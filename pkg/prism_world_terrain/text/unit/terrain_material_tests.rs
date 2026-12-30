//! Executable evidence for the terrain material layer.
//!
//! The tests pin these claims:
//!
//! 1. Every derived weight table is normalised to [`MATERIAL_WEIGHT_ONE`], lists
//!    strictly ascending layers and fits one vertex attribute.
//! 2. The shipped rule table produces the plane, slope, cliff and snow-line
//!    fixture tables, with the exact numbers in [`fixture_tables`].
//! 3. Every band is half-open, so a sample exactly on a threshold has one
//!    defined table and the neighbouring sample one bucket below has another.
//! 4. One bucket absorbs every slope inside it, and a normal is quantised once.
//! 5. Two LODs of the same tile derive identical weights at every shared world
//!    position of real baked meshes.
//! 6. Both sides of a face seam derive identical weights for the same world
//!    point, also when the two normals differ inside one bucket.
//! 7. A representation switch keeps the weights, and a table that scores by
//!    representation is refused instead of silently changing the surface.
//! 8. The packed GPU attribute round-trips bit for bit.
//! 9. Each of the four budgets rejects a request one unit past its limit.
//! 10. Derivation is order independent and bitwise reproducible.
//! 11. Invalid tables, samples and attributes are rejected explicitly.

use super::*;

use alloc::vec::Vec;

/// Edge length of the baked material fixtures, in metres.
const LATTICE_METRES: f32 = 4.0;

/// Height every seam and representation fixture is sampled at.
const SEAM_HEIGHT_MM: i64 = 800;

/// LOD of the seam fixtures, so a row carries five samples.
const SEAM_LOD: u32 = 2;

/// A fixture that failed, with the reason.
///
/// The payload is only inspected through the derived `Debug` output, which the
/// compiler cannot see, so the variants are marked as used explicitly.
#[allow(dead_code)]
#[derive(Debug)]
enum TestError {
    /// The material layer refused an input.
    Material(MaterialError),
    /// The cube-sphere projection refused a face coordinate.
    CubeSphere(CubeSphereError),
    /// The tile key refused a level.
    Tile(TileError),
    /// The bake refused a heightfield.
    Bake(BakeError<core::convert::Infallible>),
    /// The import refused a sample stream.
    Import(HeightfieldImportError),
    /// The seam contract refused a row.
    Seam(FaceSeamError),
    /// The representation contract refused a surface.
    Transition(RepresentationTransitionError),
    /// The heightfield specification refused a grid.
    Representation(RepresentationError),
    /// A documented invariant did not hold.
    Invariant(&'static str),
}

impl From<MaterialError> for TestError {
    fn from(error: MaterialError) -> Self {
        Self::Material(error)
    }
}

impl From<CubeSphereError> for TestError {
    fn from(error: CubeSphereError) -> Self {
        Self::CubeSphere(error)
    }
}

impl From<TileError> for TestError {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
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

impl From<FaceSeamError> for TestError {
    fn from(error: FaceSeamError) -> Self {
        Self::Seam(error)
    }
}

impl From<RepresentationTransitionError> for TestError {
    fn from(error: RepresentationTransitionError) -> Self {
        Self::Transition(error)
    }
}

impl From<RepresentationError> for TestError {
    fn from(error: RepresentationError) -> Self {
        Self::Representation(error)
    }
}

/// A fixture sample at the lower bound of `bucket`, at `height_mm`, on a
/// heightfield.
fn sample_at(bucket: u8, height_mm: i64) -> Result<MaterialSample, TestError> {
    sample_of(bucket, height_mm, RegionRepresentation::Heightfield)
}

/// A fixture sample at the lower bound of `bucket`, at `height_mm`.
fn sample_of(
    bucket: u8,
    height_mm: i64,
    representation: RegionRepresentation,
) -> Result<MaterialSample, TestError> {
    let slope = SlopeQ16::from_q16(u16::from(bucket) * MATERIAL_SLOPE_BUCKET_WIDTH);
    Ok(MaterialSample::new(slope, height_mm, representation)?)
}

/// Derives the table of one fixture sample and asserts its exact contents.
fn expect_table(
    set: &MaterialLayerSet,
    bucket: u8,
    height_mm: i64,
    layers: &[u8],
    weights: &[u16],
) -> Result<(), TestError> {
    let derived = set.derive(sample_at(bucket, height_mm)?)?;
    assert_eq!(
        derived.layers(),
        layers,
        "layers at bucket {bucket} height {height_mm}"
    );
    assert_eq!(
        derived.weights(),
        weights,
        "weights at bucket {bucket} height {height_mm}"
    );
    assert_eq!(derived.sum(), u32::from(MATERIAL_WEIGHT_ONE));
    Ok(())
}

/// The height of one lattice sample of the material fixture, in millimetres.
///
/// The surface tilts by 500 mm/m along `x` and 80 mm/m along `z`. Both ramps are
/// multiples of the coarse and the fine grid step, so a lattice sample is a pure
/// function of the world position: every LOD bakes the same heights, the same
/// finite-difference normals and therefore the same weights.
fn lattice_height_mm(x: usize, z: usize, side: usize) -> i64 {
    let segments = (side - 1) as i64;
    let x = x as i64;
    let z = z as i64;
    200 + (2000 * x) / segments + (320 * z) / segments
}

/// Reads the baked height of one lattice sample, in millimetres.
fn baked_height_mm(field: &HeightfieldTile, x: usize, z: usize) -> Result<i64, TestError> {
    let column = u32::try_from(x).map_err(|_| TestError::Invariant("column fits in u32"))?;
    let row = u32::try_from(z).map_err(|_| TestError::Invariant("row fits in u32"))?;
    let raw = field
        .height_mm([column, row])
        .ok_or(TestError::Invariant("the lattice sample exists"))?;
    i64::try_from(raw).map_err(|_| TestError::Invariant("the height fits in i64"))
}

/// Bakes one LOD of the material fixture and returns the field, its mesh and the
/// lattice edge length.
fn baked_lattice(
    level: u8,
    limits: BakeLimits,
) -> Result<(HeightfieldTile, HeightfieldMesh, usize), TestError> {
    let side = (1usize << level) + 1;
    let tile = TileKey::new(CubeFace::PositiveY, level, 0, 0)?;
    let spec = HeightfieldSpec::new(side as u32, 1)?;
    let mut samples = Vec::new();
    for z in 0..side {
        for x in 0..side {
            samples.push(lattice_height_mm(x, z, side) as i16);
        }
    }
    let field = HeightfieldTile::from_encoded_samples(tile, spec, 7, samples, limits)?;
    let mesh = HeightfieldMesh::build(&field, [LATTICE_METRES, LATTICE_METRES], limits)?;
    Ok((field, mesh, side))
}

/// The cubemap face coordinate of lattice index `index` on `segments` cells.
fn axis_coord(index: u32, segments: u32) -> f32 {
    2.0 * index as f32 / segments as f32 - 1.0
}

/// The world position of one lattice point of `face`.
fn lattice_position(
    face: CubeFace,
    u_index: u32,
    v_index: u32,
    segments: u32,
) -> Result<[f32; 3], TestError> {
    let uv = FaceUv::new(
        face,
        axis_coord(u_index, segments),
        axis_coord(v_index, segments),
    )?;
    Ok(face_uv_to_direction(uv).components())
}

/// The `(u, v)` lattice indices of sample `index` on `face_edge`.
fn edge_lattice(face_edge: FaceEdge, index: u32, segments: u32) -> (u32, u32) {
    let constant = face_edge.constant_index(segments);
    match face_edge.axis() {
        FaceAxis::U => (index, constant),
        FaceAxis::V => (constant, index),
    }
}

/// A full square lattice of `face` at `lod`, in `z * side + x` order.
#[allow(clippy::type_complexity)]
fn sphere_lattice(
    face: CubeFace,
    lod: u32,
) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>), TestError> {
    let segments = 1u32 << lod;
    let side = segments as usize + 1;
    // The region contract wants one vertex per lattice point, in `z * side + x`
    // order.
    let mut vertices = Vec::new();
    for z in 0..segments + 1 {
        for x in 0..segments + 1 {
            vertices.push(lattice_position(face, x, z, segments)?);
        }
    }
    let mut normals = Vec::new();
    for position in &vertices {
        normals.push(*position);
    }
    let mut indices = Vec::new();
    let step = side as u32;
    for z in 0..segments {
        for x in 0..segments {
            let base = z * step + x;
            indices.push(base);
            indices.push(base + step);
            indices.push(base + 1);
            indices.push(base + 1);
            indices.push(base + step);
            indices.push(base + step + 1);
        }
    }
    Ok((vertices, normals, indices))
}

/// The length of `vector`.
fn length(vector: [f32; 3]) -> f32 {
    libm::sqrtf(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
}

/// The distance between two world positions.
fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    length([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

/// A unit normal whose sine of the slope is exactly `bucket * 256 + offset`,
/// so the sample lands inside `bucket` while the normal itself is new.
fn bent_normal(base: [f32; 3], bucket: u8, offset: u16) -> Result<[f32; 3], TestError> {
    let target = u16::from(bucket) * MATERIAL_SLOPE_BUCKET_WIDTH + offset;
    let sine = f32::from(target) / 65_536.0;
    let cosine_squared = 1.0 - sine * sine;
    if cosine_squared <= 0.0 {
        return Err(TestError::Invariant("the bent normal stays on the sphere"));
    }
    let cosine = libm::sqrtf(cosine_squared);
    let horizontal = libm::sqrtf(base[0] * base[0] + base[2] * base[2]);
    let (x, z) = if horizontal > 0.0 {
        (base[0] / horizontal, base[2] / horizontal)
    } else {
        (1.0, 0.0)
    };
    Ok([x * sine, cosine, z * sine])
}

#[test]
fn every_bucket_and_height_band_derives_a_normalised_table() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    let heights = [
        MATERIAL_HEIGHT_MIN_MM,
        0,
        99,
        100,
        500,
        1499,
        1500,
        2000,
        MATERIAL_HEIGHT_MAX_MM,
    ];
    let mut derived = 0u32;
    for bucket in 0..=255u8 {
        for height_mm in heights {
            let weights = set.derive(sample_at(bucket, height_mm)?)?;
            assert!(!weights.is_empty(), "a table always has a layer");
            assert!(
                weights.len() <= TERRAIN_MATERIAL_VERTEX_LAYERS,
                "{} layers at bucket {bucket} height {height_mm}",
                weights.len()
            );
            assert_eq!(weights.sum(), u32::from(MATERIAL_WEIGHT_ONE));
            let mut total = 0u32;
            for weight in weights.weights() {
                assert!(*weight > 0, "a listed layer carries weight");
                total += u32::from(*weight);
            }
            assert_eq!(total, u32::from(MATERIAL_WEIGHT_ONE));
            for pair in weights.layers().windows(2) {
                assert!(pair[0] < pair[1], "layers are strictly ascending");
            }
            derived += 1;
        }
    }
    assert_eq!(derived, 256 * heights.len() as u32);
    Ok(())
}

#[test]
fn fixture_tables_match_the_plane_slope_cliff_and_snow_line() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    // Plane: flat ground below the snow line is grass.
    expect_table(&set, 20, 500, &[4], &[65_535])?;
    // Slope: 33° and mid height splits half soil, half grass.
    expect_table(&set, 80, 500, &[1, 4], &[32_768, 32_767])?;
    // Cliff: 78° is bare rock whatever the mid height is.
    expect_table(&set, 200, 800, &[0], &[65_535])?;
    // Snow line: high ground below the rock slope splits rock and snow.
    expect_table(&set, 120, 1600, &[0, 3], &[32_768, 32_767])?;
    Ok(())
}

#[test]
fn band_edges_are_half_open() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    // Slope hand-over at bucket 96: `[0, 96)` is soil and grass, `[96, ...)`
    // also matches rock.
    expect_table(&set, 95, 500, &[1, 4], &[32_768, 32_767])?;
    expect_table(&set, 96, 500, &[0, 1], &[32_768, 32_767])?;
    // Height hand-over at 1500 mm: `[100, 1500)` is soil and grass,
    // `[1500, ...)` is rock and snow.
    expect_table(&set, 120, 1499, &[0, 1], &[32_768, 32_767])?;
    expect_table(&set, 120, 1500, &[0, 3], &[32_768, 32_767])?;
    // Height hand-over at 100 mm: `[...min, 100)` is sand, `[100, ...)` grass.
    expect_table(&set, 20, 99, &[2], &[65_535])?;
    expect_table(&set, 20, 100, &[4], &[65_535])?;
    // The bands themselves are half-open and reject an empty interval.
    assert!(SlopeBand::new(96, 96).is_err());
    assert!(SlopeBand::new(100, 96).is_err());
    assert!(SlopeBand::new(0, 257).is_err());
    assert!(HeightBand::new(100, 100).is_err());
    assert!(SlopeBand::new(96, 160)?.contains(SlopeBucket::new(96)));
    assert!(!SlopeBand::new(96, 160)?.contains(SlopeBucket::new(160)));
    assert!(HeightBand::new(100, 1500)?.contains(100));
    assert!(!HeightBand::new(100, 1500)?.contains(1500));
    Ok(())
}

#[test]
fn one_bucket_absorbs_every_slope_inside_it() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    for bucket in 0..=255u8 {
        let lower = set.derive(sample_at(bucket, 500)?)?;
        for offset in [1u16, 127, 255] {
            let raw = u16::from(bucket) * MATERIAL_SLOPE_BUCKET_WIDTH + offset;
            let sample = MaterialSample::new(
                SlopeQ16::from_q16(raw),
                500,
                RegionRepresentation::Heightfield,
            )?;
            assert_eq!(sample.slope_bucket().index(), bucket);
            assert_eq!(
                set.derive(sample)?,
                lower,
                "bucket {bucket} offset {offset}"
            );
        }
    }
    // A float normal is quantised once, so an integer normal of the same
    // direction lands on the same sine.
    let integer = SlopeQ16::from_normal_q16([3, 4, 0])?;
    let float = SlopeQ16::from_normal_f32([0.6, 0.8, 0.0])?;
    assert_eq!(integer.q16(), 39_321);
    assert_eq!(float.q16(), integer.q16());
    assert_eq!(integer.bucket().index(), 153);
    assert_eq!(SlopeQ16::from_normal_q16([0, 1, 0])?, SlopeQ16::ZERO);
    assert_eq!(SlopeQ16::from_normal_q16([0, 0, 1])?, SlopeQ16::MAX);
    Ok(())
}

#[test]
fn the_same_world_point_keeps_its_weights_across_lods() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    let limits = BakeLimits {
        max_samples: 1 << 20,
        max_bytes: 1 << 26,
    };
    let (coarse_field, coarse_mesh, coarse_side) = baked_lattice(2, limits)?;
    let (fine_field, fine_mesh, fine_side) = baked_lattice(4, limits)?;
    assert_eq!(coarse_side, 5);
    assert_eq!(fine_side, 17);
    assert_eq!(coarse_mesh.positions().len(), 25);
    assert_eq!(fine_mesh.positions().len(), 289);
    let stride = (fine_side - 1) / (coarse_side - 1);
    let mut shared = 0usize;
    let mut tables = Vec::new();
    for coarse_z in 0..coarse_side {
        for coarse_x in 0..coarse_side {
            let fine_x = coarse_x * stride;
            let fine_z = coarse_z * stride;
            let coarse_index = coarse_z * coarse_side + coarse_x;
            let fine_index = fine_z * fine_side + fine_x;
            assert_eq!(
                coarse_mesh.positions()[coarse_index],
                fine_mesh.positions()[fine_index],
                "same world position at ({coarse_x}, {coarse_z})"
            );
            assert_eq!(
                coarse_mesh.normals()[coarse_index],
                fine_mesh.normals()[fine_index],
                "same normal at ({coarse_x}, {coarse_z})"
            );
            let coarse_height = baked_height_mm(&coarse_field, coarse_x, coarse_z)?;
            let fine_height = baked_height_mm(&fine_field, fine_x, fine_z)?;
            assert_eq!(coarse_height, fine_height);
            let coarse_table = set.derive(MaterialSample::from_normal_f32(
                coarse_mesh.normals()[coarse_index],
                coarse_height,
                RegionRepresentation::Heightfield,
            )?)?;
            let fine_table = set.derive(MaterialSample::from_normal_f32(
                fine_mesh.normals()[fine_index],
                fine_height,
                RegionRepresentation::Heightfield,
            )?)?;
            assert_eq!(
                coarse_table, fine_table,
                "weights at ({coarse_x}, {coarse_z})"
            );
            for layer in MaterialLayer::ALL {
                assert!(
                    coarse_table
                        .weight_of(layer)
                        .abs_diff(fine_table.weight_of(layer))
                        <= 1
                );
            }
            if !tables.contains(&coarse_table) {
                tables.push(coarse_table);
            }
            shared += 1;
        }
    }
    assert_eq!(shared, 25);
    // The tile crosses the snow line, so the fixture really exercises more than
    // one rule row.
    assert_eq!(tables.len(), 2);
    Ok(())
}

#[test]
fn both_sides_of_a_face_seam_derive_the_same_weights() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    let segments = 1u32 << SEAM_LOD;
    let mut samples = 0usize;
    let mut bent = 0usize;
    let mut max_gap = 0.0f32;
    for face in CubeFace::ALL {
        for edge in TileEdge::ALL {
            let face_edge = FaceEdge::new(face, edge);
            let pairing = face_seam_neighbor(face_edge);
            let neighbor_edge = pairing.face_edge();
            let tile = TileKey::new(face, SEAM_LOD as u8, 0, 0)?;
            let (positions, normals, indices) = sphere_lattice(face, SEAM_LOD)?;
            let surface = RegionSurface::heightfield(tile, positions, normals, indices, edge)?;
            let row = surface
                .boundary_row()
                .ok_or(TestError::Invariant("a heightfield publishes a row"))?;
            assert_eq!(row.vertices().len(), segments as usize + 1);
            for (index, vertex) in row.vertices().iter().enumerate() {
                let index = index as u32;
                let neighbor_index = pairing.map_lattice(index, segments, segments)?;
                let (u_index, v_index) = edge_lattice(neighbor_edge, neighbor_index, segments);
                let neighbor_position =
                    lattice_position(neighbor_edge.face(), u_index, v_index, segments)?;
                let gap = distance(vertex.position, neighbor_position);
                if gap > max_gap {
                    max_gap = gap;
                }
                assert_eq!(
                    vertex.position, neighbor_position,
                    "seam position on {face_edge:?} sample {index}"
                );
                // The same world point and the same normal: identical tables.
                let near = set.derive(MaterialSample::from_normal_f32(
                    vertex.normal,
                    SEAM_HEIGHT_MM,
                    RegionRepresentation::Heightfield,
                )?)?;
                let far = set.derive(MaterialSample::from_normal_f32(
                    vertex.normal,
                    SEAM_HEIGHT_MM,
                    RegionRepresentation::DualContouring,
                )?)?;
                assert_eq!(near, far);
                // A normal-band mismatch that stays inside one slope bucket also
                // keeps the tables identical: two different normals, same bucket.
                let bucket = SlopeQ16::from_normal_f32(vertex.normal)?.bucket().index();
                let low = bent_normal(vertex.normal, bucket, 40)?;
                let high = bent_normal(vertex.normal, bucket, 216)?;
                assert_ne!(low, high, "the two bent normals really differ");
                assert_eq!(
                    SlopeQ16::from_normal_f32(low)?.bucket().index(),
                    bucket,
                    "the bent normal stays inside the bucket"
                );
                let left = set.derive(MaterialSample::from_normal_f32(
                    low,
                    SEAM_HEIGHT_MM,
                    RegionRepresentation::Heightfield,
                )?)?;
                let right = set.derive(MaterialSample::from_normal_f32(
                    high,
                    SEAM_HEIGHT_MM,
                    RegionRepresentation::DualContouring,
                )?)?;
                assert_eq!(left, right, "within-bucket normals share the table");
                bent += 1;
                samples += 1;
            }
        }
    }
    // Six faces times four edges times five samples of a LOD-2 row.
    assert_eq!(samples, 6 * 4 * (segments as usize + 1));
    assert_eq!(bent, samples);
    // The paired faces project the shared edge onto the same `f32` bits, so the
    // gap is exactly zero and not merely small.
    assert_eq!(max_gap, 0.0, "max seam gap {max_gap}");
    Ok(())
}

#[test]
fn a_representation_switch_keeps_the_weight_semantics() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    assert!(set.representation_invariant());
    set.validate_representation_invariance()?;
    // The shipped table ignores the representation over the whole domain.
    let heights = [
        MATERIAL_HEIGHT_MIN_MM,
        99,
        100,
        1499,
        1500,
        2000,
        MATERIAL_HEIGHT_MAX_MM,
    ];
    for bucket in 0..=255u8 {
        for height_mm in heights {
            let heightfield = set.derive(sample_of(
                bucket,
                height_mm,
                RegionRepresentation::Heightfield,
            )?)?;
            let contour = set.derive(sample_of(
                bucket,
                height_mm,
                RegionRepresentation::DualContouring,
            )?)?;
            assert_eq!(heightfield, contour);
        }
    }
    // A table that scores by representation is refused, and it really would
    // change the weights.
    let dependent = MaterialLayerSet::new(&[
        MaterialLayerRule::with_representation_scales(
            MaterialLayer::Rock,
            SlopeBand::full(),
            HeightBand::full(),
            65_535,
            32_768,
        )?,
        MaterialLayerRule::with_representation_scales(
            MaterialLayer::Soil,
            SlopeBand::full(),
            HeightBand::full(),
            32_768,
            65_535,
        )?,
    ])?;
    assert!(!dependent.representation_invariant());
    assert_eq!(
        dependent.validate_representation_invariance(),
        Err(MaterialError::RepresentationScaleMismatch)
    );
    let heightfield = dependent.derive(sample_of(0, 500, RegionRepresentation::Heightfield)?)?;
    let contour = dependent.derive(sample_of(0, 500, RegionRepresentation::DualContouring)?)?;
    assert_ne!(heightfield, contour);
    // Both representations of the same lattice share the boundary row, so the
    // switch hands the same vertices - and the same weights - to the renderer.
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let (positions, normals, indices) = sphere_lattice(tile.face(), u32::from(tile.level()))?;
    let heightfield_surface = RegionSurface::heightfield(
        tile,
        positions.clone(),
        normals.clone(),
        indices.clone(),
        TileEdge::South,
    )?;
    let row = heightfield_surface
        .boundary_row()
        .ok_or(TestError::Invariant("a heightfield publishes a row"))?
        .clone();
    let contour_surface = RegionSurface::dual_contouring(tile, positions, normals, indices)?
        .with_boundary_row(row)?;
    assert_eq!(
        contour_surface.representation(),
        RegionRepresentation::DualContouring
    );
    let heightfield_row = heightfield_surface
        .boundary_row()
        .ok_or(TestError::Invariant("a heightfield publishes a row"))?;
    let contour_row = contour_surface
        .boundary_row()
        .ok_or(TestError::Invariant("the contour region publishes a row"))?;
    assert_eq!(heightfield_row.vertices(), contour_row.vertices());
    for (left, right) in heightfield_row
        .vertices()
        .iter()
        .zip(contour_row.vertices())
    {
        let before = set.derive(MaterialSample::from_normal_f32(
            left.normal,
            SEAM_HEIGHT_MM,
            RegionRepresentation::Heightfield,
        )?)?;
        let after = set.derive(MaterialSample::from_normal_f32(
            right.normal,
            SEAM_HEIGHT_MM,
            RegionRepresentation::DualContouring,
        )?)?;
        assert_eq!(before, after);
    }
    Ok(())
}

#[test]
fn the_packed_vertex_round_trips_bit_for_bit() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    // The u8 grid refines u16 exactly: 255 * 257 == 65535.
    assert_eq!(
        u16::from(MATERIAL_PACKED_WEIGHT_ONE) * 257,
        MATERIAL_WEIGHT_ONE
    );
    let table = set.derive(sample_at(80, 500)?)?;
    assert_eq!(table.weights(), &[32_768, 32_767]);
    assert!(!table.is_vertex_domain());
    let packed = table.pack()?;
    assert_eq!(packed.slots(), 2);
    assert_eq!(packed.weights(), [128, 127, 0, 0]);
    assert_eq!(packed.layers(), [1, 4, 0, 0]);
    assert_eq!(packed.layer_mask(), 0b0001_0010);
    assert_eq!(packed.to_bytes(), [128, 127, 0, 0, 1, 4, 0, 0]);
    let decoded = packed.decode()?;
    assert_eq!(decoded.layers(), &[1, 4]);
    assert_eq!(decoded.weights(), &[32_896, 32_639]);
    assert_eq!(decoded.sum(), u32::from(MATERIAL_WEIGHT_ONE));
    assert!(decoded.is_vertex_domain());
    for (wide, narrow) in table.weights().iter().zip(decoded.weights()) {
        assert!(wide.abs_diff(*narrow) <= u16::from(MATERIAL_PACKED_WEIGHT_ONE));
    }
    // Decoding and re-encoding is the identity on the packed attribute.
    assert_eq!(decoded.pack()?, packed);
    // A one-hot table needs one slot and survives decoding unchanged.
    let one_hot = set.derive(sample_at(200, 800)?)?;
    let single = one_hot.pack()?;
    assert_eq!(single.slots(), 1);
    assert_eq!(single.weights(), [255, 0, 0, 0]);
    assert_eq!(single.layers(), [0, 0, 0, 0]);
    assert_eq!(single.layer_mask(), 0b0000_0001);
    assert_eq!(single.decode()?, one_hot);
    // Five layers do not fit one vertex attribute.
    let five = MaterialLayerSet::new(&[
        MaterialLayerRule::new(
            MaterialLayer::Rock,
            SlopeBand::full(),
            HeightBand::full(),
            65_535,
        )?,
        MaterialLayerRule::new(
            MaterialLayer::Soil,
            SlopeBand::full(),
            HeightBand::full(),
            65_535,
        )?,
        MaterialLayerRule::new(
            MaterialLayer::Sand,
            SlopeBand::full(),
            HeightBand::full(),
            65_535,
        )?,
        MaterialLayerRule::new(
            MaterialLayer::Snow,
            SlopeBand::full(),
            HeightBand::full(),
            65_535,
        )?,
        MaterialLayerRule::new(
            MaterialLayer::Grass,
            SlopeBand::full(),
            HeightBand::full(),
            65_535,
        )?,
    ])?;
    let derived = five.derive(sample_at(0, 500)?)?;
    assert_eq!(derived.len(), 5);
    assert_eq!(derived.weights(), &[13_107u16; 5]);
    assert_eq!(derived.pack(), Err(MaterialError::VertexLayersExceeded));
    Ok(())
}

#[test]
fn every_budget_rejects_one_unit_past_its_limit() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    let samples = [
        sample_at(0, 0)?,
        sample_at(20, 500)?,
        sample_at(80, 1500)?,
        sample_at(200, 800)?,
    ];
    let work = set.estimate(samples.len() as u64)?;
    assert_eq!(work.layers(), 5);
    assert_eq!(work.vertices(), 4);
    assert_eq!(work.weight_bytes(), 32);
    assert_eq!(work.work_units(), 24);
    let roomy = MaterialBudget::new(5, 4, 32, 24);
    assert_eq!(work.admits(roomy), Ok(()));
    assert_eq!(
        work.admits(MaterialBudget::new(4, 4, 32, 24)),
        Err(MaterialError::LayerBudgetExceeded)
    );
    assert_eq!(
        work.admits(MaterialBudget::new(5, 3, 32, 24)),
        Err(MaterialError::VertexBudgetExceeded)
    );
    assert_eq!(
        work.admits(MaterialBudget::new(5, 4, 31, 24)),
        Err(MaterialError::WeightBudgetExceeded)
    );
    assert_eq!(
        work.admits(MaterialBudget::new(5, 4, 32, 23)),
        Err(MaterialError::WorkBudgetExceeded)
    );
    // The batch path fails closed before it allocates, with the same verdicts.
    assert!(set.derive_batch(&samples, roomy).is_ok());
    assert_eq!(
        set.derive_batch(&samples, MaterialBudget::new(4, 4, 32, 24)),
        Err(MaterialError::LayerBudgetExceeded)
    );
    assert_eq!(
        set.derive_batch(&samples, MaterialBudget::new(5, 3, 32, 24)),
        Err(MaterialError::VertexBudgetExceeded)
    );
    assert_eq!(
        set.derive_batch(&samples, MaterialBudget::new(5, 4, 31, 24)),
        Err(MaterialError::WeightBudgetExceeded)
    );
    assert_eq!(
        set.derive_batch(&samples, MaterialBudget::new(5, 4, 32, 23)),
        Err(MaterialError::WorkBudgetExceeded)
    );
    // The shipped tile budget admits one 65_536-vertex tile and no more.
    let tile_budget = MaterialBudget::tile();
    let tile_work = set.estimate(65_536)?;
    assert_eq!(tile_work.admits(tile_budget), Ok(()));
    assert_eq!(
        set.estimate(65_537)?.admits(tile_budget),
        Err(MaterialError::VertexBudgetExceeded)
    );
    // Overflow is reported instead of wrapping into a small budget.
    assert_eq!(
        MaterialWork::estimate(5, u64::MAX),
        Err(MaterialError::CostOverflow)
    );
    Ok(())
}

#[test]
fn derivation_is_order_independent_and_bitwise_reproducible() -> Result<(), TestError> {
    let set = MaterialLayerSet::shipped()?;
    let samples = [
        sample_at(0, 0)?,
        sample_at(20, 500)?,
        sample_at(80, 500)?,
        sample_of(96, 500, RegionRepresentation::DualContouring)?,
        sample_at(120, 1499)?,
        sample_of(120, 1600, RegionRepresentation::DualContouring)?,
        sample_at(200, 800)?,
        sample_at(255, MATERIAL_HEIGHT_MAX_MM)?,
    ];
    let budget = MaterialBudget::new(8, 8, 64, 48);
    let batch = set.derive_batch(&samples, budget)?;
    assert_eq!(batch.vertices().len(), samples.len());
    assert_eq!(batch.work().vertices(), 8);
    assert_eq!(batch.work().weight_bytes(), 64);
    assert_eq!(batch.work().work_units(), 48);
    let mut forward = Vec::new();
    batch.write_bytes(&mut forward)?;
    assert_eq!(forward.len(), 8 * TERRAIN_MATERIAL_VERTEX_BYTES as usize);
    // Every vertex is the packed table of its own sample.
    for (sample, vertex) in samples.iter().zip(batch.vertices()) {
        assert_eq!(*vertex, set.derive(*sample)?.pack()?);
    }
    // Reversing the input reverses the vertex stream, byte for byte.
    let mut reversed_samples = Vec::new();
    for sample in samples.iter().rev() {
        reversed_samples.push(*sample);
    }
    let reversed = set.derive_batch(&reversed_samples, budget)?;
    let mut backward = Vec::new();
    reversed.write_bytes(&mut backward)?;
    for (index, sample) in samples.iter().enumerate() {
        let mirror = samples.len() - 1 - index;
        assert_eq!(
            &forward[index * 8..index * 8 + 8],
            &backward[mirror * 8..mirror * 8 + 8],
            "sample {index} is independent of its position"
        );
        assert_eq!(batch.vertices()[index], reversed.vertices()[mirror]);
        assert_eq!(*sample, reversed_samples[mirror]);
    }
    // A second run over the same input is bitwise identical.
    let again = set.derive_batch(&samples, budget)?;
    let mut second = Vec::new();
    again.write_bytes(&mut second)?;
    assert_eq!(second, forward);
    assert_eq!(again.vertices(), batch.vertices());
    // Re-normalising the same raw scores is the one explicit normalisation
    // path, so an explicit table and a derived table cannot disagree.
    let explicit = MaterialWeights::normalize(&[1, 4], &[1, 1])?;
    assert_eq!(explicit, MaterialWeights::new(&[1, 4], &[32_768, 32_767])?);
    assert_eq!(explicit, set.derive(sample_at(80, 500)?)?);
    Ok(())
}

#[test]
fn invalid_tables_samples_and_attributes_are_rejected() -> Result<(), TestError> {
    // Layer tables.
    assert_eq!(
        MaterialLayerSet::new(&[]),
        Err(MaterialError::EmptyLayerTable)
    );
    let rock = MaterialLayerRule::new(
        MaterialLayer::Rock,
        SlopeBand::full(),
        HeightBand::full(),
        65_535,
    )?;
    let soil = MaterialLayerRule::new(
        MaterialLayer::Soil,
        SlopeBand::full(),
        HeightBand::full(),
        65_535,
    )?;
    assert_eq!(
        MaterialLayerSet::new(&[soil, rock]),
        Err(MaterialError::UnsortedLayerTable)
    );
    assert_eq!(
        MaterialLayerSet::new(&[rock, rock]),
        Err(MaterialError::DuplicateLayer)
    );
    assert_eq!(
        MaterialLayerRule::new(
            MaterialLayer::Rock,
            SlopeBand::full(),
            HeightBand::full(),
            0
        ),
        Err(MaterialError::InvalidScale)
    );
    // Weight tables.
    assert_eq!(
        MaterialWeights::new(&[], &[]),
        Err(MaterialError::EmptyWeightTable)
    );
    assert_eq!(
        MaterialWeights::new(&[1], &[]),
        Err(MaterialError::WeightTableMismatch)
    );
    assert_eq!(
        MaterialWeights::new(&[1, 4], &[65_535, 1]),
        Err(MaterialError::WeightSumNotOne)
    );
    assert_eq!(
        MaterialWeights::new(&[1, 1], &[32_768, 32_767]),
        Err(MaterialError::UnsortedLayers)
    );
    assert_eq!(
        MaterialWeights::new(&[1, 4], &[65_535, 0]),
        Err(MaterialError::ZeroWeight)
    );
    assert_eq!(
        MaterialWeights::new(&[9], &[65_535]),
        Err(MaterialError::InvalidLayerIndex)
    );
    assert_eq!(
        MaterialWeights::normalize(&[1, 4], &[0, 0]),
        Err(MaterialError::ZeroWeightSum)
    );
    // Samples.
    assert_eq!(
        MaterialSample::new(
            SlopeQ16::ZERO,
            MATERIAL_HEIGHT_MAX_MM + 1,
            RegionRepresentation::Heightfield
        ),
        Err(MaterialError::HeightOutOfRange)
    );
    assert_eq!(
        SlopeQ16::from_normal_f32([0.0, 0.0, 0.0]),
        Err(MaterialError::DegenerateNormal)
    );
    assert_eq!(
        SlopeQ16::from_normal_f32([f32::NAN, 0.0, 1.0]),
        Err(MaterialError::NonFiniteNormal)
    );
    // A sample outside every rule has no table at all.
    let sand_only = MaterialLayerSet::new(&[MaterialLayerRule::new(
        MaterialLayer::Sand,
        SlopeBand::new(0, 96)?,
        HeightBand::new(0, 100)?,
        65_535,
    )?])?;
    assert_eq!(
        sand_only.derive(sample_at(200, 500)?),
        Err(MaterialError::NoLayerMatched)
    );
    // A corrupt attribute read back from the GPU is refused, not repaired.
    let corrupt = MaterialPackedVertex::from_parts([200, 55, 0, 0], [1, 9, 0, 0], 2);
    assert_eq!(corrupt.decode(), Err(MaterialError::InvalidVertexAttribute));
    let empty = MaterialPackedVertex::from_parts([0, 0, 0, 0], [0, 0, 0, 0], 0);
    assert_eq!(empty.decode(), Err(MaterialError::InvalidVertexAttribute));
    Ok(())
}
