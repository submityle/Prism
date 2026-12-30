//! Cross-checks the representation switch against the production `SurfaceQuery`
//! path and against the shipped multi-level seam transition.
//!
//! The unit tests pin each layer's own contract. The question here is the one a
//! consumer asks: with a heightfield and a dual-contoured pool built through the
//! public API only, does an independent query implementation agree with the
//! collision surface, does a hundred mixed representation-and-LOD switches stay
//! answerable, and does a stitched seam survive being queried as collision
//! geometry?

use prism_world_terrain::{
    build_collision_lod, build_dc_collision_lod, CollisionHeightSource, CollisionLodBand,
    CollisionLodError, CollisionLodLimits, CollisionMorphMode, CollisionRepresentationKind,
    CollisionSwitchLimits, CollisionSwitchState, CubeFace, DcCollisionLodError,
    DcCollisionLodLimits, DcFaceParam, DcMultiLevelError, DcMultiLevelLimits, DcMultiLevelSeam,
    DcMultiLevelTransition, DcTransitionError, DcTransitionRail, DcTransitionRailVertex,
    MorphWeight, RegionCollisionError, RegionCollisionRepresentation, RegionCollisionSwitchError,
    RegionSurface, RepresentationTransitionError, SurfaceQuery, SurfaceQueryError,
    SurfaceQueryLimits, TerrainCollisionError, TileEdge, TileError, TileKey,
};

/// Samples per side of the level-3 fixture.
const SIDE: usize = 9;

/// The level of the fixture.
const LOD: u8 = 3;

/// The LOD distance of the seam band.
const DELTA: u32 = 1;

/// The edge the seam band lives on.
const EDGE: TileEdge = TileEdge::North;

/// The residue of comparing the collision surface with an independent query.
const QUERY_RESIDUE: f64 = 1e-9;

/// A failure raised by the code under test.
///
/// The crate is `no_std`, so none of its error types implement
/// [`std::error::Error`]; this wrapper keeps `?` usable in a test that does.
#[derive(Debug)]
enum Failure {
    /// A tile key was refused.
    Tile(TileError),
    /// A heightfield collision representation was refused.
    Lod(CollisionLodError),
    /// A dual-contouring collision representation was refused.
    Dc(DcCollisionLodError),
    /// A representation switch was refused.
    Transition(RepresentationTransitionError),
    /// A switch-side query failed.
    Query(RegionCollisionError),
    /// A collision switch was refused.
    Switch(RegionCollisionSwitchError),
    /// A transition rail was refused.
    Rail(DcTransitionError),
    /// A multi-level band was refused.
    MultiLevel(DcMultiLevelError),
    /// The independent query surface was refused.
    Surface(SurfaceQueryError),
    /// A collision-surface query failed.
    Collision(TerrainCollisionError),
    /// An assertion of this file failed.
    Message(&'static str),
}

impl core::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Tile(error) => write!(formatter, "tile: {error:?}"),
            Self::Lod(error) => write!(formatter, "collision LOD: {error:?}"),
            Self::Dc(error) => write!(formatter, "dual-contouring collision: {error:?}"),
            Self::Transition(error) => write!(formatter, "representation switch: {error:?}"),
            Self::Query(error) => write!(formatter, "collision query: {error:?}"),
            Self::Switch(error) => write!(formatter, "collision switch: {error:?}"),
            Self::Rail(error) => write!(formatter, "transition rail: {error:?}"),
            Self::MultiLevel(error) => write!(formatter, "multi-level band: {error:?}"),
            Self::Surface(error) => write!(formatter, "surface query: {error:?}"),
            Self::Collision(error) => write!(formatter, "collision surface: {error:?}"),
            Self::Message(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for Failure {}

impl From<&'static str> for Failure {
    fn from(message: &'static str) -> Self {
        Self::Message(message)
    }
}

impl From<TileError> for Failure {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
    }
}

impl From<CollisionLodError> for Failure {
    fn from(error: CollisionLodError) -> Self {
        Self::Lod(error)
    }
}

impl From<DcCollisionLodError> for Failure {
    fn from(error: DcCollisionLodError) -> Self {
        Self::Dc(error)
    }
}

impl From<RepresentationTransitionError> for Failure {
    fn from(error: RepresentationTransitionError) -> Self {
        Self::Transition(error)
    }
}

impl From<RegionCollisionError> for Failure {
    fn from(error: RegionCollisionError) -> Self {
        Self::Query(error)
    }
}

impl From<RegionCollisionSwitchError> for Failure {
    fn from(error: RegionCollisionSwitchError) -> Self {
        Self::Switch(error)
    }
}

impl From<DcTransitionError> for Failure {
    fn from(error: DcTransitionError) -> Self {
        Self::Rail(error)
    }
}

impl From<DcMultiLevelError> for Failure {
    fn from(error: DcMultiLevelError) -> Self {
        Self::MultiLevel(error)
    }
}

impl From<SurfaceQueryError> for Failure {
    fn from(error: SurfaceQueryError) -> Self {
        Self::Surface(error)
    }
}

impl From<TerrainCollisionError> for Failure {
    fn from(error: TerrainCollisionError) -> Self {
        Self::Collision(error)
    }
}

/// The result type of every test in this file.
type BoxError = Failure;

/// The analytic surface both representations sample.
///
/// Every coefficient is a dyadic rational and every product stays below `2^24`,
/// so the value is exact in `f32`. The quadratic term is what makes a refinement
/// observable: a bilinear surface is reproduced exactly at every resolution.
fn height_at_point(x: f32, z: f32) -> f32 {
    x * 0.25 - z * 0.125 + x * x * 0.015625 - z * z * 0.0078125 + x * z * 0.0625 - 1.0
}

/// A `+-0.25 m` lateral displacement, zero on the border ring.
fn node_jitter(x: usize, z: usize, side: usize) -> (f32, f32) {
    if x == 0 || z == 0 || x + 1 == side || z + 1 == side {
        return (0.0, 0.0);
    }
    let first = ((x * 7 + z * 13) % 5) as f32;
    let second = ((x * 11 + z * 3) % 5) as f32;
    ((first - 2.0) * 0.125, (second - 2.0) * 0.125)
}

/// One region's dual-contouring pool, built at a chosen spacing.
struct Pool {
    /// Vertex positions.
    positions: Vec<[f32; 3]>,
    /// Vertex normals.
    normals: Vec<[f32; 3]>,
    /// Triangle corners.
    indices: Vec<u32>,
}

impl Pool {
    /// Builds a pool of `nodes` samples per side over the extent `span`.
    fn new(nodes: usize, span: f32) -> Self {
        let step = span / (nodes - 1) as f32;
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        for row in 0..nodes {
            for column in 0..nodes {
                let x = column as f32 * step;
                let z = row as f32 * step;
                let (dx, dz) = node_jitter(column, row, nodes);
                positions.push([x + dx * step, height_at_point(x, z), z + dz * step]);
                // A plain upward normal: the collision queries below are
                // independent of the shading normal, and the builder only checks
                // that every normal is finite.
                normals.push([0.0, 1.0, 0.0]);
            }
        }
        let mut indices: Vec<u32> = Vec::new();
        for row in 0..nodes - 1 {
            for column in 0..nodes - 1 {
                let base = (row * nodes + column) as u32;
                let stride = nodes as u32;
                indices.extend_from_slice(&[base, base + 1, base + stride]);
                indices.extend_from_slice(&[base + 1, base + stride + 1, base + stride]);
            }
        }
        Self {
            positions,
            normals,
            indices,
        }
    }
}

/// The fixture: one heightfield, its base pool, and a refinement.
struct Scene {
    /// The tile of the level-3 fixture.
    tile: TileKey,
    /// The lattice, `z * side + x`.
    heights: Vec<f32>,
    /// The seam band on [`EDGE`].
    band: CollisionLodBand,
}

impl Scene {
    /// Builds the scene.
    fn new() -> Result<Self, BoxError> {
        let tile = TileKey::new(CubeFace::PositiveZ, LOD, 0, 0)?;
        let mut heights: Vec<f32> = Vec::new();
        for z in 0..SIDE {
            for x in 0..SIDE {
                heights.push(height_at_point(x as f32, z as f32));
            }
        }
        let fine: Vec<f32> = (0..SIDE)
            .map(|index| heights[(SIDE - 1) * SIDE + index])
            .collect();
        let coarse: Vec<f32> = fine.iter().copied().step_by(1 << DELTA).collect();
        let band = CollisionLodBand::new(
            tile,
            EDGE,
            DELTA,
            &coarse,
            &fine,
            CollisionLodLimits::new(1 << 20, 1 << 20, 1 << 20, 1 << 26, 1 << 26, 8.0, 1.0e6),
        )?;
        Ok(Self {
            tile,
            heights,
            band,
        })
    }

    /// The heightfield commitment, at the fine end of its morph.
    fn heightfield(&self) -> Result<RegionCollisionRepresentation, BoxError> {
        Ok(RegionCollisionRepresentation::Heightfield(
            build_collision_lod(
                self.tile,
                EDGE,
                &self.heights,
                &self.band,
                CollisionMorphMode::DisplayBlend,
                MorphWeight::fine(DELTA)?,
                CollisionLodLimits::new(1 << 20, 1 << 20, 1 << 20, 1 << 26, 1 << 26, 8.0, 1.0e6),
            )?,
        ))
    }

    /// The base dual-contouring commitment, on the same footprint.
    fn dual_contouring(&self) -> Result<RegionCollisionRepresentation, BoxError> {
        let pool = Pool::new(SIDE, (SIDE - 1) as f32);
        Ok(RegionCollisionRepresentation::DualContouring(
            build_dc_collision_lod(
                self.tile,
                &pool.positions,
                &pool.normals,
                &pool.indices,
                DcCollisionLodLimits::new(1 << 20, 1 << 20, 1 << 24, 1 << 26, 1.0e6, 8),
            )?,
        ))
    }

    /// A refinement over the same extent, which is what a LOD switch hands the
    /// switch layer once the caller has mapped the finer tile into world space.
    fn refined(&self) -> Result<RegionCollisionRepresentation, BoxError> {
        let nodes = (SIDE - 1) * 2 + 1;
        let pool = Pool::new(nodes, (SIDE - 1) as f32);
        Ok(RegionCollisionRepresentation::DualContouring(
            build_dc_collision_lod(
                TileKey::new(CubeFace::PositiveZ, LOD + 1, 0, 0)?,
                &pool.positions,
                &pool.normals,
                &pool.indices,
                DcCollisionLodLimits::new(1 << 20, 1 << 20, 1 << 24, 1 << 26, 1.0e6, 8),
            )?,
        ))
    }
}

/// Switch budgets no scene in this file reaches.
fn switch_limits() -> CollisionSwitchLimits {
    CollisionSwitchLimits::new(1 << 24, 1 << 25, 1 << 22, 1 << 20, 1 << 30, 8.0)
}

/// The interior points used for every comparison.
fn sample_points(per_axis: usize) -> Vec<[f64; 2]> {
    let extent = (SIDE - 1) as f64;
    let mut points: Vec<[f64; 2]> = Vec::new();
    for row in 1..per_axis {
        for column in 1..per_axis {
            points.push([
                extent * column as f64 / per_axis as f64,
                extent * row as f64 / per_axis as f64,
            ]);
        }
    }
    points
}

/// Builds a query over a surface with the budget of its own lattice.
fn query_of(surface: &RegionSurface, nodes: usize) -> Result<SurfaceQuery<'_>, BoxError> {
    let triangles = 2 * (nodes - 1) * (nodes - 1);
    // The acceleration grid is at most `64^3` cells by construction, so asking
    // for exactly that ceiling keeps the budget out of the way of the fixture.
    Ok(SurfaceQuery::new(
        surface,
        SurfaceQueryLimits::new(triangles, 64 * 64 * 64, 1 << 22, 1 << 24),
    )?)
}

#[test]
fn the_collision_surface_is_what_an_independent_query_sees() -> Result<(), BoxError> {
    let scene = Scene::new()?;
    let pool = Pool::new(SIDE, (SIDE - 1) as f32);
    let surface = RegionSurface::dual_contouring(
        scene.tile,
        pool.positions.clone(),
        pool.normals.clone(),
        pool.indices.clone(),
    )?;
    let query = query_of(&surface, SIDE)?;
    let representation = scene.dual_contouring()?;
    let collision = match &representation {
        RegionCollisionRepresentation::DualContouring(representation) => representation,
        RegionCollisionRepresentation::Heightfield(_) => {
            return Err("the fixture is a dual-contouring pool".into());
        }
    };
    assert!(
        collision.verify_pool(&pool.positions, &pool.normals, &pool.indices),
        "the collision pool is the display pool"
    );
    assert_eq!(
        collision.height_error_bound(),
        0.0,
        "an adopted pool declares an exact bound, not a small one"
    );

    let mut checked = 0_usize;
    let mut worst = 0.0_f64;
    for point in sample_points(9) {
        let independent = query.height_at(point)?.height();
        let baked = representation.height_at(point)?;
        let difference = (independent - baked).abs();
        assert!(
            difference <= QUERY_RESIDUE,
            "the independent query and the collision surface disagree by {difference} at {point:?}"
        );
        worst = worst.max(difference);
        checked += 1;
    }
    assert_eq!(checked, 64, "sixty-four interior samples were compared");
    assert!(worst <= QUERY_RESIDUE, "the worst gap is {worst:e}");
    assert_eq!(
        representation.kind(),
        CollisionRepresentationKind::DualContouring
    );
    Ok(())
}

#[test]
fn a_hundred_mixed_switches_never_leave_a_hole() -> Result<(), BoxError> {
    let scene = Scene::new()?;
    let ladder = [
        scene.heightfield()?,
        scene.dual_contouring()?,
        scene.refined()?,
    ];
    let points = sample_points(4);
    let mut state = CollisionSwitchState::new(scene.dual_contouring()?);
    let mut switches = 0_usize;
    let mut queries = 0_usize;
    let mut worst = 0.0_f32;
    let mut representations = 0_usize;
    let mut lods = 0_usize;
    for step in 0..100_usize {
        // The stride is coprime with the ladder length, so every step moves and
        // no iteration re-commits the side that is already active.
        let next = ladder[(step * 2) % ladder.len()].clone();
        let receipt = state.switch(next, switch_limits())?;
        assert!(
            receipt.fully_covered(),
            "both sides cover the whole footprint at step {step}"
        );
        assert_eq!(
            receipt.covered(),
            receipt.samples,
            "no sample of the footprint is uncovered"
        );
        if receipt.switched_representation() {
            representations += 1;
        }
        if receipt.switched_lod() {
            lods += 1;
        }
        worst = worst.max(receipt.measured_deviation);
        switches += 1;
        // The display clears the old surface a frame after the new one is
        // committed; this window is exactly where a fall-through would show up.
        for point in &points {
            state.height_at(*point)?;
            queries += 1;
        }
    }
    assert_eq!(switches, 100, "one hundred switches were committed");
    assert_eq!(queries, 900, "nine hundred queries were answered");
    assert!(
        representations > 0 && lods > 0,
        "both axes really moved: {representations} representation and {lods} LOD switches"
    );
    assert!(
        worst <= switch_limits().max_switch_deviation,
        "the worst measured deviation is {worst:e}"
    );
    // Collapsing the overlap keeps the region answerable: the surviving side
    // covers the footprint on its own.
    let superseded = state.settle().ok_or("a side was superseded")?;
    assert_ne!(
        superseded.fingerprint(),
        state.fingerprint(),
        "the collapsed side is not the surviving one"
    );
    for point in &points {
        state.height_at(*point)?;
    }
    Ok(())
}

/// Two flat blocks with a gap between them, and the rails that bridge it.
fn seam_pool(delta: u32) -> Result<(Pool, DcMultiLevelTransition), BoxError> {
    let segments = 4_usize;
    let step = 1_u32 << delta;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    // The west block spans x in [-4, -0.25]; the east block x in [0.25, 4].
    for (minimum, maximum) in [(-4.0_f32, -0.25_f32), (0.25, 4.0)] {
        let base = positions.len() as u32;
        for corner in [
            [minimum, 0.0, 0.0],
            [maximum, 0.0, 0.0],
            [minimum, 0.0, 4.0],
            [maximum, 0.0, 4.0],
        ] {
            positions.push(corner);
            normals.push([0.0, 1.0, 0.0]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
        indices.extend_from_slice(&[base + 1, base + 3, base + 2]);
    }
    let mut coarse_vertices: Vec<DcTransitionRailVertex> = Vec::new();
    for index in 0..=segments {
        coarse_vertices.push(DcTransitionRailVertex {
            position: [-0.25, 0.0, index as f32],
            normal: [0.0, 1.0, 0.0],
            face_uv: DcFaceParam::new(0, index as u32 * step),
        });
    }
    // The fine rail carries exactly one midpoint vertex per coarse segment,
    // which is what makes the pair 2:1 at every level of the multi-level band.
    let mut fine_vertices: Vec<DcTransitionRailVertex> = Vec::new();
    for index in 0..=segments * step as usize {
        fine_vertices.push(DcTransitionRailVertex {
            position: [0.25, 0.0, index as f32 / step as f32],
            normal: [0.0, 1.0, 0.0],
            face_uv: DcFaceParam::new(0, index as u32),
        });
    }
    let coarse = DcTransitionRail::open(coarse_vertices)?;
    let fine = DcTransitionRail::open(fine_vertices)?;
    let band = DcMultiLevelTransition::build(
        DcMultiLevelSeam::new(LOD as u32, LOD as u32 + delta)?,
        &coarse,
        &fine,
        DcMultiLevelLimits {
            max_delta: 4,
            max_vertices: 1 << 22,
            max_triangles: 1 << 22,
            max_work_units: 1 << 26,
            max_bytes: 1 << 28,
            max_abs_coordinate: 1.0e6,
        },
    )?;
    let base = positions.len() as u32;
    positions.extend_from_slice(band.positions());
    normals.extend_from_slice(band.normals());
    for corner in band.indices() {
        indices.push(base + corner);
    }
    Ok((
        Pool {
            positions,
            normals,
            indices,
        },
        band,
    ))
}

#[test]
fn a_stitched_seam_is_closed_under_collision_queries() -> Result<(), BoxError> {
    for delta in 1..=3_u32 {
        let (stitched, band) = seam_pool(delta)?;
        // Two flat blocks, four corners and two triangles each.
        let block_vertices = 2 * 4;
        let block_indices = 2 * 2 * 3;
        let block_triangles = 2 * 2;
        let representation = build_dc_collision_lod(
            TileKey::new(CubeFace::PositiveZ, LOD, 0, 0)?,
            &stitched.positions,
            &stitched.normals,
            &stitched.indices,
            DcCollisionLodLimits::new(1 << 20, 1 << 20, 1 << 24, 1 << 26, 1.0e6, 8),
        )?;
        assert!(
            representation.verify_pool(&stitched.positions, &stitched.normals, &stitched.indices),
            "the band is part of the collision pool"
        );
        // 32 samples on each side of the seam line, all inside the band's span.
        let mut sampled = 0_usize;
        let mut on_plane = 0_usize;
        let mut from_band = 0_usize;
        let mut worst = 0.0_f64;
        for x in [-0.125_f64, 0.125] {
            for step in 0..32_usize {
                let z = 4.0 * (step as f64 + 0.5) / 32.0;
                let sample = representation.height_at([x, z])?;
                assert!(sample.height().is_finite(), "a seam sample is finite");
                if sample.height() == 0.0 {
                    on_plane += 1;
                }
                worst = worst.max(sample.height().abs());
                match sample.source() {
                    CollisionHeightSource::Triangle { triangle } => {
                        assert!(
                            triangle as usize >= block_triangles,
                            "the sample was answered by a band triangle"
                        );
                    }
                    CollisionHeightSource::Patch { .. } => {
                        return Err("a triangle soup never reports a patch source".into());
                    }
                }
                from_band += 1;
                sampled += 1;
            }
        }
        assert_eq!(sampled, 64, "sixty-four seam samples were taken");
        assert_eq!(on_plane, 64, "every seam sample is exactly on the plane");
        assert_eq!(from_band, 64, "all sixty-four came from the band");
        assert!(worst <= 1.0e-9, "the worst seam height is {worst:e}");
        assert!(
            band.seam().delta() == delta,
            "the band is the seam asked for"
        );

        // The counterfactual: without the band the same query has nowhere to
        // land. That is what "the seam cannot be fallen through" means.
        let unstitched = build_dc_collision_lod(
            TileKey::new(CubeFace::PositiveZ, LOD, 0, 0)?,
            &stitched.positions[..block_vertices],
            &stitched.normals[..block_vertices],
            &stitched.indices[..block_indices],
            DcCollisionLodLimits::new(1 << 20, 1 << 20, 1 << 24, 1 << 26, 1.0e6, 8),
        )?;
        for step in 0..32_usize {
            let z = 4.0 * (step as f64 + 0.5) / 32.0;
            assert!(
                unstitched.height_at([0.0, z]).is_err(),
                "without the band the seam has no surface"
            );
        }
    }
    Ok(())
}
