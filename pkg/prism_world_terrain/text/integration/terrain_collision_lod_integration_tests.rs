//! Cross-checks the LOD-aware collision representation against the production
//! `SurfaceQuery` path over the same `RegionSurface`.
//!
//! The collision layer bakes a heightfield patch from a morphed seam row. The
//! question this file answers is not "does the patch agree with itself" but
//! "does an independent query implementation agree on the same geometry", plus
//! "is the surface the player walks on the surface that is drawn".

use prism_world_terrain::{
    build_collision_lod, CollisionFormat, CollisionLodBand, CollisionLodError, CollisionLodLimits,
    CollisionLodRepresentation, CollisionLodState, CollisionMorphMode, CubeFace, MorphWeight,
    RegionSurface, SurfaceQuery, SurfaceQueryLimits, SurfaceRay, TileEdge, TileKey,
};

/// Samples per side of the integration fixture: `2^3 + 1`.
const SIDE: usize = 9;

/// The LOD of the integration fixture.
const LOD: u8 = 3;

/// The LOD difference of the integration fixture.
const DELTA: u32 = 2;

/// The edge the fixture morphs on.
const EDGE: TileEdge = TileEdge::South;

/// A failure raised by the code under test.
type BoxError = Box<dyn std::error::Error>;

/// One resolved lattice plus the surfaces and queries built from it.
struct Scene {
    tile: TileKey,
    heights: Vec<f32>,
    band: CollisionLodBand,
}

impl Scene {
    /// Builds the fixture.
    fn new(level: u8, delta: u32) -> Result<Self, BoxError> {
        let side = (1_usize << level) + 1;
        let tile =
            TileKey::new(CubeFace::PositiveZ, level, 0, 0).map_err(|error| format!("{error:?}"))?;
        let mut heights = Vec::with_capacity(side * side);
        for z in 0..side {
            for x in 0..side {
                heights.push(height_at(x, z));
            }
        }
        let fine = seam_row(&heights, side);
        let ratio = 1_usize << delta;
        let coarse: Vec<f32> = fine.iter().copied().step_by(ratio).collect();
        let band = CollisionLodBand::new(tile, EDGE, delta, &coarse, &fine, limits(side)?)?;
        Ok(Self {
            tile,
            heights,
            band,
        })
    }

    /// The side of this scene's lattice.
    fn side(&self) -> usize {
        (1_usize << self.tile.level()) + 1
    }

    /// Replaces this scene's lattice with the same lattice whose seam row is
    /// the morphed row, and returns a surface over it.
    ///
    /// The query is built by the caller because [`SurfaceQuery`] borrows the
    /// surface it reads.
    fn morphed_surface(
        &self,
        mode: CollisionMorphMode,
        weight: MorphWeight,
    ) -> Result<RegionSurface, BoxError> {
        let side = self.side();
        let row = self.band.morphed_heights(mode, weight.weight())?;
        let mut heights = self.heights.clone();
        for (index, value) in row.iter().enumerate() {
            // The seam row is the lattice row the layer documents: `z * side + x`
            // with the south edge at `z == 0`.
            let offset = seam_offsets(EDGE, side)[index];
            heights[offset] = *value;
        }
        surface_of(&heights, side, self.tile, EDGE)
    }

    /// Builds a collision representation at the given mode and weight.
    fn build(
        &self,
        mode: CollisionMorphMode,
        weight: MorphWeight,
    ) -> Result<CollisionLodRepresentation, BoxError> {
        Ok(build_collision_lod(
            self.tile,
            EDGE,
            &self.heights,
            &self.band,
            mode,
            weight,
            limits(self.side())?,
        )?)
    }
}

/// A deterministic height that is exact in `f32` (a ninth of a unit step).
fn height_at(x: usize, z: usize) -> f32 {
    let k = (x.wrapping_mul(7).wrapping_add(z.wrapping_mul(13))) % 16;
    (k as f32) / 8.0 - 1.0
}

/// The seam row of a lattice, in the layer's own order.
fn seam_row(heights: &[f32], side: usize) -> Vec<f32> {
    seam_offsets(EDGE, side)
        .iter()
        .map(|offset| heights[*offset])
        .collect()
}

/// The lattice offsets of the seam row, `z * side + x`.
fn seam_offsets(edge: TileEdge, side: usize) -> Vec<usize> {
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

/// The collision budget of a lattice of this side.
fn limits(side: usize) -> Result<CollisionLodLimits, BoxError> {
    let vertices = side * side;
    let triangles = 2 * (side - 1) * (side - 1);
    Ok(CollisionLodLimits::new(
        side,
        vertices,
        triangles,
        24 * vertices + 12 * triangles + 4 * vertices + 16 * side,
        side + vertices + 4 * triangles,
        f32::MAX,
        1.0e6,
    ))
}

/// Builds the surface stream of a lattice.
fn surface_of(
    heights: &[f32],
    side: usize,
    tile: TileKey,
    edge: TileEdge,
) -> Result<RegionSurface, BoxError> {
    let mut positions = Vec::with_capacity(side * side);
    for z in 0..side {
        for x in 0..side {
            let h = heights[z * side + x];
            positions.push([x as f32, h, z as f32]);
        }
    }
    let mut normals = Vec::with_capacity(side * side);
    for z in 0..side {
        for x in 0..side {
            let left = heights[z * side + x.saturating_sub(1)];
            let right = heights[z * side + (x + 1).min(side - 1)];
            let back = heights[z.saturating_sub(1) * side + x];
            let front = heights[(z + 1).min(side - 1) * side + x];
            let dx = right - left;
            let dz = front - back;
            let normal = [-dx, 2.0, -dz];
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            let scale = if length > 0.0 { 1.0 / length } else { 1.0 };
            normals.push([normal[0] * scale, normal[1] * scale, normal[2] * scale]);
        }
    }
    let mut indices = Vec::with_capacity(6 * (side - 1) * (side - 1));
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let a = (z * side + x) as u32;
            let b = (z * side + x + 1) as u32;
            let c = ((z + 1) * side + x) as u32;
            let d = ((z + 1) * side + x + 1) as u32;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    Ok(
        RegionSurface::heightfield(tile, positions, normals, indices, edge)
            .map_err(|error| format!("{error:?}"))?,
    )
}

/// Builds a query over a surface with the budget of its own lattice.
fn query_of(surface: &RegionSurface, side: usize) -> Result<SurfaceQuery<'_>, BoxError> {
    Ok(SurfaceQuery::new(
        surface,
        SurfaceQueryLimits::new(2 * (side - 1) * (side - 1), side * side, 1 << 20, 1 << 26),
    )?)
}

#[test]
fn the_patch_and_the_surface_query_agree_on_the_fine_rail() -> Result<(), BoxError> {
    let scene = Scene::new(LOD, DELTA)?;
    let surface =
        scene.morphed_surface(CollisionMorphMode::DisplayBlend, MorphWeight::fine(DELTA)?)?;
    let query = query_of(&surface, SIDE)?;
    let representation =
        scene.build(CollisionMorphMode::DisplayBlend, MorphWeight::fine(DELTA)?)?;
    let extent = (SIDE - 1) as f64;
    let mut checked = 0_usize;
    let mut worst = 0.0_f64;
    for z_step in 0..7_usize {
        for x_step in 0..7_usize {
            // The grid includes the seam row and the far edge on purpose.
            let x = x_step as f64 * extent / 6.0;
            let z = z_step as f64 * extent / 6.0;
            let independent = query.height_at([x, z])?.height();
            let baked = representation.height_at([x, z])?.height();
            let difference = (independent - baked).abs();
            assert!(
                difference <= 1.0e-9,
                "the independent query and the baked patch disagree by {difference} at [{x}, {z}]"
            );
            worst = worst.max(difference);
            checked += 1;
        }
    }
    assert_eq!(surface.positions().len(), SIDE * SIDE);
    assert_eq!(representation.collision().vertex_count(), SIDE * SIDE);
    assert_eq!(
        representation.collision().triangle_count(),
        2 * (SIDE - 1) * (SIDE - 1)
    );
    assert_eq!(
        representation.collision().format(),
        CollisionFormat::HeightfieldPatch
    );
    std::println!("independent height query: {checked} points, worst |diff| {worst}");
    Ok(())
}

#[test]
fn the_patch_and_the_surface_query_agree_on_downward_rays() -> Result<(), BoxError> {
    let scene = Scene::new(LOD, DELTA)?;
    let surface =
        scene.morphed_surface(CollisionMorphMode::DisplayBlend, MorphWeight::fine(DELTA)?)?;
    let query = query_of(&surface, SIDE)?;
    let representation =
        scene.build(CollisionMorphMode::DisplayBlend, MorphWeight::fine(DELTA)?)?;
    let mut checked = 0_usize;
    let mut worst = 0.0_f64;
    for step in 0..32_usize {
        let x = step as f64 * (SIDE - 1) as f64 / 31.0;
        let z = if step % 2 == 0 { 0.0 } else { 0.5 };
        let independent = query.height_at([x, z])?.height();
        let ray = SurfaceRay::new(
            [x as f32, (independent + 20.0) as f32, z as f32],
            [0.0, -1.0, 0.0],
        )?;
        let independent_hit = query
            .raycast(&ray, 200.0)?
            .ok_or("the independent query must hit the surface")?;
        let baked_hit = representation
            .raycast(&ray, 200.0)?
            .ok_or("the baked patch must hit the surface")?;
        let difference = (independent_hit.position()[1] - baked_hit.position()[1]).abs();
        assert!(
            difference <= 1.0e-4,
            "the two raycast paths disagree by {difference} at [{x}, {z}]"
        );
        worst = worst.max(difference);
        checked += 1;
    }
    std::println!("independent raycast: {checked} rays, worst |diff| {worst}");
    Ok(())
}

#[test]
fn the_morphed_row_is_the_row_the_surface_reports() -> Result<(), BoxError> {
    let scene = Scene::new(LOD, DELTA)?;
    for level in 0..=DELTA {
        for mode in [
            CollisionMorphMode::DisplayBlend,
            CollisionMorphMode::ConservativeEnvelope,
        ] {
            let weight = MorphWeight::new(level, DELTA)?;
            let surface = scene.morphed_surface(mode, weight)?;
            let row = surface
                .boundary_row()
                .ok_or("a heightfield surface must carry its boundary row")?;
            let expected = scene.band.morphed_heights(mode, weight.weight())?;
            assert_eq!(row.vertices().len(), expected.len());
            for (index, vertex) in row.vertices().iter().enumerate() {
                assert_eq!(
                    vertex.position[1].to_bits(),
                    expected[index].to_bits(),
                    "the row the surface reports is not the row the band morphed ({} at {index})",
                    mode.label()
                );
            }
        }
    }
    std::println!("row agreement: {} ladder positions x 2 modes", DELTA + 1);
    Ok(())
}

#[test]
fn a_mid_morph_patch_stays_between_the_two_rail_surfaces() -> Result<(), BoxError> {
    let scene = Scene::new(LOD, DELTA)?;
    let fine_surface =
        scene.morphed_surface(CollisionMorphMode::DisplayBlend, MorphWeight::fine(DELTA)?)?;
    let fine = query_of(&fine_surface, SIDE)?;
    let coarse_surface = scene.morphed_surface(
        CollisionMorphMode::DisplayBlend,
        MorphWeight::collapsed(DELTA)?,
    )?;
    let coarse = query_of(&coarse_surface, SIDE)?;
    let mid = scene.build(
        CollisionMorphMode::DisplayBlend,
        MorphWeight::new(1, DELTA)?,
    )?;
    let amplitude = f64::from(scene.band.amplitude());
    let mut checked = 0_usize;
    let mut widest = 0.0_f64;
    for step in 0..64_usize {
        let x = step as f64 * (SIDE - 1) as f64 / 63.0;
        let z = if step % 2 == 0 { 0.0 } else { 0.5 };
        let coarse_height = coarse.height_at([x, z])?.height();
        let fine_height = fine.height_at([x, z])?.height();
        let walked = mid.height_at([x, z])?.height();
        let top = coarse_height.max(fine_height);
        let bottom = coarse_height.min(fine_height);
        assert!(
            walked >= bottom - 1.0e-9 && walked <= top + 1.0e-9,
            "the mid-morph patch left the two-sided bracket at [{x}, {z}]: {walked} not in [{bottom}, {top}]"
        );
        widest = widest.max(top - bottom);
        checked += 1;
    }
    assert!(widest <= amplitude + 1.0e-12, "the bracket is not the band");
    std::println!("mid-morph bracket: {checked} columns, widest {widest}, amplitude {amplitude}");
    Ok(())
}

#[test]
fn the_whole_stack_is_bit_identical_on_a_second_run() -> Result<(), BoxError> {
    let mut first = Vec::new();
    let mut second = Vec::new();
    for output in [&mut first, &mut second] {
        let scene = Scene::new(LOD, DELTA)?;
        let representation = scene.build(
            CollisionMorphMode::DisplayBlend,
            MorphWeight::new(1, DELTA)?,
        )?;
        output.push(representation.fingerprint());
        for position in representation.collision().positions() {
            for value in position {
                output.push(u64::from(value.to_bits()));
            }
        }
        for step in 0..32_usize {
            let x = step as f64 * (SIDE - 1) as f64 / 31.0;
            output.push(representation.height_at([x, 0.25])?.height().to_bits());
            output.push(
                representation
                    .closest_point([x, 1.0, 0.25])?
                    .distance()
                    .to_bits(),
            );
        }
    }
    assert_eq!(first, second, "two runs of the same input differ");
    std::println!("determinism: {} words identical", first.len());
    Ok(())
}

#[test]
fn a_budget_refusal_leaves_the_committed_representation_alone() -> Result<(), BoxError> {
    let scene = Scene::new(LOD, DELTA)?;
    let exact = limits(SIDE)?;
    let mut state = CollisionLodState::new(scene.build(
        CollisionMorphMode::DisplayBlend,
        MorphWeight::new(1, DELTA)?,
    )?);
    let committed = state.fingerprint();
    let next = scene.build(
        CollisionMorphMode::DisplayBlend,
        MorphWeight::new(0, DELTA)?,
    )?;
    assert_ne!(
        next.fingerprint(),
        committed,
        "the switch must change the state"
    );
    // The sample budget is a band-level budget: the row is refused before any
    // lattice is built from it.
    let fine = seam_row(&scene.heights, SIDE);
    let coarse: Vec<f32> = fine.iter().copied().step_by(1 << DELTA).collect();
    let short_samples = CollisionLodLimits::new(
        SIDE - 1,
        exact.max_vertices,
        exact.max_triangles,
        exact.max_bytes,
        exact.max_work_units,
        exact.max_morph_amplitude,
        exact.max_abs_coordinate,
    );
    let band_attempt =
        CollisionLodBand::new(scene.tile, EDGE, DELTA, &coarse, &fine, short_samples);
    assert!(
        matches!(band_attempt, Err(CollisionLodError::SampleLimit { .. })),
        "the sample budget one short must refuse the band"
    );
    let mut refused = 1_usize;
    for (label, tight) in [
        (
            "vertices",
            CollisionLodLimits::new(
                exact.max_samples,
                SIDE * SIDE - 1,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_morph_amplitude,
                exact.max_abs_coordinate,
            ),
        ),
        (
            "triangles",
            CollisionLodLimits::new(
                exact.max_samples,
                exact.max_vertices,
                exact.max_triangles - 1,
                exact.max_bytes,
                exact.max_work_units,
                exact.max_morph_amplitude,
                exact.max_abs_coordinate,
            ),
        ),
        (
            "bytes",
            CollisionLodLimits::new(
                exact.max_samples,
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes - 1,
                exact.max_work_units,
                exact.max_morph_amplitude,
                exact.max_abs_coordinate,
            ),
        ),
        (
            "work",
            CollisionLodLimits::new(
                exact.max_samples,
                exact.max_vertices,
                exact.max_triangles,
                exact.max_bytes,
                exact.max_work_units - 1,
                exact.max_morph_amplitude,
                exact.max_abs_coordinate,
            ),
        ),
    ] {
        let attempt = build_collision_lod(
            scene.tile,
            EDGE,
            &scene.heights,
            &scene.band,
            CollisionMorphMode::DisplayBlend,
            MorphWeight::new(0, DELTA)?,
            tight,
        );
        assert!(attempt.is_err(), "the {label} budget one short must refuse");
        let receipt = state.replace(next.clone(), tight);
        assert!(
            receipt.is_err(),
            "the {label} budget one short must refuse the switch"
        );
        assert_eq!(
            state.fingerprint(),
            committed,
            "the {label} refusal moved the committed state"
        );
        refused += 1;
    }
    let receipt = state.replace(next, exact)?;
    assert_eq!(receipt.previous, committed);
    assert_eq!(state.fingerprint(), receipt.current);
    std::println!("budget refusals: {refused} at one short, state {committed:016x} kept");
    Ok(())
}
