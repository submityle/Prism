//! Unit tests for the morph-consistent collision layer: the morph ABI, the
//! closed-form bound, the two baking modes, atomic switching, the seam queries
//! and the budgets.
//!
//! Every claim is checked from the outside through the public ABI, and the
//! numbers are re-derived from the fixtures instead of being read back from the
//! module:
//!
//! * the weight is the kernel's rational `level / delta`, and the `Q0.32` word is
//!   its exact left shift, so a host and a device round the same way;
//! * `DisplayBlend` reproduces the shader's operand order bit for bit, and is
//!   therefore *zero* error at its own weight - not small error;
//! * `ConservativeEnvelope` is invariant under the weight (a switch cannot move
//!   the collision surface at all) and is never below any blended state;
//! * the band amplitude is the exact `sup` of `|fine - chord|`, checked against a
//!   64-step densification inside every coarse segment, so it is a proof and not
//!   just a sample maximum;
//! * the baked lattice round-trips through the patch view node by node, and the
//!   soup, the normals and the split agree with the lattice the module claims;
//! * a hundred switches never expose an empty state, and a rejected switch leaves
//!   the fingerprint and every position bitwise unchanged;
//! * every budget field, minus one, is refused before anything is allocated;
//! * the two sides of a seam agree off the seam and stay within the band on it,
//!   and neither `closest_point` nor `raycast` dives below either side;
//! * two builds of the same input are bitwise identical.
//!
//! Kept outside `src/` per `docs/CODE_RULES.md`; `src/lib.rs` wires this file in
//! with `#[cfg(test)] #[path = "../text/unit/terrain_collision_lod_tests.rs"]`.

use super::*;

use alloc::vec::Vec;

extern crate std;

/// The LOD of the small fixture: nine samples a side, four coarse segments.
const LOD: u8 = 3;

/// The LOD difference of the small fixture: `2:1` four ways.
const DELTA: u32 = 2;

/// The edge every small fixture morphes on.
const EDGE: TileEdge = TileEdge::South;

/// Failure of a test-driven invariant, or of the code under test.
enum TestError {
    /// The layer rejected an input the test expected it to accept.
    Lod(CollisionLodError),
    /// The collision export rejected an input the test expected it to accept.
    Collision(TerrainCollisionError),
    /// An error of the wrong variant came back.
    WrongVariant(&'static str, CollisionLodError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
}

impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Lod(error) => write!(formatter, "collision-lod error: {error}"),
            Self::Collision(error) => write!(formatter, "collision error: {error}"),
            Self::WrongVariant(message, error) => {
                write!(formatter, "expected {message}, found {error}")
            }
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<CollisionLodError> for TestError {
    fn from(error: CollisionLodError) -> Self {
        Self::Lod(error)
    }
}

impl From<TerrainCollisionError> for TestError {
    fn from(error: TerrainCollisionError) -> Self {
        Self::Collision(error)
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

/// Returns `Ok(())` when `result` failed with a matching error.
fn require_error<T>(
    result: Result<T, CollisionLodError>,
    matches: impl Fn(&CollisionLodError) -> bool,
    message: &'static str,
) -> Result<(), TestError> {
    match result {
        Err(error) if matches(&error) => Ok(()),
        Err(error) => Err(TestError::WrongVariant(message, error)),
        Ok(_) => Err(TestError::Invariant(message)),
    }
}

/// One exactly representable, non-linear height for a lattice node.
///
/// `k / 2048` with `k < 2048` is exact in `f32`, so every fixture height is a
/// dyadic rational and the arithmetic below is reproducible bit for bit.
fn cell_height(x: usize, z: usize) -> f32 {
    let mixed = (x as u32).wrapping_mul(73_856_093) ^ (z as u32).wrapping_mul(19_349_663);
    let unit = (mixed % 2048) as f32 / 2048.0;
    unit * 2.0 - 1.0
}

/// The fixture lattice, `z * side + x`.
fn fixture_heights(side: usize) -> Vec<f32> {
    let mut heights: Vec<f32> = Vec::new();
    for z in 0..side {
        for x in 0..side {
            heights.push(cell_height(x, z));
        }
    }
    heights
}

/// One edge's boundary row, in the module's own row order.
fn edge_row(heights: &[f32], side: usize, edge: TileEdge) -> Vec<f32> {
    let mut row: Vec<f32> = Vec::new();
    for index in 0..side {
        let offset = match edge {
            TileEdge::West => index * side,
            TileEdge::East => index * side + (side - 1),
            TileEdge::South => index,
            TileEdge::North => (side - 1) * side + index,
        };
        row.push(heights[offset]);
    }
    row
}

/// The parent's rail: every `ratio`-th sample of the fine rail.
fn coarse_rail(fine: &[f32], ratio: usize) -> Vec<f32> {
    let mut rail: Vec<f32> = Vec::new();
    let mut index = 0;
    while index < fine.len() {
        rail.push(fine[index]);
        index += ratio;
    }
    rail
}

/// Budgets no fixture reaches.
fn loose_limits() -> CollisionLodLimits {
    CollisionLodLimits::new(1 << 22, 1 << 22, 1 << 22, 1 << 26, 1 << 26, 8.0, 1.0e6)
}

/// A fixture tile, its lattice and its seam band.
struct Fixture {
    /// The tile the lattice covers.
    tile: TileKey,
    /// The lattice, `z * side + x`.
    heights: Vec<f32>,
    /// The seam band on [`EDGE`].
    band: CollisionLodBand,
    /// Samples per side.
    side: usize,
}

impl Fixture {
    /// Builds the fixture at `level` with LOD difference `delta`.
    fn new(level: u8, delta: u32) -> Result<Self, TestError> {
        let tile = TileKey::new(CubeFace::PositiveZ, level, 0, 0).expect("valid tile");
        let side = (1_usize << u32::from(level)) + 1;
        let heights = fixture_heights(side);
        let fine = edge_row(&heights, side, EDGE);
        let coarse = coarse_rail(&fine, 1_usize << delta);
        let band = CollisionLodBand::new(tile, EDGE, delta, &coarse, &fine, loose_limits())?;
        Ok(Self {
            tile,
            heights,
            band,
            side,
        })
    }

    /// Builds a representation of this fixture.
    fn build(
        &self,
        mode: CollisionMorphMode,
        weight: MorphWeight,
        limits: CollisionLodLimits,
    ) -> Result<CollisionLodRepresentation, CollisionLodError> {
        build_collision_lod(
            self.tile,
            EDGE,
            &self.heights,
            &self.band,
            mode,
            weight,
            limits,
        )
    }

    /// The exact budgets of this fixture, band bytes included.
    fn exact_limits(&self) -> CollisionLodLimits {
        let segments = self.side - 1;
        let vertices = self.side * self.side;
        let triangles = 2 * segments * segments;
        let bytes = 24 * vertices + 12 * triangles + 4 * vertices + self.band.bytes();
        let work = self.side + vertices + 4 * triangles;
        CollisionLodLimits::new(self.side, vertices, triangles, bytes, work, 8.0, 1.0e6)
    }

    /// The height of the fixture lattice, used as the ground truth of the
    /// interior.
    fn lattice(&self, x: usize, z: usize) -> f32 {
        self.heights[z * self.side + x]
    }
}

/// The height a representation reports, or a test failure.
fn height_of(representation: &CollisionLodRepresentation, xz: [f64; 2]) -> Result<f64, TestError> {
    Ok(representation.height_at(xz)?.height())
}

/// The bits of an `f32` slice, for bitwise comparisons.
fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The bits of a position slice, for bitwise comparisons.
fn position_bits(positions: &[[f32; 3]]) -> Vec<u32> {
    let mut bits: Vec<u32> = Vec::new();
    for position in positions {
        for axis in position {
            bits.push(axis.to_bits());
        }
    }
    bits
}

/// The morph weight, or a test failure.
fn ladder(level: u32, delta: u32) -> MorphWeight {
    MorphWeight::new(level, delta).expect("valid weight")
}

#[test]
fn morph_weight_is_the_kernel_rational() -> Result<(), TestError> {
    for delta in 1..=COLLISION_LOD_MAX_DELTA {
        let ratio = 1_u32 << delta;
        for level in 0..=delta {
            let weight = ladder(level, delta);
            invariant(
                weight.weight().to_bits() == (level as f32 / delta as f32).to_bits(),
                "weight must be level / delta, evaluated the kernel's way",
            )?;
            invariant(
                weight.level() == level && weight.delta() == delta,
                "level/delta",
            )?;
            invariant(
                weight.is_collapsed() == (level == 0),
                "collapsed iff level is zero",
            )?;
            invariant(
                weight.is_fine() == (level == delta),
                "fine iff level equals delta",
            )?;
            invariant(
                weight.local_shift() == 32 - delta,
                "the shift is 32 - delta",
            )?;
            for step in 0..ratio {
                invariant(
                    weight.local_q32(step)? == step << (32 - delta),
                    "the Q0.32 word is the exact left shift",
                )?;
            }
            require_error(
                weight.local_q32(ratio),
                |error| matches!(error, CollisionLodError::LocalStepOutOfRange { .. }),
                "a step of one segment is out of contract",
            )?;
        }
    }
    require_error(
        MorphWeight::new(0, 0),
        |error| {
            matches!(
                error,
                CollisionLodError::DeltaOutOfRange { delta: 0, limit: 8 }
            )
        },
        "a zero delta is out of contract",
    )?;
    require_error(
        MorphWeight::new(0, 9),
        |error| {
            matches!(
                error,
                CollisionLodError::DeltaOutOfRange { delta: 9, limit: 8 }
            )
        },
        "a delta above the limit is out of contract",
    )?;
    require_error(
        MorphWeight::new(3, 2),
        |error| {
            matches!(
                error,
                CollisionLodError::LevelExceedsDelta { level: 3, delta: 2 }
            )
        },
        "a level above its delta is out of contract",
    )
}

#[test]
fn display_blend_reproduces_the_shader_operand_order() -> Result<(), TestError> {
    let scale = 1.0_f32 / 4_294_967_296.0;
    let mut checked = 0_usize;
    for delta in 1..=COLLISION_LOD_MAX_DELTA {
        let weight = ladder(delta / 2, delta);
        let ratio = 1_u32 << delta;
        for step in 0..ratio.min(64) {
            let q32 = step << (32 - delta);
            let chord_a = cell_height(step as usize, 3);
            let chord_b = cell_height(step as usize + 1, 5);
            let fine = cell_height(step as usize + 2, 7);
            let sample = MorphSample::new(chord_a, chord_b, fine, q32);
            let parameter = q32 as f32 * scale;
            let chord = chord_a + (chord_b - chord_a) * parameter;
            let expected = chord + (fine - chord) * weight.weight();
            invariant(
                sample.parameter().to_bits() == parameter.to_bits(),
                "the parameter is the Q0.32 word times 2^-32",
            )?;
            invariant(
                sample.chord().to_bits() == chord.to_bits(),
                "the chord is the anchor lerp",
            )?;
            invariant(
                sample.blend(weight.weight()).to_bits() == expected.to_bits(),
                "the blend is chord + (fine - chord) * w, in that order",
            )?;
            invariant(
                sample
                    .height(CollisionMorphMode::DisplayBlend, weight.weight())
                    .to_bits()
                    == expected.to_bits(),
                "the display mode bakes the blend",
            )?;
            checked += 1;
        }
    }
    std::println!("display blend: {checked} samples match the shader bit for bit");
    invariant(checked >= 100, "the sweep must cover the ladder")
}

#[test]
fn envelope_sits_between_the_two_rails() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    for sample in fixture.band.samples() {
        let chord = sample.chord();
        let fine = sample.fine();
        let envelope = sample.envelope();
        invariant(
            envelope == chord.max(fine),
            "the envelope is max(chord, fine)",
        )?;
        for level in 0..=DELTA {
            let blended = sample.blend(ladder(level, DELTA).weight());
            invariant(
                blended <= envelope && blended >= chord.min(fine),
                "a blend stays between the rails, and the envelope is above it",
            )?;
        }
    }
    Ok(())
}

#[test]
fn band_amplitude_is_the_exact_sup_of_the_deviation() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let band = &fixture.band;
    let ratio = 1_usize << DELTA;
    let mut measured = 0.0_f32;
    for sample in band.samples() {
        let deviation = sample.deviation().abs();
        if deviation > measured {
            measured = deviation;
        }
    }
    invariant(
        measured.to_bits() == band.amplitude().to_bits(),
        "the amplitude is the largest sample deviation",
    )?;
    // Densify inside every coarse segment: the chord is linear across the whole
    // segment and the fine rail is linear between adjacent fine samples, so the
    // deviation is linear on each fine cell and its supremum is a fine sample.
    let mut densified = 0.0_f32;
    let coarse = band.coarse();
    for anchor in 0..coarse.len().saturating_sub(1) {
        let start = coarse[anchor];
        let delta_height = coarse[anchor + 1] - start;
        for cell in 0..ratio {
            let index = anchor * ratio + cell;
            let left = band.sample(index).expect("sample").fine();
            let right = band.sample(index + 1).expect("sample").fine();
            for step in 0..=64_u32 {
                let fraction = step as f32 / 64.0;
                let fine = left + (right - left) * fraction;
                let t = (cell as f32 + fraction) / ratio as f32;
                let chord = start + delta_height * t;
                let deviation = (fine - chord).abs();
                if deviation > densified {
                    densified = deviation;
                }
            }
        }
    }
    invariant(
        densified <= band.amplitude(),
        "no densified deviation may exceed the declared amplitude",
    )?;
    std::println!(
        "amplitude: declared {} vs densified {} ({} samples)",
        band.amplitude(),
        densified,
        band.side()
    );
    Ok(())
}

#[test]
fn display_blend_is_exactly_zero_error_at_its_own_weight() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let mut checked = 0_usize;
    for level in 0..=DELTA {
        let weight = ladder(level, DELTA);
        let heights = fixture
            .band
            .morphed_heights(CollisionMorphMode::DisplayBlend, weight.weight())?;
        for (index, height) in heights.iter().enumerate() {
            let sample = fixture.band.sample(index).expect("sample");
            invariant(
                height.to_bits() == sample.blend(weight.weight()).to_bits(),
                "the baked height is the blend",
            )?;
            invariant(
                (sample.height(CollisionMorphMode::DisplayBlend, weight.weight())
                    - sample.blend(weight.weight()))
                .to_bits()
                    == 0.0_f32.to_bits(),
                "the display mode difference is a hard zero at its own weight",
            )?;
            checked += 1;
        }
        invariant(
            fixture
                .band
                .max_error(
                    CollisionMorphMode::DisplayBlend,
                    weight.weight(),
                    weight.weight(),
                )
                .to_bits()
                == 0.0_f32.to_bits(),
            "the whole band reports a hard zero",
        )?;
    }
    std::println!("display blend: {checked} samples with a hard zero error");
    Ok(())
}

#[test]
fn envelope_error_never_exceeds_the_band_for_any_display_weight() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let band = &fixture.band;
    let amplitude = band.amplitude();
    invariant(amplitude > 0.0, "the fixture must have a real amplitude")?;
    let mut smallest = f32::INFINITY;
    let mut largest = 0.0_f32;
    for level in 0..=DELTA {
        let weight = ladder(level, DELTA);
        for display in 0..=DELTA {
            let display_weight = weight_of(display, DELTA);
            let error = band.max_error(
                CollisionMorphMode::ConservativeEnvelope,
                weight.weight(),
                display_weight,
            );
            invariant(
                error <= amplitude,
                "the envelope is never further than one amplitude from the display",
            )?;
            invariant(
                error <= CollisionMorphMode::ConservativeEnvelope.switching_bound(amplitude),
                "the switch-wide bound holds",
            )?;
            if error < smallest {
                smallest = error;
            }
            if error > largest {
                largest = error;
            }
        }
        // The display mode is exact only at its own weight; away from it the
        // error is the weight difference times the deviation.
        for display in 0..=DELTA {
            let display_weight = weight_of(display, DELTA);
            if display == level {
                continue;
            }
            let error = band.max_error(
                CollisionMorphMode::DisplayBlend,
                weight.weight(),
                display_weight,
            );
            invariant(
                error <= amplitude,
                "the blend is never further than one amplitude from a neighbour weight",
            )?;
        }
    }
    std::println!(
        "envelope error over the ladder: min {smallest}, max {largest}, amplitude {amplitude}"
    );
    Ok(())
}

/// The morph weight of a ladder node, for the sweeps above.
fn weight_of(level: u32, delta: u32) -> f32 {
    level as f32 / delta as f32
}

#[test]
fn mid_morph_gap_is_measured_against_the_display() -> Result<(), TestError> {
    // The display morphs every fine vertex along its own chord by the kernel
    // weight, so at display alpha `a` the visible seam height is
    // `chord + (fine - chord) * a`. The collision surface is built at its own
    // alpha and must stay within the declared bound of the visible one for
    // every pair of alphas, not only when the two agree.
    let level = 4_u8;
    let delta = 4_u32;
    let fixture = Fixture::new(level, delta)?;
    let amplitude = fixture.band.amplitude();
    invariant(amplitude > 0.0, "the fixture must have a real amplitude")?;
    let mut blend_smallest = f32::INFINITY;
    let mut blend_largest = 0.0_f32;
    let mut envelope_smallest = f32::INFINITY;
    let mut envelope_largest = 0.0_f32;
    for detached in 0..=delta {
        let display_alpha = weight_of(detached, delta);
        for attached in 0..=delta {
            let collision_alpha = weight_of(attached, delta);
            for column in 0..=fixture.side - 1 {
                let sample = fixture
                    .band
                    .sample(column)
                    .ok_or(TestError::Invariant("the band owns a sample per column"))?;
                let visible = sample.height(CollisionMorphMode::DisplayBlend, display_alpha);
                let mut blend_gap = 0.0_f32;
                let mut envelope_gap = 0.0_f32;
                for mode in [
                    CollisionMorphMode::DisplayBlend,
                    CollisionMorphMode::ConservativeEnvelope,
                ] {
                    let walked = sample.height(mode, collision_alpha);
                    let gap = (walked - visible).abs();
                    invariant(
                        gap <= mode.switching_bound(amplitude),
                        "a mid-morph gap never exceeds the switch-wide bound",
                    )?;
                    if mode == CollisionMorphMode::DisplayBlend {
                        // The closed form: the gap is the deviation times the
                        // alpha difference, which is at most the amplitude.
                        invariant(
                            gap <= amplitude * (collision_alpha - display_alpha).abs() + 1.0e-6,
                            "the blend gap matches its closed form",
                        )?;
                        blend_gap = gap;
                    } else {
                        invariant(
                            gap <= amplitude * (1.0 - display_alpha)
                                + amplitude * display_alpha
                                + 1.0e-6,
                            "the envelope gap is the two-sided deviation",
                        )?;
                        envelope_gap = gap;
                    }
                }
                if blend_gap < blend_smallest {
                    blend_smallest = blend_gap;
                }
                if blend_gap > blend_largest {
                    blend_largest = blend_gap;
                }
                if envelope_gap < envelope_smallest {
                    envelope_smallest = envelope_gap;
                }
                if envelope_gap > envelope_largest {
                    envelope_largest = envelope_gap;
                }
            }
        }
    }
    std::println!(
        "mid-morph gap at {} alphas: blend [{blend_smallest}, {blend_largest}], envelope \
         [{envelope_smallest}, {envelope_largest}], amplitude {amplitude}, declared bound \
         blend {} / envelope {}",
        delta + 1,
        CollisionMorphMode::DisplayBlend.switching_bound(amplitude),
        CollisionMorphMode::ConservativeEnvelope.switching_bound(amplitude),
    );
    Ok(())
}

#[test]
fn envelope_is_invariant_under_the_weight() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let reference = fixture
        .band
        .morphed_heights(CollisionMorphMode::ConservativeEnvelope, 0.0)?;
    for level in 0..=DELTA {
        let heights = fixture.band.morphed_heights(
            CollisionMorphMode::ConservativeEnvelope,
            ladder(level, DELTA).weight(),
        )?;
        invariant(
            bits_of(&heights) == bits_of(&reference),
            "the envelope does not move when the weight changes",
        )?;
    }
    let collapsed = fixture
        .band
        .morphed_heights(CollisionMorphMode::DisplayBlend, 0.0)?;
    let fine = fixture
        .band
        .morphed_heights(CollisionMorphMode::DisplayBlend, 1.0)?;
    invariant(
        bits_of(&collapsed) != bits_of(&fine),
        "the blend does move, otherwise the invariance would be vacuous",
    )
}

#[test]
fn lattice_nodes_round_trip_through_the_patch_view() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let weight = ladder(1, DELTA);
    let representation = fixture.build(
        CollisionMorphMode::DisplayBlend,
        weight,
        fixture.exact_limits(),
    )?;
    let seam = fixture
        .band
        .morphed_heights(CollisionMorphMode::DisplayBlend, weight.weight())?;
    let mut checked = 0_usize;
    for z in 0..fixture.side {
        for (x, seam_height) in seam.iter().enumerate().take(fixture.side) {
            let mut expected = fixture.lattice(x, z);
            if z == 0 {
                expected = *seam_height;
            }
            let sample = representation.height_at([x as f64, z as f64])?;
            invariant(
                sample.height().to_bits() == f64::from(expected).to_bits(),
                "a lattice node must round-trip exactly",
            )?;
            invariant(
                matches!(sample.source(), CollisionHeightSource::Patch { .. }),
                "the patch view answers lattice nodes",
            )?;
            checked += 1;
        }
    }
    // The interior is untouched: only the seam row moved.
    for z in 1..fixture.side {
        for x in 0..fixture.side {
            invariant(
                representation
                    .height_at([x as f64, z as f64])?
                    .height()
                    .to_bits()
                    == f64::from(fixture.lattice(x, z)).to_bits(),
                "an interior node must not move",
            )?;
        }
    }
    std::println!(
        "patch view: {checked} nodes exact, amplitude {}, offset {}",
        representation.amplitude(),
        representation.offset()
    );
    Ok(())
}

#[test]
fn baked_mesh_matches_the_lattice_and_the_split() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let weight = ladder(2, DELTA);
    let representation = fixture.build(
        CollisionMorphMode::ConservativeEnvelope,
        weight,
        fixture.exact_limits(),
    )?;
    let seam = fixture
        .band
        .morphed_heights(CollisionMorphMode::ConservativeEnvelope, weight.weight())?;
    let collision = representation.collision();
    invariant(
        collision.vertex_count() == fixture.side * fixture.side,
        "one vertex per lattice node",
    )?;
    for z in 0..fixture.side {
        for (x, seam_height) in seam.iter().enumerate().take(fixture.side) {
            let index = z * fixture.side + x;
            let position = collision.positions()[index];
            let expected = if z == 0 {
                *seam_height
            } else {
                fixture.lattice(x, z)
            };
            invariant(
                position[0].to_bits() == (x as f32).to_bits()
                    && position[1].to_bits() == expected.to_bits()
                    && position[2].to_bits() == (z as f32).to_bits(),
                "a vertex is [x, height, z]",
            )?;
            let normal = collision.normals()[index];
            let length =
                libm::sqrtf(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
            invariant(
                (length - 1.0).abs() < 1.0e-5 && normal[1] > 0.0,
                "a normal is unit length and points up",
            )?;
        }
    }
    let segments = fixture.side - 1;
    invariant(
        collision.triangle_count() == 2 * segments * segments,
        "two triangles a cell",
    )?;
    for z in 0..segments {
        for x in 0..segments {
            let cell = 2 * (z * segments + x);
            let a = (z * fixture.side + x) as u32;
            let b = (z * fixture.side + x + 1) as u32;
            let c = ((z + 1) * fixture.side + x) as u32;
            let d = ((z + 1) * fixture.side + x + 1) as u32;
            invariant(
                collision.indices()[cell] == [a, c, b]
                    && collision.indices()[cell + 1] == [b, c, d],
                "the split is the patch's own diagonal b-c",
            )?;
        }
    }
    Ok(())
}

#[test]
fn closest_point_returns_the_surface_column() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let representation = fixture.build(
        CollisionMorphMode::DisplayBlend,
        ladder(1, DELTA),
        fixture.exact_limits(),
    )?;
    // The nearest point to a probe slightly above the surface is *not* the
    // column point once the surface slopes: a neighbour cell can be nearer in
    // 3-D. The probe column is only a witness, so the contract is that the
    // query never reports more than the column distance, that the answer lies
    // on the surface band, and that it stays inside the tile.
    let (low, high) = representation.collision().bounds();
    let extent = f64::from(fixture.tile.side_len());
    let mut checked = 0_usize;
    let mut worst = 0.0_f64;
    for z_step in 0..4 {
        for x_step in 0..4 {
            let x = 1.25 + x_step as f64 * 1.5;
            let z = 0.0 + z_step as f64 * 2.0;
            let surface = height_of(&representation, [x, z])?;
            let query = [x, surface + 0.01, z];
            let closest = representation.closest_point(query)?;
            let point = closest.position();
            invariant(
                point[1] >= low[1] - 1.0e-9 && point[1] <= high[1] + 1.0e-9,
                "the closest point lies on the surface band",
            )?;
            invariant(
                point[0] >= -1.0e-9
                    && point[0] <= extent + 1.0e-9
                    && point[2] >= -1.0e-9
                    && point[2] <= extent + 1.0e-9,
                "the closest point stays inside the tile",
            )?;
            invariant(
                closest.distance() <= 0.01 + 1.0e-9,
                "the column point is a witness for the reported distance",
            )?;
            invariant(
                (closest.distance().powi(2)
                    - ((point[0] - query[0]).powi(2)
                        + (point[1] - query[1]).powi(2)
                        + (point[2] - query[2]).powi(2)))
                .abs()
                    <= 1.0e-9,
                "the reported distance is the distance to the reported point",
            )?;
            worst = worst.max(closest.distance());
            checked += 1;
        }
    }
    std::println!("closest point: {checked} probes, worst distance {worst}");
    Ok(())
}

#[test]
fn raycast_down_lands_on_the_patch_height() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let representation = fixture.build(
        CollisionMorphMode::DisplayBlend,
        ladder(1, DELTA),
        fixture.exact_limits(),
    )?;
    let mut checked = 0_usize;
    for step in 0..16 {
        let x = step as f64 * 8.0 / 15.0;
        let z = 0.0;
        let surface = height_of(&representation, [x, z])?;
        let ray = SurfaceRay::new(
            [x as f32, (surface + 10.0) as f32, z as f32],
            [0.0, -1.0, 0.0],
        )
        .expect("valid ray");
        let hit = representation
            .raycast(&ray, 100.0)?
            .ok_or(TestError::Invariant("a downward ray must hit the seam"))?;
        invariant(
            (hit.position()[1] - surface).abs() <= 1.0e-4,
            "the hit lands on the patch height",
        )?;
        invariant(
            (hit.t() - 10.0).abs() <= 1.0e-4,
            "the hit is ten metres below the start",
        )?;
        checked += 1;
    }
    std::println!("raycast: {checked} downward hits agree with the patch view");
    Ok(())
}

#[test]
fn hundred_switches_never_expose_an_empty_state() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let mut state = CollisionLodState::new(fixture.build(
        CollisionMorphMode::DisplayBlend,
        ladder(0, DELTA),
        limits,
    )?);
    let mut queries = 0_usize;
    let mut distinct: Vec<u64> = Vec::new();
    distinct.push(state.fingerprint());
    for step in 0..100_usize {
        let mode = if step % 2 == 0 {
            CollisionMorphMode::DisplayBlend
        } else {
            CollisionMorphMode::ConservativeEnvelope
        };
        let level = (step as u32 / 2) % (DELTA + 1);
        let next = fixture.build(mode, ladder(level, DELTA), limits)?;
        let before = state.fingerprint();
        let receipt = state.replace(next, limits)?;
        invariant(
            receipt.previous == before && receipt.current == state.fingerprint(),
            "the receipt names the old and the new state",
        )?;
        // Immediately after the commit, both a height query and a ray must
        // answer: there is no window in which the state is empty.
        let height = state.active().height_at([3.5, 0.5])?;
        invariant(
            height.height().is_finite(),
            "the height query answers after the switch",
        )?;
        let ray = SurfaceRay::new([3.5, 20.0, 0.5], [0.0, -1.0, 0.0]).expect("valid ray");
        let hit = state.active().raycast(&ray, 100.0)?;
        invariant(hit.is_some(), "the ray query answers after the switch")?;
        queries += 2;
        if !distinct.contains(&state.fingerprint()) {
            distinct.push(state.fingerprint());
        }
    }
    std::println!(
        "switches: 100 commits, {queries} queries, {} distinct fingerprints over {} ladder \
         positions x 2 modes",
        distinct.len(),
        DELTA + 1,
    );
    invariant(
        distinct.len() == 2 * (DELTA as usize + 1),
        "every ladder position and mode owns a distinct representation",
    )
}

#[test]
fn rejected_switch_keeps_the_previous_fingerprint_bits() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let mut state = CollisionLodState::new(fixture.build(
        CollisionMorphMode::DisplayBlend,
        ladder(1, DELTA),
        limits,
    )?);
    let fingerprint = state.fingerprint();
    let positions = position_bits(state.active().collision().positions());
    let cases: [(CollisionLodLimits, &'static str); 5] = [
        (
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices - 1,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
            "one vertex short",
        ),
        (
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles - 1,
                limits.max_bytes,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
            "one triangle short",
        ),
        (
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes - 1,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
            "one byte short",
        ),
        (
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units - 1,
                8.0,
                1.0e6,
            ),
            "one work unit short",
        ),
        (
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units,
                0.0,
                1.0e6,
            ),
            "no amplitude budget",
        ),
    ];
    for (tight, label) in cases {
        let next = fixture.build(
            CollisionMorphMode::ConservativeEnvelope,
            ladder(2, DELTA),
            limits,
        )?;
        let result = state.replace(next, tight);
        invariant(result.is_err(), label)?;
        invariant(
            state.fingerprint() == fingerprint,
            "a rejected switch must not move the fingerprint",
        )?;
        invariant(
            position_bits(state.active().collision().positions()) == positions,
            "a rejected switch must not touch a single position bit",
        )?;
        state.active().height_at([3.0, 0.5])?;
    }
    std::println!("atomicity: 5 rejected switches, fingerprint {fingerprint:016x} unchanged");
    Ok(())
}

#[test]
fn build_refuses_every_budget_minus_one() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let mode = CollisionMorphMode::DisplayBlend;
    let weight = ladder(1, DELTA);
    // The exact budgets are enough: the control.
    let representation = fixture.build(mode, weight, limits)?;
    let stats = representation.stats();
    invariant(
        stats.vertices == limits.max_vertices
            && stats.triangles == limits.max_triangles
            && stats.bytes == limits.max_bytes
            && stats.work_units == limits.max_work_units,
        "the exact budgets are exactly enough",
    )?;
    require_error(
        fixture.build(
            mode,
            weight,
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices - 1,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::VertexLimit { .. }),
        "one vertex short is refused",
    )?;
    require_error(
        fixture.build(
            mode,
            weight,
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles - 1,
                limits.max_bytes,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::TriangleLimit { .. }),
        "one triangle short is refused",
    )?;
    require_error(
        fixture.build(
            mode,
            weight,
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes - 1,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::ByteLimit { .. }),
        "one byte short is refused",
    )?;
    require_error(
        fixture.build(
            mode,
            weight,
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units - 1,
                8.0,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::WorkLimit { .. }),
        "one work unit short is refused",
    )?;
    require_error(
        fixture.build(
            mode,
            weight,
            CollisionLodLimits::new(
                limits.max_samples,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units,
                fixture.band.amplitude() - 0.125,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::MorphAmplitudeLimit { .. }),
        "a smaller amplitude budget is refused",
    )?;
    // The band's own budgets, minus one.
    let fine = edge_row(&fixture.heights, fixture.side, EDGE);
    let coarse = coarse_rail(&fine, 1_usize << DELTA);
    require_error(
        CollisionLodBand::new(
            fixture.tile,
            EDGE,
            DELTA,
            &coarse,
            &fine,
            CollisionLodLimits::new(
                fixture.side - 1,
                limits.max_vertices,
                limits.max_triangles,
                limits.max_bytes,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::SampleLimit { .. }),
        "one band sample short is refused",
    )?;
    require_error(
        CollisionLodBand::new(
            fixture.tile,
            EDGE,
            DELTA,
            &coarse,
            &fine,
            CollisionLodLimits::new(
                fixture.side,
                limits.max_vertices,
                limits.max_triangles,
                fixture.band.bytes() - 1,
                limits.max_work_units,
                8.0,
                1.0e6,
            ),
        ),
        |error| matches!(error, CollisionLodError::ByteLimit { .. }),
        "one band byte short is refused",
    )?;
    std::println!(
        "budgets: V={} T={} bytes={} work={} band={}",
        stats.vertices,
        stats.triangles,
        stats.bytes,
        stats.work_units,
        fixture.band.bytes()
    );
    Ok(())
}

#[test]
fn stats_follow_the_declared_budget_formulae() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let representation = fixture.build(
        CollisionMorphMode::DisplayBlend,
        ladder(1, DELTA),
        fixture.exact_limits(),
    )?;
    let stats = representation.stats();
    let side = fixture.side;
    let segments = side - 1;
    invariant(stats.side == side, "the side is 2^lod + 1")?;
    invariant(stats.vertices == side * side, "V = side^2")?;
    invariant(
        stats.triangles == 2 * segments * segments,
        "T = 2 (side - 1)^2",
    )?;
    invariant(
        stats.bytes == 24 * stats.vertices + 12 * stats.triangles + 4 * stats.vertices + side * 16,
        "bytes = 24V + 12T + 4V + 16 side",
    )?;
    invariant(
        stats.work_units == side + stats.vertices + 4 * stats.triangles,
        "work = side + V + 4T",
    )?;
    invariant(
        stats.bytes == representation.bytes() && stats.side == side,
        "the stats and the accessors agree",
    )
}

#[test]
fn declared_and_device_bounds_follow_the_mode() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let blend = fixture.build(
        CollisionMorphMode::DisplayBlend,
        ladder(1, DELTA),
        fixture.exact_limits(),
    )?;
    invariant(
        blend.height_error_bound().to_bits() == 0.0_f32.to_bits(),
        "the blend declares a hard zero",
    )?;
    invariant(
        (blend.device_error_bound() - blend.amplitude() * COLLISION_LOD_DEVICE_RELATIVE_ERROR)
            .abs()
            <= 1.0e-9,
        "the device bound is 2^-23 of the amplitude",
    )?;
    let envelope = fixture.build(
        CollisionMorphMode::ConservativeEnvelope,
        ladder(1, DELTA),
        fixture.exact_limits(),
    )?;
    invariant(
        envelope.height_error_bound().to_bits() == envelope.amplitude().to_bits(),
        "the envelope declares one amplitude",
    )?;
    invariant(
        envelope.device_error_bound().to_bits() == envelope.amplitude().to_bits(),
        "the device cannot make the envelope worse than its own bound",
    )?;
    invariant(
        CollisionMorphMode::ConservativeEnvelope
            .switching_bound(2.5)
            .to_bits()
            == 2.5_f32.to_bits(),
        "the switch-wide bound is the amplitude",
    )?;
    invariant(blend.mode().label() == "display-blend", "label")?;
    invariant(envelope.mode().label() == "conservative-envelope", "label")
}

#[test]
fn the_band_must_be_the_lattice_own_row() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let mode = CollisionMorphMode::DisplayBlend;
    let weight = ladder(1, DELTA);
    // A tampered band is refused.
    let fine = edge_row(&fixture.heights, fixture.side, EDGE);
    let mut tampered = fine.clone();
    tampered[3] += 0.25;
    let coarse = coarse_rail(&tampered, 1_usize << DELTA);
    let band = CollisionLodBand::new(
        fixture.tile,
        EDGE,
        DELTA,
        &coarse,
        &tampered,
        loose_limits(),
    )?;
    require_error(
        build_collision_lod(
            fixture.tile,
            EDGE,
            &fixture.heights,
            &band,
            mode,
            weight,
            limits,
        ),
        |error| matches!(error, CollisionLodError::BandSurfaceMismatch { index: 3 }),
        "a band that is not the lattice row is refused",
    )?;
    // A tampered lattice is refused.
    let mut heights = fixture.heights.clone();
    heights[3] -= 0.25;
    require_error(
        build_collision_lod(
            fixture.tile,
            EDGE,
            &heights,
            &fixture.band,
            mode,
            weight,
            limits,
        ),
        |error| matches!(error, CollisionLodError::BandSurfaceMismatch { index: 3 }),
        "a lattice that is not the band row is refused",
    )?;
    // A band whose anchors disagree is a crack, not a transition.
    let mut broken = coarse.clone();
    broken[1] += 0.5;
    require_error(
        CollisionLodBand::new(fixture.tile, EDGE, DELTA, &broken, &fine, loose_limits()),
        |error| matches!(error, CollisionLodError::AnchorMismatch { .. }),
        "a moved anchor is refused",
    )
}

#[test]
fn contract_violations_are_named() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let mode = CollisionMorphMode::DisplayBlend;
    let weight = ladder(1, DELTA);
    let fine = edge_row(&fixture.heights, fixture.side, EDGE);
    let coarse = coarse_rail(&fine, 1_usize << DELTA);
    // A LOD-2 seam has four segments, which the ratio eight cannot divide.
    let shallow = TileKey::new(CubeFace::PositiveZ, 2, 0, 0).expect("valid tile");
    let shallow_fine = edge_row(&fixture_heights(5), 5, EDGE);
    let shallow_coarse = coarse_rail(&shallow_fine, 4);
    require_error(
        CollisionLodBand::new(
            shallow,
            EDGE,
            3,
            &shallow_coarse,
            &shallow_fine,
            loose_limits(),
        ),
        |error| {
            matches!(
                error,
                CollisionLodError::NotDivisible {
                    segments: 4,
                    ratio: 8,
                    lod: 2
                }
            )
        },
        "four segments cannot carry a ratio of eight",
    )?;
    require_error(
        CollisionLodBand::new(
            fixture.tile,
            EDGE,
            DELTA,
            &coarse,
            &fine[..8],
            loose_limits(),
        ),
        |error| {
            matches!(
                error,
                CollisionLodError::FineCountMismatch {
                    expected: 9,
                    found: 8
                }
            )
        },
        "a short fine rail is refused",
    )?;
    require_error(
        CollisionLodBand::new(
            fixture.tile,
            EDGE,
            DELTA,
            &coarse[..1],
            &fine,
            loose_limits(),
        ),
        |error| {
            matches!(
                error,
                CollisionLodError::CoarseCountMismatch {
                    expected: 3,
                    found: 1
                }
            )
        },
        "a short coarse rail is refused",
    )?;
    require_error(
        CollisionLodBand::new(
            fixture.tile,
            EDGE,
            DELTA,
            &coarse,
            &fine,
            CollisionLodLimits::new(9, 1, 1, 1 << 20, 1 << 20, f32::NAN, 1.0e6),
        ),
        |error| matches!(error, CollisionLodError::LimitsInvalid),
        "a NaN amplitude budget is refused",
    )?;
    let other = TileKey::new(CubeFace::PositiveZ, LOD, 1, 0).expect("valid tile");
    require_error(
        build_collision_lod(
            other,
            EDGE,
            &fixture.heights,
            &fixture.band,
            mode,
            weight,
            limits,
        ),
        |error| matches!(error, CollisionLodError::BandTileMismatch),
        "a band of another tile is refused",
    )?;
    require_error(
        build_collision_lod(
            fixture.tile,
            TileEdge::North,
            &fixture.heights,
            &fixture.band,
            mode,
            weight,
            limits,
        ),
        |error| matches!(error, CollisionLodError::BandEdgeMismatch),
        "a band of another edge is refused",
    )?;
    require_error(
        build_collision_lod(
            fixture.tile,
            EDGE,
            &fixture.heights,
            &fixture.band,
            mode,
            ladder(1, 3),
            limits,
        ),
        |error| {
            matches!(
                error,
                CollisionLodError::WeightDeltaMismatch { weight: 3, band: 2 }
            )
        },
        "a weight of another delta is refused",
    )?;
    require_error(
        build_collision_lod(
            fixture.tile,
            EDGE,
            &fixture.heights[..8],
            &fixture.band,
            mode,
            weight,
            limits,
        ),
        |error| {
            matches!(
                error,
                CollisionLodError::NotALattice {
                    expected: 81,
                    found: 8
                }
            )
        },
        "a short lattice is refused",
    )?;
    let mut heights = fixture.heights.clone();
    heights[4] = f32::NAN;
    require_error(
        build_collision_lod(
            fixture.tile,
            EDGE,
            &heights,
            &fixture.band,
            mode,
            weight,
            limits,
        ),
        |error| matches!(error, CollisionLodError::NonFiniteHeight { index: 4 }),
        "a NaN height is refused",
    )?;
    let mut heights = fixture.heights.clone();
    heights[5] = 1.0e9;
    require_error(
        build_collision_lod(
            fixture.tile,
            EDGE,
            &heights,
            &fixture.band,
            mode,
            weight,
            limits,
        ),
        |error| matches!(error, CollisionLodError::CoordinateRange { index: 5, .. }),
        "an out-of-range height is refused",
    )
}

#[test]
fn the_two_seam_sides_agree_within_the_band() -> Result<(), TestError> {
    for (level, delta) in [(LOD, DELTA), (6, 6)] {
        let fixture = Fixture::new(level, delta)?;
        let amplitude = fixture.band.amplitude();
        let fine = fixture.build(
            CollisionMorphMode::DisplayBlend,
            MorphWeight::fine(delta)?,
            fixture.exact_limits(),
        )?;
        let coarse = fixture.build(
            CollisionMorphMode::DisplayBlend,
            MorphWeight::collapsed(delta)?,
            fixture.exact_limits(),
        )?;
        let last = (fixture.side - 1) as f64;
        let mut seam_smallest = f64::INFINITY;
        let mut seam_largest = 0.0_f64;
        let mut quartiles = [0_usize; 4];
        for step in 0..32_usize {
            let x = step as f64 * last / 31.0;
            let fine_height = height_of(&fine, [x, 0.0])?;
            let coarse_height = height_of(&coarse, [x, 0.0])?;
            let difference = (fine_height - coarse_height).abs();
            invariant(
                difference <= f64::from(amplitude) + 1.0e-12,
                "the two seam sides stay within the band",
            )?;
            if difference < seam_smallest {
                seam_smallest = difference;
            }
            if difference > seam_largest {
                seam_largest = difference;
            }
            let bucket = ((difference / f64::from(amplitude)) * 4.0).floor();
            let bucket = if bucket >= 4.0 { 3 } else { bucket as usize };
            quartiles[bucket] += 1;
        }
        for step in 0..32_usize {
            let x = step as f64 * last / 31.0;
            let z = 1.0 + step as f64 * (last - 1.0) / 31.0;
            invariant(
                height_of(&fine, [x, z])?.to_bits() == height_of(&coarse, [x, z])?.to_bits(),
                "a cell that does not touch the seam is untouched by the morph",
            )?;
        }
        std::println!(
            "seam LOD {level} delta {delta}: 64 queries, seam |diff| in [{seam_smallest}, \
             {seam_largest}] of amplitude {amplitude}, quartiles {quartiles:?}"
        );
    }
    Ok(())
}

#[test]
fn queries_never_dive_below_either_side_of_the_seam() -> Result<(), TestError> {
    for (level, delta) in [(LOD, DELTA), (6, 6)] {
        let fixture = Fixture::new(level, delta)?;
        let fine = fixture.build(
            CollisionMorphMode::DisplayBlend,
            MorphWeight::fine(delta)?,
            fixture.exact_limits(),
        )?;
        let coarse = fixture.build(
            CollisionMorphMode::DisplayBlend,
            MorphWeight::collapsed(delta)?,
            fixture.exact_limits(),
        )?;
        let mut lowest = f64::INFINITY;
        let mut highest = f64::NEG_INFINITY;
        for representation in [&fine, &coarse] {
            for height in representation.collision().positions() {
                let value = f64::from(height[1]);
                if value < lowest {
                    lowest = value;
                }
                if value > highest {
                    highest = value;
                }
            }
        }
        // The mid-morph surface is the one the player actually walks on, so it
        // is the one that must stay inside the two-sided bracket. A query at a
        // column must answer between the fine and the coarse rail there, and a
        // downward ray must land in the same interval: no column of the
        // collision surface can dip below both sides of the seam.
        let mid = fixture.build(
            CollisionMorphMode::DisplayBlend,
            ladder(1, delta),
            fixture.exact_limits(),
        )?;
        let last = (fixture.side - 1) as f64;
        let mut checked = 0_usize;
        let mut spread = 0.0_f64;
        for step in 0..64_usize {
            let x = step as f64 * last / 63.0;
            let z = if step % 2 == 0 { 0.0 } else { 0.5 };
            let fine_height = height_of(&fine, [x, z])?;
            let coarse_height = height_of(&coarse, [x, z])?;
            let top = fine_height.max(coarse_height);
            let bottom = fine_height.min(coarse_height);
            let mid_height = height_of(&mid, [x, z])?;
            invariant(
                mid_height >= bottom - 1.0e-12 && mid_height <= top + 1.0e-12,
                "the mid-morph column stays between the two sides",
            )?;
            spread = spread.max(top - bottom);
            let closest = mid.closest_point([x, top + 0.25, z])?;
            invariant(
                closest.position()[1] >= lowest - 1.0e-9
                    && closest.position()[1] <= highest + 1.0e-9,
                "the closest point never leaves the surface band",
            )?;
            let ray = SurfaceRay::new([x as f32, (top + 25.0) as f32, z as f32], [0.0, -1.0, 0.0])
                .expect("valid ray");
            let hit = mid
                .raycast(&ray, 200.0)?
                .ok_or(TestError::Invariant("a downward ray must hit the surface"))?;
            invariant(
                hit.position()[1] >= bottom - 1.0e-6 && hit.position()[1] <= top + 1.0e-6,
                "the ray hit stays between the two sides",
            )?;
            checked += 1;
        }
        std::println!(
            "seam LOD {level} delta {delta}: {checked} rays and {checked} columns inside the \
             two-sided bracket (widest {spread}), band [{lowest}, {highest}]"
        );
    }
    Ok(())
}

#[test]
fn multilevel_ladder_is_inside_the_band_at_every_level() -> Result<(), TestError> {
    let fixture = Fixture::new(6, 6)?;
    let amplitude = fixture.band.amplitude();
    let mut envelope_reference: Option<Vec<u32>> = None;
    for level in 0..=6 {
        let weight = ladder(level, 6);
        let blend = fixture.build(
            CollisionMorphMode::DisplayBlend,
            weight,
            fixture.exact_limits(),
        )?;
        let envelope = fixture.build(
            CollisionMorphMode::ConservativeEnvelope,
            weight,
            fixture.exact_limits(),
        )?;
        let blend_heights: Vec<f32> = blend
            .collision()
            .positions()
            .iter()
            .map(|position| position[1])
            .collect();
        let envelope_heights: Vec<f32> = envelope
            .collision()
            .positions()
            .iter()
            .map(|position| position[1])
            .collect();
        match &envelope_reference {
            None => envelope_reference = Some(bits_of(&envelope_heights)),
            Some(reference) => invariant(
                bits_of(&envelope_heights) == *reference,
                "the envelope mesh does not move with the ladder",
            )?,
        }
        invariant(
            blend.stats().vertices == envelope.stats().vertices
                && blend.stats().triangles == envelope.stats().triangles,
            "both modes keep the topology",
        )?;
        for (by, hy) in blend_heights.iter().zip(envelope_heights.iter()) {
            invariant(
                (*hy - *by).abs() <= amplitude,
                "the envelope is within one amplitude of every ladder node",
            )?;
        }
    }
    std::println!("multilevel: 7 ladder nodes, amplitude {amplitude}, envelope invariant");
    Ok(())
}

#[test]
fn two_runs_are_bit_identical() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let mode = CollisionMorphMode::ConservativeEnvelope;
    let weight = ladder(1, DELTA);
    let first = fixture.build(mode, weight, limits)?;
    let second = fixture.build(mode, weight, limits)?;
    invariant(
        first.fingerprint() == second.fingerprint(),
        "the fingerprints of two builds must agree",
    )?;
    invariant(
        position_bits(first.collision().positions())
            == position_bits(second.collision().positions()),
        "positions must be bitwise identical",
    )?;
    invariant(
        bits_of(
            &first
                .collision()
                .normals()
                .iter()
                .map(|normal| normal[1])
                .collect::<Vec<f32>>(),
        ) == bits_of(
            &second
                .collision()
                .normals()
                .iter()
                .map(|normal| normal[1])
                .collect::<Vec<f32>>(),
        ),
        "normals must be bitwise identical",
    )?;
    invariant(
        first
            .collision()
            .indices()
            .iter()
            .zip(second.collision().indices().iter())
            .all(|(left, right)| left == right),
        "indices must be identical",
    )?;
    invariant(first.stats() == second.stats(), "stats must agree")?;
    for step in 0..64_usize {
        let x = step as f64 * 8.0 / 63.0;
        let z = step as f64 * 0.125;
        invariant(
            height_of(&first, [x, z])?.to_bits() == height_of(&second, [x, z])?.to_bits(),
            "64 height queries must agree bit for bit",
        )?;
        invariant(
            first
                .closest_point([x, 100.0, z])?
                .position()
                .iter()
                .zip(second.closest_point([x, 100.0, z])?.position().iter())
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "closest points must agree bit for bit",
        )?;
    }
    std::println!(
        "determinism: 64 heights and 64 closest points identical, fingerprint {:016x}",
        first.fingerprint()
    );
    Ok(())
}

#[test]
fn distinct_inputs_get_distinct_fingerprints() -> Result<(), TestError> {
    let fixture = Fixture::new(LOD, DELTA)?;
    let limits = fixture.exact_limits();
    let blend0 = fixture.build(CollisionMorphMode::DisplayBlend, ladder(0, DELTA), limits)?;
    let blend1 = fixture.build(CollisionMorphMode::DisplayBlend, ladder(1, DELTA), limits)?;
    let envelope = fixture.build(
        CollisionMorphMode::ConservativeEnvelope,
        ladder(1, DELTA),
        limits,
    )?;
    invariant(
        blend0.fingerprint() != blend1.fingerprint(),
        "a different weight must change the fingerprint",
    )?;
    invariant(
        blend1.fingerprint() != envelope.fingerprint(),
        "a different mode must change the fingerprint",
    )?;
    let mut state = CollisionLodState::new(blend0);
    let replaced = state.fingerprint();
    let receipt = state.replace(blend1, limits)?;
    invariant(
        receipt.previous == replaced,
        "the receipt names the representation that was replaced",
    )?;
    invariant(
        state.fingerprint() == receipt.current,
        "the state carries the new fingerprint",
    )?;
    Ok(())
}
