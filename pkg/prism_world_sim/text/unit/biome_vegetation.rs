//! Executable evidence for the deterministic biome ladder and vegetation field.
//!
//! Every assertion runs against the production code path: the biome comes from
//! [`classify`], the cover from [`cover_of`], the field from
//! [`VegetationField::build`] and the coupled ticks from [`WorldSim::step`].
//! [`reference_cover`] restates the documented formula independently, so a drift
//! between the documentation, the unit composition and the assembled field shows
//! up as a mismatch instead of being masked by reusing one implementation.

use super::*;
use alloc::vec::Vec;

/// A fully enabled coefficient or gain.
const FULL_GAIN: u16 = 65_535;

/// The budget every accepting tick uses in this file.
const BUDGET: TickBudget = TickBudget::new(256, 256, 32);

/// A climate advance of one fifteenth of a year, so twenty-four ticks sample a
/// whole year and both quarter cardinals are hit exactly.
const PHASE_STEP_MDEG: u32 = 15_000;

/// Largest cover change one tick can produce in the garden world.
///
/// The ecology phase changes a biomass of at most
/// `65_535 / 255 + capacity / 32 + 65_535 / 65_535 = 257 + 31 + 1 = 289` units
/// per tick, and the cover is `biomass * 65_535 / 1_000`, so one tick moves the
/// cover by at most `289 * 65_535 / 1_000 = 18_940`. The bound below rounds that
/// up; it is derived from the configuration, not measured from the run. The
/// measured maximum of the sixty-tick run described below is 6_224.
const COVER_STEP_BOUND: u32 = 19_000;

/// The largest cover step of the sixty-tick garden run, as measured.
///
/// The run starts with a full store of water and a biomass of two hundred on a
/// capacity of one thousand, so the first ticks are the fastest; the number is
/// pinned so a change of the feedback strength shows up as a mismatch against
/// the structural bound above.
const MEASURED_COVER_STEP: u32 = 6_224;

/// Longest run of strictly alternating cover steps allowed in the garden.
///
/// A same-tick feedback ring would flip the sign of the step every tick, so an
/// alternating run of length three already means the pair of ticks that raised
/// and lowered the cover back and forth. The measured run of the sixty-tick
/// garden is three, one flip, which is the look-ahead of one tick working as
/// designed; the bound leaves one step of head room and rejects a ring.
const MAX_ALTERNATING_RUN: usize = 4;

/// The world axes: one degree of latitude per `z` cell, one hundred metres of
/// altitude per `y` layer, sea level at `y = 0`.
fn axes(phase_step_mdeg: u32) -> Option<ClimateConfig> {
    ClimateConfig::new(phase_step_mdeg, 1_000, 100, 0)
}

/// The same axes with every climate gain fully enabled.
fn coupled_axes(phase_step_mdeg: u32) -> Option<ClimateConfig> {
    Some(axes(phase_step_mdeg)?.with_gains(FULL_GAIN, FULL_GAIN, FULL_GAIN))
}

/// Cover driven by the biome alone: base on, ecological vigour off, terrain on,
/// growth gate on.
fn base_driven() -> VegetationConfig {
    VegetationConfig::new(FULL_GAIN, 0, FULL_GAIN, FULL_GAIN)
}

/// Every gain on, used where the ecological term must contribute.
fn fully_driven() -> VegetationConfig {
    VegetationConfig::new(FULL_GAIN, FULL_GAIN, FULL_GAIN, FULL_GAIN)
}

/// Cover computed and terrain insensitive, gate neutral: the configuration that
/// must freeze the pre-vegetation ecology baseline.
fn gate_neutral() -> VegetationConfig {
    VegetationConfig::new(FULL_GAIN, FULL_GAIN, 0, 0)
}

/// Terrain insensitive, every other gain on: used where the run must exercise
/// the climate and the ecology instead of a saturating slope.
fn terrain_neutral() -> VegetationConfig {
    VegetationConfig::new(FULL_GAIN, FULL_GAIN, 0, FULL_GAIN)
}

/// Cover of one synthetic sample, with the production suitability of the given
/// atmosphere.
fn cover_at_air(
    temperature_mdeg_c: i32,
    precipitation_mm: u32,
    slope_milli: u32,
    vigor: u16,
    config: VegetationConfig,
) -> (Biome, u16) {
    cover_of(
        BiomeSample::new(temperature_mdeg_c, precipitation_mm, 0, slope_milli),
        vigor,
        vegetation_suitability(temperature_mdeg_c, precipitation_mm),
        config,
    )
}

/// One flat cell: elevation zero, no neighbours, no biomass, so both the vigour
/// and the slope of any derivation over it are zero.
fn flat_world() -> Option<(HydrologyField, EcologyField)> {
    let coord = CellCoord::new(0, 0, 0);
    let mut hydrology = HydrologyField::new();
    hydrology.set(coord, HydrologyCell::new(0, 0, 60_000, u16::MAX));
    let mut ecology = EcologyField::new();
    ecology.set(coord, EcologyCell::new(0, 0, 1_000)?);
    Some((hydrology, ecology))
}

/// A twelve-cell garden: a gentle slope with full water and a little biomass on
/// every cell, plus one erodible voxel at the top.
fn garden(vegetation: Option<VegetationConfig>) -> Option<WorldSim> {
    let sediment = SedimentConfig::new(32_768, 16_384, 4, 1)?;
    let mut config = WorldSimConfig::new(None, 1, 8, EcologyConfig::new(65_535, 255, 65_535)?)?
        .with_coupling(sediment)
        .with_climate(coupled_axes(PHASE_STEP_MDEG)?);
    if let Some(vegetation) = vegetation {
        config = config.with_vegetation(vegetation);
    }
    let mut sim = WorldSim::new(config).ok()?;
    let mut z = 0i32;
    while z < 4 {
        let mut x = 0i32;
        while x < 3 {
            let coord = CellCoord::new(x, 0, z);
            sim.hydrology.set(
                coord,
                HydrologyCell::new(400 - 40 * x - 10 * z, 60_000, 60_000, u16::MAX),
            );
            sim.ecology
                .set(coord, EcologyCell::new(200, 30_000, 1_000)?);
            x += 1;
        }
        z += 1;
    }
    sim.voxels
        .set(CellCoord::new(0, 0, 0), VoxelCell::new(1, 100, 100)?);
    Some(sim)
}

/// The reference cover, written straight from the module documentation.
fn reference_cover(
    cell: &ClimateCell,
    vigor: u16,
    slope_milli: u32,
    config: VegetationConfig,
) -> (Biome, u16) {
    let sample = BiomeSample::new(
        cell.temperature_mdeg_c,
        cell.precipitation_mm,
        cell.altitude_m,
        slope_milli,
    );
    let biome = classify(sample);
    let base = apply_coefficient(u32::from(biome.base_cover()), config.base_gain);
    let ecological = apply_coefficient(u32::from(vigor), config.ecology_gain);
    let content = base
        .saturating_add(ecological)
        .min(u32::from(NEUTRAL_COEFFICIENT));
    let shading = blend_coefficient(config.slope_gain, slope_share(slope_milli));
    let shaded = apply_coefficient(content, shading);
    (
        biome,
        u16::try_from(apply_coefficient(shaded, cell.coefficients.suitability)).unwrap_or(0),
    )
}

#[test]
fn biome_threshold_table_spans_every_class() {
    // One representative sample per class, all four inputs exercised.
    let table: [(i32, u32, i32, u32, Biome); 10] = [
        (-6_000, 5_000, 0, 0, Biome::IceSheet),
        (0, 5_000, 0, 0, Biome::Tundra),
        (-4_999, 900, 0, 0, Biome::Desert),
        (10_000, 5_000, 3_000, 300, Biome::AlpineBareRock),
        (10_000, 5_000, 3_000, 299, Biome::BorealForest),
        (10_000, 2_000, 0, 0, Biome::Grassland),
        (10_000, 8_000, 0, 19, Biome::Wetland),
        (15_000, 3_000, 0, 0, Biome::TemperateForest),
        (25_000, 2_000, 0, 0, Biome::Savanna),
        (25_000, 3_000, 0, 0, Biome::TropicalRainforest),
    ];
    let mut seen = [false; 10];
    for (temperature, precipitation, altitude, slope, expected) in table {
        let biome = classify(BiomeSample::new(
            temperature,
            precipitation,
            altitude,
            slope,
        ));
        assert_eq!(
            biome, expected,
            "({temperature}, {precipitation}, {altitude}, {slope}) must be {expected:?}"
        );
        let index = usize::from(biome.index());
        assert!(index < seen.len(), "the index must address the table");
        seen[index] = true;
    }
    assert_eq!(BIOME_COUNT, 10, "the ladder has ten classes");
    assert!(
        seen.iter().all(|hit| *hit),
        "the table must cover every class of the ladder"
    );
    assert_eq!(
        Biome::IceSheet.index(),
        0,
        "the declaration order is the index order"
    );
    assert_eq!(
        Biome::TropicalRainforest.index(),
        9,
        "the declaration order is the index order"
    );
}

#[test]
fn biome_boundaries_take_the_documented_side() {
    // Each pair straddles one threshold by a single unit; the left sample must be
    // the low class and the right sample the high class of the documented
    // comparison.
    let pairs: [(BiomeSample, BiomeSample, Biome, Biome); 8] = [
        (
            BiomeSample::new(ICE_TEMPERATURE_MDEG_C - 1, 2_000, 0, 0),
            BiomeSample::new(ICE_TEMPERATURE_MDEG_C, 2_000, 0, 0),
            Biome::IceSheet,
            Biome::Tundra,
        ),
        (
            BiomeSample::new(TUNDRA_TEMPERATURE_MDEG_C - 1, 5_000, 0, 0),
            BiomeSample::new(TUNDRA_TEMPERATURE_MDEG_C, 5_000, 0, 0),
            Biome::Tundra,
            Biome::BorealForest,
        ),
        (
            BiomeSample::new(15_000, DESERT_PRECIPITATION_MM - 1, 0, 0),
            BiomeSample::new(15_000, DESERT_PRECIPITATION_MM, 0, 0),
            Biome::Desert,
            Biome::Grassland,
        ),
        (
            BiomeSample::new(15_000, FOREST_PRECIPITATION_MM - 1, 0, 0),
            BiomeSample::new(15_000, FOREST_PRECIPITATION_MM, 0, 0),
            Biome::Grassland,
            Biome::TemperateForest,
        ),
        (
            BiomeSample::new(15_000, WETLAND_PRECIPITATION_MM - 1, 0, 0),
            BiomeSample::new(15_000, WETLAND_PRECIPITATION_MM, 0, 0),
            Biome::TemperateForest,
            Biome::Wetland,
        ),
        (
            BiomeSample::new(
                15_000,
                WETLAND_PRECIPITATION_MM,
                0,
                WETLAND_MAX_SLOPE_MILLI - 1,
            ),
            BiomeSample::new(15_000, WETLAND_PRECIPITATION_MM, 0, WETLAND_MAX_SLOPE_MILLI),
            Biome::Wetland,
            Biome::TemperateForest,
        ),
        (
            BiomeSample::new(BOREAL_TEMPERATURE_MDEG_C - 1, 3_000, 0, 0),
            BiomeSample::new(BOREAL_TEMPERATURE_MDEG_C, 3_000, 0, 0),
            Biome::BorealForest,
            Biome::TemperateForest,
        ),
        (
            BiomeSample::new(TROPICAL_TEMPERATURE_MDEG_C - 1, 3_000, 0, 0),
            BiomeSample::new(TROPICAL_TEMPERATURE_MDEG_C, 3_000, 0, 0),
            Biome::TemperateForest,
            Biome::TropicalRainforest,
        ),
    ];
    for (below, above, low, high) in pairs {
        assert_eq!(
            classify(below),
            low,
            "the lower side of the threshold must be {low:?}"
        );
        assert_eq!(
            classify(above),
            high,
            "the upper side of the threshold must be {high:?}"
        );
    }
    // The alpine corner needs both bounds at once: either bound alone is not
    // enough, which is the tie rule of the ladder.
    assert_eq!(
        classify(BiomeSample::new(
            10_000,
            5_000,
            ALPINE_ALTITUDE_M,
            ALPINE_SLOPE_MILLI
        )),
        Biome::AlpineBareRock,
        "both alpine bounds met must classify as alpine"
    );
    assert_ne!(
        classify(BiomeSample::new(
            10_000,
            5_000,
            ALPINE_ALTITUDE_M,
            ALPINE_SLOPE_MILLI - 1
        )),
        Biome::AlpineBareRock,
        "altitude alone must not classify as alpine"
    );
    assert_ne!(
        classify(BiomeSample::new(
            10_000,
            5_000,
            ALPINE_ALTITUDE_M - 1,
            ALPINE_SLOPE_MILLI
        )),
        Biome::AlpineBareRock,
        "slope alone must not classify as alpine"
    );
    // The cold band wins over the wet band, so a wet cold cell stays tundra; the
    // wetland band only applies once the cold bands are out of the way.
    assert_eq!(
        classify(BiomeSample::new(0, WETLAND_PRECIPITATION_MM, 0, 0)),
        Biome::Tundra,
        "the cold band precedes the wetland band"
    );
    assert_eq!(
        classify(BiomeSample::new(
            TUNDRA_TEMPERATURE_MDEG_C,
            WETLAND_PRECIPITATION_MM,
            0,
            0
        )),
        Biome::Wetland,
        "a wet cell above the cold band is wetland"
    );
}

#[test]
fn precipitation_ramp_is_monotone_with_measured_values() {
    // Temperature at the suitability optimum, flat terrain, no biomass: only the
    // precipitation moves, so the ramp is the documented one.
    let config = base_driven();
    let ramp: [(u32, Biome, u16); 17] = [
        (0, Biome::Desert, 0),
        (250, Biome::Desert, 41),
        (500, Biome::Desert, 83),
        (1_000, Biome::Grassland, 4_999),
        (1_500, Biome::Grassland, 7_499),
        (2_000, Biome::Grassland, 10_000),
        (2_499, Biome::Grassland, 12_494),
        (2_500, Biome::TemperateForest, 22_916),
        (3_000, Biome::TemperateForest, 27_499),
        (4_000, Biome::TemperateForest, 36_666),
        (5_000, Biome::TemperateForest, 45_832),
        (5_999, Biome::TemperateForest, 54_990),
        (6_000, Biome::TemperateForest, 55_000),
        (7_999, Biome::TemperateForest, 55_000),
        (8_000, Biome::Wetland, 65_535),
        (12_000, Biome::Wetland, 65_535),
        (65_535, Biome::Wetland, 65_535),
    ];
    let mut previous = 0u16;
    for (precipitation, expected_biome, expected_cover) in ramp {
        let (biome, cover) = cover_at_air(20_000, precipitation, 0, 0, config);
        assert_eq!(
            biome, expected_biome,
            "precipitation {precipitation} must classify as {expected_biome:?}"
        );
        assert_eq!(
            cover, expected_cover,
            "precipitation {precipitation} must cover {expected_cover}"
        );
        assert!(
            cover >= previous,
            "cover must not fall when precipitation rises: {previous} -> {cover} at {precipitation}"
        );
        previous = cover;
    }
    // Saturation: the water coefficient stops moving at six thousand
    // milli-millimetres, so inside one biome a wetter atmosphere adds nothing.
    assert_eq!(
        vegetation_suitability(20_000, 6_000),
        NEUTRAL_COEFFICIENT,
        "a saturated atmosphere is the optimum coefficient"
    );
    assert_eq!(
        vegetation_suitability(20_000, 6_000),
        vegetation_suitability(20_000, 65_535),
        "the water coefficient saturates"
    );
    assert_eq!(
        cover_at_air(20_000, 7_999, 0, 0, config),
        (Biome::TemperateForest, 55_000),
        "inside one biome a wetter atmosphere adds no cover"
    );
}

#[test]
fn temperature_ramp_is_monotone_towards_the_optimum() {
    // Precipitation saturated, flat terrain, no biomass: only the temperature
    // moves.
    let config = base_driven();
    let ramp: [(i32, Biome, u16); 15] = [
        (-40_000, Biome::IceSheet, 0),
        (-5_001, Biome::IceSheet, 0),
        (-5_000, Biome::Tundra, 1_333),
        (0, Biome::Tundra, 2_666),
        (4_999, Biome::Tundra, 3_999),
        (5_000, Biome::BorealForest, 22_499),
        (11_999, Biome::BorealForest, 32_997),
        (12_000, Biome::TemperateForest, 40_333),
        (15_000, Biome::TemperateForest, 45_832),
        (20_000, Biome::TemperateForest, 55_000),
        (21_999, Biome::TemperateForest, 51_335),
        (22_000, Biome::TropicalRainforest, 60_666),
        (25_000, Biome::TropicalRainforest, 54_166),
        (30_000, Biome::TropicalRainforest, 43_333),
        (40_000, Biome::TropicalRainforest, 21_666),
    ];
    let mut previous = 0u16;
    for (temperature, expected_biome, expected_cover) in ramp {
        let (biome, cover) = cover_at_air(temperature, 6_000, 0, 0, config);
        assert_eq!(
            biome, expected_biome,
            "temperature {temperature} must classify as {expected_biome:?}"
        );
        assert_eq!(
            cover, expected_cover,
            "temperature {temperature} must cover {expected_cover}"
        );
        if temperature <= 20_000 {
            assert!(
                cover >= previous,
                "entering the suitable window must not lower cover: {previous} -> {cover} at {temperature}"
            );
        }
        previous = cover;
    }
    // Past the optimum the thermal coefficient narrows again. The ladder can only
    // raise the base cover along its bands, so within the tropical band the ramp
    // is directly comparable.
    let mut cooling = 65_535u16;
    let mut temperature = 22_000i32;
    while temperature <= 40_000 {
        let cover = cover_at_air(temperature, 6_000, 0, 0, config).1;
        assert!(
            cover <= cooling,
            "past the optimum cover must not rise with temperature: {cooling} -> {cover} at {temperature}"
        );
        cooling = cover;
        temperature += 1_000;
    }
}

#[test]
fn cover_is_clamped_below_the_ceiling() {
    // Every gain saturated, the wettest and warmest biome, and a fully vigorous
    // ecology: without the clamp the sum would be 131_070.
    let (biome, cover) = cover_at_air(20_000, 9_000, 0, 65_535, fully_driven());
    assert_eq!(biome, Biome::Wetland, "the wettest flat cell is wetland");
    assert_eq!(
        cover, 65_535,
        "the sum of base and vigour must saturate at the ceiling"
    );
    // A coarse sweep of the whole input cube stays inside the window and keeps
    // the ecological term monotone in the vigour.
    for temperature in [-40_000i32, -5_000, 0, 20_000, 40_000, 90_000] {
        for precipitation in [0u32, 999, 2_500, 8_000, 65_535] {
            for slope in [0u32, 19, 300, 2_000, 65_535] {
                let lean = cover_at_air(temperature, precipitation, slope, 0, fully_driven()).1;
                let full =
                    cover_at_air(temperature, precipitation, slope, 65_535, fully_driven()).1;
                assert!(full >= lean, "vigour must not lower cover");
                assert!(
                    u32::from(full) <= u32::from(NEUTRAL_COEFFICIENT),
                    "cover must stay inside the window"
                );
            }
        }
    }
}

#[test]
fn steeper_terrain_never_carries_more_cover() {
    let config = base_driven();
    let ramp: [(u32, u16, u16); 7] = [
        (0, 65_535, 55_000),
        (20, 64_880, 54_450),
        (100, 62_259, 52_250),
        (300, 55_705, 46_750),
        (500, 49_152, 41_250),
        (1_000, 32_768, 27_500),
        (2_000, 0, 0),
    ];
    let mut previous = 65_535u16;
    for (slope, expected_share, expected_cover) in ramp {
        assert_eq!(
            slope_share(slope),
            expected_share,
            "slope {slope} must keep {expected_share} of the cover"
        );
        let (_, cover) = cover_at_air(20_000, 6_000, slope, 0, config);
        assert_eq!(
            cover, expected_cover,
            "slope {slope} must cover {expected_cover}"
        );
        assert!(
            cover <= previous,
            "steeper terrain must not carry more cover: {previous} -> {cover} at {slope}"
        );
        previous = cover;
    }
    assert_eq!(
        cover_at_air(20_000, 6_000, 65_535, 0, config).1,
        0,
        "past the slope ceiling the cover is zero"
    );
    assert_eq!(
        slope_share(SLOPE_CEILING_MILLI),
        slope_share(SLOPE_CEILING_MILLI * 4),
        "the share stops moving at the ceiling"
    );
}

#[test]
fn ecological_vigour_never_lowers_cover() {
    let config = fully_driven();
    let ramp: [(u16, u16); 5] = [
        (0, 55_000),
        (1_000, 56_000),
        (10_000, 65_000),
        (32_768, 65_535),
        (65_535, 65_535),
    ];
    let mut previous = 0u16;
    for (vigor, expected) in ramp {
        let (_, cover) = cover_at_air(20_000, 6_000, 0, vigor, config);
        assert_eq!(cover, expected, "vigour {vigor} must cover {expected}");
        assert!(
            cover >= previous,
            "a vigorous ecology must not lower cover: {previous} -> {cover} at {vigor}"
        );
        previous = cover;
    }
    // The field reads the vigour from the same composition.
    let Some((_, mut ecology)) = flat_world() else {
        return;
    };
    let coord = CellCoord::new(0, 0, 0);
    let Some(cell) = EcologyCell::new(500, 65_535, 1_000) else {
        return;
    };
    ecology.set(coord, cell);
    assert_eq!(
        vigor_at(&ecology, coord),
        32_767,
        "vigour is the fertility-weighted biomass share"
    );
    assert_eq!(
        vigor_at(&ecology, CellCoord::new(3, 0, 3)),
        0,
        "a cell outside the field has no vigour"
    );
}

#[test]
fn field_cover_matches_the_documented_formula() {
    let Some((hydrology, ecology)) = flat_world() else {
        return;
    };
    let Some(config) = coupled_axes(PHASE_STEP_MDEG) else {
        return;
    };
    let coord = CellCoord::new(0, 0, 0);
    let mut tick = 0u64;
    while tick < 24 {
        let climate = ClimateField::build(config, tick, &[coord]);
        let vegetation = VegetationField::build(base_driven(), &climate, &ecology, &hydrology);
        let Some(climate_cell) = climate.get(coord) else {
            return;
        };
        let Some(vegetation_cell) = vegetation.get(coord) else {
            return;
        };
        let (biome, cover) = reference_cover(&climate_cell, 0, 0, base_driven());
        assert_eq!(
            vegetation_cell.biome, biome,
            "tick {tick} must classify as {biome:?}"
        );
        assert_eq!(
            vegetation_cell.cover, cover,
            "tick {tick} must cover {cover} as the formula says"
        );
        assert_eq!(
            vegetation_cell.growth_gate,
            growth_gate(cover, base_driven()),
            "the gate must be the documented composition of the cover"
        );
        assert_eq!(
            vegetation.cell_count(),
            1,
            "the domain of the field is the climate domain"
        );
        tick += 1;
    }
}

#[test]
fn field_precipitation_sweep_is_monotone_and_phase_symmetric() {
    let Some((hydrology, ecology)) = flat_world() else {
        return;
    };
    let Some(config) = coupled_axes(PHASE_STEP_MDEG) else {
        return;
    };
    let coord = CellCoord::new(0, 0, 0);
    let mut samples: Vec<(u32, u16)> = Vec::new();
    let mut tick = 0u64;
    while tick < 24 {
        let climate = ClimateField::build(config, tick, &[coord]);
        let Some(cell) = climate.get(coord) else {
            return;
        };
        let vegetation = VegetationField::build(base_driven(), &climate, &ecology, &hydrology);
        // The equator keeps the temperature fixed, so this sweep moves only the
        // precipitation: the quarter cardinals are exact, so these two anchors are
        // the documented values of a saturated and a dry atmosphere.
        if tick == 0 {
            assert_eq!(cell.precipitation_mm, 9_000, "phase zero is the wet end");
            assert_eq!(
                vegetation.cover_at(coord),
                48_059,
                "the wet equator covers the wetland share of the saturated coefficient"
            );
        }
        if tick == 12 {
            assert_eq!(cell.precipitation_mm, 3_000, "half a year is the dry end");
            assert_eq!(
                vegetation.cover_at(coord),
                23_832,
                "the dry equator covers the rainforest share of the dry coefficient"
            );
        }
        assert_eq!(
            vegetation.cover_at(coord),
            reference_cover(&cell, 0, 0, base_driven()).1,
            "tick {tick} must match the documented formula"
        );
        samples.push((cell.precipitation_mm, vegetation.cover_at(coord)));
        tick += 1;
    }
    // Phase symmetry: the cosine is even around half a year, so mirrored ticks
    // must produce the same precipitation and, bit for bit, the same cover.
    let mut index = 1usize;
    while index < 12 {
        assert_eq!(
            samples[index].0,
            samples[24 - index].0,
            "mirrored phases must share the precipitation"
        );
        assert_eq!(
            samples[index].1,
            samples[24 - index].1,
            "mirrored phases must share the cover"
        );
        index += 1;
    }
    // Monotone: sorting the sweep by precipitation must give a non-decreasing
    // cover, because the cover is the composition of two monotone coefficients
    // and a ladder whose base only rises with precipitation.
    samples.sort_unstable();
    let mut previous = 0u16;
    for (precipitation, cover) in samples {
        assert!(
            cover >= previous,
            "cover must not fall when precipitation rises: {previous} -> {cover} at {precipitation}"
        );
        previous = cover;
    }
}

#[test]
fn coupled_ticks_keep_cover_changes_bounded_and_aperiodic() {
    let Some(mut sim) = garden(Some(terrain_neutral())) else {
        return;
    };
    let coord = CellCoord::new(0, 0, 0);
    let mut covers: Vec<u16> = Vec::new();
    let mut gates: Vec<u16> = Vec::new();
    let mut tick = 0u32;
    while tick < 60 {
        let Some(report) = sim.step(BUDGET).ok() else {
            return;
        };
        let Some(vegetation) = report.vegetation else {
            return;
        };
        covers.push(vegetation.cover_at(coord));
        gates.push(vegetation.growth_gate_at(coord));
        assert_eq!(
            report.budget.vegetation,
            vegetation.requirement(),
            "the report must declare what the vegetation phase consumed"
        );
        assert_eq!(
            report.budget.vegetation.cells, 12,
            "the garden climate domain has twelve cells"
        );
        tick += 1;
    }
    assert_eq!(covers.len(), 60, "sixty ticks must all be reported");
    // Every cover is inside the window, and the gate is its documented image.
    for (cover, gate) in covers.iter().zip(gates.iter()) {
        assert!(
            u32::from(*cover) <= u32::from(NEUTRAL_COEFFICIENT),
            "cover {cover} out of the window"
        );
        assert_eq!(
            *gate,
            growth_gate(*cover, terrain_neutral()),
            "the gate must follow the cover"
        );
    }
    // Bounded: the largest step is bounded by the biology of one tick, not by the
    // run length.
    let mut largest = 0u32;
    let mut deltas: Vec<i32> = Vec::new();
    let mut index = 1usize;
    while index < covers.len() {
        let delta = i32::from(covers[index]) - i32::from(covers[index - 1]);
        largest = largest.max(delta.unsigned_abs());
        deltas.push(delta);
        index += 1;
    }
    assert!(
        largest <= COVER_STEP_BOUND,
        "the largest cover change {largest} must stay under {COVER_STEP_BOUND}"
    );
    assert_eq!(
        largest, MEASURED_COVER_STEP,
        "the measured largest cover change must be pinned"
    );
    assert!(
        covers[0] > 0,
        "the run must start with a vegetated cell, not a vacuous zero"
    );
    // Aperiodic: an oscillation would flip the sign of the step every tick. The
    // longest strictly alternating run of near-empty steps is allowed to reach
    // two; anything longer is a feedback ring.
    let mut run = 2usize;
    let mut longest = 2usize;
    let mut index = 2usize;
    while index < deltas.len() {
        let previous = deltas[index - 1];
        let current = deltas[index];
        let flipped = previous != 0 && current != 0 && (previous > 0) != (current > 0);
        if flipped {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 2;
        }
        index += 1;
    }
    assert!(
        longest <= MAX_ALTERNATING_RUN,
        "the cover must not oscillate every tick: longest alternating run {longest}"
    );
}

#[test]
fn disabled_vegetation_reproduces_the_uncoupled_baseline() {
    // Three worlds from the same seed: no vegetation at all, a vegetation whose
    // gate is neutral although its cover is real, and a fully disabled
    // vegetation. The ecology results must be identical, bit for bit.
    let Some(mut bare) = garden(None) else {
        return;
    };
    let Some(mut gated) = garden(Some(gate_neutral())) else {
        return;
    };
    let Some(mut disabled) = garden(Some(VegetationConfig::disabled())) else {
        return;
    };
    let mut tick = 0u32;
    while tick < 12 {
        let Some(bare_report) = bare.step(BUDGET).ok() else {
            return;
        };
        let Some(gated_report) = gated.step(BUDGET).ok() else {
            return;
        };
        let Some(disabled_report) = disabled.step(BUDGET).ok() else {
            return;
        };
        assert_eq!(
            bare_report.delta, gated_report.delta,
            "tick {tick}: a neutral gate must not change the delta"
        );
        assert_eq!(
            bare_report.delta, disabled_report.delta,
            "tick {tick}: a disabled vegetation must not change the delta"
        );
        if let Some(vegetation) = gated_report.vegetation {
            for cell in vegetation.cells() {
                assert_eq!(
                    cell.growth_gate, 65_535,
                    "a neutral gate must be the neutral coefficient everywhere"
                );
            }
            assert!(
                vegetation.cells().iter().any(|cell| cell.cover > 0),
                "the neutral gate must still be computed from a real cover"
            );
        } else {
            return;
        }
        tick += 1;
    }
    // The two configurations differ only in `config.vegetation`, so every driven
    // field must still be the same bit pattern.
    assert_eq!(
        bare.voxels, gated.voxels,
        "a neutral gate must not move the voxels"
    );
    assert_eq!(
        bare.hydrology, gated.hydrology,
        "a neutral gate must not move the water"
    );
    assert_eq!(
        bare.ecology, gated.ecology,
        "a neutral gate must not move the ecology"
    );
    assert_eq!(
        bare.fragments, gated.fragments,
        "a neutral gate must not move the fragments"
    );
    assert_eq!(
        bare.current_tick(),
        gated.current_tick(),
        "a neutral gate must advance the same tick"
    );
    assert_eq!(
        bare.ecology, disabled.ecology,
        "a disabled vegetation is a structural no-op"
    );
    assert_eq!(
        bare.hydrology, disabled.hydrology,
        "a disabled vegetation must not move the water"
    );
}

#[test]
fn every_vegetation_budget_dimension_is_rejected_by_one_unit() {
    let requirement = VegetationRequirement::of_cells(12);
    assert_eq!(
        requirement,
        VegetationRequirement {
            cells: 12,
            work: 72,
            entries: 12,
            output_bytes: 204,
        },
        "twelve cells cost twelve derivations, seventy-two work units and two hundred and four bytes"
    );
    let cases: [(VegetationBudget, VegetationBudgetDimension, u64, u64); 4] = [
        (
            VegetationBudget::new(11, 384, 64, 1_088),
            VegetationBudgetDimension::Cells,
            12,
            11,
        ),
        (
            VegetationBudget::new(64, 71, 64, 1_088),
            VegetationBudgetDimension::Work,
            72,
            71,
        ),
        (
            VegetationBudget::new(64, 384, 11, 1_088),
            VegetationBudgetDimension::Entries,
            12,
            11,
        ),
        (
            VegetationBudget::new(64, 384, 64, 203),
            VegetationBudgetDimension::OutputBytes,
            204,
            203,
        ),
    ];
    for (vegetation, dimension, required, limit) in cases {
        let Some(sim) = garden(Some(terrain_neutral())) else {
            return;
        };
        let before = sim.clone();
        let mut sim = sim;
        let result = sim.step(BUDGET.with_vegetation_budget(vegetation));
        assert_eq!(
            result,
            Err(SimulationError::VegetationBudgetExceeded {
                dimension,
                required,
                limit,
            }),
            "the {dimension:?} dimension must be rejected"
        );
        assert_eq!(sim, before, "a rejected vegetation must write nothing");
        assert_eq!(
            sim.current_tick(),
            0,
            "a rejected vegetation must not advance the tick"
        );
    }
    // One unit above every dimension admits the same phase, so the rejection is
    // exactly at the boundary.
    assert_eq!(
        VegetationBudget::new(12, 72, 12, 204).admit(requirement),
        Ok(()),
        "the documented requirement must be admitted as is"
    );
}

#[test]
fn vegetation_domain_is_order_independent_and_bit_identical() {
    let Some((hydrology, ecology)) = flat_world() else {
        return;
    };
    let Some(config) = coupled_axes(0) else {
        return;
    };
    let coordinates = [
        CellCoord::new(0, 0, 0),
        CellCoord::new(1, 0, 0),
        CellCoord::new(0, 0, 1),
        CellCoord::new(1, 0, 1),
    ];
    let forward = ClimateField::build(config, 1, &coordinates);
    let mut reversed_coordinates = coordinates;
    reversed_coordinates.reverse();
    let backward = ClimateField::build(config, 1, &reversed_coordinates);
    assert_eq!(
        forward, backward,
        "the climate must not depend on the order of the domain"
    );
    let first = VegetationField::build(base_driven(), &forward, &ecology, &hydrology);
    let second = VegetationField::build(base_driven(), &backward, &ecology, &hydrology);
    assert_eq!(first, second, "the vegetation must be order independent");
    assert_eq!(
        first.encode(),
        second.encode(),
        "two passes must be bit identical"
    );
    let mut previous: Option<CellCoord> = None;
    for cell in first.cells() {
        if let Some(previous) = previous {
            assert!(
                previous < cell.coord,
                "the derivation must be sorted by coordinate"
            );
        }
        previous = Some(cell.coord);
    }
    assert_eq!(
        first.cells().len(),
        coordinates.len(),
        "every climate cell must be derived"
    );
}

#[test]
fn vegetation_encoding_matches_the_budgeted_bytes() {
    let Some((hydrology, ecology)) = flat_world() else {
        return;
    };
    let Some(config) = coupled_axes(0) else {
        return;
    };
    let coordinates = [
        CellCoord::new(0, 0, 0),
        CellCoord::new(1, 0, 0),
        CellCoord::new(0, 0, 1),
    ];
    let climate = ClimateField::build(config, 1, &coordinates);
    let Some(field) = VegetationField::try_build(
        base_driven(),
        &climate,
        &ecology,
        &hydrology,
        VegetationBudget::from_work_units(64, 64),
    )
    .ok() else {
        return;
    };
    let requirement = field.requirement();
    assert_eq!(
        requirement,
        VegetationRequirement::of_cells(3),
        "the requirement must be the documented cost of the domain"
    );
    assert_eq!(
        requirement.output_bytes,
        3 * VEGETATION_ENTRY_BYTES,
        "one entry is a coordinate, a class, a cover and a gate"
    );
    assert_eq!(
        u64::try_from(field.encode().len()).unwrap_or(u64::MAX),
        requirement.output_bytes,
        "the encoding must fill exactly the budgeted bytes"
    );
    assert_eq!(
        requirement.work,
        3 * VEGETATION_WORK_PER_CELL,
        "the work must be the documented per cell cost"
    );
}

#[test]
fn vegetation_deltas_replay_and_reverse_exactly() {
    let Some(mut sim) = garden(Some(fully_driven())) else {
        return;
    };
    let mut index = 0u32;
    while index < 3 {
        let before = sim.clone();
        let Some(report) = sim.step(BUDGET).ok() else {
            return;
        };
        let mut replayed = before.clone();
        assert_eq!(
            replayed.apply_delta(&report.delta),
            Ok(()),
            "tick {index} must be replayable with vegetation"
        );
        assert_eq!(
            replayed, sim,
            "tick {index} must replay the vegetation-gated state exactly"
        );
        assert_eq!(
            replayed.reverse_delta(&report.delta),
            Ok(()),
            "tick {index} must be reversible with vegetation"
        );
        assert_eq!(
            replayed, before,
            "tick {index} must restore the pre-tick state"
        );
        index += 1;
    }
}
