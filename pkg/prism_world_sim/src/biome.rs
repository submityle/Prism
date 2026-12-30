//! Deterministic integer biome classification.
//!
//! A biome is a pure function of four integers: mean air temperature in
//! milli-degrees Celsius, precipitation in milli-millimetres per tick, altitude
//! above sea level in metres and terrain slope in milli-units. The classifier
//! reads no clock, no random source and no stored simulation state, so two runs
//! with the same sample always classify the same cell into the same biome.
//!
//! Classification is a fixed ladder of half-open tests: the first branch that
//! matches decides the result, and every boundary is a named constant. The
//! ladder order is part of the contract, not an accident of the enumeration
//! order: a cold high mountain is bare rock before it is tundra, and a warm
//! flat swamp is wetland before it is forest.
//!
//! Every threshold comparison is written as `<` or `>=`, so a sample exactly on
//! a boundary belongs to the warmer, wetter or higher side. That rule is
//! documented per step and asserted by the executable evidence in
//! `text/unit/biome_vegetation.rs`.

/// Temperature below which a cell is permanent ice, in milli-degrees Celsius.
///
/// `-5_000` is `-5.000 °C`. The test is strict: `-5_000` itself is tundra, so
/// the ice sheet covers `(-inf, -5_000)`.
pub const ICE_TEMPERATURE_MDEG_C: i32 = -5_000;

/// Altitude at which a steep cell becomes bare rock, in metres.
///
/// The test is inclusive: `3_000` metres with a steep enough slope is already
/// bare rock. Altitude alone is not enough; the slope must also reach
/// [`ALPINE_SLOPE_MILLI`].
pub const ALPINE_ALTITUDE_M: i32 = 3_000;

/// Slope at which an alpine cell is bare rock, in milli-units.
///
/// `300` is a rise of `0.3` per cell of run, roughly 16.7 degrees. The test is
/// inclusive, so exactly `300` is bare rock.
pub const ALPINE_SLOPE_MILLI: u32 = 300;

/// Temperature below which a cell is tundra, in milli-degrees Celsius.
///
/// Applies after the ice sheet and the alpine rock test. The test is strict:
/// `5_000` itself already belongs to the next warmer band.
pub const TUNDRA_TEMPERATURE_MDEG_C: i32 = 5_000;

/// Precipitation from which a flat cell saturates into wetland, in
/// milli-millimetres per tick.
///
/// `8_000` is `8 mm` per tick. The test is inclusive.
pub const WETLAND_PRECIPITATION_MM: u32 = 8_000;

/// Slope below which a wet cell stays wetland instead of draining, in
/// milli-units.
///
/// The test is strict: exactly `20` is already too steep to hold standing
/// water, so the cell falls through to the forest or grass bands.
pub const WETLAND_MAX_SLOPE_MILLI: u32 = 20;

/// Precipitation below which a cell is desert, in milli-millimetres per tick.
///
/// The test is strict, so a sample at exactly `1_000` is already grass, tundra
/// or shrubland rather than desert.
pub const DESERT_PRECIPITATION_MM: u32 = 1_000;

/// Precipitation from which a cell can carry closed forest, in
/// milli-millimetres per tick.
///
/// The test is inclusive; below it the cell falls back to grassland or
/// savanna.
pub const FOREST_PRECIPITATION_MM: u32 = 2_500;

/// Temperature below which the temperate bands give way to the boreal band, in
/// milli-degrees Celsius.
///
/// The test is strict, so `12_000` itself is temperate.
pub const BOREAL_TEMPERATURE_MDEG_C: i32 = 12_000;

/// Temperature from which the tropical bands apply, in milli-degrees Celsius.
///
/// The test is inclusive, so `22_000` itself is tropical.
pub const TROPICAL_TEMPERATURE_MDEG_C: i32 = 22_000;

/// Number of distinct biomes the classifier can return.
pub const BIOME_COUNT: usize = 10;

/// A deterministic vegetation zone.
///
/// The variants are declared in their stable index order: [`Biome::index`] is
/// the declaration position, and the vegetation encoding stores that index, so
/// reordering the variants would change the wire format. Append new biomes at
/// the end and never renumber an existing one.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Biome {
    /// Permanent ice: below [`ICE_TEMPERATURE_MDEG_C`].
    IceSheet,
    /// Bare rock on a high, steep slope, independent of temperature.
    AlpineBareRock,
    /// Cold, dry or wet ground above the ice line and below
    /// [`TUNDRA_TEMPERATURE_MDEG_C`] that is not desert.
    Tundra,
    /// Saturated flat ground with at least [`WETLAND_PRECIPITATION_MM`].
    Wetland,
    /// Ground with less than [`DESERT_PRECIPITATION_MM`].
    Desert,
    /// Cold forest with at least [`FOREST_PRECIPITATION_MM`].
    BorealForest,
    /// Grassland, steppe or savanna outside the tropical and boreal bands.
    Grassland,
    /// Temperate closed forest with at least [`FOREST_PRECIPITATION_MM`].
    TemperateForest,
    /// Tropical grass and shrubland below [`FOREST_PRECIPITATION_MM`].
    Savanna,
    /// Tropical closed forest with at least [`FOREST_PRECIPITATION_MM`].
    TropicalRainforest,
}

impl Biome {
    /// Stable index of the biome, `0` for ice through `9` for tropical rain
    /// forest.
    #[must_use]
    pub const fn index(self) -> u8 {
        match self {
            Self::IceSheet => 0,
            Self::AlpineBareRock => 1,
            Self::Tundra => 2,
            Self::Wetland => 3,
            Self::Desert => 4,
            Self::BorealForest => 5,
            Self::Grassland => 6,
            Self::TemperateForest => 7,
            Self::Savanna => 8,
            Self::TropicalRainforest => 9,
        }
    }

    /// Baseline vegetation cover of the biome, as a `0..=65_535` share.
    ///
    /// The values are ordered along the documented climate gradients: warmer
    /// temperature bands never lower the base cover, and wetter precipitation
    /// bands never lower it either. Wetland is the saturated end of both
    /// gradients and therefore carries the full cover.
    #[must_use]
    pub const fn base_cover(self) -> u16 {
        match self {
            Self::IceSheet => 0,
            Self::AlpineBareRock => 500,
            Self::Desert => 1_000,
            Self::Tundra => 8_000,
            Self::Savanna => 26_000,
            Self::Grassland => 30_000,
            Self::BorealForest => 45_000,
            Self::TemperateForest => 55_000,
            Self::TropicalRainforest => 65_000,
            Self::Wetland => 65_535,
        }
    }
}

/// The four integers a biome is classified from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BiomeSample {
    /// Mean air temperature in milli-degrees Celsius.
    pub temperature_mdeg_c: i32,
    /// Precipitation per tick in milli-millimetres.
    pub precipitation_mm: u32,
    /// Altitude above sea level in metres.
    pub altitude_m: i32,
    /// Terrain slope in milli-units, `1_000` being a rise of one cell per cell.
    pub slope_milli: u32,
}

impl BiomeSample {
    /// Creates a classification sample.
    #[must_use]
    pub const fn new(
        temperature_mdeg_c: i32,
        precipitation_mm: u32,
        altitude_m: i32,
        slope_milli: u32,
    ) -> Self {
        Self {
            temperature_mdeg_c,
            precipitation_mm,
            altitude_m,
            slope_milli,
        }
    }
}

/// Classifies one sample with the documented threshold ladder.
///
/// The steps are evaluated in order and the first match wins:
///
/// 1. `temperature_mdeg_c < ICE_TEMPERATURE_MDEG_C` is [`Biome::IceSheet`].
/// 2. `altitude_m >= ALPINE_ALTITUDE_M` and
///    `slope_milli >= ALPINE_SLOPE_MILLI` is [`Biome::AlpineBareRock`].
/// 3. `temperature_mdeg_c < TUNDRA_TEMPERATURE_MDEG_C` is
///    [`Biome::Desert`] below [`DESERT_PRECIPITATION_MM`] and
///    [`Biome::Tundra`] otherwise, so a cold arid cell is a cold desert rather
///    than a tundra.
/// 4. `precipitation_mm >= WETLAND_PRECIPITATION_MM` and
///    `slope_milli < WETLAND_MAX_SLOPE_MILLI` is [`Biome::Wetland`].
/// 5. `precipitation_mm < DESERT_PRECIPITATION_MM` is [`Biome::Desert`].
/// 6. `temperature_mdeg_c < BOREAL_TEMPERATURE_MDEG_C` is
///    [`Biome::BorealForest`] with at least [`FOREST_PRECIPITATION_MM`] and
///    [`Biome::Grassland`] below it.
/// 7. `temperature_mdeg_c >= TROPICAL_TEMPERATURE_MDEG_C` is
///    [`Biome::TropicalRainforest`] with at least [`FOREST_PRECIPITATION_MM`]
///    and [`Biome::Savanna`] below it.
/// 8. Everything else is [`Biome::TemperateForest`] with at least
///    [`FOREST_PRECIPITATION_MM`] and [`Biome::Grassland`] below it.
///
/// The ice and alpine tests come first because glaciation and exposed rock
/// dominate any temperature or precipitation band; wetland comes before the
/// dry and forest tests because standing water is decided by the water balance,
/// not by the surrounding vegetation belt.
#[must_use]
pub const fn classify(sample: BiomeSample) -> Biome {
    if sample.temperature_mdeg_c < ICE_TEMPERATURE_MDEG_C {
        return Biome::IceSheet;
    }
    if sample.altitude_m >= ALPINE_ALTITUDE_M && sample.slope_milli >= ALPINE_SLOPE_MILLI {
        return Biome::AlpineBareRock;
    }
    if sample.temperature_mdeg_c < TUNDRA_TEMPERATURE_MDEG_C {
        return if sample.precipitation_mm < DESERT_PRECIPITATION_MM {
            Biome::Desert
        } else {
            Biome::Tundra
        };
    }
    if sample.precipitation_mm >= WETLAND_PRECIPITATION_MM
        && sample.slope_milli < WETLAND_MAX_SLOPE_MILLI
    {
        return Biome::Wetland;
    }
    if sample.precipitation_mm < DESERT_PRECIPITATION_MM {
        return Biome::Desert;
    }
    if sample.temperature_mdeg_c < BOREAL_TEMPERATURE_MDEG_C {
        return if sample.precipitation_mm >= FOREST_PRECIPITATION_MM {
            Biome::BorealForest
        } else {
            Biome::Grassland
        };
    }
    if sample.temperature_mdeg_c >= TROPICAL_TEMPERATURE_MDEG_C {
        return if sample.precipitation_mm >= FOREST_PRECIPITATION_MM {
            Biome::TropicalRainforest
        } else {
            Biome::Savanna
        };
    }
    if sample.precipitation_mm >= FOREST_PRECIPITATION_MM {
        Biome::TemperateForest
    } else {
        Biome::Grassland
    }
}
