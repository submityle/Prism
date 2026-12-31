//! Spectral colour for the CPU material layer: the CIE 1931 2 degree standard
//! observer, `XYZ` to linear `sRGB`, spectral integration of thin-film
//! responses, and `Hero-wavelength` sampling for Monte Carlo transport.
//!
//! # Why this module exists
//!
//! [`crate::thin_film`] evaluates the Airy response at exactly three fixed
//! wavelengths ([`crate::thin_film::FILM_CHANNEL_WAVELENGTHS_NM`] = 650 / 550 /
//! 450 nm) and writes them straight into the red / green / blue channels. That
//! is the realtime shortcut: it is cheap, it is bit-stable, and it is what the
//! production shading path consumes today. It is also wrong whenever the film
//! response varies fast across one channel's band, because a thick or
//! high-index film can move a whole Airy fringe *between* two of those sample
//! points and the three-channel path will never see it. This module adds the
//! honest version next to it: evaluate the response at every 5 nm step, weight
//! it with the CIE colour matching functions, and integrate.
//!
//! Both modes live behind the same public surface so a caller (or a test) can
//! put them side by side; see [`film_reflectance_linear_srgb`] and
//! [`three_channel_reflectance_linear_srgb`].
//!
//! # Conventions
//!
//! - **Wavelengths** are nanometres (`nm`) everywhere, never metres.
//! - **Observer**: the CIE 1931 2 degree standard observer, sampled every 5 nm
//!   from 360 nm to 830 nm inclusive — 95 entries, [`CIE_SAMPLE_COUNT`]. The
//!   table [`CIE_1931_2DEG_CMF`] is the classic 5 nm tabulation (see its own
//!   docs for the published checkpoints the tests pin).
//! - **Integration**: the trapezoid rule on that 5 nm grid. Interior samples
//!   carry a weight of 5 nm, the two endpoints 2.5 nm. There is no energy
//!   outside the tabulated band: the table defines the integration support, and
//!   [`cie_xyz_at`] returns zero outside it rather than clamping.
//! - **White point**: the *reference white of this mode* is the equal-energy
//!   illuminant E, i.e. a spectrum that is 1.0 at every wavelength, also called
//!   a perfect diffuse white. Its luminance is normalised to `Y = 1`
//!   (tristimulus integrals divided by `integral(y_bar)`, which is ~106.86 nm
//!   for this table), and [`spectrum_to_linear_srgb`] additionally divides by
//!   that white's linear `sRGB` value so a perfect diffuse white is exactly
//!   `[1, 1, 1]`. The conversion matrix itself is the standard linear `sRGB`
//!   (Rec. 709 primaries) matrix, which is referenced to **D65**; the equal
//!   energy white therefore lands at approximately `[1.2048, 0.9484, 0.9087]`
//!   before that per-channel calibration. The consequence, documented on
//!   [`spectrum_to_linear_srgb`], is that a flat unit spectrum reads exactly
//!   neutral here, exactly as a film with unit reflectance reads exactly
//!   `[1, 1, 1]` in the three-channel path. That is what makes the two modes
//!   comparable; a D65-referenced, physically-illuminated reading would instead
//!   tint a unit spectrum slightly warm.
//! - **Units of the results**: [`spectrum_to_xyz`] returns `XYZ` with `Y = 1`
//!   for the reference white; the `sRGB` functions return linear (not
//!   gamma-encoded) light where 1.0 is the reference white's radiance. Nothing
//!   in this module applies the sRGB transfer function.
//!
//! # What is and is not here
//!
//! The estimator side ([`hero_wavelength`], [`hero_weight`]) is built for
//! Monte Carlo transport: it samples wavelengths from the `y_bar` distribution
//! and returns an unbiased weight, so `N` hero samples reproduce the
//! deterministic integral of [`spectrum_to_xyz`] in expectation. It is *not* a
//! spectral upsampling scheme (no Jakob-Hanika coefficient fit, no RGB to
//! spectrum inverse), and there is no `GPU` twin of this module: the film
//! response in the shading path is still the three-channel one.

use crate::optical::ThinFilm;
use crate::thin_film::{film_reflectance, film_response_at};

/// Shortest wavelength covered by [`CIE_1931_2DEG_CMF`], in nanometres.
pub const CIE_MIN_WAVELENGTH_NM: f32 = 360.0;

/// Longest wavelength covered by [`CIE_1931_2DEG_CMF`], in nanometres.
pub const CIE_MAX_WAVELENGTH_NM: f32 = 830.0;

/// Spacing between two [`CIE_1931_2DEG_CMF`] samples, in nanometres.
pub const CIE_WAVELENGTH_STEP_NM: f32 = 5.0;

/// Number of entries in [`CIE_1931_2DEG_CMF`]: 95 samples at 5 nm.
pub const CIE_SAMPLE_COUNT: usize = 95;

/// One row of the CIE 1931 2 degree colour matching table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CieSample {
    /// The sample wavelength, in nanometres.
    pub wavelength_nm: f32,
    /// The `x_bar` colour matching function (the red-ish `X` response).
    pub x_bar: f32,
    /// The `y_bar` colour matching function, identical to the photopic
    /// luminous efficiency function `V(lambda)`.
    pub y_bar: f32,
    /// The `z_bar` colour matching function (the blue `Z` response).
    pub z_bar: f32,
}

/// Builds one [`CieSample`] row.
const fn cmf(wavelength_nm: f32, x_bar: f32, y_bar: f32, z_bar: f32) -> CieSample {
    CieSample {
        wavelength_nm,
        x_bar,
        y_bar,
        z_bar,
    }
}

/// The CIE 1931 2 degree standard observer, 360-830 nm at 5 nm steps.
///
/// The values are the canonical 5 nm tabulation of the CIE 1931 colour
/// matching functions (the table reproduced in Wyszecki & Stiles,
/// *Color Science*, and published by the CIE as the 2 degree observer data;
/// the same numbers ship in essentially every colour library). Rows are
/// ordered by increasing wavelength and every value is non-negative.
///
/// Published checkpoints the tests pin: 380 nm = `(0.001368, 0.000039,
/// 0.006450)`, 550 nm = `(0.433450, 0.994950, 0.008750)`, 700 nm =
/// `(0.011359, 0.004102, 0.0)`. Derived invariants the tests also pin: the
/// `y_bar` maximum is exactly 1.0 at 555 nm, `z_bar` peaks at 445 nm, and the
/// three trapezoid integrals are equal to within a fraction of a percent (the
/// equal-energy white condition).
pub const CIE_1931_2DEG_CMF: [CieSample; CIE_SAMPLE_COUNT] = [
    cmf(360.0, 0.000_129_9, 0.000_003_917, 0.000_606_1),
    cmf(365.0, 0.000_232_1, 0.000_006_965, 0.001_086_0),
    cmf(370.0, 0.000_414_9, 0.000_012_390, 0.001_946_0),
    cmf(375.0, 0.000_741_6, 0.000_022_020, 0.003_486_0),
    cmf(380.0, 0.001_368_0, 0.000_039_000, 0.006_450_0),
    cmf(385.0, 0.002_236_0, 0.000_064_000, 0.010_550_0),
    cmf(390.0, 0.004_243_0, 0.000_120_000, 0.020_050_0),
    cmf(395.0, 0.007_650_0, 0.000_217_000, 0.036_210_0),
    cmf(400.0, 0.014_310_0, 0.000_396_000, 0.067_850_0),
    cmf(405.0, 0.023_190_0, 0.000_640_000, 0.110_200_0),
    cmf(410.0, 0.043_510_0, 0.001_210_000, 0.207_400_0),
    cmf(415.0, 0.077_630_0, 0.002_180_000, 0.371_300_0),
    cmf(420.0, 0.134_380_0, 0.004_000_000, 0.645_600_0),
    cmf(425.0, 0.214_770_0, 0.007_300_000, 1.039_050_0),
    cmf(430.0, 0.283_900_0, 0.011_600_000, 1.385_600_0),
    cmf(435.0, 0.328_500_0, 0.016_840_000, 1.622_960_0),
    cmf(440.0, 0.348_280_0, 0.023_000_000, 1.747_060_0),
    cmf(445.0, 0.348_060_0, 0.029_800_000, 1.782_600_0),
    cmf(450.0, 0.336_200_0, 0.038_000_000, 1.772_110_0),
    cmf(455.0, 0.318_700_0, 0.048_000_000, 1.744_100_0),
    cmf(460.0, 0.290_800_0, 0.060_000_000, 1.669_200_0),
    cmf(465.0, 0.251_100_0, 0.073_900_000, 1.528_100_0),
    cmf(470.0, 0.195_360_0, 0.090_980_000, 1.287_640_0),
    cmf(475.0, 0.142_100_0, 0.112_600_000, 1.041_900_0),
    cmf(480.0, 0.095_640_0, 0.139_020_000, 0.812_950_0),
    cmf(485.0, 0.057_950_0, 0.169_300_000, 0.616_200_0),
    cmf(490.0, 0.032_010_0, 0.208_020_000, 0.465_180_0),
    cmf(495.0, 0.014_700_0, 0.258_600_000, 0.353_300_0),
    cmf(500.0, 0.004_900_0, 0.323_000_000, 0.272_000_0),
    cmf(505.0, 0.002_400_0, 0.407_300_000, 0.212_300_0),
    cmf(510.0, 0.009_300_0, 0.503_000_000, 0.158_200_0),
    cmf(515.0, 0.029_100_0, 0.608_200_000, 0.111_700_0),
    cmf(520.0, 0.063_270_0, 0.710_000_000, 0.078_250_0),
    cmf(525.0, 0.109_600_0, 0.793_200_000, 0.057_250_0),
    cmf(530.0, 0.165_500_0, 0.862_000_000, 0.042_160_0),
    cmf(535.0, 0.225_750_0, 0.914_850_000, 0.029_840_0),
    cmf(540.0, 0.290_400_0, 0.954_000_000, 0.020_300_0),
    cmf(545.0, 0.359_700_0, 0.980_300_000, 0.013_400_0),
    cmf(550.0, 0.433_450_0, 0.994_950_000, 0.008_750_0),
    cmf(555.0, 0.512_050_0, 1.000_000_000, 0.005_750_0),
    cmf(560.0, 0.594_500_0, 0.995_000_000, 0.003_900_0),
    cmf(565.0, 0.678_400_0, 0.978_600_000, 0.002_750_0),
    cmf(570.0, 0.762_100_0, 0.952_000_000, 0.002_100_0),
    cmf(575.0, 0.842_500_0, 0.915_400_000, 0.001_800_0),
    cmf(580.0, 0.916_300_0, 0.870_000_000, 0.001_650_0),
    cmf(585.0, 0.978_600_0, 0.816_300_000, 0.001_400_0),
    cmf(590.0, 1.026_300_0, 0.757_000_000, 0.001_100_0),
    cmf(595.0, 1.056_700_0, 0.694_900_000, 0.001_000_0),
    cmf(600.0, 1.062_200_0, 0.631_000_000, 0.000_800_0),
    cmf(605.0, 1.045_600_0, 0.566_800_000, 0.000_600_0),
    cmf(610.0, 1.002_600_0, 0.503_000_000, 0.000_340_0),
    cmf(615.0, 0.938_400_0, 0.441_200_000, 0.000_240_0),
    cmf(620.0, 0.854_450_0, 0.381_000_000, 0.000_190_0),
    cmf(625.0, 0.751_400_0, 0.321_000_000, 0.000_100_0),
    cmf(630.0, 0.642_400_0, 0.265_000_000, 0.000_050_0),
    cmf(635.0, 0.541_900_0, 0.217_000_000, 0.000_030_0),
    cmf(640.0, 0.447_900_0, 0.175_000_000, 0.000_020_0),
    cmf(645.0, 0.360_800_0, 0.138_200_000, 0.000_010_0),
    cmf(650.0, 0.283_500_0, 0.107_000_000, 0.0),
    cmf(655.0, 0.218_700_0, 0.081_600_000, 0.0),
    cmf(660.0, 0.164_900_0, 0.061_000_000, 0.0),
    cmf(665.0, 0.121_200_0, 0.044_580_000, 0.0),
    cmf(670.0, 0.087_400_0, 0.032_000_000, 0.0),
    cmf(675.0, 0.063_600_0, 0.023_200_000, 0.0),
    cmf(680.0, 0.046_770_0, 0.017_000_000, 0.0),
    cmf(685.0, 0.032_900_0, 0.011_920_000, 0.0),
    cmf(690.0, 0.022_700_0, 0.008_210_000, 0.0),
    cmf(695.0, 0.015_840_0, 0.005_723_000, 0.0),
    cmf(700.0, 0.011_359_0, 0.004_102_000, 0.0),
    cmf(705.0, 0.008_111_0, 0.002_929_000, 0.0),
    cmf(710.0, 0.005_790_0, 0.002_091_000, 0.0),
    cmf(715.0, 0.004_109_0, 0.001_484_000, 0.0),
    cmf(720.0, 0.002_899_0, 0.001_047_000, 0.0),
    cmf(725.0, 0.002_049_0, 0.000_740_000, 0.0),
    cmf(730.0, 0.001_440_0, 0.000_520_000, 0.0),
    cmf(735.0, 0.001_000_0, 0.000_361_000, 0.0),
    cmf(740.0, 0.000_690_0, 0.000_249_000, 0.0),
    cmf(745.0, 0.000_476_0, 0.000_172_000, 0.0),
    cmf(750.0, 0.000_332_0, 0.000_120_000, 0.0),
    cmf(755.0, 0.000_235_0, 0.000_085_000, 0.0),
    cmf(760.0, 0.000_166_0, 0.000_060_000, 0.0),
    cmf(765.0, 0.000_117_0, 0.000_042_000, 0.0),
    cmf(770.0, 0.000_083_0, 0.000_030_000, 0.0),
    cmf(775.0, 0.000_059_0, 0.000_021_000, 0.0),
    cmf(780.0, 0.000_042_0, 0.000_015_000, 0.0),
    cmf(785.0, 0.000_030_0, 0.000_011_000, 0.0),
    cmf(790.0, 0.000_021_0, 0.000_007_000, 0.0),
    cmf(795.0, 0.000_015_0, 0.000_005_000, 0.0),
    cmf(800.0, 0.000_010_0, 0.000_004_000, 0.0),
    cmf(805.0, 0.000_007_0, 0.000_003_000, 0.0),
    cmf(810.0, 0.000_005_0, 0.000_002_000, 0.0),
    cmf(815.0, 0.000_004_0, 0.000_001_000, 0.0),
    cmf(820.0, 0.000_003_0, 0.000_001_000, 0.0),
    cmf(825.0, 0.000_002_0, 0.000_001_000, 0.0),
    cmf(830.0, 0.000_001_0, 0.0, 0.0),
];

/// Linear `sRGB` (Rec. 709 primaries) to CIE `XYZ`, the standard **D65**
/// referenced matrix (rows are the `X`, `Y`, `Z` outputs).
///
/// The coefficients match `prism_render_architecture::particle::cie_xyz` so the
/// material layer and the particle colour pipeline cannot disagree about the
/// sRGB primaries.
pub const LINEAR_SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.412_390_8, 0.357_584_33, 0.180_480_8],
    [0.212_639_00, 0.715_168_65, 0.072_192_32],
    [0.019_330_818, 0.119_194_78, 0.950_532_15],
];

/// CIE `XYZ` to linear `sRGB` (Rec. 709 primaries), the inverse of
/// [`LINEAR_SRGB_TO_XYZ`] for the **D65** reference white.
pub const XYZ_TO_LINEAR_SRGB: [[f32; 3]; 3] = [
    [3.240_970_0, -1.537_383_2, -0.498_610_76],
    [-0.969_243_65, 1.875_967_5, 0.041_555_06],
    [0.055_630_080, -0.203_976_96, 1.056_971_5],
];

/// Trapezoid weight of table row `index`, in nanometres.
///
/// Interior rows carry the full 5 nm spacing; the two endpoints carry half of
/// it, which is exactly the composite trapezoid rule on the uniform grid.
const fn trapezoid_weight(index: usize) -> f64 {
    if index == 0 || index + 1 == CIE_SAMPLE_COUNT {
        0.5 * CIE_WAVELENGTH_STEP_NM as f64
    } else {
        CIE_WAVELENGTH_STEP_NM as f64
    }
}

/// Trapezoid integrals of the three colour matching functions, in nanometres.
///
/// These are the normalisation constants of the mode:
/// `Y = 1` for the reference white means dividing by `TRISTIMULUS_INTEGRALS[1]`
/// (the `y_bar` integral, `106.857` for this table). The three entries are equal
/// to within a fraction of a percent, which is the equal-energy white
/// condition the tests pin.
const CIE_TRISTIMULUS_INTEGRALS_F64: [f64; 3] = {
    let mut sum = [0.0f64; 3];
    let mut index = 0;
    while index < CIE_SAMPLE_COUNT {
        let weight = trapezoid_weight(index);
        let sample = CIE_1931_2DEG_CMF[index];
        sum[0] += sample.x_bar as f64 * weight;
        sum[1] += sample.y_bar as f64 * weight;
        sum[2] += sample.z_bar as f64 * weight;
        index += 1;
    }
    sum
};

/// Trapezoid integrals of [`CIE_1931_2DEG_CMF`], in nanometres.
///
/// Exposed because they are the mode's normalisation constants: a caller that
/// wants raw tristimulus values (rather than the `Y = 1` normalised ones) needs
/// them, and a test that validates a replacement table needs them. Entry `1` is
/// the `y_bar` integral used as the luminance normaliser.
pub const TRISTIMULUS_INTEGRALS: [f32; 3] = [
    CIE_TRISTIMULUS_INTEGRALS_F64[0] as f32,
    CIE_TRISTIMULUS_INTEGRALS_F64[1] as f32,
    CIE_TRISTIMULUS_INTEGRALS_F64[2] as f32,
];

/// `XYZ` of the reference white of this mode: the equal-energy (perfect
/// diffuse) white, normalised to `Y = 1`.
///
/// With `int(x_bar) = int(y_bar) = int(z_bar)` this is `[1.0, 1.0, 1.0]` up to
/// the sub-percent imbalance of the published table; the exact values are kept
/// rather than snapped so the white stays consistent with
/// [`spectrum_to_xyz`].
pub const PERFECT_DIFFUSE_WHITE_XYZ: [f32; 3] = [
    (CIE_TRISTIMULUS_INTEGRALS_F64[0] / CIE_TRISTIMULUS_INTEGRALS_F64[1]) as f32,
    1.0,
    (CIE_TRISTIMULUS_INTEGRALS_F64[2] / CIE_TRISTIMULUS_INTEGRALS_F64[1]) as f32,
];

/// Linear `sRGB` value of the reference white, i.e. the per-channel divisor
/// that makes a perfect diffuse white exactly `[1, 1, 1]`.
///
/// `[1.2048, 0.9484, 0.9087]` for this table: that is
/// [`XYZ_TO_LINEAR_SRGB`] applied to [`PERFECT_DIFFUSE_WHITE_XYZ`], and the
/// non-unit value is simply the statement that the equal-energy white is not
/// D65. See [`spectrum_to_linear_srgb`].
pub const PERFECT_DIFFUSE_WHITE_LINEAR_SRGB: [f32; 3] =
    mat3_mul_vec_f32(&XYZ_TO_LINEAR_SRGB, PERFECT_DIFFUSE_WHITE_XYZ);

/// Multiplies a 3x3 matrix by a length-3 column vector, in `f32`.
const fn mat3_mul_vec_f32(matrix: &[[f32; 3]; 3], vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}

/// Returns the CIE 1931 2 degree colour matching values at `wavelength_nm`.
///
/// The result is `[x_bar, y_bar, z_bar]`, unitless. Inside
/// `[`[`CIE_MIN_WAVELENGTH_NM`]`, `[`CIE_MAX_WAVELENGTH_NM`]]` the table is
/// interpolated linearly between the two neighbouring 5 nm samples, and the two
/// endpoints are returned exactly. **Outside that range the result is
/// `[0, 0, 0]`** — the table defines the support of the integral, so nothing
/// outside it contributes energy; the lookup does not clamp to the endpoint
/// values, which would fabricate a constant tail. A non-finite
/// `wavelength_nm` also returns `[0, 0, 0]`.
pub fn cie_xyz_at(wavelength_nm: f32) -> [f32; 3] {
    if !wavelength_nm.is_finite()
        || wavelength_nm < CIE_MIN_WAVELENGTH_NM
        || wavelength_nm > CIE_MAX_WAVELENGTH_NM
    {
        return [0.0; 3];
    }
    // Offset in table steps; `<= 93` because the last step starts at 825 nm.
    let position = (wavelength_nm - CIE_MIN_WAVELENGTH_NM) / CIE_WAVELENGTH_STEP_NM;
    let index = position as usize;
    let index = index.min(CIE_SAMPLE_COUNT - 2);
    let fraction = position - index as f32;
    let low = CIE_1931_2DEG_CMF[index];
    let high = CIE_1931_2DEG_CMF[index + 1];
    [
        low.x_bar + (high.x_bar - low.x_bar) * fraction,
        low.y_bar + (high.y_bar - low.y_bar) * fraction,
        low.z_bar + (high.z_bar - low.z_bar) * fraction,
    ]
}

/// Converts CIE `XYZ` to linear `sRGB` with the D65 primaries matrix.
///
/// `XYZ` is expected normalised so that the reference white has `Y = 1`; the
/// forward matrix sends `XYZ` of the D65 white (`[0.95046, 1.0, 1.08906]`) to
/// `[1, 1, 1]`. The result is linear light with no transfer function applied and
/// is **not clamped**, so out-of-gamut colours keep their negative lobes, which
/// keeps the transform invertible and preserves energy.
pub fn xyz_to_linear_srgb(xyz: [f32; 3]) -> [f32; 3] {
    mat3_mul_vec_f32(&XYZ_TO_LINEAR_SRGB, xyz)
}

/// Converts linear `sRGB` to CIE `XYZ` with the D65 primaries matrix.
///
/// The inverse of [`xyz_to_linear_srgb`]; linear light in, `XYZ` out, with the
/// reference white at `Y = 1`.
pub fn linear_srgb_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    mat3_mul_vec_f32(&LINEAR_SRGB_TO_XYZ, rgb)
}

/// Integrates a spectral radiance function to `XYZ` normalised to `Y = 1`.
///
/// `spectrum` maps a wavelength in nanometres to radiance in arbitrary but
/// consistent units. The integral is the composite trapezoid rule over
/// [`CIE_1931_2DEG_CMF`] (5 nm step, half weight at the two endpoints), divided
/// by [`TRISTIMULUS_INTEGRALS`]`[1]` so that a spectrum that is 1.0 everywhere —
/// the reference white — returns `Y = 1`.
///
/// Contributions outside 360-830 nm are ignored by construction (there are no
/// samples there). A non-finite sample is treated as zero so one bad sample
/// cannot poison the whole integral; negative samples are integrated as given,
/// because a legitimate out-of-gamut or difference spectrum can be negative.
pub fn spectrum_to_xyz(spectrum: impl Fn(f32) -> f32) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    for (index, sample) in CIE_1931_2DEG_CMF.iter().enumerate() {
        let value = spectrum(sample.wavelength_nm);
        if !value.is_finite() {
            continue;
        }
        let weighted = value as f64 * trapezoid_weight(index);
        sum[0] += sample.x_bar as f64 * weighted;
        sum[1] += sample.y_bar as f64 * weighted;
        sum[2] += sample.z_bar as f64 * weighted;
    }
    let inverse_y = 1.0 / CIE_TRISTIMULUS_INTEGRALS_F64[1];
    [
        (sum[0] * inverse_y) as f32,
        (sum[1] * inverse_y) as f32,
        (sum[2] * inverse_y) as f32,
    ]
}

/// Integrates a spectral radiance function to linear `sRGB`.
///
/// [`spectrum_to_xyz`], then [`xyz_to_linear_srgb`], then divided channel-wise
/// by [`PERFECT_DIFFUSE_WHITE_LINEAR_SRGB`] so that **a spectrum that is 1.0 at
/// every wavelength returns exactly `[1, 1, 1]`** and a spectrum that is 0.0
/// everywhere returns `[0, 0, 0]`.
///
/// The white point of the returned value is therefore the equal-energy white,
/// not D65: this is a deliberate per-channel calibration in linear `sRGB` (a
/// diagonal scaling, not a chromatic adaptation in `XYZ`), chosen so that
/// "unit reflectance at every wavelength" reads as neutral white and so that
/// this mode is numerically comparable with the three-channel path, which also
/// reports a unit reflectance as `[1, 1, 1]`. The D65 matrix still decides the
/// *shape* of the gamut and which spectra look saturated.
pub fn spectrum_to_linear_srgb(spectrum: impl Fn(f32) -> f32) -> [f32; 3] {
    let rgb = xyz_to_linear_srgb(spectrum_to_xyz(spectrum));
    [
        rgb[0] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[0],
        rgb[1] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[1],
        rgb[2] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[2],
    ]
}

/// Returns the spectral reflectance of a thin film as linear `sRGB`.
///
/// The film is the same lossless single layer [`crate::thin_film`] models;
/// `eta_a` / `eta_b` are the refractive indices of the incident and transmitted
/// media, `film` its index and thickness, and `cosine` the cosine of the
/// incident angle (`1.0` at normal incidence). See
/// [`crate::thin_film::film_response_at`] for the degenerate-case conventions.
///
/// The response is evaluated at every 5 nm sample of
/// [`CIE_1931_2DEG_CMF`] and integrated by [`spectrum_to_linear_srgb`], so a
/// film with unit reflectance at every wavelength returns `[1, 1, 1]` and one
/// with zero reflectance returns `[0, 0, 0]`. Cost is 95 Airy evaluations per
/// call — an order of magnitude more than
/// [`three_channel_reflectance_linear_srgb`], which is why the realtime path
/// does not use it.
pub fn film_reflectance_linear_srgb(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
) -> [f32; 3] {
    spectrum_to_linear_srgb(|wavelength_nm| {
        film_response_at(eta_a, eta_b, film, cosine, wavelength_nm).0
    })
}

/// Returns the spectral transmittance of a thin film as linear `sRGB`.
///
/// The transmittance counterpart of [`film_reflectance_linear_srgb`]; because
/// the film is lossless the per-wavelength reflectance and transmittance sum to
/// one, so the two results sum to one channel-wise up to `f32` rounding (which
/// is what makes "reflectance plus transmittance never exceeds white" a testable
/// statement).
pub fn film_transmittance_linear_srgb(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
) -> [f32; 3] {
    spectrum_to_linear_srgb(|wavelength_nm| {
        film_response_at(eta_a, eta_b, film, cosine, wavelength_nm).1
    })
}

/// Returns the film reflectance exactly as the three-channel realtime path
/// reports it.
///
/// This is [`film_reflectance`], the current production behaviour: the Airy
/// response at [`crate::thin_film::FILM_CHANNEL_WAVELENGTHS_NM`] (650 / 550 /
/// 450 nm) written straight into red / green / blue with no colour space
/// conversion. The numbers are bit-identical to
/// [`crate::thin_film::film_reflectance`] — this wrapper exists so both modes
/// can be compared in one place without the caller having to know which module
/// owns which.
pub fn three_channel_reflectance_linear_srgb(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
) -> [f32; 3] {
    film_reflectance(eta_a, eta_b, film, cosine)
}

/// Number of wavelengths in one `Hero-wavelength` sample set.
///
/// Four is the count the roadmap picks for dispersive materials (hero plus the
/// three round-robin wavelengths): enough to resolve a narrow spectral feature
/// without paying for a full spectral render.
pub const HERO_WAVELENGTH_SAMPLES: u32 = 4;

/// Cumulative `y_bar` distribution over [`CIE_1931_2DEG_CMF`], normalised to 1.
///
/// Entry `i` is the trapezoid mass of the samples `0..i`, so
/// `CUMULATIVE_Y_BAR[0] == 0` and `CUMULATIVE_Y_BAR[94] == 1`. This is the CDF
/// [`hero_wavelength`] inverts; it is built at compile time from the table, so
/// replacing the table automatically replaces the sampler.
const CUMULATIVE_Y_BAR: [f64; CIE_SAMPLE_COUNT] = {
    let mut cumulative = [0.0f64; CIE_SAMPLE_COUNT];
    let mut total = 0.0f64;
    let mut index = 0;
    while index + 1 < CIE_SAMPLE_COUNT {
        let low = CIE_1931_2DEG_CMF[index].y_bar as f64;
        let high = CIE_1931_2DEG_CMF[index + 1].y_bar as f64;
        total += 0.5 * (low + high) * CIE_WAVELENGTH_STEP_NM as f64;
        cumulative[index + 1] = total;
        index += 1;
    }
    let mut entry = 0;
    while entry < CIE_SAMPLE_COUNT {
        cumulative[entry] /= total;
        entry += 1;
    }
    cumulative
};

/// Deterministic 32-bit finaliser (the `lowbias32` integer hash).
const fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Jitter of one stratum, in `[0, 1)`, derived from the stratum index and seed.
///
/// The top 24 bits of the hash are used directly, which is exactly the `f32`
/// mantissa width, so the result is uniform over `[0, 1)` with no rounding bias
/// and fully reproducible from `(stratum, seed)`.
fn stratum_jitter(stratum: u32, seed: u32) -> f32 {
    let hashed = hash_u32(stratum ^ seed.wrapping_mul(0x9e37_79b9));
    ((hashed >> 8) as f32) / 16_777_216.0
}

/// Inverts [`CUMULATIVE_Y_BAR`] at the unit-interval value `u`.
///
/// Because the tabulated `y_bar` is piecewise linear, the density inside one
/// 5 nm segment is linear too and the segment's CDF is a quadratic in the
/// in-segment parameter. Solving that quadratic (rather than interpolating the
/// cumulative sums linearly) makes the sampler exactly the distribution the
/// trapezoid normalization implies, which is what keeps [`hero_weight`]
/// unbiased rather than merely approximately so.
fn wavelength_from_cdf(u: f64) -> f32 {
    if !(u > 0.0) {
        return CIE_MIN_WAVELENGTH_NM;
    }
    if u >= 1.0 {
        return CIE_MAX_WAVELENGTH_NM;
    }
    // Invariant: `CUMULATIVE_Y_BAR[low] <= u < CUMULATIVE_Y_BAR[high]`.
    let mut low = 0usize;
    let mut high = CIE_SAMPLE_COUNT - 1;
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        if CUMULATIVE_Y_BAR[middle] <= u {
            low = middle;
        } else {
            high = middle;
        }
    }
    let y_low = CIE_1931_2DEG_CMF[low].y_bar as f64;
    let y_high = CIE_1931_2DEG_CMF[high].y_bar as f64;
    let mass = CUMULATIVE_Y_BAR[high] - CUMULATIVE_Y_BAR[low];
    if !(mass > 0.0) {
        return CIE_MIN_WAVELENGTH_NM + CIE_WAVELENGTH_STEP_NM * low as f32;
    }
    let fraction = ((u - CUMULATIVE_Y_BAR[low]) / mass).clamp(0.0, 1.0);
    let slope = y_high - y_low;
    let offset = if slope.abs() <= f64::EPSILON {
        // Constant density: the CDF is linear in the segment parameter.
        fraction
    } else {
        let discriminant = y_low * y_low + slope * (y_low + y_high) * fraction;
        ((-y_low + discriminant.max(0.0).sqrt()) / slope).clamp(0.0, 1.0)
    };
    let wavelength = CIE_MIN_WAVELENGTH_NM + CIE_WAVELENGTH_STEP_NM * (low as f32 + offset as f32);
    wavelength.clamp(CIE_MIN_WAVELENGTH_NM, CIE_MAX_WAVELENGTH_NM)
}

/// Draws one `Hero-wavelength` sample, in nanometres.
///
/// `sample_index` selects a stratum of `sample_count`; the unit interval is cut
/// into `sample_count` equal strata and the wavelength is drawn uniformly
/// inside the stratum (`u = (index + jitter) / count`) and then mapped through
/// the inverse `y_bar` CDF. Stratifying on the luminance distribution is the
/// point of `Hero` sampling: every one of the `N` wavelengths that ride along
/// with a path carries a fraction `1/N` of the photopic energy, so the noise
/// that remains is chromatic rather than luminance noise.
///
/// The jitter is a deterministic hash of `(sample_index, seed)`, so the sequence
/// is reproducible bit for bit from those two words, different seeds give
/// independent jitter, and the set `{hero_wavelength(i, N, seed) | i < N}` is
/// strictly increasing in `i` (one wavelength per stratum, no clustering).
/// `sample_count == 0` is treated as one stratum, and `sample_index` is reduced
/// modulo `sample_count`.
pub fn hero_wavelength(sample_index: u32, sample_count: u32, seed: u32) -> f32 {
    let count = sample_count.max(1);
    let stratum = sample_index % count;
    let u = (stratum as f64 + stratum_jitter(stratum, seed) as f64) / count as f64;
    wavelength_from_cdf(u)
}

/// Unbiased `XYZ` weight of a wavelength drawn by [`hero_wavelength`].
///
/// The sampler draws from `pdf(lambda) = y_bar(lambda) / int(y_bar)`, so the
/// estimator weight for a unit-radiance spectrum is
/// `(x_bar, y_bar, z_bar) / pdf(lambda) / int(y_bar)`, which reduces to
/// `(x_bar / y_bar, 1, z_bar / y_bar)` — finite over the whole table because
/// `y_bar` is strictly positive there. Averaging this weight over `N`
/// stratified samples estimates [`PERFECT_DIFFUSE_WHITE_XYZ`] (i.e. `[1, 1, 1]`
/// up to the table's sub-percent imbalance), and substituting any spectrum
/// `phi` into that average estimates [`spectrum_to_xyz`]`(phi)` — the estimator
/// is exactly unbiased, not just consistent, because the weight uses the same
/// piecewise-linear measure the CDF inverts.
///
/// A wavelength outside the table (or a non-finite one) has no defined
/// importance and returns `[0, 0, 0]`.
pub fn hero_weight(wavelength_nm: f32) -> [f32; 3] {
    let xyz = cie_xyz_at(wavelength_nm);
    if !(xyz[1] > 0.0) {
        return [0.0; 3];
    }
    // `(x_bar, y_bar, z_bar) / pdf / int(y_bar)` with `pdf = y_bar / int(y_bar)`
    // collapses to `(x_bar / y_bar, 1, z_bar / y_bar)`; dividing by `y_bar`
    // once is both cheaper and better conditioned than dividing by `pdf` and
    // then by the integral.
    let inverse_y = 1.0 / xyz[1];
    [xyz[0] * inverse_y, 1.0, xyz[2] * inverse_y]
}

/// Monte Carlo estimate of [`spectrum_to_xyz`]`(spectrum)` from hero samples.
///
/// Averages `spectrum(hero_wavelength(i, sample_count, seed)) * hero_weight(..)`
/// over the `sample_count` strata. `sample_count == 0` is treated as one sample.
/// This is the estimator a spectral path tracer accumulates per path; it is
/// unbiased for [`spectrum_to_xyz`] and its variance falls with stratified
/// sampling rather than with the spectrum's own smoothness.
pub fn hero_estimate_xyz(spectrum: impl Fn(f32) -> f32, sample_count: u32, seed: u32) -> [f32; 3] {
    let count = sample_count.max(1);
    let mut sum = [0.0f64; 3];
    for index in 0..count {
        let wavelength_nm = hero_wavelength(index, count, seed);
        let radiance = spectrum(wavelength_nm);
        if !radiance.is_finite() {
            continue;
        }
        let weight = hero_weight(wavelength_nm);
        for (channel, slot) in sum.iter_mut().enumerate() {
            *slot += radiance as f64 * weight[channel] as f64;
        }
    }
    let inverse_count = 1.0 / count as f64;
    [
        (sum[0] * inverse_count) as f32,
        (sum[1] * inverse_count) as f32,
        (sum[2] * inverse_count) as f32,
    ]
}

/// Monte Carlo estimate of [`spectrum_to_linear_srgb`]`(spectrum)` from hero
/// samples.
///
/// [`hero_estimate_xyz`] followed by the same `XYZ` to `sRGB` conversion and
/// reference-white calibration as [`spectrum_to_linear_srgb`], so the two can
/// be compared directly to measure the estimator error.
pub fn hero_estimate_linear_srgb(
    spectrum: impl Fn(f32) -> f32,
    sample_count: u32,
    seed: u32,
) -> [f32; 3] {
    let rgb = xyz_to_linear_srgb(hero_estimate_xyz(spectrum, sample_count, seed));
    [
        rgb[0] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[0],
        rgb[1] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[1],
        rgb[2] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[2],
    ]
}

/// Number of representative wavelengths in the built-in spectral film sampler.
///
/// Four is the smallest count that still samples both sides of one Airy fringe
/// on a coarse film, and it is the largest count whose white-normalised weights
/// stay well conditioned (see [`SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB`]).
pub const SPECTRAL_FILM_SAMPLE_COUNT: usize = 4;

/// Representative wavelengths of the built-in spectral film sampler, in nm.
///
/// The set is *fitted*, not transcribed: [`spectral_film_basis_fit`] runs a
/// greedy forward selection over the 380–780 nm grid, minimising the worst
/// error of the normalised observer response over a smooth spectral basis, and
/// these four wavelengths are its output. Every weight below is therefore
/// non-negative and sums to one per channel, which makes the estimator a
/// *convex combination* of the sampled responses:
///
/// * a sample pair that is lossless wavelength by wavelength reconstructs to
///   `[1, 1, 1]` exactly, with no clamping;
/// * the reconstructed value of a physical reflectance always lies inside
///   `[0, 1]`, so [`spectral_film_channels`] never needs to bend the physics;
/// * the blue end is reached by *sampling* at 450 nm instead of by extrapolating
///   across the photopic core, which is what the previous signed basis did.
///
/// The set is fixed (no jitter, no seed) so the CPU evaluator and the generated
/// `WGSL` share literally the same numbers.
pub const SPECTRAL_FILM_WAVELENGTHS_NM: [f32; SPECTRAL_FILM_SAMPLE_COUNT] =
    [450.0, 470.0, 545.0, 600.0];

/// Linear-`sRGB` weights of [`SPECTRAL_FILM_WAVELENGTHS_NM`], indexed
/// `[channel][sample]`.
///
/// Generated by [`spectral_film_basis_fit`]: per channel the weights are the
/// simplex-constrained least-squares fit of the normalised observer response
/// over a smooth spectral basis (a flat spectrum plus Gaussian bumps across the
/// visible band), so they are non-negative and sum to exactly one.
///
/// Because they are non-negative, the estimate is a convex combination: a white
/// spectrum — and therefore any film at total internal reflection — reconstructs
/// to `[1, 1, 1]` bit for bit, and every physically valid response stays inside
/// `[0, 1]` without the clamp that the signed basis needed.
///
/// The test `spectral_film_basis_fit_reproduces_the_shipped_constants` reruns the
/// fit and pins these numbers against it.
pub const SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB: [[f32; SPECTRAL_FILM_SAMPLE_COUNT]; 3] = [
    [0.127_825_33, 0.048_829_753, 0.256_355_64, 0.566_989_24],
    [0.055_726_662, 0.086_002_804, 0.455_897_36, 0.402_373_14],
    [0.520_177_7, 0.401_221_84, 0.039_907_735, 0.038_692_664],
];

/// Recomputes the *photopic-quantile* sampler for an arbitrary sample count.
///
/// Samples sit at the mid-quantiles of the `y_bar` CDF and the weights are the
/// white-calibrated `hero_weight` values, so this recipe carries signed weights
/// outside the sampled band. It is kept in the shipped API because it is the
/// documented predecessor of the shipped basis and because the equal-energy
/// partition is still the right choice for Monte-Carlo hero-wavelength sampling
/// ([`hero_wavelength`]).
///
/// It is **not** the generator of [`SPECTRAL_FILM_WAVELENGTHS_NM`] any more —
/// that is [`spectral_film_basis_fit`]. The test
/// `photopic_bake_is_the_documented_recipe` keeps this function honest.
///
/// `N == 0` yields empty arrays.
/// Fits the shipped non-negative film basis: four wavelengths plus a
/// `[channel][sample]` weight matrix on the simplex.
///
/// The procedure is deterministic and documented so the table can be re-derived
/// instead of trusted:
///
/// 1. **Target.** For a test spectrum `s` and channel `c`, the target is
///    `integral(x_bar_c * s) / integral(x_bar_c)` — the normalised observer
///    response, so a flat spectrum maps to `1` in every channel.
/// 2. **Basis.** A flat spectrum plus Gaussian bumps (`sigma = 45 nm` every
///    40 nm, `sigma = 22 nm` every 80 nm) across 360–830 nm.
/// 3. **Fit.** Per channel, minimise the worst `|sum_i w_i s(lambda_i) - target|`
///    over the basis with `w >= 0`, `sum_i w_i = 1`: projected gradient (400
///    steps, step `0.02 / basis_len`) followed by an exact projection onto the
///    simplex.
/// 4. **Selection.** Greedy forward selection on the 5 nm grid: start at 545 nm
///    and repeatedly add the wavelength that most reduces the worst basis error.
///
/// The greedy order and the fitted values are asserted against
/// [`SPECTRAL_FILM_WAVELENGTHS_NM`] and [`SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB`] by
/// `spectral_film_basis_fit_reproduces_the_shipped_constants`.
pub fn spectral_film_basis_fit() -> ([f32; SPECTRAL_FILM_SAMPLE_COUNT], [[f32; SPECTRAL_FILM_SAMPLE_COUNT]; 3])
{
    const COUNT: usize = SPECTRAL_FILM_SAMPLE_COUNT;

    // Smooth test spectra: a flat one plus two families of Gaussian bumps.
    let mut basis: Vec<Box<dyn Fn(f32) -> f32>> = vec![Box::new(|_: f32| 1.0f32)];
    for center in (380..=780).step_by(40) {
        let center = center as f32;
        basis.push(Box::new(move |lambda: f32| {
            (-0.5 * ((lambda - center) / 45.0).powi(2)).exp()
        }));
    }
    for center in (400..=760).step_by(80) {
        let center = center as f32;
        basis.push(Box::new(move |lambda: f32| {
            (-0.5 * ((lambda - center) / 22.0).powi(2)).exp()
        }));
    }

    let targets: Vec<[f32; 3]> = basis
        .iter()
        .map(|spectrum| {
            let mut totals = [0.0f32; 3];
            for (channel, total) in totals.iter_mut().enumerate() {
                let mut integral = 0.0f32;
                let mut normalization = 0.0f32;
                let mut lambda = CIE_MIN_WAVELENGTH_NM;
                while lambda <= CIE_MAX_WAVELENGTH_NM {
                    let weight = cie_xyz_at(lambda)[channel];
                    integral += weight * spectrum(lambda);
                    normalization += weight;
                    lambda += CIE_WAVELENGTH_STEP_NM;
                }
                *total = integral / normalization;
            }
            totals
        })
        .collect();

    // Simplex-constrained least squares for one channel.
    let fit = |wavelengths: &[f32], channel: usize| -> Vec<f32> {
        let count = wavelengths.len();
        let mut weights = vec![1.0f32 / count as f32; count];
        let mut gradient = vec![0.0f32; count];
        for _ in 0..400 {
            gradient.iter_mut().for_each(|slot| *slot = 0.0);
            for (spectrum, target) in basis.iter().zip(&targets) {
                let mut estimate = 0.0f32;
                for (index, wavelength_nm) in wavelengths.iter().enumerate() {
                    estimate += weights[index] * spectrum(*wavelength_nm);
                }
                let residual = estimate - target[channel];
                for (index, wavelength_nm) in wavelengths.iter().enumerate() {
                    gradient[index] += 2.0 * residual * spectrum(*wavelength_nm);
                }
            }
            let step = 0.02f32 / basis.len() as f32;
            for (index, weight) in weights.iter_mut().enumerate() {
                *weight -= step * gradient[index];
            }
            // Project onto the probability simplex.
            let mut sorted = weights.clone();
            sorted.sort_by(|left, right| right.partial_cmp(left).unwrap());
            let mut cumulative = 0.0f32;
            let mut threshold = 0.0f32;
            for (index, value) in sorted.iter().enumerate() {
                cumulative += value;
                let candidate = (cumulative - 1.0) / (index as f32 + 1.0);
                if *value - candidate > 0.0 {
                    threshold = candidate;
                }
            }
            for weight in weights.iter_mut() {
                *weight = (*weight - threshold).max(0.0);
            }
        }
        weights
    };

    // Worst basis error of a candidate set.
    let worst_error = |wavelengths: &[f32]| -> f32 {
        let mut worst = 0.0f32;
        for channel in 0..3 {
            let weights = fit(wavelengths, channel);
            for (spectrum, target) in basis.iter().zip(&targets) {
                let mut estimate = 0.0f32;
                for (index, wavelength_nm) in wavelengths.iter().enumerate() {
                    estimate += weights[index] * spectrum(*wavelength_nm);
                }
                worst = worst.max((estimate - target[channel]).abs());
            }
        }
        worst
    };

    let grid: Vec<f32> = (380..=780).step_by(5).map(|value| value as f32).collect();
    let mut chosen: Vec<f32> = vec![545.0];
    while chosen.len() < COUNT {
        let mut best: Option<(f32, f32)> = None;
        for candidate in &grid {
            if chosen.iter().any(|existing| (existing - candidate).abs() < 1.0) {
                continue;
            }
            let mut trial = chosen.clone();
            trial.push(*candidate);
            let error = worst_error(&trial);
            if best.is_none_or(|(_, best_error)| error < best_error) {
                best = Some((*candidate, error));
            }
        }
        let (candidate, _) = best.expect("the grid always offers a candidate");
        chosen.push(candidate);
    }
    chosen.sort_by(|left, right| left.partial_cmp(right).unwrap());

    let mut wavelengths = [0.0f32; COUNT];
    wavelengths.copy_from_slice(&chosen);
    let mut weights = [[0.0f32; COUNT]; 3];
    for channel in 0..3 {
        let fitted = fit(&chosen, channel);
        for (index, value) in fitted.iter().enumerate() {
            weights[channel][index] = *value;
        }
    }
    (wavelengths, weights)
}

pub fn spectral_film_bake<const N: usize>() -> ([f32; N], [[f32; N]; 3]) {
    let mut wavelengths = [0.0f32; N];
    let mut columns = [[0.0f64; N]; 3];
    for index in 0..N {
        let wavelength_nm = wavelength_from_cdf((index as f64 + 0.5) / N as f64);
        wavelengths[index] = wavelength_nm;
        // `hero_weight / N`, calibrated to linear `sRGB` exactly like
        // `spectrum_to_linear_srgb` calibrates its integral.
        let weight = hero_weight(wavelength_nm);
        let xyz = [
            weight[0] / N as f32,
            weight[1] / N as f32,
            weight[2] / N as f32,
        ];
        let rgb = xyz_to_linear_srgb(xyz);
        for channel in 0..3 {
            columns[channel][index] =
                (rgb[channel] / PERFECT_DIFFUSE_WHITE_LINEAR_SRGB[channel]) as f64;
        }
    }
    let mut weights = [[0.0f32; N]; 3];
    for channel in 0..3 {
        let total: f64 = columns[channel].iter().sum();
        for (index, slot) in weights[channel].iter_mut().enumerate() {
            *slot = if total.abs() > f64::EPSILON {
                (columns[channel][index] / total) as f32
            } else {
                0.0
            };
        }
    }
    (wavelengths, weights)
}

/// Sums `sample(eta_a, eta_b, film, cosine, wavelength)` over the baked
/// wavelengths with the baked weights, in `f32`.
///
/// Because the shipped weights are non-negative and sum to one, the sum is a
/// convex combination of values in `[0, 1]` and can only leave that range through
/// floating-point rounding. The clamp is therefore defensive: it keeps the
/// transport code's energy assumption airtight without ever bending physics.
fn spectral_film_channels(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
    transmittance: bool,
) -> [f32; 3] {
    let mut channels = [0.0f32; 3];
    for (index, wavelength_nm) in SPECTRAL_FILM_WAVELENGTHS_NM.iter().enumerate() {
        let (reflectance, transmission) = film_response_at(eta_a, eta_b, film, cosine, *wavelength_nm);
        let sample = if transmittance {
            transmission
        } else {
            reflectance
        };
        for channel in 0..3 {
            channels[channel] += SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB[channel][index] * sample;
        }
    }
    for channel in 0..3 {
        channels[channel] = channels[channel].clamp(0.0, 1.0);
    }
    channels
}

/// Spectral film reflectance in linear `sRGB`.
///
/// Evaluates the Airy response at the [`SPECTRAL_FILM_SAMPLE_COUNT`] baked
/// wavelengths and weights them with [`SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB`], so
/// dispersion across the visible band is resolved instead of being folded into
/// three channel centres. Because the weights are normalised per channel, a
/// film that reflects `1.0` at every wavelength returns `[1, 1, 1]` exactly.
pub fn film_reflectance_spectral(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
) -> [f32; 3] {
    spectral_film_channels(eta_a, eta_b, film, cosine, false)
}

/// Spectral film transmittance in linear `sRGB`; the transpose of
/// [`film_reflectance_spectral`] on the transmission side.
pub fn film_transmittance_spectral(
    eta_a: f32,
    eta_b: f32,
    film: ThinFilm,
    cosine: f32,
) -> [f32; 3] {
    spectral_film_channels(eta_a, eta_b, film, cosine, true)
}

/// Which film evaluation a filmed interface uses.
///
/// [`FilmSpectrum::ThreeChannel`] is the historic path — one Airy evaluation per
/// channel centre (650 / 550 / 450 nm) written straight into the channel — and
/// is the default so every existing number, test and generated shader stays
/// exactly as it was. [`FilmSpectrum::Spectral`] opts into the baked spectral
/// sampler above.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FilmSpectrum {
    /// Three channel centres, the historic realtime path.
    #[default]
    ThreeChannel,
    /// `SPECTRAL_FILM_SAMPLE_COUNT` baked wavelengths with `sRGB` weights.
    Spectral,
}

impl FilmSpectrum {
    /// Stable lowercase tag written into authoring documents.
    ///
    /// These strings are part of the on-disk format: renaming one silently
    /// changes every document that already carries it, so they are pinned by
    /// round-trip tests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThreeChannel => "three_channel",
            Self::Spectral => "spectral",
        }
    }

    /// Parse an [`FilmSpectrum::as_str`] tag.
    ///
    /// Unknown spellings return `None` instead of falling back to the default,
    /// so a typo in a document is reported rather than silently downgraded to
    /// the historic three channel path.
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "three_channel" => Some(Self::ThreeChannel),
            "spectral" => Some(Self::Spectral),
            _ => None,
        }
    }

    /// True for [`FilmSpectrum::Spectral`].
    pub const fn is_spectral(self) -> bool {
        matches!(self, Self::Spectral)
    }

    /// Film reflectance in linear `sRGB` for this mode.
    pub fn reflectance(self, eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> [f32; 3] {
        match self {
            Self::ThreeChannel => film_reflectance(eta_a, eta_b, film, cosine),
            Self::Spectral => film_reflectance_spectral(eta_a, eta_b, film, cosine),
        }
    }

    /// Film transmittance in linear `sRGB` for this mode.
    pub fn transmittance(self, eta_a: f32, eta_b: f32, film: ThinFilm, cosine: f32) -> [f32; 3] {
        match self {
            Self::ThreeChannel => crate::thin_film::film_transmittance(eta_a, eta_b, film, cosine),
            Self::Spectral => film_transmittance_spectral(eta_a, eta_b, film, cosine),
        }
    }
}

#[cfg(test)]
#[path = "../text/unit/spectral.rs"]
mod tests;
