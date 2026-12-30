//! Material layering and splat weights for terrain vertices.
//!
//! Terrain carries geometry only; this module adds the material half of a vertex:
//! a bounded, ordered layer set (rock/soil/sand/snow/grass/...), integer splat
//! weights that always sum to [`MATERIAL_WEIGHT_ONE`], the rule table that
//! derives those weights from slope, height and representation, and a packed
//! four-layer vertex attribute that a GPU can consume as-is.
//!
//! Everything is integer: slope is quantised to `sin(slope)` in Q16.16, height
//! travels in millimetres, and weights live in `u16` on a fixed `ONE` of 65535.
//! There is no floating point in the derivation path, so two calls with equal
//! inputs are bitwise equal, and the layer order of the rule table cannot change
//! a result.
//!
//! # Determinism
//!
//! * The rule table is required to be sorted by [`MaterialLayer::index`], so a
//!   derivation walks it in one canonical order.
//! * Every activated rule contributes a `u16` score; weights are the exact
//!   largest-remainder apportionment of [`MATERIAL_WEIGHT_ONE`] over the scores,
//!   with ties broken by the lower layer index.
//! * Slope and height are bucketed/half-open, so a value that sits exactly on a
//!   boundary has one and only one reading.
//!
//! # Normalisation
//!
//! [`MaterialWeights::new`] rejects a table whose weights do not sum to exactly
//! [`MATERIAL_WEIGHT_ONE`]; there is no silent rescale path. A caller that wants
//! to renormalise has to say so ([`MaterialWeights::normalize`]), and that
//! function reports [`MaterialError::ZeroWeightSum`] instead of inventing
//! weights for an all-zero table.

use alloc::vec::Vec;
use core::fmt;

use crate::terrain_representation_transition::RegionRepresentation;

/// Wire/semantic version of the material weight contract.
pub const TERRAIN_MATERIAL_VERSION: u32 = 1;

/// The fixed-point one of a `u16` weight: every weight table sums to this.
pub const MATERIAL_WEIGHT_ONE: u16 = u16::MAX;

/// Largest accepted number of material layers in one layer set.
pub const TERRAIN_MATERIAL_MAX_LAYERS: usize = 8;

/// Number of layers carried by one packed vertex attribute.
pub const TERRAIN_MATERIAL_VERTEX_LAYERS: usize = 4;

/// Bytes of one packed vertex attribute: four weights and four layer indices.
pub const TERRAIN_MATERIAL_VERTEX_BYTES: u64 = 8;

/// Number of slope buckets a rule table can address.
pub const MATERIAL_SLOPE_BUCKET_COUNT: u16 = 256;

/// Width of one slope bucket, in Q16.16 slope units.
pub const MATERIAL_SLOPE_BUCKET_WIDTH: u16 = 256;

/// Lowest accepted sample height, in millimetres.
pub const MATERIAL_HEIGHT_MIN_MM: i64 = -1_000_000_000;

/// Highest accepted sample height, in millimetres.
pub const MATERIAL_HEIGHT_MAX_MM: i64 = 1_000_000_000;

/// The fixed-point one of a packed `u8` weight.
pub const MATERIAL_PACKED_WEIGHT_ONE: u8 = u8::MAX;

/// A material layer kind. The discriminant is the canonical catalog order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum MaterialLayer {
    /// Bare rock, the cliff and summit layer.
    Rock = 0,
    /// Soil, the moderate-slope layer.
    Soil = 1,
    /// Sand, the low-altitude flat layer.
    Sand = 2,
    /// Snow, the high-altitude layer.
    Snow = 3,
    /// Grass, the low-slope layer.
    Grass = 4,
    /// Mud, a marsh layer.
    Mud = 5,
    /// Gravel, a scree layer.
    Gravel = 6,
    /// Ice, a frozen-water layer.
    Ice = 7,
}

impl MaterialLayer {
    /// Every layer in canonical catalog order.
    pub const ALL: [Self; TERRAIN_MATERIAL_MAX_LAYERS] = [
        Self::Rock,
        Self::Soil,
        Self::Sand,
        Self::Snow,
        Self::Grass,
        Self::Mud,
        Self::Gravel,
        Self::Ice,
    ];

    /// The canonical catalog index, `0..=`[`TERRAIN_MATERIAL_MAX_LAYERS`].
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// The layer with catalog index `index`, or `None` when out of range.
    pub const fn from_index(index: u8) -> Option<Self> {
        match index {
            0 => Some(Self::Rock),
            1 => Some(Self::Soil),
            2 => Some(Self::Sand),
            3 => Some(Self::Snow),
            4 => Some(Self::Grass),
            5 => Some(Self::Mud),
            6 => Some(Self::Gravel),
            7 => Some(Self::Ice),
            _ => None,
        }
    }
}

/// Why a material table, sample or batch was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialError {
    /// The layer table is empty.
    EmptyLayerTable,
    /// The layer table has more than [`TERRAIN_MATERIAL_MAX_LAYERS`] rows.
    TooManyLayers,
    /// The layer table is not sorted by [`MaterialLayer::index`].
    UnsortedLayerTable,
    /// One layer appears twice in a layer table.
    DuplicateLayer,
    /// A catalog index is outside [`MaterialLayer::ALL`].
    InvalidLayerIndex,
    /// A slope band is empty or reaches past the bucket count.
    InvalidSlopeBand,
    /// A height band is empty or reaches past the accepted height range.
    InvalidHeightBand,
    /// A per-representation scale is zero.
    InvalidScale,
    /// The sample height is outside the accepted range.
    HeightOutOfRange,
    /// A normal component is not finite.
    NonFiniteNormal,
    /// A normal has zero length.
    DegenerateNormal,
    /// No rule of the table accepted the sample.
    NoLayerMatched,
    /// Matching rules all have a zero score.
    ZeroWeightSum,
    /// Weights of one table do not sum to [`MATERIAL_WEIGHT_ONE`].
    WeightSumNotOne,
    /// A weight table carries no layer.
    EmptyWeightTable,
    /// The layer and weight columns of one table differ in length.
    WeightTableMismatch,
    /// One weight is zero, so its layer is not part of the table.
    ZeroWeight,
    /// The layer columns are not strictly ascending.
    UnsortedLayers,
    /// A weight table carries more layers than one vertex attribute can hold.
    VertexLayersExceeded,
    /// A packed attribute breaks its own invariants.
    InvalidVertexAttribute,
    /// The layer set's scales differ per representation, so a representation
    /// switch is not weight-preserving.
    RepresentationScaleMismatch,
    /// The layer budget was exceeded.
    LayerBudgetExceeded,
    /// The vertex budget was exceeded.
    VertexBudgetExceeded,
    /// The weight-byte budget was exceeded.
    WeightBudgetExceeded,
    /// The work budget was exceeded.
    WorkBudgetExceeded,
    /// A budget arithmetic step overflowed.
    CostOverflow,
    /// An output allocation failed.
    AllocationFailed,
}

impl fmt::Display for MaterialError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::EmptyLayerTable => "material layer table is empty",
            Self::TooManyLayers => "material layer table has too many rows",
            Self::UnsortedLayerTable => "material layer table is not sorted by layer index",
            Self::DuplicateLayer => "material layer table repeats a layer",
            Self::InvalidLayerIndex => "material layer index is out of range",
            Self::InvalidSlopeBand => "material slope band is empty or out of range",
            Self::InvalidHeightBand => "material height band is empty or out of range",
            Self::InvalidScale => "material layer scale is zero",
            Self::HeightOutOfRange => "material sample height is out of range",
            Self::NonFiniteNormal => "material sample normal is not finite",
            Self::DegenerateNormal => "material sample normal has zero length",
            Self::NoLayerMatched => "no material layer rule matched the sample",
            Self::ZeroWeightSum => "material weights sum to zero",
            Self::WeightSumNotOne => "material weights do not sum to one",
            Self::EmptyWeightTable => "material weight table is empty",
            Self::WeightTableMismatch => "material layer and weight columns differ",
            Self::ZeroWeight => "material weight is zero",
            Self::UnsortedLayers => "material layers are not strictly ascending",
            Self::VertexLayersExceeded => "material weight table exceeds one vertex attribute",
            Self::InvalidVertexAttribute => "packed material vertex attribute is invalid",
            Self::RepresentationScaleMismatch => "material layer scale depends on representation",
            Self::LayerBudgetExceeded => "material layer budget exceeded",
            Self::VertexBudgetExceeded => "material vertex budget exceeded",
            Self::WeightBudgetExceeded => "material weight byte budget exceeded",
            Self::WorkBudgetExceeded => "material work budget exceeded",
            Self::CostOverflow => "material budget arithmetic overflowed",
            Self::AllocationFailed => "material output allocation failed",
        };
        formatter.write_str(text)
    }
}

impl core::error::Error for MaterialError {}

/// Reserves `count` elements, mapping an allocation failure to the material
/// error vocabulary.
fn allocate<T>(count: usize) -> Result<Vec<T>, MaterialError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| MaterialError::AllocationFailed)?;
    Ok(values)
}

/// A slope sample: the sine of the surface slope angle, in Q16.16.
///
/// The slope is measured against the `+Y` axis of the sample frame, which is the
/// up axis of every heightfield frame and of a dual-contouring local frame. A
/// horizontal face is [`SlopeQ16::ZERO`]; a vertical face clamps to
/// [`SlopeQ16::MAX`]. The encoding is monotone: ordering the quantised slopes is
/// the same as ordering the slopes themselves.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SlopeQ16(u16);

impl SlopeQ16 {
    /// A horizontal face.
    pub const ZERO: Self = Self(0);

    /// The highest representable slope.
    pub const MAX: Self = Self(u16::MAX);

    /// Wraps a raw Q16.16 sine, saturating to [`SlopeQ16::MAX`].
    pub const fn from_q16(raw: u16) -> Self {
        Self(raw)
    }

    /// Wraps a raw signed Q16.16 sine, saturating to the representable range.
    pub const fn from_signed_q16(raw: i32) -> Self {
        if raw <= 0 {
            Self::ZERO
        } else if raw > u16::MAX as i32 {
            Self::MAX
        } else {
            Self(raw as u16)
        }
    }

    /// The raw Q16.16 sine.
    pub const fn q16(self) -> u16 {
        self.0
    }

    /// The slope bucket this sample lands in.
    ///
    /// The bucket is a truncating division, so bucket `b` covers the closed-open
    /// Q16.16 interval `[b * 256, (b + 1) * 256)`.
    pub const fn bucket(self) -> SlopeBucket {
        SlopeBucket((self.0 / MATERIAL_SLOPE_BUCKET_WIDTH) as u8)
    }

    /// The slope of an integer Q16.16 normal, in the sample frame's up axis.
    ///
    /// # Errors
    ///
    /// [`MaterialError::DegenerateNormal`] when the normal has zero length.
    pub fn from_normal_q16(normal: [i32; 3]) -> Result<Self, MaterialError> {
        let [x, y, z] = normal;
        let horizontal = (u64::from(x.unsigned_abs()) * u64::from(x.unsigned_abs()))
            .saturating_add(u64::from(z.unsigned_abs()) * u64::from(z.unsigned_abs()));
        let vertical = u64::from(y.unsigned_abs()) * u64::from(y.unsigned_abs());
        let length_squared = horizontal.saturating_add(vertical);
        if length_squared == 0 {
            return Err(MaterialError::DegenerateNormal);
        }
        // `sin` is taken from the squared ratio so that small normals keep their
        // precision: `sin^2` in Q32, then one integer square root. The ratio is
        // at most `2^32` and the root at most `2^16`, so the saturation below
        // only fires for a vertical face.
        let ratio_q32 = (u128::from(horizontal) << 32) / u128::from(length_squared);
        let root = (ratio_q32 as u64).isqrt();
        let saturated = if root > u64::from(u16::MAX) {
            u16::MAX
        } else {
            root as u16
        };
        Ok(Self(saturated))
    }

    /// The slope of a floating-point normal, quantised once at the boundary.
    ///
    /// This is the only floating-point step in the module: an adapter that
    /// receives `f32` normals converts them here, and every later step is
    /// integer, so equal inputs still produce equal weights.
    ///
    /// # Errors
    ///
    /// [`MaterialError::NonFiniteNormal`] when a component is not finite or too
    /// large to quantise, [`MaterialError::DegenerateNormal`] when the normal has
    /// zero length.
    pub fn from_normal_f32(normal: [f32; 3]) -> Result<Self, MaterialError> {
        let mut quantised = [0i32; 3];
        for (slot, component) in normal.iter().enumerate() {
            if !component.is_finite() {
                return Err(MaterialError::NonFiniteNormal);
            }
            let scaled = f64::from(*component) * f64::from(1i32 << 16);
            if !scaled.is_finite() || scaled.abs() > f64::from(i32::MAX) {
                return Err(MaterialError::NonFiniteNormal);
            }
            quantised[slot] = libm::round(scaled) as i32;
        }
        Self::from_normal_q16(quantised)
    }
}

/// One of the [`MATERIAL_SLOPE_BUCKET_COUNT`] buckets a rule table addresses.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SlopeBucket(u8);

impl SlopeBucket {
    /// The shallowest bucket.
    pub const MIN: Self = Self(0);

    /// The steepest bucket.
    pub const MAX: Self = Self((MATERIAL_SLOPE_BUCKET_COUNT - 1) as u8);

    /// The bucket with the given index.
    pub const fn new(index: u8) -> Self {
        Self(index)
    }

    /// The bucket index, `0..`[`MATERIAL_SLOPE_BUCKET_COUNT`].
    pub const fn index(self) -> u8 {
        self.0
    }

    /// The Q16.16 slope at the bucket's lower bound.
    pub const fn lower_q16(self) -> u16 {
        (self.0 as u16) * MATERIAL_SLOPE_BUCKET_WIDTH
    }
}

/// A half-open band of slope buckets, `[min, max)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlopeBand {
    min: u16,
    max: u16,
}

impl SlopeBand {
    /// The band `[min, max)` in bucket units.
    ///
    /// # Errors
    ///
    /// [`MaterialError::InvalidSlopeBand`] when `min >= max` or `max` exceeds
    /// [`MATERIAL_SLOPE_BUCKET_COUNT`].
    pub const fn new(min: u16, max: u16) -> Result<Self, MaterialError> {
        if min >= max || max > MATERIAL_SLOPE_BUCKET_COUNT {
            return Err(MaterialError::InvalidSlopeBand);
        }
        Ok(Self { min, max })
    }

    /// The band covering every bucket.
    pub const fn full() -> Self {
        Self {
            min: 0,
            max: MATERIAL_SLOPE_BUCKET_COUNT,
        }
    }

    /// The inclusive lower bucket bound.
    pub const fn min(self) -> u16 {
        self.min
    }

    /// The exclusive upper bucket bound.
    pub const fn max(self) -> u16 {
        self.max
    }

    /// Whether `bucket` falls inside the band.
    pub const fn contains(self, bucket: SlopeBucket) -> bool {
        let index = bucket.0 as u16;
        self.min <= index && index < self.max
    }
}

/// A half-open band of heights, `[min_mm, max_mm)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeightBand {
    min_mm: i64,
    max_mm: i64,
}

impl HeightBand {
    /// The band `[min_mm, max_mm)` in millimetres.
    ///
    /// # Errors
    ///
    /// [`MaterialError::InvalidHeightBand`] when `min_mm >= max_mm` or the band
    /// reaches outside `[MATERIAL_HEIGHT_MIN_MM, MATERIAL_HEIGHT_MAX_MM + 1)`.
    /// The upper bound may be one past the maximum so that a "and above" band is
    /// expressible without a special case.
    pub const fn new(min_mm: i64, max_mm: i64) -> Result<Self, MaterialError> {
        if min_mm >= max_mm
            || min_mm < MATERIAL_HEIGHT_MIN_MM
            || max_mm > MATERIAL_HEIGHT_MAX_MM + 1
        {
            return Err(MaterialError::InvalidHeightBand);
        }
        Ok(Self { min_mm, max_mm })
    }

    /// The band covering every accepted height.
    pub const fn full() -> Self {
        Self {
            min_mm: MATERIAL_HEIGHT_MIN_MM,
            max_mm: MATERIAL_HEIGHT_MAX_MM + 1,
        }
    }

    /// The inclusive lower height bound, in millimetres.
    pub const fn min_mm(self) -> i64 {
        self.min_mm
    }

    /// The exclusive upper height bound, in millimetres.
    pub const fn max_mm(self) -> i64 {
        self.max_mm
    }

    /// Whether `height_mm` falls inside the band.
    pub const fn contains(self, height_mm: i64) -> bool {
        self.min_mm <= height_mm && height_mm < self.max_mm
    }
}

/// One weight-derivation input: quantised slope, height and representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialSample {
    slope: SlopeQ16,
    height_mm: i64,
    representation: RegionRepresentation,
}

impl MaterialSample {
    /// A sample from an already quantised slope.
    ///
    /// # Errors
    ///
    /// [`MaterialError::HeightOutOfRange`] when `height_mm` is outside
    /// `[MATERIAL_HEIGHT_MIN_MM, MATERIAL_HEIGHT_MAX_MM]`.
    pub const fn new(
        slope: SlopeQ16,
        height_mm: i64,
        representation: RegionRepresentation,
    ) -> Result<Self, MaterialError> {
        if height_mm < MATERIAL_HEIGHT_MIN_MM || height_mm > MATERIAL_HEIGHT_MAX_MM {
            return Err(MaterialError::HeightOutOfRange);
        }
        Ok(Self {
            slope,
            height_mm,
            representation,
        })
    }

    /// A sample from an integer Q16.16 normal.
    ///
    /// # Errors
    ///
    /// [`MaterialError::DegenerateNormal`] for a zero-length normal and
    /// [`MaterialError::HeightOutOfRange`] for a height outside the accepted
    /// range.
    pub fn from_normal_q16(
        normal: [i32; 3],
        height_mm: i64,
        representation: RegionRepresentation,
    ) -> Result<Self, MaterialError> {
        let slope = SlopeQ16::from_normal_q16(normal)?;
        Self::new(slope, height_mm, representation)
    }

    /// A sample from a floating-point normal, quantised once.
    ///
    /// # Errors
    ///
    /// [`MaterialError::NonFiniteNormal`], [`MaterialError::DegenerateNormal`] and
    /// [`MaterialError::HeightOutOfRange`] as above.
    pub fn from_normal_f32(
        normal: [f32; 3],
        height_mm: i64,
        representation: RegionRepresentation,
    ) -> Result<Self, MaterialError> {
        let slope = SlopeQ16::from_normal_f32(normal)?;
        Self::new(slope, height_mm, representation)
    }

    /// The quantised slope.
    pub const fn slope(self) -> SlopeQ16 {
        self.slope
    }

    /// The slope bucket the derivation actually reads.
    pub const fn slope_bucket(self) -> SlopeBucket {
        self.slope.bucket()
    }

    /// The height, in millimetres.
    pub const fn height_mm(self) -> i64 {
        self.height_mm
    }

    /// The representation the vertex belongs to.
    pub const fn representation(self) -> RegionRepresentation {
        self.representation
    }
}

/// One rule of a layer table: a slope band, a height band and the per
/// representation score a match contributes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialLayerRule {
    layer: MaterialLayer,
    slope: SlopeBand,
    height: HeightBand,
    heightfield_scale_q16: u16,
    dual_contouring_scale_q16: u16,
}

impl MaterialLayerRule {
    /// A rule whose score is `scale_q16` on both representations.
    ///
    /// # Errors
    ///
    /// [`MaterialError::InvalidScale`] when `scale_q16` is zero: a zero score
    /// would make the rule unobservable and would let a table pass its coverage
    /// check while contributing nothing.
    pub const fn new(
        layer: MaterialLayer,
        slope: SlopeBand,
        height: HeightBand,
        scale_q16: u16,
    ) -> Result<Self, MaterialError> {
        Self::with_representation_scales(layer, slope, height, scale_q16, scale_q16)
    }

    /// A rule whose score differs per representation.
    ///
    /// Two different scales break the heightfield/dual-contouring switch: the
    /// same vertex would change weight when the representation changes. Such a
    /// table is still constructible for experiments, but
    /// [`MaterialLayerSet::validate_representation_invariance`] rejects it.
    ///
    /// # Errors
    ///
    /// [`MaterialError::InvalidScale`] when either scale is zero.
    pub const fn with_representation_scales(
        layer: MaterialLayer,
        slope: SlopeBand,
        height: HeightBand,
        heightfield_scale_q16: u16,
        dual_contouring_scale_q16: u16,
    ) -> Result<Self, MaterialError> {
        if heightfield_scale_q16 == 0 || dual_contouring_scale_q16 == 0 {
            return Err(MaterialError::InvalidScale);
        }
        Ok(Self {
            layer,
            slope,
            height,
            heightfield_scale_q16,
            dual_contouring_scale_q16,
        })
    }

    /// The layer this rule activates.
    pub const fn layer(self) -> MaterialLayer {
        self.layer
    }

    /// The rule's slope band.
    pub const fn slope(self) -> SlopeBand {
        self.slope
    }

    /// The rule's height band.
    pub const fn height(self) -> HeightBand {
        self.height
    }

    /// The score in Q16.16 units for `representation`.
    pub const fn scale_q16(self, representation: RegionRepresentation) -> u16 {
        if representation.is_heightfield() {
            self.heightfield_scale_q16
        } else {
            self.dual_contouring_scale_q16
        }
    }

    /// Whether the rule activates for `sample`.
    pub const fn matches(self, sample: MaterialSample) -> bool {
        self.slope.contains(sample.slope_bucket()) && self.height.contains(sample.height_mm)
    }
}

/// A validated weight table: strictly ascending layers and weights summing to
/// [`MATERIAL_WEIGHT_ONE`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialWeights {
    layers: Vec<u8>,
    weights: Vec<u16>,
}

impl MaterialWeights {
    /// A validated weight table.
    ///
    /// # Errors
    ///
    /// [`MaterialError::WeightTableMismatch`] when the columns differ in length,
    /// [`MaterialError::EmptyWeightTable`] for an empty table,
    /// [`MaterialError::TooManyLayers`] past the layer cap,
    /// [`MaterialError::UnsortedLayers`] when layers are not strictly ascending,
    /// [`MaterialError::InvalidLayerIndex`] for an out-of-range layer,
    /// [`MaterialError::ZeroWeight`] for a zero weight and
    /// [`MaterialError::WeightSumNotOne`] when the sum is not exactly
    /// [`MATERIAL_WEIGHT_ONE`]. Nothing is rescaled on the way.
    pub fn new(layers: &[u8], weights: &[u16]) -> Result<Self, MaterialError> {
        if layers.len() != weights.len() {
            return Err(MaterialError::WeightTableMismatch);
        }
        if layers.is_empty() {
            return Err(MaterialError::EmptyWeightTable);
        }
        if layers.len() > TERRAIN_MATERIAL_MAX_LAYERS {
            return Err(MaterialError::TooManyLayers);
        }
        let mut sum = 0u32;
        for (index, layer) in layers.iter().enumerate() {
            if MaterialLayer::from_index(*layer).is_none() {
                return Err(MaterialError::InvalidLayerIndex);
            }
            if index > 0 && *layer <= layers[index - 1] {
                return Err(MaterialError::UnsortedLayers);
            }
        }
        for weight in weights {
            if *weight == 0 {
                return Err(MaterialError::ZeroWeight);
            }
            sum += u32::from(*weight);
        }
        if sum != u32::from(MATERIAL_WEIGHT_ONE) {
            return Err(MaterialError::WeightSumNotOne);
        }
        let mut table = Self {
            layers: allocate(layers.len())?,
            weights: allocate(weights.len())?,
        };
        table.layers.extend_from_slice(layers);
        table.weights.extend_from_slice(weights);
        Ok(table)
    }

    /// The layer column, strictly ascending.
    pub fn layers(&self) -> &[u8] {
        &self.layers
    }

    /// The weight column, aligned with [`Self::layers`].
    pub fn weights(&self) -> &[u16] {
        &self.weights
    }

    /// The number of layers carrying weight.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the table carries no layer at all. Always `false` for a table
    /// built by this module, but callers can hold the type in a field.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// The sum of the weights, which is [`MATERIAL_WEIGHT_ONE`] by construction.
    pub fn sum(&self) -> u32 {
        self.weights.iter().map(|weight| u32::from(*weight)).sum()
    }

    /// The weight of `layer`, or zero when the layer is absent.
    pub fn weight_of(&self, layer: MaterialLayer) -> u16 {
        self.layers
            .iter()
            .position(|candidate| *candidate == layer.index())
            .map_or(0, |slot| self.weights[slot])
    }

    /// Whether the table fits one packed vertex attribute: at most
    /// [`TERRAIN_MATERIAL_VERTEX_LAYERS`] layers, each weight a multiple of 257.
    pub fn is_vertex_domain(&self) -> bool {
        self.weights.len() <= TERRAIN_MATERIAL_VERTEX_LAYERS
            && self.weights.iter().all(|weight| weight.is_multiple_of(257))
    }

    /// Builds a table from arbitrary raw layer scores, apportioning them onto
    /// [`MATERIAL_WEIGHT_ONE`] with exact largest-remainder arithmetic.
    ///
    /// This is the only renormalisation path and it is always explicit: nothing
    /// in this module rescales behind a caller's back. Raw scores need not sum to
    /// [`MATERIAL_WEIGHT_ONE`] and may be zero; a score that apportions to zero
    /// simply drops out, so a caller can hand over sparse scores.
    ///
    /// # Errors
    ///
    /// [`MaterialError::WeightTableMismatch`] when the columns differ in length,
    /// [`MaterialError::EmptyWeightTable`] for an empty table,
    /// [`MaterialError::TooManyLayers`] past the layer cap,
    /// [`MaterialError::InvalidLayerIndex`] for an out-of-range layer,
    /// [`MaterialError::UnsortedLayers`] when layers are not strictly ascending,
    /// [`MaterialError::ZeroWeightSum`] when every raw score is zero and
    /// [`MaterialError::AllocationFailed`] when the output cannot be allocated.
    pub fn normalize(layers: &[u8], raw: &[u16]) -> Result<Self, MaterialError> {
        if layers.len() != raw.len() {
            return Err(MaterialError::WeightTableMismatch);
        }
        if layers.is_empty() {
            return Err(MaterialError::EmptyWeightTable);
        }
        if layers.len() > TERRAIN_MATERIAL_MAX_LAYERS {
            return Err(MaterialError::TooManyLayers);
        }
        let mut total = 0u64;
        for (index, layer) in layers.iter().enumerate() {
            if MaterialLayer::from_index(*layer).is_none() {
                return Err(MaterialError::InvalidLayerIndex);
            }
            if index > 0 && *layer <= layers[index - 1] {
                return Err(MaterialError::UnsortedLayers);
            }
        }
        for weight in raw {
            total += u64::from(*weight);
        }
        if total == 0 {
            return Err(MaterialError::ZeroWeightSum);
        }
        let one = u64::from(MATERIAL_WEIGHT_ONE);
        let mut weights = allocate(raw.len())?;
        let mut remainders = allocate(raw.len())?;
        let mut assigned = 0u64;
        for weight in raw {
            let numerator = u64::from(*weight) * one;
            let scaled = numerator / total;
            weights.push(scaled as u16);
            remainders.push(numerator % total);
            assigned += scaled;
        }
        let mut used = alloc::vec![false; raw.len()];
        let mut leftover = one - assigned;
        while leftover > 0 {
            let mut best = usize::MAX;
            for slot in 0..raw.len() {
                if used[slot] {
                    continue;
                }
                let better = match best {
                    usize::MAX => true,
                    current => remainders[slot] > remainders[current],
                };
                if better {
                    best = slot;
                }
            }
            if best == usize::MAX {
                break;
            }
            used[best] = true;
            weights[best] = weights[best].saturating_add(1);
            leftover -= 1;
        }
        let mut kept_layers = allocate(layers.len())?;
        let mut kept_weights = allocate(layers.len())?;
        for (slot, layer) in layers.iter().enumerate() {
            if weights[slot] == 0 {
                continue;
            }
            kept_layers.push(*layer);
            kept_weights.push(weights[slot]);
        }
        Self::new(&kept_layers, &kept_weights)
    }

    /// Projects the table onto the packed vertex domain: at most
    /// [`TERRAIN_MATERIAL_VERTEX_LAYERS`] layers, each weight the multiple of 257
    /// that a `u8` carries.
    ///
    /// The projection is exact in the packed domain: the weights are apportioned
    /// onto [`MATERIAL_PACKED_WEIGHT_ONE`] first, so
    /// `pack(self.quantize_vertex_domain()?)` round-trips bit for bit.
    ///
    /// # Errors
    ///
    /// [`MaterialError::VertexLayersExceeded`] when the table carries more layers
    /// than one attribute holds; layers are never dropped silently.
    pub fn quantize_vertex_domain(&self) -> Result<Self, MaterialError> {
        let (packed_weights, packed_layers, slots) = self.apportion_vertex()?;
        let mut pairs: [(u8, u16); TERRAIN_MATERIAL_VERTEX_LAYERS] =
            [(0u8, 0u16); TERRAIN_MATERIAL_VERTEX_LAYERS];
        for slot in 0..slots {
            pairs[slot] = (packed_layers[slot], u16::from(packed_weights[slot]) * 257);
        }
        for slot in 1..slots {
            let mut cursor = slot;
            while cursor > 0 && pairs[cursor].0 < pairs[cursor - 1].0 {
                pairs.swap(cursor, cursor - 1);
                cursor -= 1;
            }
        }
        let mut layers = allocate(slots)?;
        let mut weights = allocate(slots)?;
        for (layer, weight) in pairs.iter().take(slots) {
            layers.push(*layer);
            weights.push(*weight);
        }
        Self::new(&layers, &weights)
    }

    /// Packs the table into one GPU vertex attribute.
    ///
    /// Weights are put in descending order, ties by ascending layer index, and
    /// apportioned onto [`MATERIAL_PACKED_WEIGHT_ONE`], so the packed sum is
    /// always 255.
    ///
    /// # Errors
    ///
    /// [`MaterialError::VertexLayersExceeded`] when the table carries more than
    /// [`TERRAIN_MATERIAL_VERTEX_LAYERS`] layers. Layers are never dropped
    /// silently: callers that want a projection must quantise first.
    pub fn pack(&self) -> Result<MaterialPackedVertex, MaterialError> {
        let (weights, layers, slots) = self.apportion_vertex()?;
        Ok(MaterialPackedVertex {
            weights,
            layers,
            slots: slots as u8,
        })
    }

    /// The packed weights, packed layers and slot count of one attribute.
    fn apportion_vertex(
        &self,
    ) -> Result<
        (
            [u8; TERRAIN_MATERIAL_VERTEX_LAYERS],
            [u8; TERRAIN_MATERIAL_VERTEX_LAYERS],
            usize,
        ),
        MaterialError,
    > {
        let count = self.weights.len();
        if count > TERRAIN_MATERIAL_VERTEX_LAYERS {
            return Err(MaterialError::VertexLayersExceeded);
        }
        // Descending weight, ties by ascending layer index: a stable insertion
        // sort over the already-ascending layer column.
        let mut order = [0usize; TERRAIN_MATERIAL_VERTEX_LAYERS];
        for (slot, entry) in order.iter_mut().enumerate().take(count) {
            *entry = slot;
        }
        for slot in 1..count {
            let mut cursor = slot;
            while cursor > 0 && self.weights[order[cursor]] > self.weights[order[cursor - 1]] {
                order.swap(cursor, cursor - 1);
                cursor -= 1;
            }
        }
        let total = u64::from(MATERIAL_WEIGHT_ONE);
        let scale = u64::from(MATERIAL_PACKED_WEIGHT_ONE);
        let mut weights = [0u8; TERRAIN_MATERIAL_VERTEX_LAYERS];
        let mut remainders = [0u64; TERRAIN_MATERIAL_VERTEX_LAYERS];
        let mut assigned = 0u32;
        for slot in 0..count {
            let numerator = u64::from(self.weights[order[slot]]) * scale;
            let packed = numerator / total;
            weights[slot] = packed as u8;
            remainders[slot] = numerator % total;
            assigned += packed as u32;
        }
        let mut used = [false; TERRAIN_MATERIAL_VERTEX_LAYERS];
        let mut leftover = u32::from(MATERIAL_PACKED_WEIGHT_ONE) - assigned;
        while leftover > 0 {
            let mut best = usize::MAX;
            for slot in 0..count {
                if used[slot] {
                    continue;
                }
                let better = match best {
                    usize::MAX => true,
                    current => remainders[slot] > remainders[current],
                };
                if better {
                    best = slot;
                }
            }
            if best == usize::MAX {
                break;
            }
            used[best] = true;
            weights[best] = weights[best].saturating_add(1);
            leftover -= 1;
        }
        let mut layers = [0u8; TERRAIN_MATERIAL_VERTEX_LAYERS];
        for slot in 0..count {
            layers[slot] = self.layers[order[slot]];
        }
        Ok((weights, layers, count))
    }
}

/// One compact vertex attribute: four `u8` weights and four layer indices.
///
/// The layout is eight bytes, weights first, then layers, both in slot order:
///
/// ```text
/// byte 0   1   2   3   4   5   6   7
///      w0  w1  w2  w3  l0  l1  l2  l3
/// ```
///
/// Weights sum to [`MATERIAL_PACKED_WEIGHT_ONE`], and slots past
/// [`Self::slots`] are zero. A `u8` weight `w` decodes to the `u16` weight
/// `w * 257`, which is the unique multiple of 257 mapping 255 onto
/// [`MATERIAL_WEIGHT_ONE`]; that makes the round trip bitwise for canonical
/// tables.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialPackedVertex {
    weights: [u8; TERRAIN_MATERIAL_VERTEX_LAYERS],
    layers: [u8; TERRAIN_MATERIAL_VERTEX_LAYERS],
    slots: u8,
}

impl MaterialPackedVertex {
    /// Rebuilds an attribute from the parts a loader read back.
    ///
    /// The parts are stored as read, so a corrupt stream keeps its corruption
    /// until [`Self::decode`] rejects it; that makes this the only way to build
    /// an attribute that is not the output of [`MaterialWeights::pack`].
    pub const fn from_parts(
        weights: [u8; TERRAIN_MATERIAL_VERTEX_LAYERS],
        layers: [u8; TERRAIN_MATERIAL_VERTEX_LAYERS],
        slots: u8,
    ) -> Self {
        Self {
            weights,
            layers,
            slots,
        }
    }

    /// The four packed weights, slot order.
    pub const fn weights(&self) -> [u8; TERRAIN_MATERIAL_VERTEX_LAYERS] {
        self.weights
    }

    /// The four packed layer indices, slot order.
    pub const fn layers(&self) -> [u8; TERRAIN_MATERIAL_VERTEX_LAYERS] {
        self.layers
    }

    /// The number of occupied slots, `1..=`[`TERRAIN_MATERIAL_VERTEX_LAYERS`].
    pub const fn slots(&self) -> u8 {
        self.slots
    }

    /// A bit mask of the layers present, bit `i` standing for catalog index `i`.
    pub const fn layer_mask(&self) -> u8 {
        let mut mask = 0u8;
        let mut slot = 0usize;
        while slot < TERRAIN_MATERIAL_VERTEX_LAYERS {
            if slot < self.slots as usize {
                mask |= 1 << self.layers[slot];
            }
            slot += 1;
        }
        mask
    }

    /// The bytes of the attribute, ready to upload.
    pub const fn to_bytes(&self) -> [u8; TERRAIN_MATERIAL_VERTEX_BYTES as usize] {
        [
            self.weights[0],
            self.weights[1],
            self.weights[2],
            self.weights[3],
            self.layers[0],
            self.layers[1],
            self.layers[2],
            self.layers[3],
        ]
    }

    /// Decodes the attribute back into a validated weight table.
    ///
    /// # Errors
    ///
    /// [`MaterialError::InvalidVertexAttribute`] when the slot count or a layer
    /// index is out of range, [`MaterialError::WeightSumNotOne`] when the packed
    /// weights do not sum to 255 (the attribute was not produced by
    /// [`MaterialWeights::pack`]), and [`MaterialError::AllocationFailed`] when
    /// the output cannot be allocated.
    pub fn decode(&self) -> Result<MaterialWeights, MaterialError> {
        let slots = usize::from(self.slots);
        if slots == 0 || slots > TERRAIN_MATERIAL_VERTEX_LAYERS {
            return Err(MaterialError::InvalidVertexAttribute);
        }
        let mut sum = 0u32;
        for slot in 0..slots {
            if MaterialLayer::from_index(self.layers[slot]).is_none() {
                return Err(MaterialError::InvalidVertexAttribute);
            }
            sum += u32::from(self.weights[slot]);
        }
        if sum != u32::from(MATERIAL_PACKED_WEIGHT_ONE) {
            return Err(MaterialError::WeightSumNotOne);
        }
        let mut pairs: [(u8, u16); TERRAIN_MATERIAL_VERTEX_LAYERS] =
            [(0u8, 0u16); TERRAIN_MATERIAL_VERTEX_LAYERS];
        for (slot, pair) in pairs.iter_mut().enumerate().take(slots) {
            *pair = (self.layers[slot], u16::from(self.weights[slot]) * 257);
        }
        // The packed order is by weight; the table order is by layer.
        for slot in 1..slots {
            let mut cursor = slot;
            while cursor > 0 && pairs[cursor].0 < pairs[cursor - 1].0 {
                pairs.swap(cursor, cursor - 1);
                cursor -= 1;
            }
        }
        let mut layers = allocate(slots)?;
        let mut weights = allocate(slots)?;
        for (layer, weight) in pairs.iter().take(slots) {
            if *weight == 0 {
                continue;
            }
            layers.push(*layer);
            weights.push(*weight);
        }
        MaterialWeights::new(&layers, &weights)
    }
}

/// An ordered, validated layer table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialLayerSet {
    rules: Vec<MaterialLayerRule>,
}

/// The shipped default layer table, as catalog-index/slope/height tuples.
///
/// Order is ascending by layer index. Every rule spans the full height band or a
/// height band, and the union of the slope bands covers all 256 buckets for every
/// height in the accepted range, so no sample is left without a layer.
pub const DEFAULT_MATERIAL_RULE_SPECS: [(u8, u16, u16, i64, i64); 5] = [
    // Rock: everything steeper than bucket 96, at any height.
    (
        0,
        96,
        256,
        MATERIAL_HEIGHT_MIN_MM,
        MATERIAL_HEIGHT_MAX_MM + 1,
    ),
    // Soil: bucket [64, 160) and the mid altitude band.
    (1, 64, 160, 100, 1_500),
    // Sand: bucket [0, 96) below 100 mm.
    (2, 0, 96, MATERIAL_HEIGHT_MIN_MM, 100),
    // Snow: bucket [0, 224) at and above 1500 mm.
    (3, 0, 224, 1_500, MATERIAL_HEIGHT_MAX_MM + 1),
    // Grass: bucket [0, 96) and the mid altitude band.
    (4, 0, 96, 100, 1_500),
];

impl MaterialLayerSet {
    /// A validated layer table.
    ///
    /// # Errors
    ///
    /// [`MaterialError::EmptyLayerTable`] for no rules,
    /// [`MaterialError::TooManyLayers`] past
    /// [`TERRAIN_MATERIAL_MAX_LAYERS`], [`MaterialError::UnsortedLayerTable`]
    /// when the rows are not ascending by layer index and
    /// [`MaterialError::DuplicateLayer`] when a layer repeats.
    pub fn new(rules: &[MaterialLayerRule]) -> Result<Self, MaterialError> {
        if rules.is_empty() {
            return Err(MaterialError::EmptyLayerTable);
        }
        if rules.len() > TERRAIN_MATERIAL_MAX_LAYERS {
            return Err(MaterialError::TooManyLayers);
        }
        for (index, rule) in rules.iter().enumerate() {
            if index > 0 {
                let previous = rules[index - 1].layer().index();
                if rule.layer().index() == previous {
                    return Err(MaterialError::DuplicateLayer);
                }
                if rule.layer().index() < previous {
                    return Err(MaterialError::UnsortedLayerTable);
                }
            }
        }
        let mut stored = allocate(rules.len())?;
        stored.extend_from_slice(rules);
        Ok(Self { rules: stored })
    }

    /// The shipped table: rock, soil, sand, snow and grass.
    ///
    /// # Errors
    ///
    /// [`MaterialError::AllocationFailed`] when the table cannot be allocated.
    /// The specs themselves are validated constants, so no other error is
    /// reachable here.
    pub fn shipped() -> Result<Self, MaterialError> {
        let mut rules = allocate(DEFAULT_MATERIAL_RULE_SPECS.len())?;
        for (layer, slope_min, slope_max, height_min, height_max) in DEFAULT_MATERIAL_RULE_SPECS {
            let Some(kind) = MaterialLayer::from_index(layer) else {
                return Err(MaterialError::InvalidLayerIndex);
            };
            let slope = SlopeBand::new(slope_min, slope_max)?;
            let height = HeightBand::new(height_min, height_max)?;
            rules.push(MaterialLayerRule::new(
                kind,
                slope,
                height,
                MATERIAL_WEIGHT_ONE,
            )?);
        }
        Self::new(&rules)
    }

    /// The rules, ascending by layer index.
    pub fn rules(&self) -> &[MaterialLayerRule] {
        &self.rules
    }

    /// The number of rules, which is the layer count of the set.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether the set has no rule. Always `false` for a built set.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Whether every rule scores the same on both representations.
    pub fn representation_invariant(&self) -> bool {
        self.rules.iter().all(|rule| {
            rule.scale_q16(RegionRepresentation::Heightfield)
                == rule.scale_q16(RegionRepresentation::DualContouring)
        })
    }

    /// Fails when a switch of representation would change the weights.
    ///
    /// # Errors
    ///
    /// [`MaterialError::RepresentationScaleMismatch`] when a rule's scales differ.
    pub fn validate_representation_invariance(&self) -> Result<(), MaterialError> {
        if self.representation_invariant() {
            Ok(())
        } else {
            Err(MaterialError::RepresentationScaleMismatch)
        }
    }

    /// Derives the weight table of one sample.
    ///
    /// Matching rules contribute their representation scale as a score; the
    /// weights are the largest-remainder apportionment of
    /// [`MATERIAL_WEIGHT_ONE`] over those scores, so they sum to exactly
    /// [`MATERIAL_WEIGHT_ONE`] with no rescale and no rounding drift.
    ///
    /// # Errors
    ///
    /// [`MaterialError::NoLayerMatched`] when no rule accepts the sample,
    /// [`MaterialError::ZeroWeightSum`] when the matching rules all score zero,
    /// plus the [`MaterialWeights::new`] validation errors.
    pub fn derive(&self, sample: MaterialSample) -> Result<MaterialWeights, MaterialError> {
        let mut layers = [0u8; TERRAIN_MATERIAL_MAX_LAYERS];
        let mut scores = [0u16; TERRAIN_MATERIAL_MAX_LAYERS];
        let mut count = 0usize;
        let mut total = 0u64;
        for rule in &self.rules {
            if !rule.matches(sample) {
                continue;
            }
            layers[count] = rule.layer().index();
            scores[count] = rule.scale_q16(sample.representation);
            total += u64::from(scores[count]);
            count += 1;
        }
        if count == 0 {
            return Err(MaterialError::NoLayerMatched);
        }
        if total == 0 {
            return Err(MaterialError::ZeroWeightSum);
        }
        // The apportionment is the module's one normalisation routine, so a
        // derived table and an explicitly normalised one can never disagree.
        MaterialWeights::normalize(&layers[..count], &scores[..count])
    }

    /// The work one batch of `vertices` samples costs.
    ///
    /// # Errors
    ///
    /// [`MaterialError::CostOverflow`] when a product does not fit.
    pub fn estimate(&self, vertices: u64) -> Result<MaterialWork, MaterialError> {
        MaterialWork::estimate(self.rules.len(), vertices)
    }

    /// Derives a whole vertex batch under a fail-closed budget.
    ///
    /// The budget is checked before the first output element is allocated, and
    /// sample order only decides output order: element `i` depends on sample `i`
    /// alone, so two batches of the same samples in a different order carry the
    /// same attributes at permuted positions.
    ///
    /// # Errors
    ///
    /// [`MaterialError::LayerBudgetExceeded`], [`MaterialError::VertexBudgetExceeded`],
    /// [`MaterialError::WeightBudgetExceeded`], [`MaterialError::WorkBudgetExceeded`],
    /// [`MaterialError::CostOverflow`], [`MaterialError::AllocationFailed`] and
    /// every [`Self::derive`] error.
    pub fn derive_batch(
        &self,
        samples: &[MaterialSample],
        budget: MaterialBudget,
    ) -> Result<MaterialBatch, MaterialError> {
        let vertices = u64::try_from(samples.len()).map_err(|_| MaterialError::CostOverflow)?;
        let work = self.estimate(vertices)?;
        work.admits(budget)?;
        let mut packed = allocate(samples.len())?;
        for sample in samples {
            packed.push(self.derive(*sample)?.pack()?);
        }
        Ok(MaterialBatch {
            vertices: packed,
            work,
        })
    }
}

/// The four fail-closed budgets of one material derivation.
///
/// Every field is checked before the first allocation of a batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialBudget {
    /// Largest accepted layer count of the set.
    pub max_layers: u32,
    /// Largest accepted vertex count.
    pub max_vertices: u64,
    /// Largest accepted packed weight byte count.
    pub max_weight_bytes: u64,
    /// Largest accepted work-unit count.
    pub max_work: u64,
}

impl MaterialBudget {
    /// A budget with the given limits.
    pub const fn new(
        max_layers: u32,
        max_vertices: u64,
        max_weight_bytes: u64,
        max_work: u64,
    ) -> Self {
        Self {
            max_layers,
            max_vertices,
            max_weight_bytes,
            max_work,
        }
    }

    /// The budget a single tile of the shipped layer set needs, with one vertex
    /// of slack: eight layers, 65_536 vertices, 512 KiB of weights and the work
    /// of deriving them.
    pub const fn tile() -> Self {
        Self {
            max_layers: TERRAIN_MATERIAL_MAX_LAYERS as u32,
            max_vertices: 65_536,
            max_weight_bytes: 524_288,
            max_work: 65_536 * (TERRAIN_MATERIAL_MAX_LAYERS as u64 + 1),
        }
    }
}

/// The predicted cost of one material batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialWork {
    vertices: u64,
    layers: u64,
    weight_bytes: u64,
    work_units: u64,
}

impl MaterialWork {
    /// The cost of deriving `vertices` samples with `layers` rules.
    ///
    /// One work unit is one rule/sample pair, so the estimate is
    /// `vertices * (layers + 1)`: the extra unit is the normalisation pass.
    ///
    /// # Errors
    ///
    /// [`MaterialError::CostOverflow`] when a product does not fit.
    pub fn estimate(layers: usize, vertices: u64) -> Result<Self, MaterialError> {
        let layers = u64::try_from(layers).map_err(|_| MaterialError::CostOverflow)?;
        let weight_bytes = vertices
            .checked_mul(TERRAIN_MATERIAL_VERTEX_BYTES)
            .ok_or(MaterialError::CostOverflow)?;
        let per_vertex = layers.checked_add(1).ok_or(MaterialError::CostOverflow)?;
        let work_units = vertices
            .checked_mul(per_vertex)
            .ok_or(MaterialError::CostOverflow)?;
        Ok(Self {
            vertices,
            layers,
            weight_bytes,
            work_units,
        })
    }

    /// The vertex count.
    pub const fn vertices(self) -> u64 {
        self.vertices
    }

    /// The layer count.
    pub const fn layers(self) -> u64 {
        self.layers
    }

    /// The packed weight byte count.
    pub const fn weight_bytes(self) -> u64 {
        self.weight_bytes
    }

    /// The work-unit count.
    pub const fn work_units(self) -> u64 {
        self.work_units
    }

    /// Fails when the work exceeds `budget`.
    ///
    /// # Errors
    ///
    /// One error per exceeded field, checked layers first, then vertices, then
    /// bytes, then work.
    pub fn admits(self, budget: MaterialBudget) -> Result<(), MaterialError> {
        if self.layers > u64::from(budget.max_layers) {
            return Err(MaterialError::LayerBudgetExceeded);
        }
        if self.vertices > budget.max_vertices {
            return Err(MaterialError::VertexBudgetExceeded);
        }
        if self.weight_bytes > budget.max_weight_bytes {
            return Err(MaterialError::WeightBudgetExceeded);
        }
        if self.work_units > budget.max_work {
            return Err(MaterialError::WorkBudgetExceeded);
        }
        Ok(())
    }
}

/// A derived batch of packed vertex attributes, in sample order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialBatch {
    vertices: Vec<MaterialPackedVertex>,
    work: MaterialWork,
}

impl MaterialBatch {
    /// The attributes, in sample order.
    pub fn vertices(&self) -> &[MaterialPackedVertex] {
        &self.vertices
    }

    /// The predicted cost the batch was admitted under.
    pub const fn work(&self) -> MaterialWork {
        self.work
    }

    /// Appends the attribute bytes to `out`.
    ///
    /// # Errors
    ///
    /// [`MaterialError::CostOverflow`] when the byte count does not fit a
    /// `usize`, [`MaterialError::AllocationFailed`] when `out` cannot grow.
    pub fn write_bytes(&self, out: &mut Vec<u8>) -> Result<(), MaterialError> {
        let bytes =
            usize::try_from(self.work.weight_bytes).map_err(|_| MaterialError::CostOverflow)?;
        out.try_reserve_exact(bytes)
            .map_err(|_| MaterialError::AllocationFailed)?;
        for vertex in &self.vertices {
            out.extend_from_slice(&vertex.to_bytes());
        }
        Ok(())
    }
}
