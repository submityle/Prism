//! Deterministic CPU wind field and brush/collision interaction for scatter.
//!
//! The module owns a *derived* presentation overlay, never scene truth: source
//! membership, positions and cache keys come from [`crate::scatter`] or a
//! density field. Wind is an author-parameterized integer fixed-point field
//! sampled at instance origins; the interaction overlay is a transient local
//! deformation that can be restored to the wind baseline bit-exactly.
//!
//! ## Determinism and the zero-wind identity
//!
//! Velocity is millimetres per second, tilt is milli-degrees, offsets are
//! integer millimetres and strength is UNORM16. Sampling uses only the crate's
//! stable PCG hash, integer division and a quantized periodic gust envelope, so
//! replaying a recorded `(config, time, instances)` input yields identical bits
//! on every platform. A field whose base speed, gust and turbulence amplitudes
//! are all zero produces exactly [`ScatterWindPose::still`] for every instance:
//! the identity pose is the regression baseline for consumers that add wind on
//! top of unmodified scatter output.
//!
//! ## Cost and budgets
//!
//! [`ScatterWindField::sample`] allocates nothing and cannot panic. Generation
//! reserves the single output `Vec` fallibly and checks instance count, payload
//! capacity and logical work *before* that reservation. Interaction application
//! mutates the existing output in place and charges `instances × interactions`
//! logical distance tests before the first write, so an over-budget request
//! fails closed with no partial result and no silent truncation.
//!
//! This is not a physical wind simulation, not a GPU path and not a renderer
//! contract. It does not own scene entities, joint chains, cloth, collision
//! response, persistence or frame scheduling.

use alloc::{sync::Arc, vec::Vec};
use core::{fmt, mem::size_of};

use crate::{pcg_hash_u32, ScatterCandidateKey, ScatterPoint};

/// Revision of the wind field, pose and interaction arithmetic.
pub const SCATTER_WIND_VERSION: u32 = 1;

/// Milli-degrees per radian, used by the small-angle bend projection.
///
/// The bend length is `height × tilt / MILLI_DEGREES_PER_RADIAN`, i.e. the
/// first-order tangent of a rigid stem leaning by the given angle. It is a
/// quantized approximation, not a deformation solve.
pub const MILLI_DEGREES_PER_RADIAN: i64 = 57_296;

/// Logical probe units charged for one instance pose.
///
/// One sample reads two turbulence channels, each covering eight spatial
/// corners in two time slices. CPU instructions, cache misses and the gust
/// envelope are not individually metered.
pub const POSE_WORK_PER_INSTANCE: u64 = 32;

const Q16_ONE: i64 = 65_536;

/// A horizontal wind vector and its normalized strength at one point/time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindSample {
    /// X/Y/Z velocity in millimetres per second; Y is always zero.
    pub velocity_mm_s: [i32; 3],
    /// UNORM16 horizontal speed relative to the field's configured maximum.
    pub strength01: u16,
}

impl WindSample {
    /// Calm air: zero velocity and zero strength.
    pub const STILL: Self = Self {
        velocity_mm_s: [0; 3],
        strength01: 0,
    };

    /// Reports whether this sample is exactly the calm-air sample.
    pub fn is_still(self) -> bool {
        self.velocity_mm_s == [0; 3] && self.strength01 == 0
    }
}

/// Author-supplied wind parameters; every field participates in identity.
///
/// The direction is given in thousandths of a unit vector (`[1000, 0]` is +X)
/// and is normalized once by [`ScatterWindField::new`], never per sample.
/// Amplitudes are millimetres per second, distances millimetres and the period
/// milliseconds. A configuration is valid to describe zero wind; it stays a
/// complete cache identity either way.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScatterWindConfig {
    /// Namespace for gust phase, gust travel and both turbulence channels.
    pub seed: u64,
    /// Caller recipe revision, independent of [`SCATTER_WIND_VERSION`].
    pub version: u32,
    /// Horizontal direction in thousandths; must not be `[0, 0]`.
    pub direction_milli: [i32; 2],
    /// Steady horizontal speed in millimetres per second.
    pub base_speed_mm_s: u32,
    /// Peak gust excursion about the steady speed, in millimetres per second.
    pub gust_amplitude_mm_s: u32,
    /// Gust period in milliseconds; also the turbulence time cell.
    pub gust_period_ms: u32,
    /// Turbulence amplitude in millimetres per second.
    pub turbulence_amplitude_mm_s: u32,
    /// Turbulence value-noise cell size in millimetres.
    pub turbulence_cell_mm: u32,
    /// World Y of the ground plane the height attenuation is measured from.
    pub ground_height_mm: i64,
    /// Height above ground at which wind reaches full strength; must be positive.
    pub height_attenuation_mm: u32,
}

/// Validated wind field; construction normalizes and bounds every input.
///
/// Copy and comparable by value, so it can be embedded in derived cache keys
/// without a digest. It holds no allocation and no interior mutability.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScatterWindField {
    config: ScatterWindConfig,
    direction_milli: [i32; 2],
    max_speed_mm_s: u32,
}

impl ScatterWindField {
    /// Validates and normalizes author parameters without allocating.
    ///
    /// The direction is scaled to thousandths of a unit vector (rounding half
    /// up); a degenerate round-to-zero keeps the dominant axis at ±1000. The
    /// maximum speed is the sum of the three amplitudes, saturated, and bounds
    /// both [`Self::sample`] and [`WindSample::strength01`].
    pub fn new(config: ScatterWindConfig) -> Result<Self, ScatterWindError> {
        if config.direction_milli == [0, 0] {
            return Err(ScatterWindError::InvalidDirection);
        }
        if config.gust_period_ms == 0 {
            return Err(ScatterWindError::InvalidGustPeriod);
        }
        if config.turbulence_amplitude_mm_s != 0 && config.turbulence_cell_mm == 0 {
            return Err(ScatterWindError::InvalidTurbulenceCell);
        }
        if config.height_attenuation_mm == 0 {
            return Err(ScatterWindError::InvalidHeightAttenuation);
        }
        let dx = i128::from(config.direction_milli[0]);
        let dz = i128::from(config.direction_milli[1]);
        let length = isqrt_u128((dx * dx + dz * dz) as u128).max(1) as i128;
        let mut direction = [
            ((dx * 2000 + length) / (2 * length)) as i32,
            ((dz * 2000 + length) / (2 * length)) as i32,
        ];
        if direction == [0, 0] {
            let (x, z) = (config.direction_milli[0], config.direction_milli[1]);
            direction = if x.unsigned_abs() >= z.unsigned_abs() {
                [x.signum() * 1000, 0]
            } else {
                [0, z.signum() * 1000]
            };
        }
        let max_speed = u64::from(config.base_speed_mm_s)
            + u64::from(config.gust_amplitude_mm_s)
            + u64::from(config.turbulence_amplitude_mm_s);
        let max_speed_mm_s = u32::try_from(max_speed).unwrap_or(u32::MAX);
        Ok(Self {
            config,
            direction_milli: direction,
            max_speed_mm_s,
        })
    }

    /// Complete author parameters, including fields that describe zero wind.
    pub fn config(self) -> ScatterWindConfig {
        self.config
    }

    /// Normalized horizontal direction in thousandths of a unit vector.
    pub fn direction_milli(self) -> [i32; 2] {
        self.direction_milli
    }

    /// Sum of all configured amplitudes; the zero-wind fast path is `0`.
    pub fn max_speed_mm_s(self) -> u32 {
        self.max_speed_mm_s
    }

    /// Samples wind at a world point and integer time; never allocates/panics.
    ///
    /// The height attenuation ramps strength linearly from zero at the ground
    /// plane to full strength at `height_attenuation_mm`; at or above that
    /// height only the amplitudes matter. Gusts travel along the wind direction
    /// with one wavelength per configured period at maximum speed, so a gust
    /// front sweeps the field instead of pulsing everywhere in phase.
    pub fn sample(self, point_mm: [i64; 3], time_ms: u64) -> WindSample {
        if self.max_speed_mm_s == 0 {
            return WindSample::STILL;
        }
        let height_q16 = self.height_q16(point_mm[1]);
        if height_q16 == 0 {
            return WindSample::STILL;
        }
        let gust_q16 = if self.config.gust_amplitude_mm_s == 0 {
            0
        } else {
            self.gust_q16(point_mm, time_ms)
        };
        let (noise_x, noise_z) = if self.config.turbulence_amplitude_mm_s == 0 {
            (0, 0)
        } else {
            let cell = self.config.turbulence_cell_mm;
            let time_cell = self.config.gust_period_ms;
            (
                value_noise_q16(cell, point_mm, time_ms, time_cell, 0x7831_0000_0000_0001),
                value_noise_q16(cell, point_mm, time_ms, time_cell, 0x7a31_0000_0000_0002),
            )
        };
        let base = i64::from(self.config.base_speed_mm_s);
        let gust = i64::from(self.config.gust_amplitude_mm_s) * gust_q16 / Q16_ONE;
        let turbulence = i64::from(self.config.turbulence_amplitude_mm_s);
        let speed_x =
            ((base + gust + turbulence * noise_x / Q16_ONE) * height_q16 / Q16_ONE).max(0);
        let speed_z =
            ((base + gust + turbulence * noise_z / Q16_ONE) * height_q16 / Q16_ONE).max(0);
        let vx = i64::from(self.direction_milli[0]) * speed_x / 1000;
        let vz = i64::from(self.direction_milli[1]) * speed_z / 1000;
        let magnitude = isqrt_u128(mag_sq([vx, vz])) as i64;
        let limit = i64::from(self.max_speed_mm_s);
        let strength01 = if limit == 0 {
            0
        } else {
            ((magnitude * i64::from(u16::MAX)) / limit).min(i64::from(u16::MAX)) as u16
        };
        WindSample {
            velocity_mm_s: [saturate_i32(vx), 0, saturate_i32(vz)],
            strength01,
        }
    }

    fn height_q16(self, y_mm: i64) -> i64 {
        let height = y_mm.saturating_sub(self.config.ground_height_mm);
        if height <= 0 {
            return 0;
        }
        let ramp = i64::from(self.config.height_attenuation_mm);
        if height >= ramp {
            Q16_ONE
        } else {
            height * Q16_ONE / ramp
        }
    }

    fn gust_q16(self, point_mm: [i64; 3], time_ms: u64) -> i64 {
        let period = u64::from(self.config.gust_period_ms);
        let phase_ms = time_ms % period;
        let base_phase = (phase_ms as i64) * Q16_ONE / (period as i64);
        gust_wave_q16(base_phase + self.gust_phase_offset(point_mm))
    }

    /// Gust phase delay along the wind direction for one wavelength per period.
    fn gust_phase_offset(self, point_mm: [i64; 3]) -> i64 {
        let travel = point_mm[0]
            .saturating_mul(i64::from(self.direction_milli[0]))
            .saturating_add(point_mm[2].saturating_mul(i64::from(self.direction_milli[1])))
            / 1000;
        let period = u64::from(self.config.gust_period_ms);
        let wavelength = period
            .saturating_mul(u64::from(self.max_speed_mm_s.max(1)))
            .saturating_div(1000)
            .max(1);
        let wavelength = i64::try_from(wavelength).unwrap_or(i64::MAX);
        travel.rem_euclid(wavelength) * Q16_ONE / wavelength
    }
}

/// Per-instance rigidity inputs used to translate wind load into a pose.
///
/// `height_mm` is the leaning lever arm, `mass_g` the inertial resistance and
/// `compliance01` the authored softness in UNORM16. They are presentation
/// parameters owned by the caller; the kernel never infers them from geometry.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScatterWindInstance {
    /// Stable structural identity copied from the source scatter point.
    pub key: ScatterCandidateKey,
    /// World origin of the instance in signed integer millimetres.
    pub position_mm: [i64; 3],
    /// Lever arm used for the bend offset.
    pub height_mm: u32,
    /// Inertial resistance in grams; must be positive.
    pub mass_g: u32,
    /// Authored softness in UNORM16; `0` is rigid.
    pub compliance01: u16,
}

impl ScatterWindInstance {
    /// Validates the positive mass and copies the remaining parameters.
    pub fn new(
        key: ScatterCandidateKey,
        position_mm: [i64; 3],
        height_mm: u32,
        mass_g: u32,
        compliance01: u16,
    ) -> Result<Self, ScatterWindError> {
        if mass_g == 0 {
            return Err(ScatterWindError::InvalidInstanceMass);
        }
        Ok(Self {
            key,
            position_mm,
            height_mm,
            mass_g,
            compliance01,
        })
    }

    /// Builds an instance from a source scatter point with zero compliance.
    pub fn from_point(
        point: ScatterPoint,
        height_mm: u32,
        mass_g: u32,
        compliance01: u16,
    ) -> Result<Self, ScatterWindError> {
        Self::new(
            point.key,
            point.position_mm,
            height_mm,
            mass_g,
            compliance01,
        )
    }
}

/// Pose limits and the sampled time; all fields are part of the cache identity.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScatterWindPoseConfig {
    /// Sample time in milliseconds; not a monotonic clock contract.
    pub time_ms: u64,
    /// Hard clamp of the lean magnitude in milli-degrees; at most 90 000.
    pub max_tilt_milli_deg: u32,
    /// Mass at which full wind yields half of `max_tilt_milli_deg`.
    pub reference_mass_g: u32,
    /// Hard clamp of the bend offset length in millimetres (`0` disables it).
    pub max_bend_mm: u32,
}

impl ScatterWindPoseConfig {
    fn validate(self) -> Result<Self, ScatterWindError> {
        if self.reference_mass_g == 0 {
            return Err(ScatterWindError::InvalidReferenceMass);
        }
        if self.max_tilt_milli_deg > 90_000 {
            return Err(ScatterWindError::InvalidMaxTilt);
        }
        Ok(self)
    }
}

/// Lean and bend of one instance in a single layer (wind, interaction, total).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindPose {
    /// Lean components in the XZ plane, milli-degrees toward +X and +Z.
    ///
    /// The vector magnitude is the lean angle; its direction is the lean side.
    /// It is a quantized lean, not an Euler rotation or a deformation solve.
    pub tilt_milli_deg: [i32; 2],
    /// Displacement of the instance tip from its origin, in millimetres.
    pub bend_offset_mm: [i64; 3],
    /// Wind strength (wind layer) or local interaction load (overlay layer).
    pub strength01: u16,
}

impl ScatterWindPose {
    /// The identity pose: no lean, no offset, no load.
    pub const fn still() -> Self {
        Self {
            tilt_milli_deg: [0; 2],
            bend_offset_mm: [0; 3],
            strength01: 0,
        }
    }

    /// Reports whether this pose is bit-identical to [`Self::still`].
    pub fn is_still(self) -> bool {
        self.tilt_milli_deg == [0; 2] && self.bend_offset_mm == [0; 3] && self.strength01 == 0
    }

    /// Lean magnitude in milli-degrees.
    pub fn tilt_magnitude_milli_deg(self) -> i32 {
        saturate_i32(isqrt_u128(mag_sq([
            i64::from(self.tilt_milli_deg[0]),
            i64::from(self.tilt_milli_deg[1]),
        ])) as i64)
    }

    /// Euclidean length of the bend offset in millimetres.
    pub fn bend_magnitude_mm(self) -> i64 {
        isqrt_u128(volume_sq(self.bend_offset_mm)) as i64
    }
}

/// One instance's wind baseline, interaction overlay and combined pose.
///
/// The baseline field is kept so an interaction can be restored without
/// resampling the wind and without a second backing buffer: `combined` is
/// always recomputed from `wind + interaction` under the same clamps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindInstancePose {
    /// Stable structural identity; output order is ascending key order.
    pub key: ScatterCandidateKey,
    /// World origin in signed integer millimetres.
    pub position_mm: [i64; 3],
    /// Lever arm used for the bend offset.
    pub height_mm: u32,
    /// Inertial resistance in grams.
    pub mass_g: u32,
    /// Authored softness in UNORM16.
    pub compliance01: u16,
    /// Wind-only baseline pose, unaffected by any interaction.
    pub wind: ScatterWindPose,
    /// Local deformation accumulated from the applied interactions.
    pub interaction: ScatterWindPose,
    /// `wind + interaction`, clamped once by the pose configuration.
    pub combined: ScatterWindPose,
}

/// Complete structural identity of one wind/interaction result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScatterWindCacheKey {
    /// Wind algorithm revision, independent of the author recipe revision.
    pub wind_version: u32,
    /// Complete author wind recipe, compared by value.
    pub field: ScatterWindField,
    /// Pose limits and sampled time.
    pub pose: ScatterWindPoseConfig,
    /// Complete applied interaction list, or `None` for the wind baseline.
    pub interactions: Option<ScatterInteractionSet>,
}

/// Derived wind/interaction output; no partial result escapes on an error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScatterWindOutput {
    /// Poses in ascending [`ScatterCandidateKey`] order, never caller order.
    pub instances: Vec<ScatterWindInstancePose>,
    /// Inputs needed to validate, rebuild or invalidate this derived cache.
    pub cache_key: ScatterWindCacheKey,
    /// Number of wind samples taken, one per instance.
    pub instance_samples: u64,
    /// Logical wind sampling work (`instance_samples × POSE_WORK_PER_INSTANCE`).
    pub pose_work: u64,
}

impl ScatterWindOutput {
    /// Number of posed instances.
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// Reports whether this result contains no posed instance.
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Applies interactions in place, replacing any previously applied set.
    ///
    /// Work is charged as `instances × interactions` before the first write and
    /// each instance accumulates the same interaction list in canonical id
    /// order, so caller order never changes a pose. Out-of-range instances are
    /// left bit-identical to their wind baseline. The call allocates nothing;
    /// the only shared-state change is a `Vec`-free Arc clone in the cache key.
    pub fn apply_interactions(
        &mut self,
        interactions: &ScatterInteractionSet,
        budget: ScatterWindBudget,
    ) -> Result<(), ScatterWindError> {
        let count = interactions.interactions().len();
        if count > budget.max_interactions {
            return Err(ScatterWindError::InteractionBudgetExceeded {
                required: count,
                limit: budget.max_interactions,
            });
        }
        let required = work_for(self.instances.len(), count)?;
        if required > budget.max_interaction_work {
            return Err(ScatterWindError::InteractionWorkBudgetExceeded {
                required,
                limit: budget.max_interaction_work,
            });
        }
        let pose = self.cache_key.pose;
        for instance in &mut self.instances {
            let overlay = interaction_pose(instance, interactions, pose);
            instance.interaction = overlay;
            instance.combined = combined_pose(instance.wind, overlay, pose);
        }
        self.cache_key.interactions = Some(interactions.clone());
        Ok(())
    }

    /// Restores every instance to its wind baseline without resampling wind.
    ///
    /// The combined pose is assigned from the retained baseline, not obtained by
    /// subtracting the overlay, so the restored bytes equal the pre-interaction
    /// output exactly. No allocation, no error path.
    pub fn clear_interactions(&mut self) {
        for instance in &mut self.instances {
            instance.interaction = ScatterWindPose::still();
            instance.combined = instance.wind;
        }
        self.cache_key.interactions = None;
    }
}

/// Hard per-call limits; every limit is charged before the related write.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindBudget {
    /// Maximum instance count in one generation request.
    pub max_instances: usize,
    /// Maximum output `Vec` capacity times `size_of::<ScatterWindInstancePose>()`.
    ///
    /// Includes spare capacity; excludes the Vec header, the shared interaction
    /// Arc and allocator metadata. Not a peak-RSS or wire-format limit.
    pub max_pose_bytes: usize,
    /// Maximum logical work per instance; below [`POSE_WORK_PER_INSTANCE`] no
    /// request can succeed.
    pub max_instance_work: u64,
    /// Maximum logical work for one generation request.
    pub max_total_work: u64,
    /// Maximum interactions accepted by one [`Self::apply_interactions`] call.
    pub max_interactions: usize,
    /// Maximum `instances × interactions` logical distance tests.
    pub max_interaction_work: u64,
}

/// Validation, arithmetic, allocation or hard-budget failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterWindError {
    /// Wind direction is `[0, 0]` and cannot be normalized.
    InvalidDirection,
    /// Gust period is zero; it is also the turbulence time cell.
    InvalidGustPeriod,
    /// Turbulence amplitude is non-zero but its cell size is zero.
    InvalidTurbulenceCell,
    /// Height attenuation distance is zero.
    InvalidHeightAttenuation,
    /// Tilt clamp exceeds 90 000 milli-degrees.
    InvalidMaxTilt,
    /// Pose reference mass is zero.
    InvalidReferenceMass,
    /// Instance mass is zero.
    InvalidInstanceMass,
    /// Interaction radius is zero.
    InvalidInteractionRadius,
    /// Two instances share one structural key.
    DuplicateInstanceKey(ScatterCandidateKey),
    /// Two interactions share one composition id.
    DuplicateInteractionId(u64),
    /// Instance count exceeds the caller's limit.
    InstanceBudgetExceeded {
        /// Supplied instance count.
        required: usize,
        /// Maximum permitted instance count.
        limit: usize,
    },
    /// Output `Vec` capacity payload exceeds the byte limit.
    PoseBytesBudgetExceeded {
        /// Capacity payload in bytes.
        required: usize,
        /// Maximum permitted payload.
        limit: usize,
    },
    /// Logical generation work exceeds the per-request limit.
    WorkBudgetExceeded {
        /// Required logical work units.
        required: u64,
        /// Maximum permitted logical work.
        limit: u64,
    },
    /// Interaction count exceeds the per-call limit.
    InteractionBudgetExceeded {
        /// Supplied interaction count.
        required: usize,
        /// Maximum permitted interaction count.
        limit: usize,
    },
    /// Logical interaction work exceeds the per-call limit.
    InteractionWorkBudgetExceeded {
        /// Required logical work units.
        required: u64,
        /// Maximum permitted logical work.
        limit: u64,
    },
    /// Count or byte multiplication does not fit its representation.
    ArithmeticOverflow,
    /// Fallible output `Vec` reservation failed.
    AllocationFailed,
}

impl fmt::Display for ScatterWindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDirection => f.write_str("wind direction must not be [0, 0]"),
            Self::InvalidGustPeriod => f.write_str("wind gust period must be positive"),
            Self::InvalidTurbulenceCell => {
                f.write_str("non-zero turbulence requires a positive cell size")
            }
            Self::InvalidHeightAttenuation => {
                f.write_str("wind height attenuation must be positive")
            }
            Self::InvalidMaxTilt => f.write_str("wind tilt clamp must not exceed 90 degrees"),
            Self::InvalidReferenceMass => f.write_str("wind pose reference mass must be positive"),
            Self::InvalidInstanceMass => f.write_str("wind instance mass must be positive"),
            Self::InvalidInteractionRadius => {
                f.write_str("wind interaction radius must be positive")
            }
            Self::DuplicateInstanceKey(key) => write!(f, "duplicate wind instance key {key:?}"),
            Self::DuplicateInteractionId(id) => write!(f, "duplicate wind interaction id {id}"),
            Self::InstanceBudgetExceeded { required, limit } => {
                write!(f, "wind needs {required} instances, limit {limit}")
            }
            Self::PoseBytesBudgetExceeded { required, limit } => {
                write!(f, "wind pose Vec needs {required} bytes, limit {limit}")
            }
            Self::WorkBudgetExceeded { required, limit } => {
                write!(f, "wind needs {required} work units, limit {limit}")
            }
            Self::InteractionBudgetExceeded { required, limit } => {
                write!(f, "wind needs {required} interactions, limit {limit}")
            }
            Self::InteractionWorkBudgetExceeded { required, limit } => {
                write!(
                    f,
                    "wind interactions need {required} work units, limit {limit}"
                )
            }
            Self::ArithmeticOverflow => f.write_str("wind count or byte size overflow"),
            Self::AllocationFailed => f.write_str("wind pose reservation failed"),
        }
    }
}

impl core::error::Error for ScatterWindError {}

/// Sphere or capsule collision volume in global integer millimetres.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ScatterInteractionVolume {
    /// Spherical brush centred at `center_mm` with a positive radius.
    Sphere {
        /// Sphere centre.
        center_mm: [i64; 3],
        /// Positive radius in millimetres.
        radius_mm: u32,
    },
    /// Capsule from `a_mm` to `b_mm` with a positive radius.
    Capsule {
        /// First segment endpoint.
        a_mm: [i64; 3],
        /// Second segment endpoint.
        b_mm: [i64; 3],
        /// Positive radius in millimetres.
        radius_mm: u32,
    },
}

impl ScatterInteractionVolume {
    /// Configured radius in millimetres.
    pub fn radius_mm(self) -> u32 {
        match self {
            Self::Sphere { radius_mm, .. } | Self::Capsule { radius_mm, .. } => radius_mm,
        }
    }

    /// Q16 falloff and the horizontal push direction from this volume.
    ///
    /// Returns `None` outside the volume. The direction points away from the
    /// nearest volume point and is zero only when the origin sits exactly on
    /// the collider axis, in which case a fixed +X direction keeps the result
    /// deterministic.
    fn influence(self, point_mm: [i64; 3]) -> Option<([i64; 2], i64)> {
        let (nearest, radius) = match self {
            Self::Sphere {
                center_mm,
                radius_mm,
            } => (center_mm, radius_mm),
            Self::Capsule {
                a_mm,
                b_mm,
                radius_mm,
            } => (nearest_on_segment(a_mm, b_mm, point_mm), radius_mm),
        };
        let radius = i64::from(radius);
        if radius <= 0 {
            return None;
        }
        let mut delta = [0i64; 3];
        for axis in 0..3 {
            delta[axis] = point_mm[axis].saturating_sub(nearest[axis]);
        }
        let distance = isqrt_u128(volume_sq(delta)) as i64;
        if distance >= radius {
            return None;
        }
        let falloff = (radius - distance) * Q16_ONE / radius;
        let horizontal = if delta[0] == 0 && delta[2] == 0 {
            [Q16_ONE, 0]
        } else {
            delta_horizontal_q16([delta[0], delta[2]])
        };
        Some((horizontal, falloff))
    }
}

/// One authored brush/collision event.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScatterInteraction {
    /// Stable composition order; input Vec order is not significant.
    pub id: u64,
    /// Sphere or capsule volume in world millimetres.
    pub volume: ScatterInteractionVolume,
    /// UNORM16 strength, multiplied by the volume falloff.
    pub strength01: u16,
    /// Sample time in milliseconds; recorded for identity and future decay.
    pub time_ms: u64,
}

impl ScatterInteraction {
    /// Validates the positive radius and keeps every other field verbatim.
    pub fn new(
        id: u64,
        volume: ScatterInteractionVolume,
        strength01: u16,
        time_ms: u64,
    ) -> Result<Self, ScatterWindError> {
        if volume.radius_mm() == 0 {
            return Err(ScatterWindError::InvalidInteractionRadius);
        }
        Ok(Self {
            id,
            volume,
            strength01,
            time_ms,
        })
    }

    /// Builds a spherical interaction.
    pub fn sphere(
        id: u64,
        center_mm: [i64; 3],
        radius_mm: u32,
        strength01: u16,
        time_ms: u64,
    ) -> Result<Self, ScatterWindError> {
        Self::new(
            id,
            ScatterInteractionVolume::Sphere {
                center_mm,
                radius_mm,
            },
            strength01,
            time_ms,
        )
    }

    /// Builds a capsule interaction.
    pub fn capsule(
        id: u64,
        a_mm: [i64; 3],
        b_mm: [i64; 3],
        radius_mm: u32,
        strength01: u16,
        time_ms: u64,
    ) -> Result<Self, ScatterWindError> {
        Self::new(
            id,
            ScatterInteractionVolume::Capsule {
                a_mm,
                b_mm,
                radius_mm,
            },
            strength01,
            time_ms,
        )
    }
}

/// Validated, id-sorted, unique interactions immutably shared by value.
///
/// Cloning is O(1); equality compares complete records, never hashes or
/// allocation identity. Construction reuses the supplied Vec, including spare
/// capacity, and rejects duplicate composition ids instead of resolving them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ScatterInteractionSet(Arc<Vec<ScatterInteraction>>);

impl ScatterInteractionSet {
    /// Sorts by id, rejects duplicates, and checks the supplied count budget.
    pub fn new(
        mut interactions: Vec<ScatterInteraction>,
        budget: ScatterWindBudget,
    ) -> Result<Self, ScatterWindError> {
        if interactions.len() > budget.max_interactions {
            return Err(ScatterWindError::InteractionBudgetExceeded {
                required: interactions.len(),
                limit: budget.max_interactions,
            });
        }
        for interaction in &interactions {
            if interaction.volume.radius_mm() == 0 {
                return Err(ScatterWindError::InvalidInteractionRadius);
            }
        }
        interactions.sort_unstable_by_key(|interaction| interaction.id);
        for pair in interactions.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(ScatterWindError::DuplicateInteractionId(pair[0].id));
            }
        }
        Ok(Self(Arc::new(interactions)))
    }

    /// Canonical interactions in ascending id order.
    pub fn interactions(&self) -> &[ScatterInteraction] {
        self.0.as_slice()
    }

    /// Number of interactions in this set.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Reports whether the set contains no interaction.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Samples wind for every instance and builds the baseline pose output.
///
/// The input slice order is not significant: the output is sorted by structural
/// key and duplicate keys are rejected. Instance count, `POSE_WORK_PER_INSTANCE`
/// against both work limits, and the actual reserved capacity are checked before
/// any pose is written, so failures return no partial output.
pub fn pose_scatter_instances(
    field: ScatterWindField,
    pose: ScatterWindPoseConfig,
    instances: &[ScatterWindInstance],
    budget: ScatterWindBudget,
) -> Result<ScatterWindOutput, ScatterWindError> {
    let pose = pose.validate()?;
    instance_budget(instances.len(), budget)?;
    let pose_work = work_for(instances.len(), 1)?
        .checked_mul(POSE_WORK_PER_INSTANCE)
        .ok_or(ScatterWindError::ArithmeticOverflow)?;
    if POSE_WORK_PER_INSTANCE > budget.max_instance_work || pose_work > budget.max_total_work {
        return Err(ScatterWindError::WorkBudgetExceeded {
            required: pose_work,
            limit: budget.max_total_work,
        });
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(instances.len())
        .map_err(|_| ScatterWindError::AllocationFailed)?;
    check_pose_bytes(output.capacity(), budget.max_pose_bytes)?;
    for instance in instances {
        if instance.mass_g == 0 {
            return Err(ScatterWindError::InvalidInstanceMass);
        }
        let sample = field.sample(instance.position_mm, pose.time_ms);
        let wind = wind_pose(sample, instance, pose);
        output.push(ScatterWindInstancePose {
            key: instance.key,
            position_mm: instance.position_mm,
            height_mm: instance.height_mm,
            mass_g: instance.mass_g,
            compliance01: instance.compliance01,
            wind,
            interaction: ScatterWindPose::still(),
            combined: wind,
        });
    }
    output.sort_unstable_by_key(|instance| instance.key);
    for pair in output.windows(2) {
        if pair[0].key == pair[1].key {
            return Err(ScatterWindError::DuplicateInstanceKey(pair[0].key));
        }
    }
    Ok(ScatterWindOutput {
        instances: output,
        cache_key: ScatterWindCacheKey {
            wind_version: SCATTER_WIND_VERSION,
            field,
            pose,
            interactions: None,
        },
        instance_samples: instances.len() as u64,
        pose_work,
    })
}

fn instance_budget(count: usize, budget: ScatterWindBudget) -> Result<(), ScatterWindError> {
    if count > budget.max_instances {
        return Err(ScatterWindError::InstanceBudgetExceeded {
            required: count,
            limit: budget.max_instances,
        });
    }
    Ok(())
}

fn work_for(instances: usize, interactions: usize) -> Result<u64, ScatterWindError> {
    let instances = u64::try_from(instances).map_err(|_| ScatterWindError::ArithmeticOverflow)?;
    let interactions =
        u64::try_from(interactions).map_err(|_| ScatterWindError::ArithmeticOverflow)?;
    instances
        .checked_mul(interactions)
        .ok_or(ScatterWindError::ArithmeticOverflow)
}

fn check_pose_bytes(capacity: usize, limit: usize) -> Result<(), ScatterWindError> {
    let required = capacity
        .checked_mul(size_of::<ScatterWindInstancePose>())
        .ok_or(ScatterWindError::ArithmeticOverflow)?;
    if required > limit {
        return Err(ScatterWindError::PoseBytesBudgetExceeded { required, limit });
    }
    Ok(())
}

/// Converts one wind sample and instance rigidity into the wind baseline pose.
fn wind_pose(
    sample: WindSample,
    instance: &ScatterWindInstance,
    pose: ScatterWindPoseConfig,
) -> ScatterWindPose {
    if sample.is_still() {
        return ScatterWindPose::still();
    }
    let load =
        i64::from(sample.strength01) * i64::from(instance.compliance01) / i64::from(u16::MAX);
    let magnitude = tilt_magnitude_milli_deg(load, instance.mass_g, pose);
    let direction = delta_horizontal_q16([
        i64::from(sample.velocity_mm_s[0]),
        i64::from(sample.velocity_mm_s[2]),
    ]);
    let tilt = scale_tilt(direction, magnitude);
    ScatterWindPose {
        tilt_milli_deg: tilt,
        bend_offset_mm: clamp_vector3(bend_from_tilt(tilt, instance.height_mm), pose.max_bend_mm),
        strength01: sample.strength01,
    }
}

/// Scales a UNORM16 load into a lean magnitude in milli-degrees.
fn tilt_magnitude_milli_deg(load: i64, mass_g: u32, pose: ScatterWindPoseConfig) -> i64 {
    let mass_factor = mass_factor_q16(mass_g, pose.reference_mass_g);
    i64::from(pose.max_tilt_milli_deg) * load * mass_factor / (i64::from(u16::MAX) * Q16_ONE)
}

/// Projects a lean magnitude onto a Q16 horizontal unit direction.
fn scale_tilt(direction: [i64; 2], magnitude_milli_deg: i64) -> [i32; 2] {
    [
        saturate_i32(mul_div(direction[0], magnitude_milli_deg.max(0), Q16_ONE)),
        saturate_i32(mul_div(direction[1], magnitude_milli_deg.max(0), Q16_ONE)),
    ]
}

/// Mass at which the reference mass halves the lean; heavier leans less.
fn mass_factor_q16(mass_g: u32, reference_mass_g: u32) -> i64 {
    let reference = i64::from(reference_mass_g);
    let mass = i64::from(mass_g);
    reference * Q16_ONE / (reference + mass)
}

/// Accumulates the interaction overlay for one already-posed instance.
fn interaction_pose(
    instance: &ScatterWindInstancePose,
    interactions: &ScatterInteractionSet,
    pose: ScatterWindPoseConfig,
) -> ScatterWindPose {
    let mut weight = 0i64;
    let mut sum = [0i64; 2];
    for interaction in interactions.interactions() {
        let Some((direction, falloff)) = interaction.volume.influence(instance.position_mm) else {
            continue;
        };
        let hit = i64::from(interaction.strength01) * falloff / Q16_ONE;
        if hit == 0 {
            continue;
        }
        weight = (weight + hit).min(i64::from(u16::MAX));
        sum[0] = sum[0].saturating_add(direction[0] * hit);
        sum[1] = sum[1].saturating_add(direction[1] * hit);
    }
    if weight == 0 {
        return ScatterWindPose::still();
    }
    let direction = normalize_q16(sum);
    let lean = scale_tilt(
        direction,
        tilt_magnitude_milli_deg(weight, instance.mass_g, pose),
    );
    // A collision also presses the instance down; half the horizontal bend is
    // applied on -Y so the combined displacement stays inside `max_bend_mm`.
    let mut bend = bend_from_tilt(lean, instance.height_mm);
    bend[1] = -(isqrt_u128(volume_sq(bend)) as i64) / 2;
    ScatterWindPose {
        tilt_milli_deg: lean,
        bend_offset_mm: clamp_vector3(bend, pose.max_bend_mm),
        strength01: weight as u16,
    }
}

/// Adds the overlay to the retained baseline and clamps the result once.
fn combined_pose(
    wind: ScatterWindPose,
    interaction: ScatterWindPose,
    pose: ScatterWindPoseConfig,
) -> ScatterWindPose {
    let tilt = clamp_tilt(
        [
            i64::from(wind.tilt_milli_deg[0]) + i64::from(interaction.tilt_milli_deg[0]),
            i64::from(wind.tilt_milli_deg[1]) + i64::from(interaction.tilt_milli_deg[1]),
        ],
        pose.max_tilt_milli_deg,
    );
    let mut bend = [0i64; 3];
    for (axis, offset) in bend.iter_mut().enumerate() {
        *offset = wind.bend_offset_mm[axis].saturating_add(interaction.bend_offset_mm[axis]);
    }
    ScatterWindPose {
        tilt_milli_deg: tilt,
        bend_offset_mm: clamp_vector3(bend, pose.max_bend_mm),
        strength01: wind.strength01.saturating_add(interaction.strength01),
    }
}

fn clamp_tilt(tilt: [i64; 2], max_milli_deg: u32) -> [i32; 2] {
    let max = i64::from(max_milli_deg);
    let magnitude = isqrt_u128(mag_sq(tilt)) as i64;
    if magnitude == 0 || magnitude <= max {
        return [saturate_i32(tilt[0]), saturate_i32(tilt[1])];
    }
    [
        saturate_i32(mul_div(tilt[0], max, magnitude)),
        saturate_i32(mul_div(tilt[1], max, magnitude)),
    ]
}

fn bend_from_tilt(tilt: [i32; 2], height_mm: u32) -> [i64; 3] {
    let magnitude = isqrt_u128(mag_sq([i64::from(tilt[0]), i64::from(tilt[1])])) as i64;
    if magnitude == 0 || height_mm == 0 {
        return [0; 3];
    }
    let length = mul_div(i64::from(height_mm), magnitude, MILLI_DEGREES_PER_RADIAN);
    [
        mul_div(i64::from(tilt[0]), length, magnitude),
        0,
        mul_div(i64::from(tilt[1]), length, magnitude),
    ]
}

fn clamp_vector3(vector: [i64; 3], max: u32) -> [i64; 3] {
    let magnitude = isqrt_u128(volume_sq(vector)) as i64;
    let max = i64::from(max);
    if magnitude == 0 || magnitude <= max {
        return vector;
    }
    [
        mul_div(vector[0], max, magnitude),
        mul_div(vector[1], max, magnitude),
        mul_div(vector[2], max, magnitude),
    ]
}

/// Nearest point on segment `a..b`, using saturating integer projection.
///
/// Beyond roughly 2^55 mm the Q16 projection parameter saturates; the supported
/// world domain is far below that, and saturation keeps the call panic-free.
fn nearest_on_segment(a: [i64; 3], b: [i64; 3], point: [i64; 3]) -> [i64; 3] {
    let mut ab = [0i128; 3];
    let mut ap = [0i128; 3];
    for axis in 0..3 {
        ab[axis] = i128::from(b[axis]) - i128::from(a[axis]);
        ap[axis] = i128::from(point[axis]) - i128::from(a[axis]);
    }
    let length_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if length_sq == 0 {
        return a;
    }
    let dot = ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2];
    let parameter = (dot.saturating_mul(Q16_ONE as i128) / length_sq).clamp(0, Q16_ONE as i128);
    let mut nearest = [0i64; 3];
    for axis in 0..3 {
        let offset = ab[axis] * parameter / Q16_ONE as i128;
        nearest[axis] = saturate_i64(i128::from(a[axis]) + offset);
    }
    nearest
}

fn delta_horizontal_q16(delta: [i64; 2]) -> [i64; 2] {
    let magnitude = isqrt_u128(mag_sq(delta)) as i64;
    if magnitude == 0 {
        return [Q16_ONE, 0];
    }
    [
        mul_div(delta[0], Q16_ONE, magnitude),
        mul_div(delta[1], Q16_ONE, magnitude),
    ]
}

/// Normalizes an accumulated direction to Q16 length, keeping it bounded.
fn normalize_q16(vector: [i64; 2]) -> [i64; 2] {
    let magnitude = isqrt_u128(mag_sq(vector)) as i64;
    if magnitude == 0 {
        return [Q16_ONE, 0];
    }
    [
        mul_div(vector[0], Q16_ONE, magnitude),
        mul_div(vector[1], Q16_ONE, magnitude),
    ]
}

fn mul_div(value: i64, numerator: i64, denominator: i64) -> i64 {
    if denominator == 0 {
        return 0;
    }
    saturate_i64(i128::from(value) * i128::from(numerator) / i128::from(denominator))
}

fn saturate_i64(value: i128) -> i64 {
    if value > i128::from(i64::MAX) {
        i64::MAX
    } else if value < i128::from(i64::MIN) {
        i64::MIN
    } else {
        value as i64
    }
}

fn saturate_i32(value: i64) -> i32 {
    if value > i64::from(i32::MAX) {
        i32::MAX
    } else if value < i64::from(i32::MIN) {
        i32::MIN
    } else {
        value as i32
    }
}

fn mag_sq(vector: [i64; 2]) -> u128 {
    let x = i128::from(vector[0]);
    let z = i128::from(vector[1]);
    (x * x + z * z) as u128
}

fn volume_sq(vector: [i64; 3]) -> u128 {
    let mut sum = 0i128;
    for value in vector {
        let value = i128::from(value);
        sum += value * value;
    }
    sum as u128
}

/// Integer square root of an unsigned 128-bit value, without floating point.
fn isqrt_u128(value: u128) -> u128 {
    if value == 0 {
        return 0;
    }
    let mut bit = 1u128 << ((127 - value.leading_zeros()) & !1);
    let mut result = 0u128;
    let mut remainder = value;
    while bit != 0 {
        let candidate = result + bit;
        if remainder >= candidate {
            remainder -= candidate;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    result
}

/// Trilinearly interpolated value noise in Q16, linearly blended in time.
///
/// Sixteen corner hashes (two time slices) with floor-division interpolation.
/// The result lies in `[-65536, 65535]` with a sub-LSB mean offset; it is a
/// deterministic hash noise, not filtered gradient noise or a spectral model.
fn value_noise_q16(
    cell_mm: u32,
    point_mm: [i64; 3],
    time_ms: u64,
    time_cell_ms: u32,
    channel: u64,
) -> i64 {
    if cell_mm == 0 || time_cell_ms == 0 {
        return 0;
    }
    let cell = i64::from(cell_mm);
    let time_cell = u64::from(time_cell_ms);
    let mut lattice = [0i64; 3];
    let mut fraction = [0i64; 3];
    for axis in 0..3 {
        lattice[axis] = point_mm[axis].div_euclid(cell);
        fraction[axis] = point_mm[axis].rem_euclid(cell) * Q16_ONE / cell;
    }
    let slice = (time_ms / time_cell) as i64;
    let time_fraction = (time_ms % time_cell) as i64 * Q16_ONE / (time_cell as i64);
    let first = slice_q16(lattice, fraction, slice, channel);
    let second = slice_q16(lattice, fraction, slice.wrapping_add(1), channel);
    lerp_q16(first, second, time_fraction)
}

fn slice_q16(lattice: [i64; 3], fraction: [i64; 3], slice: i64, channel: u64) -> i64 {
    let (x, y, z) = (lattice[0], lattice[1], lattice[2]);
    let (fx, fy, fz) = (fraction[0], fraction[1], fraction[2]);
    let c00 = lerp_q16(
        corner_q16(x, y, z, slice, channel),
        corner_q16(x + 1, y, z, slice, channel),
        fx,
    );
    let c10 = lerp_q16(
        corner_q16(x, y + 1, z, slice, channel),
        corner_q16(x + 1, y + 1, z, slice, channel),
        fx,
    );
    let c01 = lerp_q16(
        corner_q16(x, y, z + 1, slice, channel),
        corner_q16(x + 1, y, z + 1, slice, channel),
        fx,
    );
    let c11 = lerp_q16(
        corner_q16(x, y + 1, z + 1, slice, channel),
        corner_q16(x + 1, y + 1, z + 1, slice, channel),
        fx,
    );
    lerp_q16(lerp_q16(c00, c10, fy), lerp_q16(c01, c11, fy), fz)
}

fn corner_q16(x: i64, y: i64, z: i64, slice: i64, channel: u64) -> i64 {
    let mut hash = hash64(channel ^ 0x7769_6e64_0000_0001);
    for value in [x as u64, y as u64, z as u64, slice as u64] {
        hash = hash64(hash ^ value);
    }
    // 24 bits of mantissa keep the uniform range exact in integer arithmetic.
    let unit = (hash >> 40) as i64;
    unit * 131_072 / 16_777_216 - Q16_ONE
}

fn lerp_q16(from: i64, to: i64, fraction: i64) -> i64 {
    from + (to - from) * fraction / Q16_ONE
}

/// Smooth periodic gust envelope in Q16, peaking at ±65536.
///
/// A parabola through the quarter-turn extremes approximates a sine; it is a
/// quantized envelope for deterministic replay, not a spectral gust model.
fn gust_wave_q16(phase_q16: i64) -> i64 {
    let half = phase_q16.rem_euclid(Q16_ONE) - 32_768;
    let magnitude = if half < 0 { -half } else { half };
    4 * half * (32_768 - magnitude) / 16_384
}

/// Ordered integer mixing; mirrors the source scatter's generation hash.
fn hash64(value: u64) -> u64 {
    (u64::from(pcg_hash_u32(value)) << 32) | u64::from(pcg_hash_u32(value ^ 0x9e37_79b9_7f4a_7c15))
}
