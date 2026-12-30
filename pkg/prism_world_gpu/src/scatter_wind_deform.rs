//! Per-vertex scatter wind deformation (ABI v1).
//!
//! [`crate::GpuScatterWindPlacement`] tilts a whole scatter instance as one rigid
//! body: every vertex of the instance rotates by the same angle. A grass blade,
//! a sapling or a fern does not behave that way — it is fixed at the base and
//! bends more the further it reaches into the wind. This module is the consumer
//! that turns the per-instance pose into a per-vertex bend, and cross-fades
//! between two LOD samples of the same vertex so a scatter object can change
//! tessellation without popping.
//!
//! ## ABI v1
//!
//! Four blocks, all little-endian words, all integers. The layout is frozen by
//! [`SCATTER_WIND_DEFORM_ABI_VERSION`] and mirrored word for word by
//! `src/shaders/scatter_wind_deform.wgsl`.
//!
//! | Block | Words | Bytes | Binding | Role |
//! |-------|-------|-------|---------|------|
//! | instance | 6 | 24 | 1, read | one per owned instance |
//! | vertex | 6 | 24 | 2 and 3, read | one per (instance, vertex) per LOD |
//! | record | 8 | 32 | 4, read-write | one per (instance, vertex) |
//! | params | 8 | 32 | 0, uniform | one per dispatch |
//!
//! Instance words:
//!
//! | Word | Field | Meaning |
//! |------|-------|---------|
//! | 0 | `height_mm` | instance height, `1..=32767` |
//! | 1 | `dir_x_q15` | wind direction X, Q15, bitcast of `i32` |
//! | 2 | `dir_z_q15` | wind direction Z, Q15, bitcast of `i32` |
//! | 3 | `bend_mm` | tip displacement at `h == 1`, `0..=32767` |
//! | 4 | `strength_and_flags` | low 16 bits `strength01`, high 16 bits flags |
//! | 5 | `reserved` | must be 0 |
//!
//! Vertex words: `x_mm`, `y_mm`, `z_mm` (local millimetres relative to the pivot,
//! inside the ABI sphere) followed by `nx_q15`, `ny_q15`, `nz_q15` (normal, Q15,
//! length `32767`).
//!
//! Record words: `x_mm`, `y_mm`, `z_mm`, `weight_q16`, `nx_q15`, `ny_q15`,
//! `nz_q15`, `flags`.
//!
//! Params words: `count`, `vertices_per_instance`, `weight_q16`,
//! `instance_count`, `abi_version`, `flags`, `reserved0`, `reserved1`.
//!
//! ## Bend
//!
//! With the pivot at local `y == 0` and the top at `y == height`:
//!
//! ```text
//! t        = clamp(y, 0, height)
//! b(t)     = bend * t * t / height / height        the h^2 growth law
//! D        = ceil_isqrt(height^2 + b(t)^2)   (rounded up, see below)
//! cos, sin = (height << 15) / D, (b(t) << 15) / D  Q15, 32768 == 1
//! ```
//!
//! and the vertex is rotated by that angle about the pivot, around the
//! horizontal axis perpendicular to the wind direction `d`:
//!
//! ```text
//! along    = (d.x * x + d.z * z) >> 15
//! across   = (d.z * x - d.x * z) >> 15
//! along'   = (along * cos + y * sin) >> 15
//! y'       = (y * cos - along * sin) >> 15
//! x', z'   = split of (d * along' + perp(d) * across)
//! ```
//!
//! `y` enters the rotation un-clamped while the angle uses the clamped `t`. A
//! vertex at or below the pivot therefore has `sin == 0` and is copied
//! bit-exactly, and a vertex above the top continues at the tip angle, so the
//! deformation is continuous across the whole height range.
//!
//! Normals rotate with the same `cos`/`sin` and are renormalised to length
//! `32767` so a record stays a legal ABI vertex for the next stage. The
//! `sin == 0` case short-circuits before any rotation, which is what makes the
//! rest pose and the pivot ring bit-exactly fixed instead of approximately so.
//!
//! ## LOD cross-fade
//!
//! Both LOD samples are bent independently and blended per component with the
//! Q16 weight `w` (`65536 == 1`):
//!
//! ```text
//! mix(a, b, w) = ((a * (65536 - w) + 32768) >> 16) + ((b * w + 32768) >> 16)
//! ```
//!
//! The blend is exact at both endpoints: at `w == 0` the second term is
//! `32768 >> 16 == 0` and the first is `a`, and symmetrically at `w == 65536`.
//! A record therefore equals the single-LOD record bit for bit at the endpoints,
//! which is what "no pop" means here, and inside the interval each component is
//! within [`SCATTER_WIND_DEFORM_BLEND_MIDPOINT_BOUND`] of the exact rational
//! blend, because each of the two shifted terms is independently rounded.
//!
//! ## Precision
//!
//! Every operation is integer: no float, no table, no trig call, so there is
//! nothing for the backend to contract, reassociate or round differently. The
//! CPU reference and the shader implement the same expression tree, and the
//! integration test asserts they agree with a displacement difference of at most
//! [`SCATTER_WIND_DEFORM_CPU_GPU_DISPLACEMENT_BOUND_MM`], which is 0.
//!
//! ## Determinism
//!
//! The record for a (instance, vertex, weight) triple is a pure function of the
//! packed words: same input, same output, on the host and on the device, in any
//! order and any number of times. [`ScatterWindDeformLedger::generation`] only
//! moves when resident content actually changes, so a caller can use it to skip
//! re-encoding a frame whose deformation did not change.
//!
//! ## Budgets and fail-closed admission
//!
//! [`ScatterWindDeformBudget`] bounds the resident instance count, one entry's
//! vertices-per-instance, the resident vertex count, the resident bytes and the
//! resident work (one unit per vertex per dispatch). Every limit is checked with
//! checked arithmetic in [`ScatterWindDeformLedger::plan`] — before a buffer is
//! allocated, before a byte is written and before the accounting is committed.
//! A rejected request leaves the resident set, the counters and the generation
//! untouched, and the two-phase `plan`/`commit` split lets the device cache
//! allocate between the two, so a failed allocation cannot leave accounting for
//! storage that does not exist.
//!
//! The ABI is fail-closed on content as well: an out-of-range height, bend,
//! direction, vertex radius, normal length or weight, a non-zero reserved word,
//! a foreign ABI version and a vertex-count/shape mismatch are all rejected by
//! name instead of being silently clamped. Clamping would make a bug look like a
//! rendering artefact; refusing makes it look like a bug.

use std::collections::HashMap;
use std::fmt;

use bytemuck::{Pod, Zeroable};

use prism_world_residency::{ScatterCandidateKey, ScatterWindPose};

use crate::gpu::GpuContext;

/// ABI revision of the instance, vertex, record and params blocks.
pub const SCATTER_WIND_DEFORM_ABI_VERSION: u32 = 1;

/// Compute entry point of the deformation kernel.
pub const SCATTER_WIND_DEFORM_ENTRY: &str = "scatter_wind_deform_main";

/// Workgroup size of the deformation kernel.
pub const SCATTER_WIND_DEFORM_WORKGROUP: u32 = 64;

/// The deformation shader, embedded so the ABI cannot drift from its host mirror.
pub const SCATTER_WIND_DEFORM_WGSL: &str = include_str!("shaders/scatter_wind_deform.wgsl");

/// Instance block size in bytes.
pub const SCATTER_WIND_DEFORM_INSTANCE_BYTES: u64 = 24;

/// Instance block size in words.
pub const SCATTER_WIND_DEFORM_INSTANCE_WORDS: usize = 6;

/// Vertex block size in bytes.
pub const SCATTER_WIND_DEFORM_VERTEX_BYTES: u64 = 24;

/// Vertex block size in words.
pub const SCATTER_WIND_DEFORM_VERTEX_WORDS: usize = 6;

/// Record block size in bytes.
pub const SCATTER_WIND_DEFORM_RECORD_BYTES: u64 = 32;

/// Record block size in words.
pub const SCATTER_WIND_DEFORM_RECORD_WORDS: usize = 8;

/// Params block size in bytes.
pub const SCATTER_WIND_DEFORM_PARAMS_BYTES: u64 = 32;

/// Q15 representation of `1.0`.
pub const SCATTER_WIND_DEFORM_Q15_ONE: i32 = 32_768;

/// Largest magnitude a Q15 component may carry.
pub const SCATTER_WIND_DEFORM_Q15_MAX: i32 = 32_767;

/// Largest admissible instance height in millimetres.
pub const SCATTER_WIND_DEFORM_MAX_HEIGHT_MM: u32 = 32_767;

/// Largest admissible tip displacement in millimetres.
pub const SCATTER_WIND_DEFORM_MAX_BEND_MM: u32 = 32_767;

/// Largest admissible local vertex radius in millimetres.
///
/// The cap leaves headroom below the Q15 word range for the truncation growth of
/// one rotation, so a deformed position can never leave the range the blend
/// arithmetic is proven safe for.
pub const SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM: i32 = 32_000;

/// Largest admissible vertices per instance.
pub const SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE: usize = 4096;

/// Q16 representation of the weight `1.0`.
pub const SCATTER_WIND_DEFORM_WEIGHT_ONE: u32 = 65_536;

/// Allowed deviation of a packed direction's Q15 length from [`SCATTER_WIND_DEFORM_Q15_MAX`].
pub const SCATTER_WIND_DEFORM_DIRECTION_TOLERANCE_Q15: u32 = 8;

/// Upper bound on the CPU/GPU position difference, in millimetres.
///
/// The kernel is integer-exact against the host reference by construction, so
/// the declared bound is zero and the integration test asserts equality rather
/// than a tolerance.
pub const SCATTER_WIND_DEFORM_CPU_GPU_DISPLACEMENT_BOUND_MM: i32 = 0;

/// Upper bound on a blended component's distance from the exact rational blend.
pub const SCATTER_WIND_DEFORM_BLEND_MIDPOINT_BOUND: i32 = 1;

/// Instance flag: the pose carries no lean, so the bend is the identity.
pub const SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL: u32 = 1;

/// Params flag: the request carries a second LOD and must be cross-faded.
pub const SCATTER_WIND_DEFORM_PARAM_FLAG_LOD_B_PRESENT: u32 = 1;

/// Record flag: this record was written by the kernel.
pub const SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED: u32 = 1;

/// Record flag: the LOD A sample was rotated (`sin != 0`).
pub const SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED: u32 = 2;

/// Record flag: the instance pose is still.
pub const SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE: u32 = 4;

/// Record flag: the record was produced by a cross-fade.
pub const SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED: u32 = 8;

/// Mask selecting the flags of an instance word.
const INSTANCE_FLAG_SHIFT: u32 = 16;

/// Reasons a resident entry is rebuilt by an `insert`.
///
/// The declaration order is the comparison order: the first difference wins, so
/// a request that changes both the shape and the bytes is reported as the shape
/// change, because the shape is what decides whether the buffers are reallocated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterWindDeformRebuildReason {
    /// A different vertex count, so the target buffers are reallocated.
    ShapeChanged,
    /// The same shape at a different LOD weight, so only the params word moves.
    WeightChanged,
    /// The same shape and weight with different instance or vertex bytes.
    GeometryChanged,
}

/// What an `insert` did to the resident set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterWindDeformChange {
    /// The key was not resident and its storage was created.
    Inserted,
    /// The key was resident with identical content; nothing was written.
    Unchanged,
    /// The key was resident with different content; see the reason.
    Rebuilt(ScatterWindDeformRebuildReason),
}

impl ScatterWindDeformChange {
    /// Whether anything was written or allocated.
    #[must_use]
    pub const fn is_changed(&self) -> bool {
        matches!(self, Self::Inserted | Self::Rebuilt(_))
    }

    /// Whether the target buffers must be reallocated.
    #[must_use]
    pub const fn needs_allocation(&self) -> bool {
        matches!(
            self,
            Self::Rebuilt(ScatterWindDeformRebuildReason::ShapeChanged)
        )
    }

    /// The rebuild reason, when this change rebuilt a resident entry.
    #[must_use]
    pub const fn rebuild_reason(&self) -> Option<ScatterWindDeformRebuildReason> {
        match self {
            Self::Rebuilt(reason) => Some(*reason),
            Self::Inserted | Self::Unchanged => None,
        }
    }
}

/// Why a deformation request was refused.
///
/// The variants name the refusal, not the symptom: a request is either admitted
/// whole or not admitted at all, so a caller never has to inspect device state to
/// learn what happened.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterWindDeformError {
    /// The packed params carry a foreign ABI revision.
    AbiVersionMismatch {
        /// Revision found in the params word.
        found: u32,
        /// Revision this build implements.
        expected: u32,
    },
    /// A word the ABI reserves was not zero.
    ReservedNotZero {
        /// Word that was not zero.
        word: &'static str,
    },
    /// `vertices_per_instance` was zero, so the instance index is undefined.
    VerticesPerInstanceZero,
    /// `vertices_per_instance` is outside the ABI or budget limit.
    VerticesPerInstanceLimit {
        /// Requested vertices per instance.
        found: usize,
        /// Largest admitted value.
        limit: usize,
    },
    /// A vertex array does not match `instances * vertices_per_instance`.
    VertexCountMismatch {
        /// Count implied by the instances.
        expected: usize,
        /// Count supplied.
        found: usize,
    },
    /// The request would exceed the resident instance budget.
    InstanceLimitExceeded {
        /// Instances the request would make resident.
        required: usize,
        /// Budget limit.
        limit: usize,
    },
    /// The request would exceed the resident vertex budget.
    VertexLimitExceeded {
        /// Vertices the request would make resident.
        required: usize,
        /// Budget limit.
        limit: usize,
    },
    /// The request would exceed the resident byte budget.
    ByteLimitExceeded {
        /// Bytes the request would make resident.
        required: u64,
        /// Budget limit.
        limit: u64,
    },
    /// The request would exceed the resident work budget.
    WorkLimitExceeded {
        /// Work units the request would make resident.
        required: u64,
        /// Budget limit.
        limit: u64,
    },
    /// An instance height is zero or above the ABI limit.
    HeightOutOfRange {
        /// Requested height in millimetres.
        found: u32,
        /// Largest admitted height.
        limit: u32,
    },
    /// A bend magnitude is above the ABI limit.
    BendOutOfRange {
        /// Requested tip displacement in millimetres.
        found: u64,
        /// Largest admitted displacement.
        limit: u32,
    },
    /// A packed direction is not a canonical Q15 unit vector.
    DirectionNotUnit {
        /// Q15 length of the packed direction.
        length: u32,
    },
    /// A vertex coordinate lies outside the ABI sphere.
    VertexOutOfRange {
        /// Axis index: 0 is X, 1 is Y, 2 is Z.
        axis: u8,
    },
    /// A normal component or normal length is outside the Q15 range.
    NormalOutOfRange {
        /// Axis index: 0 is X, 1 is Y, 2 is Z.
        axis: u8,
    },
    /// A normal is the zero vector, so it has no direction to rotate.
    DegenerateNormal,
    /// A LOD weight is above Q16 one.
    WeightOutOfRange {
        /// Requested weight.
        found: u32,
        /// Largest admitted weight.
        limit: u32,
    },
    /// A checked size computation overflowed.
    ArithmeticOverflow,
    /// The device cannot bind or allocate a buffer of the required size.
    DeviceLimit {
        /// Bytes required.
        required: u64,
        /// Device limit.
        limit: u64,
    },
    /// A readback destination is smaller than the record block.
    ReadbackTooSmall {
        /// Bytes required including the offset.
        required: u64,
        /// Bytes available.
        available: u64,
    },
    /// The key is not resident in this cache.
    UnknownKey,
}

impl fmt::Display for ScatterWindDeformError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbiVersionMismatch { found, expected } => write!(
                formatter,
                "scatter wind deform ABI version {found} is not {expected}"
            ),
            Self::ReservedNotZero { word } => {
                write!(
                    formatter,
                    "scatter wind deform reserved word `{word}` is not zero"
                )
            }
            Self::VerticesPerInstanceZero => {
                formatter.write_str("scatter wind deform vertices per instance is zero")
            }
            Self::VerticesPerInstanceLimit { found, limit } => write!(
                formatter,
                "scatter wind deform vertices per instance {found} exceeds {limit}"
            ),
            Self::VertexCountMismatch { expected, found } => write!(
                formatter,
                "scatter wind deform vertex count {found} is not {expected}"
            ),
            Self::InstanceLimitExceeded { required, limit } => write!(
                formatter,
                "scatter wind deform resident instances {required} exceeds {limit}"
            ),
            Self::VertexLimitExceeded { required, limit } => write!(
                formatter,
                "scatter wind deform resident vertices {required} exceeds {limit}"
            ),
            Self::ByteLimitExceeded { required, limit } => write!(
                formatter,
                "scatter wind deform resident bytes {required} exceeds {limit}"
            ),
            Self::WorkLimitExceeded { required, limit } => write!(
                formatter,
                "scatter wind deform resident work {required} exceeds {limit}"
            ),
            Self::HeightOutOfRange { found, limit } => write!(
                formatter,
                "scatter wind deform height {found} mm is outside 1..={limit}"
            ),
            Self::BendOutOfRange { found, limit } => write!(
                formatter,
                "scatter wind deform bend {found} mm exceeds {limit}"
            ),
            Self::DirectionNotUnit { length } => write!(
                formatter,
                "scatter wind deform direction Q15 length {length} is not unit"
            ),
            Self::VertexOutOfRange { axis } => write!(
                formatter,
                "scatter wind deform vertex axis {axis} leaves the ABI sphere"
            ),
            Self::NormalOutOfRange { axis } => write!(
                formatter,
                "scatter wind deform normal axis {axis} leaves the Q15 range"
            ),
            Self::DegenerateNormal => {
                formatter.write_str("scatter wind deform normal has zero length")
            }
            Self::WeightOutOfRange { found, limit } => write!(
                formatter,
                "scatter wind deform weight {found} exceeds Q16 {limit}"
            ),
            Self::ArithmeticOverflow => {
                formatter.write_str("scatter wind deform size computation overflowed")
            }
            Self::DeviceLimit { required, limit } => write!(
                formatter,
                "scatter wind deform buffer {required} bytes exceeds device limit {limit}"
            ),
            Self::ReadbackTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "scatter wind deform readback needs {required} bytes but has {available}"
            ),
            Self::UnknownKey => {
                formatter.write_str("scatter wind deform key is not resident in this cache")
            }
        }
    }
}

impl core::error::Error for ScatterWindDeformError {}

/// One packed instance block, 24 B / 6 words.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ScatterWindDeformInstanceWord {
    words: [u32; SCATTER_WIND_DEFORM_INSTANCE_WORDS],
}

impl ScatterWindDeformInstanceWord {
    /// Packs the deform input of one instance from its pivot height and its pose.
    ///
    /// The bend magnitude is the horizontal component of
    /// [`ScatterWindPose::bend_offset_mm`] and the bend direction is that vector
    /// quantised to Q15. `strength01` travels as metadata; it does not scale the
    /// bend, because the pose already carries the strength-scaled offset.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::HeightOutOfRange`] for a height outside
    /// `1..=32767`, [`ScatterWindDeformError::BendOutOfRange`] when the
    /// horizontal bend exceeds the ABI, and
    /// [`ScatterWindDeformError::ArithmeticOverflow`] when the quantisation
    /// cannot be represented.
    pub fn from_pose(
        height_mm: u32,
        pose: &ScatterWindPose,
    ) -> Result<Self, ScatterWindDeformError> {
        if height_mm == 0 || height_mm > SCATTER_WIND_DEFORM_MAX_HEIGHT_MM {
            return Err(ScatterWindDeformError::HeightOutOfRange {
                found: height_mm,
                limit: SCATTER_WIND_DEFORM_MAX_HEIGHT_MM,
            });
        }
        let [bend_x, _, bend_z] = pose.bend_offset_mm;
        let magnitude = integer_sqrt_u64(
            bend_x
                .unsigned_abs()
                .checked_mul(bend_x.unsigned_abs())
                .and_then(|xx| {
                    bend_z
                        .unsigned_abs()
                        .checked_mul(bend_z.unsigned_abs())
                        .and_then(|zz| xx.checked_add(zz))
                })
                .ok_or(ScatterWindDeformError::ArithmeticOverflow)?,
        );
        let limit = u64::from(SCATTER_WIND_DEFORM_MAX_BEND_MM);
        if magnitude > limit {
            return Err(ScatterWindDeformError::BendOutOfRange {
                found: magnitude,
                limit: SCATTER_WIND_DEFORM_MAX_BEND_MM,
            });
        }
        let bend_mm =
            u32::try_from(magnitude).map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
        let (dir_x, dir_z) = if bend_mm == 0 {
            (0i32, 0i32)
        } else {
            let scale = i64::from(SCATTER_WIND_DEFORM_Q15_MAX);
            let denominator = i64::from(bend_mm);
            let dir_x = i32::try_from(round_div_signed(bend_x * scale, denominator))
                .map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
            let dir_z = i32::try_from(round_div_signed(bend_z * scale, denominator))
                .map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
            (dir_x, dir_z)
        };
        let mut flags = 0u32;
        if bend_mm == 0 {
            flags |= SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL;
        }
        Self::from_words([
            height_mm,
            dir_x.cast_unsigned(),
            dir_z.cast_unsigned(),
            bend_mm,
            (flags << INSTANCE_FLAG_SHIFT) | u32::from(pose.strength01),
            0,
        ])
    }

    /// Packs an explicitly specified instance input.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::HeightOutOfRange`],
    /// [`ScatterWindDeformError::BendOutOfRange`] and
    /// [`ScatterWindDeformError::DirectionNotUnit`] when the fields are outside
    /// the ABI, and [`ScatterWindDeformError::ReservedNotZero`] when the padding
    /// word is not zero.
    pub fn from_parts(
        height_mm: u32,
        direction_q15: [i32; 2],
        bend_mm: u32,
        strength01: u16,
        still: bool,
    ) -> Result<Self, ScatterWindDeformError> {
        let flags = if still {
            SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL
        } else {
            0
        };
        Self::from_words([
            height_mm,
            direction_q15[0].cast_unsigned(),
            direction_q15[1].cast_unsigned(),
            bend_mm,
            (flags << INSTANCE_FLAG_SHIFT) | u32::from(strength01),
            0,
        ])
    }

    /// Validates and adopts a packed instance block.
    ///
    /// # Errors
    ///
    /// The range, direction and reserved-word refusals listed on
    /// [`Self::from_parts`].
    pub fn from_words(
        words: [u32; SCATTER_WIND_DEFORM_INSTANCE_WORDS],
    ) -> Result<Self, ScatterWindDeformError> {
        let [height_mm, dir_x, dir_z, bend_mm, _, reserved] = words;
        if reserved != 0 {
            return Err(ScatterWindDeformError::ReservedNotZero { word: "instance" });
        }
        if height_mm == 0 || height_mm > SCATTER_WIND_DEFORM_MAX_HEIGHT_MM {
            return Err(ScatterWindDeformError::HeightOutOfRange {
                found: height_mm,
                limit: SCATTER_WIND_DEFORM_MAX_HEIGHT_MM,
            });
        }
        if bend_mm > SCATTER_WIND_DEFORM_MAX_BEND_MM {
            return Err(ScatterWindDeformError::BendOutOfRange {
                found: u64::from(bend_mm),
                limit: SCATTER_WIND_DEFORM_MAX_BEND_MM,
            });
        }
        let x = dir_x.cast_signed();
        let z = dir_z.cast_signed();
        for component in [x, z] {
            if component.unsigned_abs() > 0xffff_u32 {
                return Err(ScatterWindDeformError::DirectionNotUnit { length: 0 });
            }
        }
        let length = direction_length(x, z);
        if bend_mm == 0 {
            if x != 0 || z != 0 {
                return Err(ScatterWindDeformError::DirectionNotUnit { length });
            }
        } else {
            let one = SCATTER_WIND_DEFORM_Q15_MAX.unsigned_abs();
            if length.abs_diff(one) > SCATTER_WIND_DEFORM_DIRECTION_TOLERANCE_Q15 {
                return Err(ScatterWindDeformError::DirectionNotUnit { length });
            }
        }
        Ok(Self { words })
    }

    /// The packed words.
    #[must_use]
    pub const fn words(&self) -> [u32; SCATTER_WIND_DEFORM_INSTANCE_WORDS] {
        self.words
    }

    /// Instance height in millimetres.
    #[must_use]
    pub const fn height_mm(&self) -> u32 {
        self.words[0]
    }

    /// Packed wind direction in Q15.
    #[must_use]
    pub const fn direction_q15(&self) -> [i32; 2] {
        [self.words[1].cast_signed(), self.words[2].cast_signed()]
    }

    /// Tip displacement at `h == 1` in millimetres.
    #[must_use]
    pub const fn bend_mm(&self) -> u32 {
        self.words[3]
    }

    /// Pose strength, `0..=65535`.
    #[must_use]
    pub const fn strength01(&self) -> u16 {
        (self.words[4] & 0xffff_u32) as u16
    }

    /// Whether the pose was flagged still.
    #[must_use]
    pub const fn is_still(&self) -> bool {
        (self.words[4] >> INSTANCE_FLAG_SHIFT) & SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL != 0
    }
}

/// One packed vertex block, 24 B / 6 words.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ScatterWindDeformVertexWord {
    words: [u32; SCATTER_WIND_DEFORM_VERTEX_WORDS],
}

impl ScatterWindDeformVertexWord {
    /// Packs and validates one local vertex.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::VertexOutOfRange`] outside the ABI sphere,
    /// [`ScatterWindDeformError::NormalOutOfRange`] outside the Q15 range and
    /// [`ScatterWindDeformError::DegenerateNormal`] for a zero normal.
    pub fn new(
        position_mm: [i32; 3],
        normal_q15: [i32; 3],
    ) -> Result<Self, ScatterWindDeformError> {
        let mut words = [0u32; SCATTER_WIND_DEFORM_VERTEX_WORDS];
        for (axis, component) in position_mm.into_iter().enumerate() {
            if component.unsigned_abs() > SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM.unsigned_abs() {
                return Err(ScatterWindDeformError::VertexOutOfRange { axis: axis as u8 });
            }
            words[axis] = component.cast_unsigned();
        }
        let radius_squared = position_mm.iter().try_fold(0i64, |total, &component| {
            total.checked_add(i64::from(component) * i64::from(component))
        });
        let limit = i64::from(SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM);
        match radius_squared {
            Some(value) if value <= limit * limit => {}
            Some(_) => return Err(ScatterWindDeformError::VertexOutOfRange { axis: 0 }),
            None => return Err(ScatterWindDeformError::ArithmeticOverflow),
        }
        for (axis, component) in normal_q15.into_iter().enumerate() {
            if component.unsigned_abs() > SCATTER_WIND_DEFORM_Q15_MAX.unsigned_abs() {
                return Err(ScatterWindDeformError::NormalOutOfRange { axis: axis as u8 });
            }
            words[3 + axis] = component.cast_unsigned();
        }
        let length = normal_length(normal_q15);
        if length == 0 {
            return Err(ScatterWindDeformError::DegenerateNormal);
        }
        if length > u64::from(SCATTER_WIND_DEFORM_Q15_MAX.unsigned_abs()) {
            return Err(ScatterWindDeformError::NormalOutOfRange { axis: 0 });
        }
        Ok(Self { words })
    }

    /// Validates and adopts a packed vertex block.
    ///
    /// # Errors
    ///
    /// The refusals listed on [`Self::new`].
    pub fn from_words(
        words: [u32; SCATTER_WIND_DEFORM_VERTEX_WORDS],
    ) -> Result<Self, ScatterWindDeformError> {
        Self::new(
            [
                words[0].cast_signed(),
                words[1].cast_signed(),
                words[2].cast_signed(),
            ],
            [
                words[3].cast_signed(),
                words[4].cast_signed(),
                words[5].cast_signed(),
            ],
        )
    }

    /// The packed words.
    #[must_use]
    pub const fn words(&self) -> [u32; SCATTER_WIND_DEFORM_VERTEX_WORDS] {
        self.words
    }

    /// Local position in millimetres.
    #[must_use]
    pub const fn position_mm(&self) -> [i32; 3] {
        [
            self.words[0].cast_signed(),
            self.words[1].cast_signed(),
            self.words[2].cast_signed(),
        ]
    }

    /// Local normal in Q15.
    #[must_use]
    pub const fn normal_q15(&self) -> [i32; 3] {
        [
            self.words[3].cast_signed(),
            self.words[4].cast_signed(),
            self.words[5].cast_signed(),
        ]
    }
}

/// One packed record block, 32 B / 8 words.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ScatterWindDeformRecordWord {
    words: [u32; SCATTER_WIND_DEFORM_RECORD_WORDS],
}

impl ScatterWindDeformRecordWord {
    /// The packed words.
    #[must_use]
    pub const fn words(&self) -> [u32; SCATTER_WIND_DEFORM_RECORD_WORDS] {
        self.words
    }

    /// Deformed position in millimetres.
    #[must_use]
    pub const fn position_mm(&self) -> [i32; 3] {
        [
            self.words[0].cast_signed(),
            self.words[1].cast_signed(),
            self.words[2].cast_signed(),
        ]
    }

    /// The weight this record was produced with.
    #[must_use]
    pub const fn weight_q16(&self) -> u32 {
        self.words[3]
    }

    /// Deformed normal in Q15, length `32767`.
    #[must_use]
    pub const fn normal_q15(&self) -> [i32; 3] {
        [
            self.words[4].cast_signed(),
            self.words[5].cast_signed(),
            self.words[6].cast_signed(),
        ]
    }

    /// The record flag word.
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.words[7]
    }

    /// Whether the record carries `flag`.
    #[must_use]
    pub const fn has_flag(&self, flag: u32) -> bool {
        self.flags() & flag != 0
    }

    /// The geometry words of a record, for bit-exact comparison.
    ///
    /// The weight and the flags are deliberately excluded: a cross-faded record
    /// differs from its single-LOD twin in those words by design.
    #[must_use]
    pub const fn geometry_words(&self) -> [u32; 6] {
        [
            self.words[0],
            self.words[1],
            self.words[2],
            self.words[4],
            self.words[5],
            self.words[6],
        ]
    }

    fn new(position_mm: [i32; 3], normal_q15: [i32; 3], weight_q16: u32, flags: u32) -> Self {
        Self {
            words: [
                position_mm[0].cast_unsigned(),
                position_mm[1].cast_unsigned(),
                position_mm[2].cast_unsigned(),
                weight_q16,
                normal_q15[0].cast_unsigned(),
                normal_q15[1].cast_unsigned(),
                normal_q15[2].cast_unsigned(),
                flags,
            ],
        }
    }
}

/// One packed params block, 32 B / 8 words.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ScatterWindDeformParamsWord {
    words: [u32; 8],
}

impl ScatterWindDeformParamsWord {
    /// Builds the uniform block of one dispatch.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::VerticesPerInstanceZero`],
    /// [`ScatterWindDeformError::VerticesPerInstanceLimit`],
    /// [`ScatterWindDeformError::WeightOutOfRange`] and
    /// [`ScatterWindDeformError::VertexCountMismatch`] when the shape does not
    /// describe a complete instance block.
    pub fn new(
        instance_count: usize,
        vertices_per_instance: usize,
        weight_q16: u32,
        lod_b_present: bool,
    ) -> Result<Self, ScatterWindDeformError> {
        if vertices_per_instance == 0 {
            return Err(ScatterWindDeformError::VerticesPerInstanceZero);
        }
        if vertices_per_instance > SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE {
            return Err(ScatterWindDeformError::VerticesPerInstanceLimit {
                found: vertices_per_instance,
                limit: SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE,
            });
        }
        if weight_q16 > SCATTER_WIND_DEFORM_WEIGHT_ONE {
            return Err(ScatterWindDeformError::WeightOutOfRange {
                found: weight_q16,
                limit: SCATTER_WIND_DEFORM_WEIGHT_ONE,
            });
        }
        let count = instance_count
            .checked_mul(vertices_per_instance)
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        let flags = if lod_b_present {
            SCATTER_WIND_DEFORM_PARAM_FLAG_LOD_B_PRESENT
        } else {
            0
        };
        Ok(Self {
            words: [
                u32::try_from(count).map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?,
                u32::try_from(vertices_per_instance)
                    .map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?,
                weight_q16,
                u32::try_from(instance_count)
                    .map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?,
                SCATTER_WIND_DEFORM_ABI_VERSION,
                flags,
                0,
                0,
            ],
        })
    }

    /// Validates and adopts a packed params block.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::AbiVersionMismatch`],
    /// [`ScatterWindDeformError::ReservedNotZero`] and every shape refusal from
    /// [`Self::new`], because `count` must equal
    /// `instance_count * vertices_per_instance`.
    pub fn from_words(words: [u32; 8]) -> Result<Self, ScatterWindDeformError> {
        let abi_version = words[4];
        if abi_version != SCATTER_WIND_DEFORM_ABI_VERSION {
            return Err(ScatterWindDeformError::AbiVersionMismatch {
                found: abi_version,
                expected: SCATTER_WIND_DEFORM_ABI_VERSION,
            });
        }
        if words[6] != 0 {
            return Err(ScatterWindDeformError::ReservedNotZero { word: "params.0" });
        }
        if words[7] != 0 {
            return Err(ScatterWindDeformError::ReservedNotZero { word: "params.1" });
        }
        let count =
            usize::try_from(words[0]).map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
        let vertices_per_instance =
            usize::try_from(words[1]).map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
        let instance_count =
            usize::try_from(words[3]).map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
        let packed = Self::new(
            instance_count,
            vertices_per_instance,
            words[2],
            words[5] & SCATTER_WIND_DEFORM_PARAM_FLAG_LOD_B_PRESENT != 0,
        )?;
        if packed.vertex_count() != count {
            return Err(ScatterWindDeformError::VertexCountMismatch {
                expected: packed.vertex_count(),
                found: count,
            });
        }
        if words[5] & !SCATTER_WIND_DEFORM_PARAM_FLAG_LOD_B_PRESENT != 0 {
            return Err(ScatterWindDeformError::ReservedNotZero {
                word: "params.flags",
            });
        }
        Ok(packed)
    }

    /// The packed words.
    #[must_use]
    pub const fn words(&self) -> [u32; 8] {
        self.words
    }

    /// Vertices in this dispatch.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.words[0] as usize
    }

    /// Vertices per owned instance.
    #[must_use]
    pub const fn vertices_per_instance(&self) -> usize {
        self.words[1] as usize
    }

    /// LOD cross-fade weight, Q16.
    #[must_use]
    pub const fn weight_q16(&self) -> u32 {
        self.words[2]
    }

    /// Instances in this dispatch.
    #[must_use]
    pub const fn instance_count(&self) -> usize {
        self.words[3] as usize
    }

    /// The ABI revision this block was packed with.
    #[must_use]
    pub const fn abi_version(&self) -> u32 {
        self.words[4]
    }

    /// Whether the dispatch cross-fades a second LOD.
    #[must_use]
    pub const fn lod_b_present(&self) -> bool {
        self.words[5] & SCATTER_WIND_DEFORM_PARAM_FLAG_LOD_B_PRESENT != 0
    }
}

/// The bent form of one LOD sample, before any cross-fade.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ScatterWindDeformBend {
    /// Position after the bend, in millimetres.
    pub position_mm: [i32; 3],
    /// Normal after the bend and renormalisation, Q15 of length `32767`.
    pub normal_q15: [i32; 3],
    /// Whether the rotation applied; `false` means the sample was copied.
    pub bended: bool,
}

/// Bends one LOD sample with the CPU reference implementation.
///
/// This is the host mirror of the compute entry point: a total function of the
/// packed words that never panics, and the value the device is compared against.
#[must_use]
pub fn bend_lod(
    instance: &ScatterWindDeformInstanceWord,
    vertex: &ScatterWindDeformVertexWord,
) -> ScatterWindDeformBend {
    let position = vertex.position_mm();
    let normal = vertex.normal_q15();
    let [cos_q15, sin_q15] = tilt_cos_sin(instance.height_mm(), instance.bend_mm(), position[1]);
    if sin_q15 == 0 {
        return ScatterWindDeformBend {
            position_mm: position,
            normal_q15: normal,
            bended: false,
        };
    }
    let [dir_x, dir_z] = instance.direction_q15();
    let along = (dir_x * position[0] + dir_z * position[2]) >> 15;
    let across = (dir_z * position[0] - dir_x * position[2]) >> 15;
    let rotated_along = (along * cos_q15 + position[1] * sin_q15) >> 15;
    let rotated_y = (position[1] * cos_q15 - along * sin_q15) >> 15;
    let bent_position = [
        (dir_x * rotated_along + dir_z * across) >> 15,
        rotated_y,
        (dir_z * rotated_along - dir_x * across) >> 15,
    ];

    let normal_along = (dir_x * normal[0] + dir_z * normal[2]) >> 15;
    let normal_across = (dir_z * normal[0] - dir_x * normal[2]) >> 15;
    let normal_rotated_along = (normal_along * cos_q15 + normal[1] * sin_q15) >> 15;
    let normal_y = (normal[1] * cos_q15 - normal_along * sin_q15) >> 15;
    let bent_x = (dir_x * normal_rotated_along + dir_z * normal_across) >> 15;
    let bent_z = (dir_z * normal_rotated_along - dir_x * normal_across) >> 15;
    let length = integer_sqrt_u64(
        (i64::from(bent_x) * i64::from(bent_x)
            + i64::from(normal_y) * i64::from(normal_y)
            + i64::from(bent_z) * i64::from(bent_z)) as u64,
    );
    if length == 0 {
        return ScatterWindDeformBend {
            position_mm: bent_position,
            normal_q15: normal,
            bended: true,
        };
    }
    let scale = i64::from(SCATTER_WIND_DEFORM_Q15_MAX);
    let denominator = i64::try_from(length).unwrap_or(i64::from(SCATTER_WIND_DEFORM_Q15_MAX));
    ScatterWindDeformBend {
        position_mm: bent_position,
        normal_q15: [
            i32::try_from(i64::from(bent_x) * scale / denominator)
                .unwrap_or(SCATTER_WIND_DEFORM_Q15_MAX),
            i32::try_from(i64::from(normal_y) * scale / denominator)
                .unwrap_or(SCATTER_WIND_DEFORM_Q15_MAX),
            i32::try_from(i64::from(bent_z) * scale / denominator)
                .unwrap_or(SCATTER_WIND_DEFORM_Q15_MAX),
        ],
        bended: true,
    }
}

/// The ABI cross-fade of one component, `w == 0` giving `lod_a` and `w == 65536`
/// giving `lod_b` bit for bit.
#[must_use]
pub fn blend_component(lod_a: i32, lod_b: i32, weight_q16: u32) -> i32 {
    let weight = i32::try_from(weight_q16).unwrap_or(SCATTER_WIND_DEFORM_WEIGHT_ONE as i32);
    let one = SCATTER_WIND_DEFORM_WEIGHT_ONE as i32;
    ((lod_a * (one - weight) + 32_768) >> 16) + ((lod_b * weight + 32_768) >> 16)
}

/// The CPU reference for one record.
///
/// # Errors
///
/// [`ScatterWindDeformError::WeightOutOfRange`] when the weight is above Q16 one.
pub fn reference_record(
    instance: &ScatterWindDeformInstanceWord,
    lod_a: &ScatterWindDeformVertexWord,
    lod_b: &ScatterWindDeformVertexWord,
    weight_q16: u32,
    lod_b_present: bool,
) -> Result<ScatterWindDeformRecordWord, ScatterWindDeformError> {
    if weight_q16 > SCATTER_WIND_DEFORM_WEIGHT_ONE {
        return Err(ScatterWindDeformError::WeightOutOfRange {
            found: weight_q16,
            limit: SCATTER_WIND_DEFORM_WEIGHT_ONE,
        });
    }
    let bent_a = bend_lod(instance, lod_a);
    let mut flags = SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED;
    if lod_b_present {
        flags |= SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED;
    }
    if instance.is_still() {
        flags |= SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE;
    }
    if bent_a.bended {
        flags |= SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED;
    }
    if !lod_b_present {
        return Ok(ScatterWindDeformRecordWord::new(
            bent_a.position_mm,
            bent_a.normal_q15,
            weight_q16,
            flags,
        ));
    }
    let bent_b = bend_lod(instance, lod_b);
    let position = [0usize, 1, 2].map(|axis| {
        blend_component(
            bent_a.position_mm[axis],
            bent_b.position_mm[axis],
            weight_q16,
        )
    });
    let normal = [0usize, 1, 2]
        .map(|axis| blend_component(bent_a.normal_q15[axis], bent_b.normal_q15[axis], weight_q16));
    Ok(ScatterWindDeformRecordWord::new(
        position, normal, weight_q16, flags,
    ))
}

/// `cos`/`sin` of the local cantilever angle, Q15.
fn tilt_cos_sin(height_mm: u32, bend_mm: u32, local_y_mm: i32) -> [i32; 2] {
    let height = i32::try_from(height_mm).unwrap_or(SCATTER_WIND_DEFORM_Q15_MAX);
    let bent = i32::try_from(bend_mm).unwrap_or(SCATTER_WIND_DEFORM_Q15_MAX);
    let clamped = local_y_mm.clamp(0, height);
    if bend_mm == 0 {
        return [SCATTER_WIND_DEFORM_Q15_ONE, 0];
    }
    let local_bend = (bent * ((clamped * clamped) / height)) / height;
    if local_bend == 0 {
        return [SCATTER_WIND_DEFORM_Q15_ONE, 0];
    }
    // The hypotenuse is rounded *up*: a floored root makes `cos`/`sin` longer
    // than one Q15 unit, and a rotation longer than one scales the vertex
    // outward instead of preserving its distance. Rounding up makes the map
    // contractive, so `|p'| <= |p|` for every admitted vertex.
    let squared = (i64::from(height) * i64::from(height)
        + i64::from(local_bend) * i64::from(local_bend)) as u64;
    let hypotenuse = integer_sqrt_ceil_u64(squared);
    let denominator = i64::try_from(hypotenuse).unwrap_or(1);
    [
        i32::try_from(i64::from(height) * i64::from(SCATTER_WIND_DEFORM_Q15_ONE) / denominator)
            .unwrap_or(SCATTER_WIND_DEFORM_Q15_ONE),
        i32::try_from(i64::from(local_bend) * i64::from(SCATTER_WIND_DEFORM_Q15_ONE) / denominator)
            .unwrap_or(0),
    ]
}

/// Ceiling square root: the smallest `root` with `root * root >= value`.
fn integer_sqrt_ceil_u64(value: u64) -> u64 {
    let root = integer_sqrt_u64(value);
    if root
        .checked_mul(root)
        .is_some_and(|squared| squared < value)
    {
        root + 1
    } else {
        root
    }
}

/// Floor square root, shared by both sides of the comparison.
fn integer_sqrt_u64(value: u64) -> u64 {
    let mut remainder = value;
    let mut root = 0u64;
    let mut bit = 1u64 << 62;
    while bit > remainder {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// Rounds `numerator / denominator` half away from zero without any float.
fn round_div_signed(numerator: i64, denominator: i64) -> i64 {
    if denominator <= 0 {
        return 0;
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder.unsigned_abs() * 2 >= denominator.unsigned_abs() {
        quotient + numerator.signum()
    } else {
        quotient
    }
}

/// Q15 length of a packed horizontal direction.
fn direction_length(x: i32, z: i32) -> u32 {
    let squared = i64::from(x) * i64::from(x) + i64::from(z) * i64::from(z);
    u32::try_from(integer_sqrt_u64(squared as u64)).unwrap_or(u32::MAX)
}

/// Length of a Q15 normal.
fn normal_length(normal: [i32; 3]) -> u64 {
    let squared = normal.iter().fold(0i64, |total, &component| {
        total + i64::from(component) * i64::from(component)
    });
    integer_sqrt_u64(squared as u64)
}

/// One staged deformation request: instances plus both LOD vertex blocks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScatterWindDeformBatch {
    instances: Box<[ScatterWindDeformInstanceWord]>,
    lod_a: Box<[ScatterWindDeformVertexWord]>,
    lod_b: Box<[ScatterWindDeformVertexWord]>,
    vertices_per_instance: usize,
}

impl ScatterWindDeformBatch {
    /// Validates and adopts one request.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::VerticesPerInstanceZero`],
    /// [`ScatterWindDeformError::VerticesPerInstanceLimit`],
    /// [`ScatterWindDeformError::VertexCountMismatch`] and
    /// [`ScatterWindDeformError::ArithmeticOverflow`] for an inconsistent shape.
    pub fn new(
        instances: Vec<ScatterWindDeformInstanceWord>,
        lod_a: Vec<ScatterWindDeformVertexWord>,
        lod_b: Vec<ScatterWindDeformVertexWord>,
        vertices_per_instance: usize,
    ) -> Result<Self, ScatterWindDeformError> {
        if vertices_per_instance == 0 {
            return Err(ScatterWindDeformError::VerticesPerInstanceZero);
        }
        if vertices_per_instance > SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE {
            return Err(ScatterWindDeformError::VerticesPerInstanceLimit {
                found: vertices_per_instance,
                limit: SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE,
            });
        }
        let expected = instances
            .len()
            .checked_mul(vertices_per_instance)
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        if lod_a.len() != expected {
            return Err(ScatterWindDeformError::VertexCountMismatch {
                expected,
                found: lod_a.len(),
            });
        }
        if lod_b.len() != expected {
            return Err(ScatterWindDeformError::VertexCountMismatch {
                expected,
                found: lod_b.len(),
            });
        }
        Ok(Self {
            instances: instances.into_boxed_slice(),
            lod_a: lod_a.into_boxed_slice(),
            lod_b: lod_b.into_boxed_slice(),
            vertices_per_instance,
        })
    }

    /// Vertex count.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.lod_a.len()
    }

    /// Instance count.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// Vertices per instance.
    #[must_use]
    pub const fn vertices_per_instance(&self) -> usize {
        self.vertices_per_instance
    }

    /// The instance block.
    #[must_use]
    pub fn instances(&self) -> &[ScatterWindDeformInstanceWord] {
        &self.instances
    }

    /// The detailed LOD vertex block.
    #[must_use]
    pub fn lod_a(&self) -> &[ScatterWindDeformVertexWord] {
        &self.lod_a
    }

    /// The coarse LOD vertex block.
    #[must_use]
    pub fn lod_b(&self) -> &[ScatterWindDeformVertexWord] {
        &self.lod_b
    }

    /// Bytes this request occupies on both sides: instances, both LOD blocks,
    /// the record block and the params block.
    ///
    /// # Panics
    ///
    /// Never in practice: the counts are bounded by
    /// [`SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE`] and the resident
    /// budgets, so the products stay far below `u64`.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let instances = (self.instances.len() as u64) * SCATTER_WIND_DEFORM_INSTANCE_BYTES;
        let per_vertex = SCATTER_WIND_DEFORM_VERTEX_BYTES * 2 + SCATTER_WIND_DEFORM_RECORD_BYTES;
        instances + (self.vertex_count() as u64) * per_vertex + SCATTER_WIND_DEFORM_PARAMS_BYTES
    }

    /// Work units: one per vertex per dispatch.
    #[must_use]
    pub fn work(&self) -> u64 {
        self.vertex_count() as u64
    }

    /// A content fingerprint over every packed word, in a fixed order.
    ///
    /// The ledger uses it to classify `GeometryChanged` without keeping a second
    /// copy of the vertex data. It is a fingerprint, not an identity: a collision
    /// can only hide a rebuild, never mix up two keys.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET_BASIS;
        hash = fingerprint_words(
            hash,
            &[
                self.instances.len() as u32,
                self.vertices_per_instance as u32,
            ],
        );
        for instance in self.instances.iter() {
            hash = fingerprint_words(hash, &instance.words());
        }
        for vertex in self.lod_a.iter() {
            hash = fingerprint_words(hash, &vertex.words());
        }
        for vertex in self.lod_b.iter() {
            hash = fingerprint_words(hash, &vertex.words());
        }
        hash
    }

    /// The CPU reference record for one vertex index.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::UnknownKey`] when `vertex` is out of range and
    /// every refusal from [`reference_record`].
    pub fn reference_record(
        &self,
        vertex: usize,
        weight_q16: u32,
        lod_b_present: bool,
    ) -> Result<ScatterWindDeformRecordWord, ScatterWindDeformError> {
        if vertex >= self.vertex_count() {
            return Err(ScatterWindDeformError::UnknownKey);
        }
        let instance = &self.instances[vertex / self.vertices_per_instance];
        reference_record(
            instance,
            &self.lod_a[vertex],
            &self.lod_b[vertex],
            weight_q16,
            lod_b_present,
        )
    }
}

/// FNV-1a offset basis.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Folds `words` into `hash` as little-endian bytes.
fn fingerprint_words(mut hash: u64, words: &[u32]) -> u64 {
    for &word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

/// Admission limits of a deformation ledger.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindDeformBudget {
    /// Largest resident instance count.
    pub max_instances: usize,
    /// Largest vertices per instance of one entry.
    pub max_vertices_per_instance: usize,
    /// Largest resident vertex count.
    pub max_vertices: usize,
    /// Largest resident byte footprint.
    pub max_bytes: u64,
    /// Largest resident work, one unit per vertex per dispatch.
    pub max_work: u64,
}

impl ScatterWindDeformBudget {
    /// A budget sized from an instance count and a vertex count.
    ///
    /// The byte budget is the exact footprint of `max_vertices` vertices plus
    /// `max_instances` instances, so it can never admit more data than the vertex
    /// count already allows; the work budget is one unit per vertex.
    #[must_use]
    pub const fn for_vertices(max_vertices: usize, max_instances: usize) -> Self {
        let vertices = max_vertices as u64;
        Self {
            max_instances,
            max_vertices_per_instance: SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE,
            max_vertices,
            max_bytes: (max_instances as u64) * SCATTER_WIND_DEFORM_INSTANCE_BYTES
                + vertices
                    * (SCATTER_WIND_DEFORM_VERTEX_BYTES * 2 + SCATTER_WIND_DEFORM_RECORD_BYTES)
                + SCATTER_WIND_DEFORM_PARAMS_BYTES,
            max_work: vertices,
        }
    }
}

/// Accounting of one resident entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindDeformResident {
    key: ScatterWindDeformKey,
    instances: usize,
    vertices: usize,
    vertices_per_instance: usize,
    weight_q16: u32,
    bytes: u64,
    work: u64,
    fingerprint: u64,
}

impl ScatterWindDeformResident {
    /// The key of this entry.
    #[must_use]
    pub const fn key(&self) -> ScatterWindDeformKey {
        self.key
    }

    /// Instances owned by this entry.
    #[must_use]
    pub const fn instances(&self) -> usize {
        self.instances
    }

    /// Vertices owned by this entry, per LOD.
    #[must_use]
    pub const fn vertices(&self) -> usize {
        self.vertices
    }

    /// Vertices per instance.
    #[must_use]
    pub const fn vertices_per_instance(&self) -> usize {
        self.vertices_per_instance
    }

    /// The resident LOD weight, Q16.
    #[must_use]
    pub const fn weight_q16(&self) -> u32 {
        self.weight_q16
    }

    /// Bytes owned by this entry.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Work units owned by this entry.
    #[must_use]
    pub const fn work(&self) -> u64 {
        self.work
    }

    /// The content fingerprint of the staged request.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

/// The admission decision for one request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindDeformPlan {
    change: ScatterWindDeformChange,
    resident: ScatterWindDeformResident,
}

impl ScatterWindDeformPlan {
    /// What committing this plan would do.
    #[must_use]
    pub const fn change(&self) -> ScatterWindDeformChange {
        self.change
    }

    /// The accounting the entry would have after the commit.
    #[must_use]
    pub const fn resident(&self) -> ScatterWindDeformResident {
        self.resident
    }

    /// The key of the planned entry.
    #[must_use]
    pub const fn key(&self) -> ScatterWindDeformKey {
        self.resident.key
    }
}

/// Accounting returned when an entry is released.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindDeformReleased {
    /// The released key.
    pub key: ScatterWindDeformKey,
    /// Released instances.
    pub instances: usize,
    /// Released vertices per LOD.
    pub vertices: usize,
    /// Released bytes.
    pub bytes: u64,
    /// Released work units.
    pub work: u64,
}

/// Key of one resident deformation target.
///
/// The instance key is the structural identity of the scatter candidate and
/// `lod_pair` is the LOD transition it belongs to, so the key never contains the
/// LOD weight: a weight change keeps the key and forces an explicit
/// [`ScatterWindDeformChange::Rebuilt`], which is what stops a stale weight from
/// surviving a frame.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ScatterWindDeformKey {
    /// Structural identity of the scatter instance.
    pub instance: ScatterCandidateKey,
    /// LOD transition rank this target belongs to.
    pub lod_pair: u16,
}

impl ScatterWindDeformKey {
    /// Builds a key from an instance identity and a LOD transition rank.
    #[must_use]
    pub const fn new(instance: ScatterCandidateKey, lod_pair: u16) -> Self {
        Self { instance, lod_pair }
    }
}

/// Host-side admission and byte accounting of deformation targets.
///
/// The ledger owns no device storage: it decides what may exist, how many bytes
/// and work units it costs, and whether a request is a rebuild or a no-op. The
/// device cache in [`GpuScatterWindDeform`] mirrors it one to one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScatterWindDeformLedger {
    budget: ScatterWindDeformBudget,
    entries: HashMap<ScatterWindDeformKey, ScatterWindDeformResident>,
    generation: u64,
    instances: usize,
    vertices: usize,
    bytes: u64,
    work: u64,
}

impl ScatterWindDeformLedger {
    /// An empty ledger under `budget`.
    #[must_use]
    pub fn new(budget: ScatterWindDeformBudget) -> Self {
        Self {
            budget,
            entries: HashMap::new(),
            generation: 0,
            instances: 0,
            vertices: 0,
            bytes: 0,
            work: 0,
        }
    }

    /// The admission limits of this ledger.
    #[must_use]
    pub const fn budget(&self) -> ScatterWindDeformBudget {
        self.budget
    }

    /// The content generation, bumped by every accepted mutation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Resident entry count.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Resident instance count.
    #[must_use]
    pub const fn resident_instances(&self) -> usize {
        self.instances
    }

    /// Resident vertex count, per LOD.
    #[must_use]
    pub const fn resident_vertices(&self) -> usize {
        self.vertices
    }

    /// Resident byte footprint.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.bytes
    }

    /// Resident work units.
    #[must_use]
    pub const fn resident_work(&self) -> u64 {
        self.work
    }

    /// The accounting of one key, when resident.
    #[must_use]
    pub fn resident(&self, key: ScatterWindDeformKey) -> Option<&ScatterWindDeformResident> {
        self.entries.get(&key)
    }

    /// The resident keys, sorted for deterministic encoding.
    #[must_use]
    pub fn keys(&self) -> Vec<ScatterWindDeformKey> {
        let mut keys: Vec<ScatterWindDeformKey> = self.entries.keys().copied().collect();
        keys.sort_unstable();
        keys
    }

    /// Decides whether `batch` at `weight_q16` may be admitted under `key`.
    ///
    /// This is a pure function: it neither allocates nor mutates, so a caller can
    /// probe first and allocate between the probe and the commit.
    ///
    /// # Errors
    ///
    /// Every budget refusal, [`ScatterWindDeformError::WeightOutOfRange`] and
    /// [`ScatterWindDeformError::VerticesPerInstanceLimit`].
    pub fn plan(
        &self,
        key: ScatterWindDeformKey,
        batch: &ScatterWindDeformBatch,
        weight_q16: u32,
    ) -> Result<ScatterWindDeformPlan, ScatterWindDeformError> {
        if weight_q16 > SCATTER_WIND_DEFORM_WEIGHT_ONE {
            return Err(ScatterWindDeformError::WeightOutOfRange {
                found: weight_q16,
                limit: SCATTER_WIND_DEFORM_WEIGHT_ONE,
            });
        }
        if batch.vertices_per_instance() > self.budget.max_vertices_per_instance {
            return Err(ScatterWindDeformError::VerticesPerInstanceLimit {
                found: batch.vertices_per_instance(),
                limit: self.budget.max_vertices_per_instance,
            });
        }
        let resident = self.project(key, batch, weight_q16)?;
        let change = match self.entries.get(&key) {
            None => ScatterWindDeformChange::Inserted,
            Some(previous) => {
                if previous.vertices != resident.vertices
                    || previous.vertices_per_instance != resident.vertices_per_instance
                {
                    ScatterWindDeformChange::Rebuilt(ScatterWindDeformRebuildReason::ShapeChanged)
                } else if previous.weight_q16 != resident.weight_q16 {
                    ScatterWindDeformChange::Rebuilt(ScatterWindDeformRebuildReason::WeightChanged)
                } else if previous.fingerprint != resident.fingerprint {
                    ScatterWindDeformChange::Rebuilt(
                        ScatterWindDeformRebuildReason::GeometryChanged,
                    )
                } else {
                    ScatterWindDeformChange::Unchanged
                }
            }
        };
        Ok(ScatterWindDeformPlan { change, resident })
    }

    /// Applies a plan and returns what it did.
    ///
    /// The budgets are re-checked against the current accounting, so a plan that
    /// was admitted against a stale ledger is refused instead of overcommitting.
    ///
    /// # Errors
    ///
    /// The same refusals as [`Self::plan`].
    pub fn commit(
        &mut self,
        plan: ScatterWindDeformPlan,
    ) -> Result<ScatterWindDeformChange, ScatterWindDeformError> {
        if plan.change == ScatterWindDeformChange::Unchanged {
            return Ok(plan.change);
        }
        let key = plan.key();
        let previous = self.entries.get(&key).copied();
        let (instance_total, vertex_total, byte_total, work_total) = self.project_totals(
            previous.map_or((0, 0, 0, 0), |entry| {
                (entry.instances, entry.vertices, entry.bytes, entry.work)
            }),
            plan.resident,
        )?;
        self.entries.insert(key, plan.resident);
        self.instances = instance_total;
        self.vertices = vertex_total;
        self.bytes = byte_total;
        self.work = work_total;
        self.generation = self.generation.wrapping_add(1);
        Ok(plan.change)
    }

    /// Plans and commits in one step.
    ///
    /// # Errors
    ///
    /// The same refusals as [`Self::plan`].
    pub fn insert(
        &mut self,
        key: ScatterWindDeformKey,
        batch: &ScatterWindDeformBatch,
        weight_q16: u32,
    ) -> Result<ScatterWindDeformChange, ScatterWindDeformError> {
        let plan = self.plan(key, batch, weight_q16)?;
        self.commit(plan)
    }

    /// Releases one entry.
    #[must_use = "a missing key changes nothing, so the released accounting is the only result"]
    pub fn remove(&mut self, key: ScatterWindDeformKey) -> Option<ScatterWindDeformReleased> {
        let entry = self.entries.remove(&key)?;
        self.instances -= entry.instances;
        self.vertices -= entry.vertices;
        self.bytes -= entry.bytes;
        self.work -= entry.work;
        self.generation = self.generation.wrapping_add(1);
        Some(ScatterWindDeformReleased {
            key,
            instances: entry.instances,
            vertices: entry.vertices,
            bytes: entry.bytes,
            work: entry.work,
        })
    }

    /// Releases every entry and returns how many were released.
    pub fn clear(&mut self) -> usize {
        let released = self.entries.len();
        if released != 0 {
            self.entries.clear();
            self.instances = 0;
            self.vertices = 0;
            self.bytes = 0;
            self.work = 0;
            self.generation = self.generation.wrapping_add(1);
        }
        released
    }

    /// Projects the accounting of one request without reference to the entry it
    /// would replace.
    fn project(
        &self,
        key: ScatterWindDeformKey,
        batch: &ScatterWindDeformBatch,
        weight_q16: u32,
    ) -> Result<ScatterWindDeformResident, ScatterWindDeformError> {
        let resident = ScatterWindDeformResident {
            key,
            instances: batch.instance_count(),
            vertices: batch.vertex_count(),
            vertices_per_instance: batch.vertices_per_instance(),
            weight_q16,
            bytes: batch.bytes(),
            work: batch.work(),
            fingerprint: batch.fingerprint(),
        };
        let previous = self
            .entries
            .get(&key)
            .copied()
            .map_or((0, 0, 0, 0), |entry| {
                (entry.instances, entry.vertices, entry.bytes, entry.work)
            });
        self.project_totals(previous, resident)?;
        Ok(resident)
    }

    /// Checks the resident totals a replacement would produce.
    fn project_totals(
        &self,
        previous: (usize, usize, u64, u64),
        next: ScatterWindDeformResident,
    ) -> Result<(usize, usize, u64, u64), ScatterWindDeformError> {
        let (previous_instances, previous_vertices, previous_bytes, previous_work) = previous;
        let instances = self
            .instances
            .checked_sub(previous_instances)
            .and_then(|total| total.checked_add(next.instances))
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        let vertices = self
            .vertices
            .checked_sub(previous_vertices)
            .and_then(|total| total.checked_add(next.vertices))
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        let bytes = self
            .bytes
            .checked_sub(previous_bytes)
            .and_then(|total| total.checked_add(next.bytes))
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        let work = self
            .work
            .checked_sub(previous_work)
            .and_then(|total| total.checked_add(next.work))
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        if instances > self.budget.max_instances {
            return Err(ScatterWindDeformError::InstanceLimitExceeded {
                required: instances,
                limit: self.budget.max_instances,
            });
        }
        if vertices > self.budget.max_vertices {
            return Err(ScatterWindDeformError::VertexLimitExceeded {
                required: vertices,
                limit: self.budget.max_vertices,
            });
        }
        if bytes > self.budget.max_bytes {
            return Err(ScatterWindDeformError::ByteLimitExceeded {
                required: bytes,
                limit: self.budget.max_bytes,
            });
        }
        if work > self.budget.max_work {
            return Err(ScatterWindDeformError::WorkLimitExceeded {
                required: work,
                limit: self.budget.max_work,
            });
        }
        Ok((instances, vertices, bytes, work))
    }
}

/// One resident target's device storage.
struct ScatterWindDeformTarget {
    instances: wgpu::Buffer,
    lod_a: wgpu::Buffer,
    lod_b: wgpu::Buffer,
    records: wgpu::Buffer,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertices: usize,
}

/// Device-side holder of deformation targets, one pipeline and one bind group
/// layout shared by every resident target.
///
/// The cache mirrors [`ScatterWindDeformLedger`] one to one: the ledger decides
/// admission, this type owns the buffers. `encode_readback` first encodes the
/// dispatch and only then the copy, because a readback of a buffer nobody
/// dispatched reads zeros, which is indistinguishable from an all-zero result.
pub struct GpuScatterWindDeform {
    context: GpuContext,
    ledger: ScatterWindDeformLedger,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    device_limit: u64,
    targets: HashMap<ScatterWindDeformKey, ScatterWindDeformTarget>,
}

impl GpuScatterWindDeform {
    /// Builds the shared pipeline and the empty target set.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::DeviceLimit`] when a single params block or one
    /// instance/vertex/record block cannot be bound on this device.
    pub fn new(
        context: &GpuContext,
        budget: ScatterWindDeformBudget,
    ) -> Result<Self, ScatterWindDeformError> {
        let device = context.device();
        let limits = device.limits();
        let device_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        for required in [
            SCATTER_WIND_DEFORM_PARAMS_BYTES,
            SCATTER_WIND_DEFORM_INSTANCE_BYTES,
            SCATTER_WIND_DEFORM_VERTEX_BYTES,
            SCATTER_WIND_DEFORM_RECORD_BYTES,
        ] {
            if required > device_limit {
                return Err(ScatterWindDeformError::DeviceLimit {
                    required,
                    limit: device_limit,
                });
            }
        }
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter wind deform bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(SCATTER_WIND_DEFORM_PARAMS_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, SCATTER_WIND_DEFORM_INSTANCE_BYTES, true),
                storage_entry(2, SCATTER_WIND_DEFORM_VERTEX_BYTES, true),
                storage_entry(3, SCATTER_WIND_DEFORM_VERTEX_BYTES, true),
                storage_entry(4, SCATTER_WIND_DEFORM_RECORD_BYTES, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter wind deform"),
            source: wgpu::ShaderSource::Wgsl(SCATTER_WIND_DEFORM_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter wind deform layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scatter wind deform pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(SCATTER_WIND_DEFORM_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            context: context.clone(),
            ledger: ScatterWindDeformLedger::new(budget),
            pipeline,
            bind_group_layout,
            device_limit,
            targets: HashMap::new(),
        })
    }

    /// The admission accounting of this cache.
    #[must_use]
    pub const fn ledger(&self) -> &ScatterWindDeformLedger {
        &self.ledger
    }

    /// The byte budget the device can actually bind.
    #[must_use]
    pub const fn device_limit(&self) -> u64 {
        self.device_limit
    }

    /// Admits `batch` under `key` and uploads what changed.
    ///
    /// The order is admit, allocate, commit, upload: a refusal or an allocation
    /// failure leaves the resident set, the accounting and the device untouched.
    ///
    /// # Errors
    ///
    /// Every refusal from [`ScatterWindDeformLedger::plan`] plus
    /// [`ScatterWindDeformError::DeviceLimit`] when a target buffer would exceed
    /// the device limit.
    pub fn insert(
        &mut self,
        key: ScatterWindDeformKey,
        batch: &ScatterWindDeformBatch,
        weight_q16: u32,
    ) -> Result<ScatterWindDeformChange, ScatterWindDeformError> {
        let plan = self.ledger.plan(key, batch, weight_q16)?;
        let change = plan.change();
        if change == ScatterWindDeformChange::Unchanged {
            return Ok(change);
        }
        // The params block is validated before anything is allocated: a request
        // that cannot produce a dispatch must not leave storage behind.
        let params = ScatterWindDeformParamsWord::new(
            batch.instance_count(),
            batch.vertices_per_instance(),
            weight_q16,
            true,
        )?;
        let reallocate = change.needs_allocation() || !self.targets.contains_key(&key);
        let created = if reallocate {
            Some(self.create_target(batch)?)
        } else {
            None
        };
        self.ledger.commit(plan)?;
        if let Some(target) = created {
            self.targets.insert(key, target);
        }
        let target = self
            .targets
            .get_mut(&key)
            .ok_or(ScatterWindDeformError::UnknownKey)?;
        target.vertices = batch.vertex_count();
        // A weight change moves the params word and nothing else: the resident
        // vertices are already the ones this request carries.
        if !matches!(
            change,
            ScatterWindDeformChange::Rebuilt(ScatterWindDeformRebuildReason::WeightChanged)
        ) {
            self.context.queue().write_buffer(
                &target.instances,
                0,
                bytemuck::cast_slice(batch.instances()),
            );
            self.context.queue().write_buffer(
                &target.lod_a,
                0,
                bytemuck::cast_slice(batch.lod_a()),
            );
            self.context.queue().write_buffer(
                &target.lod_b,
                0,
                bytemuck::cast_slice(batch.lod_b()),
            );
        }
        self.context
            .queue()
            .write_buffer(&target.params, 0, bytemuck::bytes_of(&params));
        Ok(change)
    }

    /// Encodes the dispatch of one resident target.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::UnknownKey`] when the key is not resident.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        key: ScatterWindDeformKey,
    ) -> Result<u32, ScatterWindDeformError> {
        let target = self
            .targets
            .get(&key)
            .ok_or(ScatterWindDeformError::UnknownKey)?;
        let workgroups = u32::try_from(
            target.vertices.div_ceil(
                usize::try_from(SCATTER_WIND_DEFORM_WORKGROUP)
                    .map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?,
            ),
        )
        .map_err(|_| ScatterWindDeformError::ArithmeticOverflow)?;
        if workgroups == 0 {
            return Ok(0);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scatter wind deform"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &target.bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        Ok(workgroups)
    }

    /// Encodes every resident target in key order.
    ///
    /// The order is the sorted key order, not the hash order, so two frames with
    /// the same resident set encode the same command stream.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::UnknownKey`] for a key without device storage,
    /// which this cache never produces on its own.
    pub fn encode_all(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<usize, ScatterWindDeformError> {
        let mut dispatches = 0usize;
        for key in self.ledger.keys() {
            self.encode(encoder, key)?;
            dispatches += 1;
        }
        Ok(dispatches)
    }

    /// Copies the record block of one target into `destination`.
    ///
    /// The dispatch is encoded first: copying a buffer nobody dispatched reads
    /// zeros, which looks like a valid all-zero result.
    ///
    /// # Errors
    ///
    /// [`ScatterWindDeformError::UnknownKey`] and
    /// [`ScatterWindDeformError::ReadbackTooSmall`].
    pub fn encode_readback(
        &self,
        key: ScatterWindDeformKey,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
    ) -> Result<u64, ScatterWindDeformError> {
        let target = self
            .targets
            .get(&key)
            .ok_or(ScatterWindDeformError::UnknownKey)?;
        let bytes = (target.vertices as u64) * SCATTER_WIND_DEFORM_RECORD_BYTES;
        let required = offset
            .checked_add(bytes)
            .ok_or(ScatterWindDeformError::ArithmeticOverflow)?;
        if destination.size() < required {
            return Err(ScatterWindDeformError::ReadbackTooSmall {
                required,
                available: destination.size(),
            });
        }
        self.encode(encoder, key)?;
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(&target.records, 0, destination, offset, bytes);
        }
        Ok(bytes)
    }

    /// The record buffer of one resident target.
    #[must_use]
    pub fn records(&self, key: ScatterWindDeformKey) -> Option<&wgpu::Buffer> {
        self.targets.get(&key).map(|target| &target.records)
    }

    /// Releases one target and its device storage.
    #[must_use = "a missing key changes nothing, so the released accounting is the only result"]
    pub fn remove(&mut self, key: ScatterWindDeformKey) -> Option<ScatterWindDeformReleased> {
        let released = self.ledger.remove(key)?;
        self.targets.remove(&key);
        Some(released)
    }

    /// Releases every target and its device storage.
    pub fn clear(&mut self) {
        if self.targets.is_empty() {
            self.ledger.clear();
            return;
        }
        self.targets.clear();
        self.ledger.clear();
    }

    /// Creates the buffers and the bind group of one target.
    fn create_target(
        &self,
        batch: &ScatterWindDeformBatch,
    ) -> Result<ScatterWindDeformTarget, ScatterWindDeformError> {
        let device = self.context.device();
        let instance_bytes = (batch.instance_count() as u64) * SCATTER_WIND_DEFORM_INSTANCE_BYTES;
        let vertex_bytes = (batch.vertex_count() as u64) * SCATTER_WIND_DEFORM_VERTEX_BYTES;
        let record_bytes = (batch.vertex_count() as u64) * SCATTER_WIND_DEFORM_RECORD_BYTES;
        for required in [instance_bytes, vertex_bytes, record_bytes] {
            if required > self.device_limit {
                return Err(ScatterWindDeformError::DeviceLimit {
                    required,
                    limit: self.device_limit,
                });
            }
        }
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind deform instances"),
            size: instance_bytes.max(SCATTER_WIND_DEFORM_INSTANCE_BYTES),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lod_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind deform lod a"),
            size: vertex_bytes.max(SCATTER_WIND_DEFORM_VERTEX_BYTES),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lod_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind deform lod b"),
            size: vertex_bytes.max(SCATTER_WIND_DEFORM_VERTEX_BYTES),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind deform records"),
            size: record_bytes.max(SCATTER_WIND_DEFORM_RECORD_BYTES),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind deform params"),
            size: SCATTER_WIND_DEFORM_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scatter wind deform target"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lod_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lod_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: records.as_entire_binding(),
                },
            ],
        });
        Ok(ScatterWindDeformTarget {
            instances,
            lod_a,
            lod_b,
            records,
            params,
            bind_group,
            vertices: batch.vertex_count(),
        })
    }
}

/// A bind group layout entry for one storage buffer binding.
fn storage_entry(binding: u32, size: u64, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

impl fmt::Debug for GpuScatterWindDeform {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuScatterWindDeform")
            .field("targets", &self.targets.len())
            .field("resident_bytes", &self.ledger.resident_bytes())
            .field("device_limit", &self.device_limit)
            .finish()
    }
}

#[cfg(test)]
#[path = "../text/unit/scatter_wind_deform.rs"]
mod scatter_wind_deform_tests;
