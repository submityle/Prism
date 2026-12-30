//! GPU SDF sphere-batch contact solve.
//!
//! One `SdfContactCache::solve` tick, restricted to the SDF sphere batch path,
//! executed on the GPU with an integer-only compute kernel. The host keeps
//! ownership of contact generation (see `prism_world_physics_bridge::sdf`) and
//! of every per-contact constant; the device owns the only work that scales
//! with `contacts * iterations`: the velocity sweeps (normal impulse, then
//! Coulomb friction in the two tangent directions), the Baumgarte position
//! pass between rounds, and the torque-arm refit that follows each pass.
//!
//! # ABI
//!
//! Every device quantity is Q16.16 fixed point in an `i32`: resolution
//! `2^-16` (`SDF_SPHERE_SOLVE_FIXED_UNIT`), range `+/-32767.999...`. Nothing
//! the kernel reads or writes is a float, so no vendor latitude (FMA
//! contraction, denormal flush, transcendental `ULP`) can reach a result.
//!
//! One contact record is [`SDF_SPHERE_SOLVE_CONTACT_ROWS`] rows of four `i32`
//! ([`SDF_SPHERE_SOLVE_CONTACT_BYTES`] bytes); one result record is
//! [`SDF_SPHERE_SOLVE_RESULT_ROWS`] rows ([`SDF_SPHERE_SOLVE_RESULT_BYTES`]);
//! the uniform block is [`SDF_SPHERE_SOLVE_UNIFORM_BYTES`]. The row tables are
//! the documentation in `src/shaders/sdf_sphere_solve.wgsl`; this module is the
//! only producer ([`SdfSphereSolveContact::encode`]) and consumer
//! ([`SdfSphereSolveResult::from_record`]) of that layout.
//!
//! # Precision
//!
//! Packing rounds each physical field to the nearest representable fixed point,
//! so an input field is within `2^-17` of the caller's value, and every kernel
//! product is one rounded `Q16.16 x Q16.16 -> Q16.16` step. [`SdfSphereSolveTolerance`]
//! carries the resulting per-field bound on `|gpu - cpu|` together with the
//! config it was derived for; [`SdfSphereSolveTolerance::derive`] is the only
//! way to build one, and `docs/sdf_sphere_solve.md` records the derivation and
//! the measured maxima for the three fixtures.
//!
//! # Determinism
//!
//! The kernel has no workgroup memory, no barrier, no atomic and no
//! cross-thread read: one thread reads exactly one contact record and one
//! uniform row and writes exactly one result record. The mapping from work to
//! thread is therefore total, so neither the workgroup decomposition nor the
//! dispatch order can change a single bit.
//!
//! # Budgets
//!
//! Four limits are checked before any GPU resource is created and before any
//! result is written: sphere count, contact count, buffer bytes and dispatch
//! threads ([`SdfSphereSolveBudget::admit`]). A breach is a hard error, never a
//! silent fallback, because a clipped batch would produce plausible-looking
//! but wrong physics.

#[cfg(feature = "gpu")]
mod dispatch;
#[cfg(feature = "gpu")]
mod stage;

#[cfg(feature = "gpu")]
pub use dispatch::{
    solve_routed, SdfSphereSolveCounters, SdfSphereSolveFallbackReason, SdfSphereSolveOutcome,
};
#[cfg(feature = "gpu")]
pub use stage::GpuSdfSphereSolve;

use core::fmt;

/// Version of the integer ABI below. Bumped whenever a row or a word moves.
pub const SDF_SPHERE_SOLVE_ABI_VERSION: u32 = 1;

/// Fractional bits of the fixed-point representation.
pub const SDF_SPHERE_SOLVE_FRACTION_BITS: u32 = 16;

/// One unit of the fixed-point representation, as a float, for decoding.
pub const SDF_SPHERE_SOLVE_FIXED_UNIT: f32 = 1.0 / 65_536.0;

/// Largest physical magnitude the ABI can carry (`(2^31 - 1) / 2^16`).
pub const SDF_SPHERE_SOLVE_MAX_MAGNITUDE: f32 = 32_767.0;

/// Rows in one contact record.
pub const SDF_SPHERE_SOLVE_CONTACT_ROWS: usize = 20;

/// Bytes in one contact record.
pub const SDF_SPHERE_SOLVE_CONTACT_BYTES: u64 = 320;

/// Rows in one result record.
pub const SDF_SPHERE_SOLVE_RESULT_ROWS: usize = 9;

/// Bytes in one result record.
pub const SDF_SPHERE_SOLVE_RESULT_BYTES: u64 = 144;

/// Bytes in the uniform block.
pub const SDF_SPHERE_SOLVE_UNIFORM_BYTES: u64 = 32;

/// Threads per workgroup, matching `sdf_sphere_solve.wgsl`.
pub const SDF_SPHERE_SOLVE_WORKGROUP: u32 = 64;

/// Compute entry point name, matching `sdf_sphere_solve.wgsl`.
pub const SDF_SPHERE_SOLVE_ENTRY: &str = "sdf_sphere_solve_main";

/// WGSL source of the solve kernel.
pub const SDF_SPHERE_SOLVE_WGSL: &str = include_str!("shaders/sdf_sphere_solve.wgsl");

/// Deepest position round the ABI can carry (the `corrections` array width).
pub const SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS: u32 = 8;

/// Widest velocity iteration budget the ABI accepts.
pub const SDF_SPHERE_SOLVE_MAX_VELOCITY_ITERATIONS: u32 = 64;

/// Widest total iteration budget the ABI accepts.
pub const SDF_SPHERE_SOLVE_MAX_ITERATIONS: u32 = 256;

const FIXED_SCALE: f32 = 65_536.0;

fn encode_fixed(value: f32, contact: u32, field: &'static str) -> Result<i32, SdfSphereSolveError> {
    if !value.is_finite() {
        return Err(SdfSphereSolveError::NonFiniteField { contact, field });
    }
    let scaled = value * FIXED_SCALE;
    if scaled.abs() >= 2_147_483_647.0 {
        return Err(SdfSphereSolveError::FieldOutOfRange { contact, field });
    }
    Ok(scaled.round() as i32)
}

/// One `vec4<i32>` row of the device ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SdfSphereSolveWord {
    words: [i32; 4],
}

impl SdfSphereSolveWord {
    /// Builds a row from its four `i32` words.
    #[must_use]
    pub const fn new(words: [i32; 4]) -> Self {
        Self { words }
    }

    /// The four `i32` words, in row order.
    #[must_use]
    pub const fn words(&self) -> [i32; 4] {
        self.words
    }
}

/// One packed contact record: the exact bytes the kernel reads for one thread.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SdfSphereSolveContactRecord {
    /// The rows, in ABI order.
    pub rows: [SdfSphereSolveWord; SDF_SPHERE_SOLVE_CONTACT_ROWS],
}

impl SdfSphereSolveContactRecord {
    /// The `i32` at `row`/`column`, or `None` when the row does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.words().get(column).copied()
    }
}

/// One packed result record: the exact bytes the kernel writes for one thread.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SdfSphereSolveResultRecord {
    /// The rows, in ABI order.
    pub rows: [SdfSphereSolveWord; SDF_SPHERE_SOLVE_RESULT_ROWS],
}

impl SdfSphereSolveResultRecord {
    /// The `i32` at `row`/`column`, or `None` when the row does not exist.
    #[must_use]
    pub fn word(&self, row: usize, column: usize) -> Option<i32> {
        self.rows.get(row)?.words().get(column).copied()
    }

    /// Decodes one record from little-endian bytes, or `None` when `bytes` is
    /// not exactly one record long.
    ///
    /// The device writes `i32` words, so decoding is a pure byte shuffle: no
    /// value is reinterpreted, which is what makes a byte comparison between two
    /// dispatches meaningful.
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != SDF_SPHERE_SOLVE_RESULT_BYTES as usize {
            return None;
        }
        let mut rows = [SdfSphereSolveWord::default(); SDF_SPHERE_SOLVE_RESULT_ROWS];
        for (row, slot) in rows.iter_mut().enumerate() {
            let base = row * 16;
            let mut words = [0_i32; 4];
            for (column, word) in words.iter_mut().enumerate() {
                let offset = base + column * 4;
                let chunk = bytes.get(offset..offset + 4)?;
                let mut raw = [0_u8; 4];
                raw.copy_from_slice(chunk);
                *word = i32::from_le_bytes(raw);
            }
            *slot = SdfSphereSolveWord::new(words);
        }
        Some(Self { rows })
    }
}

/// One contact, in physical units, as the caller supplies it.
///
/// The layout mirrors `SdfContactCache`'s solved point: the normal and tangent
/// basis come from `tangent_basis`, the effective masses from `effective_mass`,
/// the world inverse inertia from `inverse_inertia_world`, and the friction
/// coefficients are the already-combined `SdfContactMaterial` values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfSphereSolveContact {
    /// `(body_a index, body_a generation, body_b index, body_b generation)`.
    pub handles: [u32; 4],
    /// Contact normal, pointing from body A to body B.
    pub normal: [f32; 3],
    /// The two tangent directions of `tangent_basis`.
    pub basis: [[f32; 3]; 2],
    /// Contact point minus body A position.
    pub radius_a: [f32; 3],
    /// Contact point minus body B position.
    pub radius_b: [f32; 3],
    /// Body A linear velocity.
    pub linear_a: [f32; 3],
    /// Body A angular velocity.
    pub angular_a: [f32; 3],
    /// Body B linear velocity.
    pub linear_b: [f32; 3],
    /// Body B angular velocity.
    pub angular_b: [f32; 3],
    /// Body A world inverse inertia, row major.
    pub inertia_a: [[f32; 3]; 3],
    /// Body B world inverse inertia, row major.
    pub inertia_b: [[f32; 3]; 3],
    /// Body A inverse mass, zero when immovable.
    pub inverse_mass_a: f32,
    /// Body B inverse mass, zero when immovable.
    pub inverse_mass_b: f32,
    /// Effective mass along the normal.
    pub mass_normal: f32,
    /// Effective mass along each tangent direction.
    pub mass_tangent: [f32; 2],
    /// Restitution target velocity along the normal.
    pub restitution_target: f32,
    /// Penetration depth, non-negative.
    pub penetration: f32,
    /// Combined static friction coefficient.
    pub static_friction: f32,
    /// Combined dynamic friction coefficient.
    pub dynamic_friction: f32,
    /// Warm-start normal impulse.
    pub warm_normal: f32,
    /// Warm-start tangent impulse.
    pub warm_tangent: [f32; 2],
}

impl SdfSphereSolveContact {
    /// Packs the contact into the device ABI.
    ///
    /// Fails closed on a non-finite field, on a field outside the fixed-point
    /// range, on a non-unit normal, on a basis that is not orthonormal to the
    /// normal, on negative inverse mass, effective mass or penetration, and on
    /// a negative friction coefficient or restitution target: each of those
    /// would make the kernel return plausible-looking nonsense.
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveError::NonFiniteField`],
    /// [`SdfSphereSolveError::FieldOutOfRange`],
    /// [`SdfSphereSolveError::DegenerateBasis`],
    /// [`SdfSphereSolveError::NegativeQuantity`] or
    /// [`SdfSphereSolveError::ArithmeticOverflow`].
    pub fn encode(&self, index: u32) -> Result<SdfSphereSolveContactRecord, SdfSphereSolveError> {
        Self::check_unit_frame(self.normal, self.basis, index)?;
        let mut rows = [SdfSphereSolveWord::default(); SDF_SPHERE_SOLVE_CONTACT_ROWS];
        let fixed = |value: f32, field: &'static str| encode_fixed(value, index, field);

        rows[0] = SdfSphereSolveWord::new([
            i32::try_from(self.handles[0]).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            i32::try_from(self.handles[1]).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            i32::try_from(self.handles[2]).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            i32::try_from(self.handles[3]).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
        ]);
        rows[1] = SdfSphereSolveWord::new([
            fixed(self.normal[0], "normal.x")?,
            fixed(self.normal[1], "normal.y")?,
            fixed(self.normal[2], "normal.z")?,
            0,
        ]);
        rows[2] = SdfSphereSolveWord::new([
            fixed(self.basis[0][0], "basis0.x")?,
            fixed(self.basis[0][1], "basis0.y")?,
            fixed(self.basis[0][2], "basis0.z")?,
            0,
        ]);
        rows[3] = SdfSphereSolveWord::new([
            fixed(self.basis[1][0], "basis1.x")?,
            fixed(self.basis[1][1], "basis1.y")?,
            fixed(self.basis[1][2], "basis1.z")?,
            0,
        ]);
        rows[4] = SdfSphereSolveWord::new([
            fixed(self.radius_a[0], "radius_a.x")?,
            fixed(self.radius_a[1], "radius_a.y")?,
            fixed(self.radius_a[2], "radius_a.z")?,
            0,
        ]);
        rows[5] = SdfSphereSolveWord::new([
            fixed(self.radius_b[0], "radius_b.x")?,
            fixed(self.radius_b[1], "radius_b.y")?,
            fixed(self.radius_b[2], "radius_b.z")?,
            0,
        ]);
        rows[6] = SdfSphereSolveWord::new([
            fixed(self.linear_a[0], "linear_a.x")?,
            fixed(self.linear_a[1], "linear_a.y")?,
            fixed(self.linear_a[2], "linear_a.z")?,
            0,
        ]);
        rows[7] = SdfSphereSolveWord::new([
            fixed(self.angular_a[0], "angular_a.x")?,
            fixed(self.angular_a[1], "angular_a.y")?,
            fixed(self.angular_a[2], "angular_a.z")?,
            0,
        ]);
        rows[8] = SdfSphereSolveWord::new([
            fixed(self.linear_b[0], "linear_b.x")?,
            fixed(self.linear_b[1], "linear_b.y")?,
            fixed(self.linear_b[2], "linear_b.z")?,
            0,
        ]);
        rows[9] = SdfSphereSolveWord::new([
            fixed(self.angular_b[0], "angular_b.x")?,
            fixed(self.angular_b[1], "angular_b.y")?,
            fixed(self.angular_b[2], "angular_b.z")?,
            0,
        ]);
        for (row, values) in self.inertia_a.iter().enumerate() {
            rows[10 + row] = SdfSphereSolveWord::new([
                fixed(values[0], "inertia_a.0")?,
                fixed(values[1], "inertia_a.1")?,
                fixed(values[2], "inertia_a.2")?,
                if row == 0 {
                    Self::check_inverse_mass(self.inverse_mass_a, index, "inverse_mass_a")?
                } else {
                    0
                },
            ]);
        }
        for (row, values) in self.inertia_b.iter().enumerate() {
            rows[13 + row] = SdfSphereSolveWord::new([
                fixed(values[0], "inertia_b.0")?,
                fixed(values[1], "inertia_b.1")?,
                fixed(values[2], "inertia_b.2")?,
                if row == 0 {
                    Self::check_inverse_mass(self.inverse_mass_b, index, "inverse_mass_b")?
                } else {
                    0
                },
            ]);
        }
        rows[16] = SdfSphereSolveWord::new([
            Self::check_mass(self.mass_normal, index, "mass_normal")?,
            Self::check_mass(self.mass_tangent[0], index, "mass_tangent.0")?,
            Self::check_mass(self.mass_tangent[1], index, "mass_tangent.1")?,
            Self::check_non_negative(self.restitution_target, index, "restitution_target")?,
        ]);
        rows[17] = SdfSphereSolveWord::new([
            Self::check_non_negative(self.penetration, index, "penetration")?,
            Self::check_non_negative(self.static_friction, index, "static_friction")?,
            Self::check_non_negative(self.dynamic_friction, index, "dynamic_friction")?,
            0,
        ]);
        rows[18] = SdfSphereSolveWord::new([
            fixed(self.warm_normal, "warm_normal")?,
            fixed(self.warm_tangent[0], "warm_tangent.0")?,
            fixed(self.warm_tangent[1], "warm_tangent.1")?,
            0,
        ]);
        Ok(SdfSphereSolveContactRecord { rows })
    }

    /// Whether this contact's body A is movable.
    #[must_use]
    pub fn movable_a(&self) -> bool {
        Self::body_movable(
            self.inverse_mass_a,
            self.inertia_a[0][0],
            self.inertia_a[1][1],
            self.inertia_a[2][2],
        )
    }

    /// Whether this contact's body B is movable.
    #[must_use]
    pub fn movable_b(&self) -> bool {
        Self::body_movable(
            self.inverse_mass_b,
            self.inertia_b[0][0],
            self.inertia_b[1][1],
            self.inertia_b[2][2],
        )
    }

    fn body_movable(inverse_mass: f32, i00: f32, i11: f32, i22: f32) -> bool {
        inverse_mass != 0.0 || i00 != 0.0 || i11 != 0.0 || i22 != 0.0
    }

    fn check_unit_frame(
        normal: [f32; 3],
        basis: [[f32; 3]; 2],
        index: u32,
    ) -> Result<(), SdfSphereSolveError> {
        for value in normal {
            if !value.is_finite() {
                return Err(SdfSphereSolveError::NonFiniteField {
                    contact: index,
                    field: "normal",
                });
            }
        }
        for direction in basis {
            for value in direction {
                if !value.is_finite() {
                    return Err(SdfSphereSolveError::NonFiniteField {
                        contact: index,
                        field: "basis",
                    });
                }
            }
        }
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let normal_length = dot(normal, normal);
        let basis0_length = dot(basis[0], basis[0]);
        let basis1_length = dot(basis[1], basis[1]);
        let tolerance = 1.0e-3;
        let unit = |length: f32| (length - 1.0).abs() <= tolerance;
        if !unit(normal_length) || !unit(basis0_length) || !unit(basis1_length) {
            return Err(SdfSphereSolveError::DegenerateBasis { contact: index });
        }
        if dot(normal, basis[0]).abs() > tolerance || dot(normal, basis[1]).abs() > tolerance {
            return Err(SdfSphereSolveError::DegenerateBasis { contact: index });
        }
        if dot(basis[0], basis[1]).abs() > tolerance {
            return Err(SdfSphereSolveError::DegenerateBasis { contact: index });
        }
        Ok(())
    }

    fn check_inverse_mass(
        value: f32,
        index: u32,
        field: &'static str,
    ) -> Result<i32, SdfSphereSolveError> {
        if value < 0.0 {
            return Err(SdfSphereSolveError::NegativeQuantity {
                contact: index,
                field,
            });
        }
        encode_fixed(value, index, field)
    }

    fn check_mass(value: f32, index: u32, field: &'static str) -> Result<i32, SdfSphereSolveError> {
        Self::check_non_negative(value, index, field)
    }

    fn check_non_negative(
        value: f32,
        index: u32,
        field: &'static str,
    ) -> Result<i32, SdfSphereSolveError> {
        if value < 0.0 {
            return Err(SdfSphereSolveError::NegativeQuantity {
                contact: index,
                field,
            });
        }
        encode_fixed(value, index, field)
    }
}

/// One solved contact, decoded back into physical units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfSphereSolveResult {
    /// The body handles, echoed from the input record.
    pub handles: [u32; 4],
    /// Accumulated normal impulse.
    pub normal_impulse: f32,
    /// Accumulated tangent impulse.
    pub tangent_impulse: [f32; 2],
    /// Largest single impulse delta applied by any sweep.
    pub max_impulse_delta: f32,
    /// Position correction applied in each round, zero where none applied.
    pub corrections: [f32; SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS as usize],
    /// Solved body A linear velocity.
    pub linear_a: [f32; 3],
    /// Solved body A angular velocity.
    pub angular_a: [f32; 3],
    /// Solved body B linear velocity.
    pub linear_b: [f32; 3],
    /// Solved body B angular velocity.
    pub angular_b: [f32; 3],
    /// Velocity sweeps executed.
    pub sweeps: u32,
    /// Position rounds executed.
    pub rounds: u32,
    /// Whether the stored impulse was applied as a warm start.
    pub warm_started: bool,
}

impl SdfSphereSolveResult {
    /// Decodes one device result record.
    #[must_use]
    pub fn from_record(record: &SdfSphereSolveResultRecord) -> Self {
        let word = |row: usize, column: usize| record.word(row, column).unwrap_or(0);
        let decode =
            |row: usize, column: usize| word(row, column) as f32 * SDF_SPHERE_SOLVE_FIXED_UNIT;
        let mut corrections = [0.0_f32; SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS as usize];
        for (round, slot) in corrections.iter_mut().enumerate() {
            *slot = decode(2 + round / 4, round % 4);
        }
        Self {
            handles: [
                u32::try_from(word(0, 0)).unwrap_or(0),
                u32::try_from(word(0, 1)).unwrap_or(0),
                u32::try_from(word(0, 2)).unwrap_or(0),
                u32::try_from(word(0, 3)).unwrap_or(0),
            ],
            normal_impulse: decode(1, 0),
            tangent_impulse: [decode(1, 1), decode(1, 2)],
            max_impulse_delta: decode(1, 3),
            corrections,
            linear_a: [decode(4, 0), decode(4, 1), decode(4, 2)],
            angular_a: [decode(5, 0), decode(5, 1), decode(5, 2)],
            linear_b: [decode(6, 0), decode(6, 1), decode(6, 2)],
            angular_b: [decode(7, 0), decode(7, 1), decode(7, 2)],
            sweeps: u32::try_from(word(8, 0)).unwrap_or(0),
            rounds: u32::try_from(word(8, 1)).unwrap_or(0),
            warm_started: word(8, 2) != 0,
        }
    }
}

/// The solver configuration one dispatch runs with.
///
/// The fields mirror `SdfContactSolverConfig` restricted to what the sphere
/// batch path uses. `convergence_impulse_tolerance` is deliberately absent: the
/// kernel has no global reduction, so it always spends the full
/// `velocity_iterations * position_rounds` budget, which is the CPU behaviour
/// at `convergence_impulse_tolerance == 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfSphereSolveConfig {
    /// Baumgarte position-correction factor.
    pub baumgarte: f32,
    /// Penetration depth left uncorrected.
    pub penetration_slop_m: f32,
    /// Cap on the corrected speed, in metres per second.
    pub max_correction_speed_m_s: f32,
    /// Total iteration cap.
    pub max_iterations: u32,
    /// Velocity sweeps per position round.
    pub velocity_iterations: u32,
    /// Position rounds per solve.
    pub position_rounds: u32,
    /// Tick length, used to turn the speed cap into a distance budget.
    pub time_step_s: f32,
}

impl Default for SdfSphereSolveConfig {
    fn default() -> Self {
        Self {
            baumgarte: 0.2,
            penetration_slop_m: 0.001,
            max_correction_speed_m_s: 4.0,
            max_iterations: 32,
            velocity_iterations: 4,
            position_rounds: 3,
            time_step_s: 1.0 / 60.0,
        }
    }
}

impl SdfSphereSolveConfig {
    /// The per-round distance budget the position pass may spend.
    #[must_use]
    pub fn position_budget_m(&self) -> f32 {
        self.max_correction_speed_m_s * self.time_step_s
    }

    /// Validates the configuration against the ABI and the kernel's loops.
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveConfigError::IterationBudgetExceeded`] when the
    /// product exceeds [`SdfSphereSolveConfig::max_iterations`], and a bounds
    /// variant for any field outside its documented range.
    pub fn validate(&self) -> Result<(), SdfSphereSolveConfigError> {
        if self.velocity_iterations == 0
            || self.velocity_iterations > SDF_SPHERE_SOLVE_MAX_VELOCITY_ITERATIONS
        {
            return Err(SdfSphereSolveConfigError::VelocityIterationsOutOfRange {
                value: self.velocity_iterations,
                limit: SDF_SPHERE_SOLVE_MAX_VELOCITY_ITERATIONS,
            });
        }
        if self.position_rounds == 0 || self.position_rounds > SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS
        {
            return Err(SdfSphereSolveConfigError::PositionRoundsOutOfRange {
                value: self.position_rounds,
                limit: SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS,
            });
        }
        if self.max_iterations == 0 || self.max_iterations > SDF_SPHERE_SOLVE_MAX_ITERATIONS {
            return Err(SdfSphereSolveConfigError::MaxIterationsOutOfRange {
                value: self.max_iterations,
                limit: SDF_SPHERE_SOLVE_MAX_ITERATIONS,
            });
        }
        let requested = u64::from(self.velocity_iterations) * u64::from(self.position_rounds);
        if requested > u64::from(self.max_iterations) {
            return Err(SdfSphereSolveConfigError::IterationBudgetExceeded {
                requested,
                limit: self.max_iterations,
            });
        }
        for (value, field) in [
            (self.baumgarte, "baumgarte"),
            (self.penetration_slop_m, "penetration_slop_m"),
            (self.max_correction_speed_m_s, "max_correction_speed_m_s"),
            (self.time_step_s, "time_step_s"),
        ] {
            if !value.is_finite() {
                return Err(SdfSphereSolveConfigError::NonFinite { field });
            }
            if value < 0.0 {
                return Err(SdfSphereSolveConfigError::Negative { field });
            }
        }
        if self.time_step_s == 0.0 {
            return Err(SdfSphereSolveConfigError::Negative {
                field: "time_step_s",
            });
        }
        Ok(())
    }

    /// Packs the configuration into the uniform block.
    ///
    /// This is the second half of the ABI, next to
    /// [`encode_contacts`]: a caller that builds its own device buffers packs
    /// the uniform rows here.
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveError::InvalidConfig`] when the configuration is
    /// out of range, and [`SdfSphereSolveError::FieldOutOfRange`] or
    /// [`SdfSphereSolveError::ArithmeticOverflow`] when a packed value does not
    /// fit the fixed-point word.
    pub fn encode(&self, contact_count: u32) -> Result<[i32; 8], SdfSphereSolveError> {
        self.validate()
            .map_err(SdfSphereSolveError::InvalidConfig)?;
        let index = u32::MAX;
        Ok([
            encode_fixed(self.baumgarte, index, "baumgarte")?,
            encode_fixed(self.penetration_slop_m, index, "penetration_slop_m")?,
            encode_fixed(self.position_budget_m(), index, "position_budget")?,
            i32::try_from(self.max_iterations)
                .map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            i32::try_from(self.velocity_iterations)
                .map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            i32::try_from(self.position_rounds)
                .map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            i32::try_from(contact_count).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?,
            0,
        ])
    }
}

/// Why a configuration was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfSphereSolveConfigError {
    /// `velocity_iterations` outside `1..=64`.
    VelocityIterationsOutOfRange {
        /// The rejected value.
        value: u32,
        /// The largest accepted value.
        limit: u32,
    },
    /// `position_rounds` outside `1..=8`.
    PositionRoundsOutOfRange {
        /// The rejected value.
        value: u32,
        /// The largest accepted value.
        limit: u32,
    },
    /// `max_iterations` outside `1..=256`.
    MaxIterationsOutOfRange {
        /// The rejected value.
        value: u32,
        /// The largest accepted value.
        limit: u32,
    },
    /// `velocity_iterations * position_rounds` exceeds `max_iterations`.
    IterationBudgetExceeded {
        /// The requested sweep count.
        requested: u64,
        /// The accepted cap.
        limit: u32,
    },
    /// A field was not finite.
    NonFinite {
        /// The field name.
        field: &'static str,
    },
    /// A field was negative.
    Negative {
        /// The field name.
        field: &'static str,
    },
}

impl fmt::Display for SdfSphereSolveConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VelocityIterationsOutOfRange { value, limit } => write!(
                formatter,
                "velocity_iterations {value} is outside 1..={limit}"
            ),
            Self::PositionRoundsOutOfRange { value, limit } => {
                write!(formatter, "position_rounds {value} is outside 1..={limit}")
            }
            Self::MaxIterationsOutOfRange { value, limit } => {
                write!(formatter, "max_iterations {value} is outside 1..={limit}")
            }
            Self::IterationBudgetExceeded { requested, limit } => write!(
                formatter,
                "velocity_iterations * position_rounds = {requested} exceeds max_iterations {limit}"
            ),
            Self::NonFinite { field } => write!(formatter, "config field {field} is not finite"),
            Self::Negative { field } => write!(formatter, "config field {field} is negative"),
        }
    }
}

impl core::error::Error for SdfSphereSolveConfigError {}

/// The four fail-closed budget limits, checked before any GPU resource exists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfSphereSolveBudget {
    /// Largest accepted sphere count.
    pub max_spheres: u32,
    /// Largest accepted contact count.
    pub max_contacts: u32,
    /// Largest accepted total owned buffer bytes.
    pub max_buffer_bytes: u64,
    /// Largest accepted dispatched thread count.
    pub max_dispatch_threads: u32,
}

impl Default for SdfSphereSolveBudget {
    fn default() -> Self {
        Self::for_contacts(4_096)
    }
}

impl SdfSphereSolveBudget {
    /// A budget sized for one batch of `contacts` contacts, one thread each.
    #[must_use]
    pub const fn for_contacts(contacts: u32) -> Self {
        let threads = contacts.saturating_add(SDF_SPHERE_SOLVE_WORKGROUP - 1)
            / SDF_SPHERE_SOLVE_WORKGROUP
            * SDF_SPHERE_SOLVE_WORKGROUP;
        Self {
            max_spheres: contacts,
            max_contacts: contacts,
            max_buffer_bytes: contacts as u64 * SDF_SPHERE_SOLVE_CONTACT_BYTES
                + contacts as u64 * SDF_SPHERE_SOLVE_RESULT_BYTES * 2
                + SDF_SPHERE_SOLVE_UNIFORM_BYTES,
            max_dispatch_threads: threads,
        }
    }

    /// Checks all four limits for one dispatch.
    ///
    /// The checks run in the documented order (spheres, contacts, threads,
    /// bytes) so a caller can rely on which limit reports first, and none of
    /// them touches a device.
    ///
    /// # Errors
    ///
    /// Returns the corresponding budget variant, or
    /// [`SdfSphereSolveError::ArithmeticOverflow`] when the byte totals leave
    /// `u64`.
    pub fn admit(
        &self,
        sphere_count: u32,
        contact_count: u32,
    ) -> Result<SdfSphereSolveBytes, SdfSphereSolveError> {
        if sphere_count > self.max_spheres {
            return Err(SdfSphereSolveError::SphereCountExceedsBudget {
                required: sphere_count,
                limit: self.max_spheres,
            });
        }
        if contact_count > self.max_contacts {
            return Err(SdfSphereSolveError::ContactCountExceedsBudget {
                required: contact_count,
                limit: self.max_contacts,
            });
        }
        let threads = u64::from(contact_count).div_ceil(u64::from(SDF_SPHERE_SOLVE_WORKGROUP))
            * u64::from(SDF_SPHERE_SOLVE_WORKGROUP);
        if threads > u64::from(self.max_dispatch_threads) {
            return Err(SdfSphereSolveError::DispatchThreadsExceeded {
                required: threads,
                limit: u64::from(self.max_dispatch_threads),
            });
        }
        let bytes = Self::bytes_for(contact_count)?;
        if bytes.total > self.max_buffer_bytes {
            return Err(SdfSphereSolveError::BufferBudgetExceeded {
                required: bytes.total,
                limit: self.max_buffer_bytes,
            });
        }
        Ok(bytes)
    }

    /// The byte totals for `contacts` records, without any limit check.
    ///
    /// A stage sizes its buffers from this so it can allocate for a capacity it
    /// has already admitted, without re-running the sphere and thread limits
    /// (which describe a dispatch, not an allocation).
    ///
    /// # Errors
    ///
    /// Returns [`SdfSphereSolveError::ArithmeticOverflow`] when a total leaves
    /// `u64`.
    pub fn bytes_for(contact_count: u32) -> Result<SdfSphereSolveBytes, SdfSphereSolveError> {
        let threads = u64::from(contact_count).div_ceil(u64::from(SDF_SPHERE_SOLVE_WORKGROUP))
            * u64::from(SDF_SPHERE_SOLVE_WORKGROUP);
        let contact_bytes = u64::from(contact_count)
            .checked_mul(SDF_SPHERE_SOLVE_CONTACT_BYTES)
            .ok_or(SdfSphereSolveError::ArithmeticOverflow)?;
        let result_bytes = u64::from(contact_count)
            .checked_mul(SDF_SPHERE_SOLVE_RESULT_BYTES)
            .ok_or(SdfSphereSolveError::ArithmeticOverflow)?;
        let total = contact_bytes
            .checked_add(result_bytes)
            .and_then(|value| value.checked_add(result_bytes))
            .and_then(|value| value.checked_add(SDF_SPHERE_SOLVE_UNIFORM_BYTES))
            .ok_or(SdfSphereSolveError::ArithmeticOverflow)?;
        Ok(SdfSphereSolveBytes {
            contacts: contact_bytes,
            results: result_bytes,
            uniforms: SDF_SPHERE_SOLVE_UNIFORM_BYTES,
            total,
            threads,
        })
    }
}

/// The byte and thread totals one admitted dispatch needs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfSphereSolveBytes {
    /// Bytes for the contact records.
    pub contacts: u64,
    /// Bytes for the result records.
    pub results: u64,
    /// Bytes for the uniform block.
    pub uniforms: u64,
    /// Bytes for the whole dispatch, including the read-back staging copy.
    pub total: u64,
    /// Threads the dispatch covers, rounded up to whole workgroups.
    pub threads: u64,
}

/// The per-field bound on `|gpu - cpu|`, with the sweeps it was derived for.
///
/// Every bound is `sweeps * steps * 2^-16 * gain`, where `steps` counts the
/// quantized operations one sweep can contribute to that field and `gain` is
/// the field's own unit conversion (`1` for impulses and velocities in their
/// own units, `inverse mass + |inverse inertia| * |radius|` for velocities
/// driven by an impulse). The derivation and the measured maxima are in
/// `docs/sdf_sphere_solve.md`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfSphereSolveTolerance {
    /// Bound on the normal impulse.
    pub normal_impulse: f32,
    /// Bound on each tangent impulse component.
    pub tangent_impulse: f32,
    /// Bound on the largest single impulse delta.
    pub max_impulse_delta: f32,
    /// Bound on each position correction.
    pub correction: f32,
    /// Bound on each linear velocity component.
    pub linear_velocity: f32,
    /// Bound on each angular velocity component.
    pub angular_velocity: f32,
}

impl SdfSphereSolveTolerance {
    /// Derives the bound for one configuration.
    #[must_use]
    pub fn derive(config: &SdfSphereSolveConfig) -> Self {
        let sweeps = f32::from(
            u16::try_from(
                config
                    .velocity_iterations
                    .saturating_mul(config.position_rounds),
            )
            .unwrap_or(u16::MAX),
        );
        let rounds = f32::from(u16::try_from(config.position_rounds).unwrap_or(u16::MAX));
        let unit = SDF_SPHERE_SOLVE_FIXED_UNIT;
        Self {
            normal_impulse: 8.0 * sweeps * unit,
            tangent_impulse: 8.0 * sweeps * unit,
            max_impulse_delta: 8.0 * sweeps * unit,
            correction: 4.0 * rounds * unit,
            linear_velocity: 16.0 * sweeps * unit,
            angular_velocity: 32.0 * sweeps * unit,
        }
    }

    /// Bound for one result field name, or `None` for an unknown field.
    #[must_use]
    pub fn field(&self, field: &str) -> Option<f32> {
        match field {
            "normal_impulse" => Some(self.normal_impulse),
            "tangent_impulse" => Some(self.tangent_impulse),
            "max_impulse_delta" => Some(self.max_impulse_delta),
            "correction" => Some(self.correction),
            "linear" => Some(self.linear_velocity),
            "angular" => Some(self.angular_velocity),
            _ => None,
        }
    }

    /// Every bound, paired with its field name, for a whole-record sweep.
    #[must_use]
    pub fn fields(&self) -> [(&'static str, f32); 6] {
        [
            ("normal_impulse", self.normal_impulse),
            ("tangent_impulse", self.tangent_impulse),
            ("max_impulse_delta", self.max_impulse_delta),
            ("correction", self.correction),
            ("linear", self.linear_velocity),
            ("angular", self.angular_velocity),
        ]
    }
}

/// Everything the solve can refuse before running.
#[derive(Clone, Debug, PartialEq)]
pub enum SdfSphereSolveError {
    /// The batch holds more spheres than the budget allows.
    SphereCountExceedsBudget {
        /// The requested count.
        required: u32,
        /// The accepted count.
        limit: u32,
    },
    /// The batch holds more contacts than the budget allows.
    ContactCountExceedsBudget {
        /// The requested count.
        required: u32,
        /// The accepted count.
        limit: u32,
    },
    /// The dispatch would cover more threads than the budget allows.
    DispatchThreadsExceeded {
        /// The requested count.
        required: u64,
        /// The accepted count.
        limit: u64,
    },
    /// The owned buffers would exceed the byte budget.
    BufferBudgetExceeded {
        /// The requested bytes.
        required: u64,
        /// The accepted bytes.
        limit: u64,
    },
    /// A byte or word total left its integer type.
    ArithmeticOverflow,
    /// The configuration was rejected.
    InvalidConfig(SdfSphereSolveConfigError),
    /// A field was not finite.
    NonFiniteField {
        /// The contact index.
        contact: u32,
        /// The field name.
        field: &'static str,
    },
    /// A field was outside the fixed-point range.
    FieldOutOfRange {
        /// The contact index.
        contact: u32,
        /// The field name.
        field: &'static str,
    },
    /// A quantity that must not be negative was negative.
    NegativeQuantity {
        /// The contact index.
        contact: u32,
        /// The field name.
        field: &'static str,
    },
    /// The normal/basis frame was not orthonormal.
    DegenerateBasis {
        /// The contact index.
        contact: u32,
    },
    /// A movable body appeared in more than one contact, so the contacts are
    /// not independent and one thread per contact would not be equivalent.
    SharedMovableBody {
        /// The second contact index.
        contact: u32,
        /// The first contact index.
        first: u32,
    },
    /// The device stage holds fewer contacts than the dispatch needs.
    CapacityExceeded {
        /// The requested count.
        required: u32,
        /// The staged capacity.
        capacity: u32,
    },
    /// The device reported a fault while staging or dispatching.
    DeviceFault {
        /// What failed.
        stage: &'static str,
        /// The device message.
        detail: String,
    },
}

impl fmt::Display for SdfSphereSolveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SphereCountExceedsBudget { required, limit } => {
                write!(formatter, "sphere count {required} exceeds budget {limit}")
            }
            Self::ContactCountExceedsBudget { required, limit } => {
                write!(formatter, "contact count {required} exceeds budget {limit}")
            }
            Self::DispatchThreadsExceeded { required, limit } => write!(
                formatter,
                "dispatch threads {required} exceeds budget {limit}"
            ),
            Self::BufferBudgetExceeded { required, limit } => {
                write!(formatter, "buffer bytes {required} exceed budget {limit}")
            }
            Self::ArithmeticOverflow => write!(formatter, "byte or word total overflowed"),
            Self::InvalidConfig(error) => write!(formatter, "invalid solver config: {error}"),
            Self::NonFiniteField { contact, field } => {
                write!(formatter, "contact {contact} field {field} is not finite")
            }
            Self::FieldOutOfRange { contact, field } => write!(
                formatter,
                "contact {contact} field {field} is outside the fixed-point range"
            ),
            Self::NegativeQuantity { contact, field } => {
                write!(formatter, "contact {contact} field {field} is negative")
            }
            Self::DegenerateBasis { contact } => write!(
                formatter,
                "contact {contact} normal/basis frame is not orthonormal"
            ),
            Self::SharedMovableBody { contact, first } => write!(
                formatter,
                "contact {contact} shares a movable body with contact {first}"
            ),
            Self::CapacityExceeded { required, capacity } => {
                write!(
                    formatter,
                    "contact count {required} exceeds stage capacity {capacity}"
                )
            }
            Self::DeviceFault { stage, detail } => {
                write!(formatter, "device fault while {}: {detail}", stage)
            }
        }
    }
}

impl core::error::Error for SdfSphereSolveError {}

/// Packs a whole batch into device records, validating each contact.
///
/// This is the single place a batch is admitted into the ABI, so the routing
/// layer can validate before it decides between GPU and CPU: a batch that the
/// kernel would mis-solve is refused on both routes rather than only on the one
/// that happens to encode it.
///
/// # Errors
///
/// Returns [`SdfSphereSolveError::SharedMovableBody`] and every packing variant
/// of [`SdfSphereSolveContact::encode`], plus
/// [`SdfSphereSolveError::ArithmeticOverflow`] for a batch index above `u32`.
pub fn encode_contacts(
    contacts: &[SdfSphereSolveContact],
) -> Result<Vec<SdfSphereSolveContactRecord>, SdfSphereSolveError> {
    check_contact_independence(contacts)?;
    let mut records = Vec::with_capacity(contacts.len());
    for (index, contact) in contacts.iter().enumerate() {
        let index = u32::try_from(index).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?;
        records.push(contact.encode(index)?);
    }
    Ok(records)
}

/// Rejects a batch whose contacts are not pairwise independent.
///
/// One thread per contact is only equivalent to the CPU's sequential sweep when
/// no movable body is touched twice, because a shared movable body would make
/// two contacts race through the same velocity. The SDF sphere path satisfies
/// this by construction (one manifold point per sphere, distinct sphere
/// handles), so a violation means the caller fed a non-sphere batch.
///
/// # Errors
///
/// Returns [`SdfSphereSolveError::SharedMovableBody`] naming both contacts.
pub fn check_contact_independence(
    contacts: &[SdfSphereSolveContact],
) -> Result<(), SdfSphereSolveError> {
    let mut seen: std::collections::BTreeMap<(u32, u32), u32> = std::collections::BTreeMap::new();
    for (index, contact) in contacts.iter().enumerate() {
        let index = u32::try_from(index).map_err(|_| SdfSphereSolveError::ArithmeticOverflow)?;
        let bodies = [
            (
                (contact.handles[0], contact.handles[1]),
                contact.movable_a(),
            ),
            (
                (contact.handles[2], contact.handles[3]),
                contact.movable_b(),
            ),
        ];
        for (handle, movable) in bodies {
            if !movable {
                continue;
            }
            if let Some(first) = seen.get(&handle) {
                return Err(SdfSphereSolveError::SharedMovableBody {
                    contact: index,
                    first: *first,
                });
            }
            seen.insert(handle, index);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../text/unit/sdf_sphere_solve.rs"]
mod sdf_sphere_solve_tests;
