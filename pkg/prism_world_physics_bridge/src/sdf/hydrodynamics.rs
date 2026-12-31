//! Water buoyancy and fluid drag for rigid bodies, in integer fixed point.
//!
//! The bridge crate's physics is rigid-body against rigid-body and rigid-body
//! against terrain. It has no liquid: a body that is authored inside a lake
//! falls through the surface as if the water were not there. This module adds
//! the missing force channel.
//!
//! # Scope and isolation
//!
//! This is a **separate, opt-in channel**. It does not live inside
//! [`super::SdfContactCache`], it does not read or write the contact cache, it
//! never constructs an [`super::SdfContactKey`], and it never draws from the
//! contact slots, the contact solve budgets, or the warm-start impulse tables.
//! The channel is off by default ([`SdfHydroConfig::DISABLED`]; a
//! [`SdfHydroChannel`] built with it returns an all-zero report and writes
//! nothing). With the channel off, a tick of the existing solver is bit for bit
//! the tick it was before this module existed, because no existing line of code
//! changed: the only edit outside this file is the `mod`/`pub use` wiring.
//!
//! The reason for a separate channel rather than a field inside the contact
//! solver is that the two have different failure modes. A contact solve is a
//! displacement problem that must converge; hydrodynamics is a force
//! accumulation that must be *bounded*. Keeping them apart means a hydro budget
//! rejection cannot leave a half-solved contact island behind, and a contact
//! iteration budget cannot silently change how much a body floats.
//!
//! # Numeric layer
//!
//! Every decision in this module is integer. Water level is millimetres
//! (`i32`), fluid velocity is millimetres per second (`i32`), density is
//! kilograms per cubic metre (`u32`), gravity is millimetres per second squared
//! (`i32`), and the time step is microseconds (`u32`). Submerged volume and the
//! buoyant velocity change are `i128` so a 100 m hull cannot overflow the
//! intermediate product. There is no `f32` anywhere on the decision path, so
//! "the same tick twice gives the same bits" is a property of integer
//! arithmetic rather than of a compiler's contraction choices.
//!
//! The one floating-point step is the *commit*: the world's rigid-body state is
//! `Vec3` in metres, so the final millimetres-per-second velocity is converted
//! once with `f64` and rounded to nearest into `f32`. That is the same boundary
//! [`super::orientation`] crosses, and it is the only place where a value is
//! lost.
//!
//! # One sample per body per tick
//!
//! The host supplies the water surface through [`SdfHydroSurface`]. The channel
//! probes it **exactly once per body per tick**, at the body centre, and stores
//! the answer in its own per-body state. The rest of the tick reads only that
//! snapshot. This is what makes "the surface is fixed within a tick" structural
//! instead of a promise: there is no second call site that could observe a
//! different water level, so a surface that moves between calls cannot make a
//! tick internally inconsistent.
//!
//! # Buoyancy model
//!
//! A body is modelled as a vertical prism of footprint `area_mm2` and height
//! `height_mm`, standing upright on its own local `+Y`. The free surface is a
//! horizontal plane at the sampled `level_mm`. The submerged volume is then the
//! depth integral of the prism's horizontal cross-section,
//!
//! ```text
//! h  = clamp(level_mm - (centre_y - height/2), 0, height)   // submerged height
//! V  = area_mm2 * h                                          // mm^3
//! ```
//!
//! which for a prism is exact: the cross-section is constant over `h`, so one
//! multiplication *is* the integral. (A quadrature would need to be fine enough
//! to resolve `h`; here there is nothing to resolve.)
//!
//! The buoyant velocity change follows from Archimedes in integer units. With
//! body mass `m_g` grams, fluid density `rho` kg/m^3, gravity `g` mm/s^2 and a
//! step of `dt_us` microseconds:
//!
//! ```text
//! displaced mass [g]   = V * rho / 1e6
//! buoyant force  [g*mm/s^2] = displaced mass * g
//! impulse        [g*mm/s]   = buoyant force * dt_us / 1e6
//! dv             [mm/s]     = impulse / m_g
//!                           = rho * V * g * dt_us / (1e12 * m_g)
//! ```
//!
//! so the whole model is one `i128` numerator over one `i128` denominator. For
//! a fully submerged body the algebra collapses to `dv = g * dt * rho/rho_body`
//! exactly, which is the analytic value the tests assert.
//!
//! ## What the model gets wrong, and by how much
//!
//! `V` is the volume of an *upright* prism. A body that is tilted by `theta`
//! against a horizontal surface has its true submerged volume differ by at most
//! the wedge between the prism and the tilted solid, whose volume is bounded by
//! `(1 - cos theta) * height * area`. The bound is reported by the design doc
//! together with a measured worst case; the tests measure it against a voxel
//! reference at several angles. The error is first order in `1 - cos theta`, so
//! it is negligible for a floating crate that levels itself out and material for
//! a body held at 30 degrees. Everything else the model omits is listed under
//! "unfinished" in the design doc: no torque, no stratification, no wave orbital
//! velocity, no surface gradient across the footprint.
//!
//! # Drag model
//!
//! Drag acts on the **relative** velocity `r = v - v_fluid`, per axis, and is
//! discretised implicitly:
//!
//! ```text
//! q_den  = 65536 * 1e6                        // Q16.16 / (1e6 us) denominator
//! q_num  = k1_q16 * dt_us + k2_q16 * |r| * dt_us
//! r_next = r * q_den / (q_den + q_num)         // truncating integer division
//! v_next = v_fluid + r_next
//! ```
//!
//! Writing `gamma = q_den / (q_den + q_num)` makes the discrete operator
//! `D(r) = gamma * r` with `gamma` in `(0, 1]`. Three consequences follow
//! immediately and hold for *every* coefficient, including absurd ones:
//!
//! * `|D(r)| <= |r|` — the step is never expansive.
//! * `sign(D(r)) == sign(r)` — drag never pushes a body past the fluid velocity,
//!   so it can never reverse the direction of relative motion and inject energy.
//! * `gamma == 1` exactly if and only if `q_num == 0`, so zero coefficients are
//!   a bit-exact no-op rather than an approximation of one.
//!
//! There is therefore **no stability condition on the coefficients**: the
//! implicit form is unconditionally stable (A-stable for this scalar linear
//! problem), whereas an explicit `r_next = r - k1*dt*r - k2*dt*|r|*r` diverges
//! as soon as `k1*dt > 2`. The tests walk the coefficient to `u32::MAX` and to
//! `u32::MAX` on both axes at once and check the two invariants by bit.
//!
//! The *buoyancy* is explicit in velocity (a `dv`, like gravity), which does
//! impose a separate condition: the vertical spring formed by buoyancy against
//! weight has `omega^2 = rho * area / m` and stays bounded for `omega*dt < 2`.
//! In integer terms `omega * dt < 2` is exactly
//! `gravity * dt_us^2 < 4 * d_eq * 1e12`, a comparison with no square root in
//! it, and the channel reports the worst `omega*dt` of the tick as Q16.16 in
//! [`SdfHydroReport::max_spring_q16`]. The condition is a property of the
//! authoring (step size versus floating depth), not of a coefficient, so it is
//! reported rather than enforced; the design doc records the measured margin.
//!
//! # Budgets
//!
//! Three fail-closed dimensions, all checked **before the first write to the
//! world**:
//!
//! | budget | dimension | checked |
//! | --- | --- | --- |
//! | `max_samples` | candidate bodies (one probe each) | before sampling |
//! | `max_immersed_bodies` | bodies that turned out to be in the water | after sampling |
//! | `max_work` | `samples * 1 + immersed * 8` | after immersion is known |
//!
//! Each rejection carries `required` and `limit`, and leaves the world and the
//! channel's published state bit-identical: the evaluation pass writes into a
//! scratch buffer that is only swapped into the published slot on success.
//!
//! # Determinism
//!
//! Candidates are resolved in a canonical order (body index, then generation)
//! that is rebuilt whenever the body set changes, so the result does not depend
//! on the order the host registered its bodies. Every per-body quantity is
//! computed from the pre-tick snapshot taken in the first pass, so a later body
//! can never see an earlier body's write. There is no hash map, no thread, no
//! clock and no allocation on the hot path. Replaying the same tick therefore
//! reproduces every bit.

use core::fmt;

use glam::Vec3;
use prism_physics_core::{BodyHandle, BodyKind, PhysicsWorld};

/// Millimetres in one metre.
pub const SDF_HYDRO_MM_PER_M: i64 = 1_000;

/// Microseconds in one second.
pub const SDF_HYDRO_US_PER_S: i64 = 1_000_000;

/// One in Q16.16, the fixed-point scale of the drag coefficients.
pub const SDF_HYDRO_Q16_ONE: u32 = 65_536;

/// Density of liquid water, in kilograms per cubic metre.
pub const SDF_HYDRO_WATER_DENSITY_KG_M3: u32 = 1_000;

/// Work units charged per surface probe.
pub const SDF_HYDRO_WORK_PER_SAMPLE: u64 = 1;

/// Work units charged per immersed body.
///
/// Eight: one for the depth integral, three for the buoyant axis update, three
/// for the drag axes, and one for the commit.
pub const SDF_HYDRO_WORK_PER_BODY: u64 = 8;

/// Largest footprint area a body may declare, in square millimetres.
///
/// 10^10 mm^2 is 10 m by 10 m; the cap keeps every intermediate product inside
/// `i128` with orders of magnitude to spare.
pub const SDF_HYDRO_MAX_AREA_MM2: u64 = 10_000_000_000;

/// Largest prism height a body may declare, in millimetres (one kilometre).
pub const SDF_HYDRO_MAX_HEIGHT_MM: u32 = 1_000_000;

/// Largest body mass a body may declare, in grams (one million tonnes).
pub const SDF_HYDRO_MAX_MASS_G: u64 = 1_000_000_000_000;

/// Densest fluid the channel accepts, in kilograms per cubic metre.
///
/// 30 000 kg/m^3 is more than twice mercury, so a legitimate surface never
/// reaches it.
pub const SDF_HYDRO_MAX_DENSITY_KG_M3: u32 = 30_000;

/// Largest gravity magnitude the channel accepts, in millimetres per second
/// squared.
pub const SDF_HYDRO_MAX_GRAVITY_MM_S2: i32 = 1_000_000;

/// Largest time step the channel accepts, in microseconds (one second).
pub const SDF_HYDRO_MAX_DT_US: u32 = 1_000_000;

/// Largest absolute world coordinate the channel quantizes, in millimetres.
pub const SDF_HYDRO_MAX_ABS_COORD_MM: i64 = 1_000_000_000_000_000;

/// Largest absolute linear velocity the channel quantizes, in millimetres per
/// second.
pub const SDF_HYDRO_MAX_ABS_VELOCITY_MM_S: i64 = 1_000_000_000;

/// One water-surface answer at one probe point.
///
/// The sample describes the *column* of fluid the probe stands in, not the
/// probe's own submersion. A host returns `wet = false` only where there is no
/// water body at all (dry land, or outside the lake's footprint); a probe above
/// a lake still returns `wet = true` together with the surface height, and the
/// channel works out how much of the body is under it. That split lets one
/// sample describe both a floating and a beached body.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfHydroSample {
    /// Height of the free surface at the probe, in millimetres.
    pub level_mm: i32,
    /// Fluid velocity at the probe, in millimetres per second.
    pub flow_mm_s: [i32; 3],
    /// Fluid density at the probe, in kilograms per cubic metre.
    pub density_kg_m3: u32,
    /// Whether a fluid body covers the probe location at all.
    pub wet: bool,
}

/// Host-provided water surface used by [`SdfHydroChannel::solve`].
///
/// # Contract
///
/// The channel calls [`sample_water`](SdfHydroSurface::sample_water) exactly
/// once per candidate body per tick and keeps the answer, so an implementation
/// does not have to be referentially transparent across calls within a tick. It
/// *is* required to be a total function of the probe point: the same point must
/// give the same sample on a replay of the same tick, otherwise the channel's
/// determinism guarantee reduces to the host's.
///
/// Returning a `density_kg_m3` above [`SDF_HYDRO_MAX_DENSITY_KG_M3`] fails the
/// tick with [`SdfHydroError::InvalidSample`] before any write, so a broken
/// surface cannot silently produce a 10^12 kg buoyant impulse.
pub trait SdfHydroSurface {
    /// Returns the fluid column under `point_mm`.
    fn sample_water(&self, point_mm: [i64; 3]) -> SdfHydroSample;
}

/// How much of a body is inside the fluid during one tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub enum SdfHydroImmersion {
    /// No part of the prism is below the free surface: zero impulse, zero drag.
    #[default]
    Dry,
    /// Some, but not all, of the prism is submerged.
    Partial,
    /// The whole prism is below the free surface.
    Submerged,
}

impl SdfHydroImmersion {
    /// Whether the body received any hydrodynamic impulse this tick.
    #[must_use]
    pub const fn is_wet(self) -> bool {
        !matches!(self, Self::Dry)
    }
}

/// One body registered with a [`SdfHydroChannel`].
///
/// The prism is `area_mm2` of footprint and `height_mm` tall, centred on the
/// body's centre of mass and standing on the body's local `+Y`. `mass_g` is the
/// body's mass in grams and must equal the world's mass for the floating depth
/// to be physical; the channel does not read it back from
/// `MassProperties::inv_mass` because the inverse is lossy and the whole model
/// is integer.
///
/// The drag coefficients are Q16.16: `linear_drag_q16` is `k1 * 65536` for a
/// `k1` in 1/s, and `quadratic_drag_q16` is `k2 * 65536` for a `k2` in
/// 1/(mm/s). A coefficient of zero disables that term bit-exactly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfHydroBody {
    /// The world body this prism tracks.
    pub body: BodyHandle,
    /// Footprint area of the vertical prism, in square millimetres.
    pub area_mm2: u64,
    /// Full height of the prism along the body's local `+Y`, in millimetres.
    pub height_mm: u32,
    /// Body mass, in grams.
    pub mass_g: u64,
    /// Linear (Stokes) drag in Q16.16 1/s.
    pub linear_drag_q16: u32,
    /// Quadratic drag in Q16.16 1/(mm/s).
    pub quadratic_drag_q16: u32,
}

impl SdfHydroBody {
    /// Builds an undamped prism for `body`.
    #[must_use]
    pub const fn new(body: BodyHandle, area_mm2: u64, height_mm: u32, mass_g: u64) -> Self {
        Self {
            body,
            area_mm2,
            height_mm,
            mass_g,
            linear_drag_q16: 0,
            quadratic_drag_q16: 0,
        }
    }

    /// Sets both drag coefficients, in Q16.16.
    #[must_use]
    pub const fn with_drag(mut self, linear_drag_q16: u32, quadratic_drag_q16: u32) -> Self {
        self.linear_drag_q16 = linear_drag_q16;
        self.quadratic_drag_q16 = quadratic_drag_q16;
        self
    }

    /// Checks the descriptor against the hard caps.
    fn validate(&self) -> Result<(), SdfHydroError> {
        if self.area_mm2 == 0 || self.area_mm2 > SDF_HYDRO_MAX_AREA_MM2 {
            return Err(SdfHydroError::InvalidBodyConfig {
                body: self.body,
                field: "area_mm2",
            });
        }
        if self.height_mm == 0 || self.height_mm > SDF_HYDRO_MAX_HEIGHT_MM {
            return Err(SdfHydroError::InvalidBodyConfig {
                body: self.body,
                field: "height_mm",
            });
        }
        if self.mass_g == 0 || self.mass_g > SDF_HYDRO_MAX_MASS_G {
            return Err(SdfHydroError::InvalidBodyConfig {
                body: self.body,
                field: "mass_g",
            });
        }
        // A body cannot hold more mass than its own volume filled with the
        // densest accepted fluid. Beyond that the descriptor is a units bug and
        // the floating depth would exceed the prism height, so the equilibrium
        // test would have nothing to find.
        let volume_mm3 = u128::from(self.area_mm2).saturating_mul(u128::from(self.height_mm));
        let hydrometer_g = volume_mm3.saturating_mul(u128::from(SDF_HYDRO_MAX_DENSITY_KG_M3));
        let body_g = u128::from(self.mass_g).saturating_mul(1_000_000);
        if body_g > hydrometer_g {
            return Err(SdfHydroError::InvalidBodyConfig {
                body: self.body,
                field: "mass_g",
            });
        }
        Ok(())
    }
}

/// Channel configuration.
///
/// [`DISABLED`](SdfHydroConfig::DISABLED) is the default: the channel allocates
/// its buffers but every tick returns an all-zero report and writes nothing, so
/// a host can wire it in unconditionally without changing any existing motion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfHydroConfig {
    /// Whether the channel runs at all.
    pub enabled: bool,
    /// Gravity magnitude along `-Y`, in millimetres per second squared.
    pub gravity_mm_s2: i32,
    /// Largest number of surface probes in one tick.
    pub max_samples: usize,
    /// Largest number of bodies that may be immersed in one tick.
    pub max_immersed_bodies: usize,
    /// Largest total work in one tick.
    ///
    /// One unit per probe plus [`SDF_HYDRO_WORK_PER_BODY`] per immersed body.
    pub max_work: u64,
}

impl SdfHydroConfig {
    /// The default, off configuration.
    pub const DISABLED: Self = Self {
        enabled: false,
        gravity_mm_s2: 9_810,
        max_samples: 0,
        max_immersed_bodies: 0,
        max_work: 0,
    };

    /// An enabled configuration with the three budgets supplied.
    ///
    /// `max_samples`, `max_immersed_bodies` and `max_work` may be zero; a zero
    /// cap is legal and rejects every tick that would need one unit, which is
    /// the documented way to prove a budget is wired to a real decision.
    #[must_use]
    pub const fn new(
        gravity_mm_s2: i32,
        max_samples: usize,
        max_immersed_bodies: usize,
        max_work: u64,
    ) -> Self {
        Self {
            enabled: true,
            gravity_mm_s2,
            max_samples,
            max_immersed_bodies,
            max_work,
        }
    }

    /// Validates the configuration.
    ///
    /// A disabled configuration is always valid: it has no numeric effect.
    pub fn validate(&self) -> Result<(), SdfHydroError> {
        if !self.enabled {
            return Ok(());
        }
        if self.gravity_mm_s2 <= 0 || self.gravity_mm_s2 > SDF_HYDRO_MAX_GRAVITY_MM_S2 {
            return Err(SdfHydroError::InvalidConfig {
                field: "gravity_mm_s2",
            });
        }
        Ok(())
    }
}

/// The channel's published state for one body after the last successful tick.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfHydroBodyState {
    /// The body this state belongs to.
    pub body: BodyHandle,
    /// How much of the prism was inside the fluid.
    pub immersion: SdfHydroImmersion,
    /// Quantized centre used as the probe point, in millimetres.
    pub centre_mm: [i64; 3],
    /// Linear velocity before the tick, in millimetres per second.
    pub velocity_mm_s: [i64; 3],
    /// Linear velocity the channel committed, in millimetres per second.
    pub next_velocity_mm_s: [i64; 3],
    /// The single surface sample the tick used for this body.
    pub sample: SdfHydroSample,
    /// Submerged height of the prism, in millimetres, in `[0, height_mm]`.
    pub submerged_height_mm: i64,
    /// Submerged volume of the prism, in cubic millimetres.
    pub submerged_volume_mm3: i128,
    /// Buoyant velocity change along `+Y`, in millimetres per second.
    pub buoyancy_dv_mm_s: i128,
    /// Drag velocity change per axis, in millimetres per second.
    pub drag_dv_mm_s: [i128; 3],
    /// `omega * dt` of this body's buoyancy spring, in Q16.16.
    ///
    /// Zero for a body that cannot reach equilibrium inside its own height
    /// (fully submerged and still buoyant, or dry).
    pub spring_q16: u32,
}

/// Result of one [`SdfHydroChannel::solve`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SdfHydroReport {
    /// Bodies registered with the channel.
    pub registered: usize,
    /// Bodies that passed the resolve pass (dynamic, valid, quantizable).
    pub candidates: usize,
    /// Bodies skipped because they are not dynamic or not in the world.
    pub skipped: usize,
    /// Surface probes issued. Equals [`Self::candidates`].
    pub sampled: usize,
    /// Bodies with any part below the surface.
    pub immersed: usize,
    /// Bodies completely below the surface.
    pub fully_submerged: usize,
    /// Bodies partially below the surface.
    pub partial: usize,
    /// Bodies that were candidates but stayed dry.
    pub dry: usize,
    /// Total submerged volume, in cubic millimetres.
    pub displaced_volume_mm3: i128,
    /// Sum of every body's buoyant velocity change, in millimetres per second.
    pub buoyancy_dv_mm_s: i128,
    /// Sum of every body's drag velocity change per axis, in millimetres per
    /// second.
    pub drag_dv_mm_s: [i128; 3],
    /// Worst `omega * dt` of the tick's buoyancy springs, in Q16.16.
    pub max_spring_q16: u32,
    /// Charged work units.
    pub work: u64,
    /// Velocity writes committed to the world.
    pub writes: usize,
}

impl SdfHydroReport {
    /// Whether every buoyancy spring of the tick satisfies `omega * dt < 2`.
    ///
    /// The condition is `omega * dt < 2` with `omega * dt` the value reported by
    /// [`Self::max_spring_q16`], so the comparison is `q16 < 2 * 65_536`.
    #[must_use]
    pub const fn springs_are_stable(&self) -> bool {
        self.max_spring_q16 < 2 * SDF_HYDRO_Q16_ONE
    }
}

/// Failure modes of the water hydrodynamics channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfHydroError {
    /// A configuration field is outside its accepted range.
    InvalidConfig {
        /// The offending field name.
        field: &'static str,
    },
    /// A registered body descriptor is outside its accepted range.
    InvalidBodyConfig {
        /// The body the descriptor belongs to.
        body: BodyHandle,
        /// The offending field name.
        field: &'static str,
    },
    /// A world body's state could not be quantized to fixed point.
    InvalidBodyState {
        /// The body whose state was rejected.
        body: BodyHandle,
    },
    /// The surface returned a sample outside its accepted range.
    InvalidSample {
        /// The offending sample field name.
        field: &'static str,
    },
    /// The time step is zero or above [`SDF_HYDRO_MAX_DT_US`].
    InvalidTimeStep,
    /// The registration capacity of the channel is below the requested count.
    CapacityExceeded {
        /// Bodies requested.
        required: usize,
        /// Bodies the channel reserved for.
        limit: usize,
    },
    /// The same body handle was registered twice.
    DuplicateBody {
        /// The repeated handle.
        body: BodyHandle,
    },
    /// A hydro tick is already open.
    TickAlreadyOpen,
    /// No hydro tick is open.
    TickNotOpen,
    /// The channel already solved this tick.
    SolveAlreadyPerformed,
    /// The surface-probe budget is below this tick's candidate count.
    SampleBudgetExceeded {
        /// Probes this tick would issue.
        required: u64,
        /// Probes the configuration allows.
        limit: u64,
    },
    /// The immersion budget is below this tick's immersed body count.
    ImmersionBudgetExceeded {
        /// Bodies this tick would treat as immersed.
        required: u64,
        /// Bodies the configuration allows.
        limit: u64,
    },
    /// The work budget is below this tick's planned work.
    WorkBudgetExceeded {
        /// Work this tick would charge.
        required: u64,
        /// Work the configuration allows.
        limit: u64,
    },
    /// A channel buffer could not be reserved at construction time.
    AllocationFailed,
    /// An intermediate integer product overflowed `i128`.
    ArithmeticOverflow,
}

impl fmt::Display for SdfHydroError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field } => {
                write!(formatter, "invalid hydrodynamics config: {field}")
            }
            Self::InvalidBodyConfig { body, field } => write!(
                formatter,
                "invalid hydrodynamics body {}:{}: {field}",
                body.index(),
                body.generation()
            ),
            Self::InvalidBodyState { body } => write!(
                formatter,
                "hydrodynamics state of body {}:{} is not quantizable",
                body.index(),
                body.generation()
            ),
            Self::InvalidSample { field } => {
                write!(formatter, "invalid water surface sample: {field}")
            }
            Self::InvalidTimeStep => write!(formatter, "invalid hydrodynamics time step"),
            Self::CapacityExceeded { required, limit } => write!(
                formatter,
                "hydrodynamics registered {required} bodies, capacity is {limit}"
            ),
            Self::DuplicateBody { body } => write!(
                formatter,
                "hydrodynamics body {}:{} is registered twice",
                body.index(),
                body.generation()
            ),
            Self::TickAlreadyOpen => write!(formatter, "a hydrodynamics tick is already open"),
            Self::TickNotOpen => write!(formatter, "no hydrodynamics tick is open"),
            Self::SolveAlreadyPerformed => {
                write!(formatter, "hydrodynamics were already solved this tick")
            }
            Self::SampleBudgetExceeded { required, limit } => write!(
                formatter,
                "hydrodynamics would take {required} water samples, budget is {limit}"
            ),
            Self::ImmersionBudgetExceeded { required, limit } => write!(
                formatter,
                "hydrodynamics would immerse {required} bodies, budget is {limit}"
            ),
            Self::WorkBudgetExceeded { required, limit } => write!(
                formatter,
                "hydrodynamics would charge {required} work, budget is {limit}"
            ),
            Self::AllocationFailed => write!(formatter, "hydrodynamics allocation failed"),
            Self::ArithmeticOverflow => write!(formatter, "hydrodynamics integer overflow"),
        }
    }
}

impl std::error::Error for SdfHydroError {}

/// The water buoyancy and fluid drag channel.
///
/// See the [module documentation](self) for the model, its error bound, the
/// stability argument and the budget policy. The lifecycle mirrors
/// [`super::SdfContactCache`]:
///
/// ```text
/// channel.begin_tick()?;
/// let report = channel.solve(&mut world, dt_us, &surface)?;
/// channel.end_tick()?;
/// ```
///
/// `solve` may be skipped for a tick (a host with no water in view); the tick
/// still has to be closed by `end_tick`.
#[derive(Clone, Debug)]
pub struct SdfHydroChannel {
    config: SdfHydroConfig,
    capacity: usize,
    bodies: Vec<SdfHydroBody>,
    order: Vec<u32>,
    active: Vec<u32>,
    states: Vec<SdfHydroBodyState>,
    scratch: Vec<SdfHydroBodyState>,
    tick: u64,
    open: bool,
    solved: bool,
    last_report: SdfHydroReport,
}

impl SdfHydroChannel {
    /// Builds a channel that can track up to `max_bodies` bodies.
    ///
    /// Every buffer is reserved here, once, so a tick never allocates. The
    /// reservation is attempted only after the configuration validates, so a
    /// rejected configuration allocates nothing.
    pub fn new(config: SdfHydroConfig, max_bodies: usize) -> Result<Self, SdfHydroError> {
        config.validate()?;
        let mut bodies = Vec::new();
        bodies
            .try_reserve_exact(max_bodies)
            .map_err(|_| SdfHydroError::AllocationFailed)?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(max_bodies)
            .map_err(|_| SdfHydroError::AllocationFailed)?;
        let mut active = Vec::new();
        active
            .try_reserve_exact(max_bodies)
            .map_err(|_| SdfHydroError::AllocationFailed)?;
        let mut states = Vec::new();
        states
            .try_reserve_exact(max_bodies)
            .map_err(|_| SdfHydroError::AllocationFailed)?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(max_bodies)
            .map_err(|_| SdfHydroError::AllocationFailed)?;
        states.resize(max_bodies, SdfHydroBodyState::default());
        scratch.resize(max_bodies, SdfHydroBodyState::default());
        Ok(Self {
            config,
            capacity: max_bodies,
            bodies,
            order,
            active,
            states,
            scratch,
            tick: 0,
            open: false,
            solved: false,
            last_report: SdfHydroReport::default(),
        })
    }

    /// The active configuration.
    #[must_use]
    pub const fn config(&self) -> SdfHydroConfig {
        self.config
    }

    /// Replaces the configuration.
    ///
    /// The new configuration must validate; the old one stays in force when it
    /// does not.
    pub fn set_config(&mut self, config: SdfHydroConfig) -> Result<(), SdfHydroError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// How many bodies the channel reserved buffers for.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// The registered body descriptors, in registration order.
    #[must_use]
    pub fn bodies(&self) -> &[SdfHydroBody] {
        &self.bodies
    }

    /// Replaces the registered body set.
    ///
    /// Every descriptor is validated and every handle must be unique before the
    /// old set is dropped, so a rejected call leaves the channel untouched. The
    /// canonical solve order is rebuilt here, not per tick.
    pub fn set_bodies(&mut self, bodies: &[SdfHydroBody]) -> Result<(), SdfHydroError> {
        if bodies.len() > self.capacity {
            return Err(SdfHydroError::CapacityExceeded {
                required: bodies.len(),
                limit: self.capacity,
            });
        }
        for body in bodies {
            body.validate()?;
        }
        for (index, body) in bodies.iter().enumerate() {
            for earlier in &bodies[..index] {
                if earlier.body == body.body {
                    return Err(SdfHydroError::DuplicateBody { body: body.body });
                }
            }
        }
        self.bodies.clear();
        self.bodies.extend_from_slice(bodies);
        self.order.clear();
        for index in 0..self.bodies.len() {
            let handle = self.bodies[index].body;
            let key = (handle.index(), handle.generation());
            let position = self.order.partition_point(|&existing| {
                let other = self.bodies[existing as usize].body;
                (other.index(), other.generation()) < key
            });
            self.order.insert(position, index as u32);
        }
        for state in &mut self.states {
            *state = SdfHydroBodyState::default();
        }
        for state in &mut self.scratch {
            *state = SdfHydroBodyState::default();
        }
        Ok(())
    }

    /// The completed tick count.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Whether a tick is currently open.
    #[must_use]
    pub const fn is_tick_open(&self) -> bool {
        self.open
    }

    /// Whether `solve` already ran this tick.
    #[must_use]
    pub const fn is_solved(&self) -> bool {
        self.solved
    }

    /// The report of the last **successful** `solve`.
    ///
    /// A rejected `solve` keeps the previous report, so a caller can tell "the
    /// tick did nothing" from "the tick was refused".
    #[must_use]
    pub const fn last_report(&self) -> SdfHydroReport {
        self.last_report
    }

    /// Per-body state published by the last **successful** `solve`.
    ///
    /// Indexed like [`Self::bodies`]. A rejected `solve` leaves it untouched.
    #[must_use]
    pub fn states(&self) -> &[SdfHydroBodyState] {
        // The buffers are reserved for `capacity` bodies but only the registered
        // prefix is meaningful, so the view stops at the body count.
        &self.states[..self.bodies.len()]
    }

    /// Opens a tick.
    pub fn begin_tick(&mut self) -> Result<(), SdfHydroError> {
        if self.open {
            return Err(SdfHydroError::TickAlreadyOpen);
        }
        self.open = true;
        self.solved = false;
        self.active.clear();
        // The published state is deliberately *not* cleared here: it belongs to
        // the last successful `solve`, and leaving it alone is what makes "a
        // rejected tick changed nothing" an invariant the caller can observe.
        for state in &mut self.scratch {
            *state = SdfHydroBodyState::default();
        }
        Ok(())
    }

    /// Closes the current tick.
    pub fn end_tick(&mut self) -> Result<(), SdfHydroError> {
        if !self.open {
            return Err(SdfHydroError::TickNotOpen);
        }
        self.open = false;
        self.solved = false;
        self.active.clear();
        self.tick += 1;
        Ok(())
    }

    /// Runs one hydrodynamic tick and writes the resulting velocities.
    ///
    /// The pass is split in two: an evaluation pass that only *reads* the world
    /// and fills the scratch state, and a commit pass that only writes. The
    /// three budgets are checked between them, so a rejection leaves the world
    /// bit-identical.
    pub fn solve(
        &mut self,
        world: &mut PhysicsWorld,
        dt_us: u32,
        surface: &dyn SdfHydroSurface,
    ) -> Result<SdfHydroReport, SdfHydroError> {
        if !self.open {
            return Err(SdfHydroError::TickNotOpen);
        }
        if self.solved {
            return Err(SdfHydroError::SolveAlreadyPerformed);
        }
        self.config.validate()?;
        if !self.config.enabled {
            self.solved = true;
            self.last_report = SdfHydroReport::default();
            return Ok(SdfHydroReport::default());
        }
        if dt_us == 0 || dt_us > SDF_HYDRO_MAX_DT_US {
            return Err(SdfHydroError::InvalidTimeStep);
        }
        self.active.clear();
        for state in &mut self.scratch {
            *state = SdfHydroBodyState::default();
        }
        let mut report = SdfHydroReport {
            registered: self.bodies.len(),
            ..SdfHydroReport::default()
        };
        self.resolve(world, &mut report)?;
        if report.candidates as u64 > self.config.max_samples as u64 {
            return Err(SdfHydroError::SampleBudgetExceeded {
                required: report.candidates as u64,
                limit: self.config.max_samples as u64,
            });
        }
        self.evaluate(dt_us, surface, &mut report)?;
        if report.immersed as u64 > self.config.max_immersed_bodies as u64 {
            return Err(SdfHydroError::ImmersionBudgetExceeded {
                required: report.immersed as u64,
                limit: self.config.max_immersed_bodies as u64,
            });
        }
        let planned_work = (report.sampled as u64)
            .saturating_mul(SDF_HYDRO_WORK_PER_SAMPLE)
            .saturating_add((report.immersed as u64).saturating_mul(SDF_HYDRO_WORK_PER_BODY));
        if planned_work > self.config.max_work {
            return Err(SdfHydroError::WorkBudgetExceeded {
                required: planned_work,
                limit: self.config.max_work,
            });
        }
        report.work = planned_work;
        self.commit(world, &mut report)?;
        core::mem::swap(&mut self.states, &mut self.scratch);
        self.solved = true;
        self.last_report = report;
        Ok(report)
    }

    /// Resolve pass: quantize the candidate set, write nothing.
    fn resolve(
        &mut self,
        world: &PhysicsWorld,
        report: &mut SdfHydroReport,
    ) -> Result<(), SdfHydroError> {
        for index in 0..self.order.len() {
            let slot = self.order[index];
            let body = self.bodies[slot as usize];
            if world.bodies.kind(body.body) != Some(BodyKind::Dynamic) {
                report.skipped += 1;
                continue;
            }
            let Some(position) = world.bodies.position(body.body) else {
                report.skipped += 1;
                continue;
            };
            let Some(velocity) = world.bodies.linear_velocity(body.body) else {
                report.skipped += 1;
                continue;
            };
            let centre_mm = position_to_mm(position)
                .ok_or(SdfHydroError::InvalidBodyState { body: body.body })?;
            let velocity_mm_s = velocity_to_mm_s(velocity)
                .ok_or(SdfHydroError::InvalidBodyState { body: body.body })?;
            let state = &mut self.scratch[slot as usize];
            state.body = body.body;
            state.centre_mm = centre_mm;
            state.velocity_mm_s = velocity_mm_s;
            state.next_velocity_mm_s = velocity_mm_s;
            self.active.push(slot);
            report.candidates += 1;
        }
        Ok(())
    }

    /// Evaluate pass: one probe per candidate, then the impulse algebra.
    ///
    /// Every value here is derived from the snapshot [`Self::resolve`] stored, so
    /// no body can observe another body's result and the sample count is exactly
    /// the candidate count.
    fn evaluate(
        &mut self,
        dt_us: u32,
        surface: &dyn SdfHydroSurface,
        report: &mut SdfHydroReport,
    ) -> Result<(), SdfHydroError> {
        let gravity = self.config.gravity_mm_s2;
        for index in 0..self.active.len() {
            let slot = self.active[index];
            let body = self.bodies[slot as usize];
            let centre_mm = self.scratch[slot as usize].centre_mm;
            let velocity_mm_s = self.scratch[slot as usize].velocity_mm_s;
            let sample = surface.sample_water(centre_mm);
            if sample.wet && sample.density_kg_m3 > SDF_HYDRO_MAX_DENSITY_KG_M3 {
                return Err(SdfHydroError::InvalidSample {
                    field: "density_kg_m3",
                });
            }
            report.sampled += 1;
            let evaluated = evaluate_body(body, centre_mm, velocity_mm_s, sample, gravity, dt_us)?;
            match evaluated.immersion {
                SdfHydroImmersion::Dry => report.dry += 1,
                SdfHydroImmersion::Partial => {
                    report.partial += 1;
                    report.immersed += 1;
                }
                SdfHydroImmersion::Submerged => {
                    report.fully_submerged += 1;
                    report.immersed += 1;
                }
            }
            report.displaced_volume_mm3 += evaluated.submerged_volume_mm3;
            report.buoyancy_dv_mm_s += evaluated.buoyancy_dv_mm_s;
            for axis in 0..3 {
                report.drag_dv_mm_s[axis] += evaluated.drag_dv_mm_s[axis];
            }
            report.max_spring_q16 = report.max_spring_q16.max(evaluated.spring_q16);
            self.scratch[slot as usize] = evaluated;
        }
        Ok(())
    }

    /// Commit pass: write velocities for the immersed bodies only.
    fn commit(
        &mut self,
        world: &mut PhysicsWorld,
        report: &mut SdfHydroReport,
    ) -> Result<(), SdfHydroError> {
        for index in 0..self.active.len() {
            let slot = self.active[index] as usize;
            let state = self.scratch[slot];
            if !state.immersion.is_wet() {
                continue;
            }
            let target = Vec3::new(
                mm_s_to_metres_s(state.next_velocity_mm_s[0]),
                mm_s_to_metres_s(state.next_velocity_mm_s[1]),
                mm_s_to_metres_s(state.next_velocity_mm_s[2]),
            );
            if !world.bodies.set_linear_velocity(state.body, target) {
                // Unreachable: the resolve pass just read this body. Reported
                // rather than ignored so a future refactor cannot lose the body.
                return Err(SdfHydroError::InvalidBodyState { body: state.body });
            }
            report.writes += 1;
        }
        Ok(())
    }
}

/// Full per-body evaluation for one tick, with no I/O.
fn evaluate_body(
    body: SdfHydroBody,
    centre_mm: [i64; 3],
    velocity_mm_s: [i64; 3],
    sample: SdfHydroSample,
    gravity_mm_s2: i32,
    dt_us: u32,
) -> Result<SdfHydroBodyState, SdfHydroError> {
    let height_mm = i128::from(body.height_mm);
    let base_mm = i128::from(centre_mm[1]) - height_mm / 2;
    let submerged_mm = if sample.wet {
        (i128::from(sample.level_mm) - base_mm).clamp(0, height_mm)
    } else {
        0
    };
    let immersion = if submerged_mm == 0 {
        SdfHydroImmersion::Dry
    } else if submerged_mm == height_mm {
        SdfHydroImmersion::Submerged
    } else {
        SdfHydroImmersion::Partial
    };
    let volume_mm3 = i128::from(body.area_mm2)
        .checked_mul(submerged_mm)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let buoyancy_dv_mm_s = if immersion.is_wet() {
        buoyant_velocity_change(
            i128::from(sample.density_kg_m3),
            volume_mm3,
            i128::from(gravity_mm_s2),
            i128::from(dt_us),
            i128::from(body.mass_g),
        )?
    } else {
        0
    };
    let mut drag_dv_mm_s = [0_i128; 3];
    let mut next_velocity_mm_s = velocity_mm_s;
    if immersion.is_wet() {
        for axis in 0..3 {
            let (next, delta) = drag_axis(
                i128::from(velocity_mm_s[axis]),
                i128::from(sample.flow_mm_s[axis]),
                i128::from(body.linear_drag_q16),
                i128::from(body.quadratic_drag_q16),
                i128::from(dt_us),
            )?;
            next_velocity_mm_s[axis] =
                i64::try_from(next).map_err(|_| SdfHydroError::ArithmeticOverflow)?;
            drag_dv_mm_s[axis] = delta;
        }
    }
    let spring_q16 = if immersion.is_wet() {
        spring_ratio_q16(
            i128::from(sample.density_kg_m3),
            i128::from(body.mass_g),
            i128::from(body.area_mm2),
            submerged_mm,
            height_mm,
            i128::from(gravity_mm_s2),
            i128::from(dt_us),
        )
    } else {
        0
    };
    let next_y = i128::from(next_velocity_mm_s[1]) + buoyancy_dv_mm_s;
    next_velocity_mm_s[1] = i64::try_from(next_y).map_err(|_| SdfHydroError::ArithmeticOverflow)?;
    Ok(SdfHydroBodyState {
        body: body.body,
        immersion,
        centre_mm,
        velocity_mm_s,
        next_velocity_mm_s,
        sample,
        submerged_height_mm: i64::try_from(submerged_mm)
            .map_err(|_| SdfHydroError::ArithmeticOverflow)?,
        submerged_volume_mm3: volume_mm3,
        buoyancy_dv_mm_s,
        drag_dv_mm_s,
        spring_q16,
    })
}

/// `dv = rho * V * g * dt_us / (1e12 * m_g)`, rounded half away from zero.
fn buoyant_velocity_change(
    density_kg_m3: i128,
    volume_mm3: i128,
    gravity_mm_s2: i128,
    dt_us: i128,
    mass_g: i128,
) -> Result<i128, SdfHydroError> {
    if volume_mm3 == 0 {
        // Exact zero: no rounding path, so "fully out of the water" cannot leak a
        // half-unit impulse through `denominator / 2`.
        return Ok(0);
    }
    let numerator = density_kg_m3
        .checked_mul(volume_mm3)
        .and_then(|value| value.checked_mul(gravity_mm_s2))
        .and_then(|value| value.checked_mul(dt_us))
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let per_second = i128::from(SDF_HYDRO_US_PER_S);
    let denominator = mass_g
        .checked_mul(per_second)
        .and_then(|value| value.checked_mul(per_second))
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    Ok(divide_round_half_away(numerator, denominator))
}

/// One drag axis: returns `(next absolute velocity, drag delta)`, both integers.
///
/// `next = flow + rel * q_den / (q_den + q_num)` with a truncating division, so
/// `|next - flow| <= |rel|` and `(next - flow)` has the sign of `rel` for every
/// coefficient.
fn drag_axis(
    velocity_mm_s: i128,
    flow_mm_s: i128,
    linear_drag_q16: i128,
    quadratic_drag_q16: i128,
    dt_us: i128,
) -> Result<(i128, i128), SdfHydroError> {
    let relative = velocity_mm_s
        .checked_sub(flow_mm_s)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let q_den = i128::from(SDF_HYDRO_Q16_ONE)
        .checked_mul(i128::from(SDF_HYDRO_US_PER_S))
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let linear = linear_drag_q16
        .checked_mul(dt_us)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let speed =
        i128::try_from(relative.unsigned_abs()).map_err(|_| SdfHydroError::ArithmeticOverflow)?;
    let quadratic = quadratic_drag_q16
        .checked_mul(speed)
        .and_then(|value| value.checked_mul(dt_us))
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let q_num = linear
        .checked_add(quadratic)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let denominator = q_den
        .checked_add(q_num)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    if denominator <= 0 {
        // Unreachable: `q_den` is 65_536_000_000 and `q_num` is non-negative for
        // non-negative coefficients. Guarded so a zero denominator can never
        // reach the division.
        return Err(SdfHydroError::ArithmeticOverflow);
    }
    let scaled = relative
        .checked_mul(q_den)
        .ok_or(SdfHydroError::ArithmeticOverflow)?
        / denominator;
    let next = flow_mm_s
        .checked_add(scaled)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    let delta = scaled
        .checked_sub(relative)
        .ok_or(SdfHydroError::ArithmeticOverflow)?;
    Ok((next, delta))
}

/// `omega * dt` of the buoyancy spring, in Q16.16, for one immersed body.
///
/// The spring is `omega^2 = rho * area / mass` (a prism gains `rho * area` of
/// displaced mass per millimetre of extra depth), so
///
/// ```text
/// (omega * dt)^2 * 2^32 = rho * area * g * dt_us^2 * 2^32 / (1e12 * mass)
/// ```
///
/// and the reported value is the integer square root of that. Returns zero when
/// the body cannot reach equilibrium inside its own height, because then there
/// is no spring to destabilise.
fn spring_ratio_q16(
    density_kg_m3: i128,
    mass_g: i128,
    area_mm2: i128,
    submerged_mm: i128,
    height_mm: i128,
    gravity_mm_s2: i128,
    dt_us: i128,
) -> u32 {
    if submerged_mm <= 0 || area_mm2 <= 0 || mass_g <= 0 {
        return 0;
    }
    // Equilibrium floating depth: `mass * 1e6 / (rho * area)` millimetres.
    let per_second = i128::from(SDF_HYDRO_US_PER_S);
    let Some(scaled_mass) = mass_g.checked_mul(per_second) else {
        return 0;
    };
    let Some(denominator) = density_kg_m3.checked_mul(area_mm2) else {
        return 0;
    };
    if denominator <= 0 {
        return 0;
    }
    let equilibrium_mm = scaled_mass / denominator;
    if equilibrium_mm <= 0 || equilibrium_mm > height_mm {
        return 0;
    }
    let Some(stiffness) = density_kg_m3
        .checked_mul(area_mm2)
        .and_then(|value| value.checked_mul(gravity_mm_s2))
        .and_then(|value| value.checked_mul(dt_us))
        .and_then(|value| value.checked_mul(dt_us))
    else {
        return 0;
    };
    let Some(numerator) = stiffness.checked_mul(1_i128 << 32) else {
        return 0;
    };
    // `1e6` converts grams to the force unit and `1e12` converts `dt_us^2` to
    // `dt_s^2`; together the divisor is `mass * 1e18`.
    let Some(scale) = mass_g
        .checked_mul(per_second)
        .and_then(|value| value.checked_mul(per_second * per_second))
    else {
        return 0;
    };
    if scale <= 0 {
        return 0;
    }
    let squared = numerator / scale;
    if squared <= 0 {
        return 0;
    }
    let root = integer_sqrt(squared as u128);
    u32::try_from(root).unwrap_or(u32::MAX)
}

/// Integer square root of a non-negative value, by bisection.
fn integer_sqrt(value: u128) -> u128 {
    if value == 0 {
        return 0;
    }
    let mut low = 1_u128;
    let mut high = 1_u128 << 64;
    while low < high {
        let middle = (low + high).div_ceil(2);
        if middle <= value / middle {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

/// Integer division rounded half away from zero.
///
/// The buoyancy numerator is non-negative and the denominator positive, so the
/// general sign handling reduces to "add half the divisor before dividing".
fn divide_round_half_away(numerator: i128, denominator: i128) -> i128 {
    if denominator <= 0 {
        return 0;
    }
    if numerator >= 0 {
        (numerator + denominator / 2) / denominator
    } else {
        (numerator - denominator / 2) / denominator
    }
}

/// Quantizes a world position, in metres, to signed millimetres.
///
/// Mirrors the rounding rule of `super::sphere_batch`'s helper: round to nearest,
/// then reject anything outside [`SDF_HYDRO_MAX_ABS_COORD_MM`].
fn position_to_mm(position: Vec3) -> Option<[i64; 3]> {
    if !position.is_finite() {
        return None;
    }
    let mut result = [0_i64; 3];
    for axis in 0..3 {
        let millimetres = (f64::from(position[axis]) * 1_000.0).round();
        if !millimetres.is_finite() || millimetres.abs() > SDF_HYDRO_MAX_ABS_COORD_MM as f64 {
            return None;
        }
        result[axis] = millimetres as i64;
    }
    Some(result)
}

/// Quantizes a world velocity, in metres per second, to millimetres per second.
fn velocity_to_mm_s(velocity: Vec3) -> Option<[i64; 3]> {
    if !velocity.is_finite() {
        return None;
    }
    let mut result = [0_i64; 3];
    for axis in 0..3 {
        let millimetres = (f64::from(velocity[axis]) * 1_000.0).round();
        if !millimetres.is_finite() || millimetres.abs() > SDF_HYDRO_MAX_ABS_VELOCITY_MM_S as f64 {
            return None;
        }
        result[axis] = millimetres as i64;
    }
    Some(result)
}

/// Converts millimetres per second to metres per second, rounded to nearest.
fn mm_s_to_metres_s(millimetres_per_second: i64) -> f32 {
    (millimetres_per_second as f64 * 1.0e-3) as f32
}
