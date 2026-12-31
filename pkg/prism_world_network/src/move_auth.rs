//! Server-authoritative validation of client movement inputs.
//!
//! A client owns the input device, so it owns the *intent* but never the
//! *outcome*. [`MoveAuthority`] is the seam a host puts between "a movement
//! frame arrived" and "the world moved": it validates the input frame, queues
//! it, re-simulates it with integer kinematics, classifies every way the claim
//! can be a lie, and decides whether the world moves, is corrected, or the
//! connection needs a resync.
//!
//! # Three phases, one order
//!
//! 1. [`MoveAuthority::submit`] — malformed fields, clock lead, tick sequence,
//!    and the four budgets, in that order and **all before any mutation**. A
//!    refused frame changes nothing but the diagnostic counters; the queue, the
//!    per-tick budget usage, and the authoritative state are untouched.
//! 2. [`MoveAuthority::simulate_tick`] — drains the queue in ascending client
//!    tick (the `BTreeMap` order, so arrival order is irrelevant), integrates
//!    each frame, and classifies the declared position against the result.
//! 3. Resync — a frame whose declared position is too far from the authority
//!    (or that jumps further than one step allows) produces a
//!    [`ResyncSignal`] carrying the authoritative state, and the remaining
//!    queued frames are dropped, because they were predicted from a lie.
//!
//! # Why the missing ticks are filled instead of rejected
//!
//! A dropped UDP packet is normal, not cheating. When the client tick jumps by
//! `g` ticks, the validator synthesises `g` coast frames
//! ([`MoveIntent::COAST`]) so the server's prediction stays in lockstep with the
//! client's, and records the count in
//! [`MoveAuthStats::filled`]. A gap larger than
//! [`MoveAuthPolicy::max_fill_ticks`] is *not* filled: an unbounded gap lets a
//! client claim arbitrary amounts of simulated time, so it is refused as
//! [`Violation::GapTooLarge`] and answered with a resync.
//!
//! # Why violations are corrected, rejected, flagged, or resynced
//!
//! See [`Violation::policy`]. The short version: a claim that is merely *too
//! generous* (more distance than the speed cap allows) is corrected to the
//! authoritative position, because the intent itself was legitimate. A claim
//! that the world's geometry forbids (inside a wall, up a cliff) is rejected,
//! because honouring the intent would put the authority in an impossible state.
//! A claim that the server cannot even model consistently (a teleport, a tick
//! far in the future, a gap it refuses to fill) needs a resync, because the two
//! sides no longer share a causal history. A sustained acceleration into the
//! speed cap is only *flagged*: the clamp already bounds the movement, so the
//! behaviour cannot cheat the world, but it is exactly the fingerprint of a
//! client that believes it is faster than it is.
//!
//! # Determinism
//!
//! All arithmetic is integer fixed point with [`FIX_ONE`] sub-units per world
//! unit. There is no clock, no random source, no float, and no hash container:
//! the queue is a `BTreeMap` and the slope test is a cross-multiplication. Two
//! runs over the same frame sequence produce the same authoritative state, the
//! same verdicts, and the same counters.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

/// Fixed-point sub-units per world unit.
///
/// Positions and velocities share this scale, so a velocity of `FIX_ONE` means
/// "one world unit per tick" and an acceleration of `FIX_ONE` means "one unit
/// per tick per tick". 1024 was chosen because it divides evenly by 2, 4, 8,
/// and 16, so the friction denominator stays exact for the stock policy.
pub const FIX_ONE: i64 = 1024;

/// Yaw resolution: a full turn is [`YAW_TURN`] steps of `2π / 4096`.
///
/// A power of two keeps the quantisation exact and lets the host wrap with a
/// mask instead of a division.
pub const YAW_TURN: i64 = 4096;

/// Encoded size of one movement frame, used by the byte budget.
///
/// The layout is fixed-size on purpose: a variable-length frame would let a
/// peer spend the byte budget on length prefixes instead of intent, and the
/// budget is checked before the payload is even read.
///
/// | Offset | Bytes | Field |
/// | --- | --- | --- |
/// | 0 | 8 | `tick` (u64 LE) |
/// | 8 | 24 | intent direction, three i64 (x, y, z) |
/// | 32 | 1 | intent flags (bit 0 accelerate, bit 1 jump) |
/// | 33 | 24 | declared position, three i64 |
/// | 57 | 8 | declared yaw (i64) |
pub const MOVE_INPUT_BYTES: usize = 65;

/// Work units charged for the sequence, frequency, and malformed-field checks.
pub const WORK_SEQUENCE: usize = 2;

/// Work units charged for integrating one frame.
pub const WORK_INTEGRATE: usize = 8;

/// Work units charged for each missing tick the validator synthesises.
pub const WORK_FILL: usize = 2;

/// Saturating absolute value, so `i64::MIN` cannot panic.
const fn abs_sat(value: i64) -> i64 {
    if value == i64::MIN {
        i64::MAX
    } else if value < 0 {
        -value
    } else {
        value
    }
}

/// Clamps one component to `[-limit, limit]`.
const fn clamp_axis(value: i64, limit: i64) -> i64 {
    if value > limit {
        limit
    } else if value < -limit {
        -limit
    } else {
        value
    }
}

/// Multiplies `value` by `num / den` with a 128-bit intermediate.
///
/// Truncation is toward zero, which Rust guarantees for integer division, so
/// the rounding rule is part of the contract rather than an implementation
/// detail. A zero denominator yields zero instead of panicking: the caller's
/// policy validation already rejects such a policy, and a defensive zero keeps
/// a misconfigured host from taking the simulation down.
fn scale_axis(value: i64, num: i64, den: i64) -> i64 {
    if den == 0 {
        return 0;
    }
    let scaled = (value as i128) * (num as i128) / (den as i128);
    if scaled > i64::MAX as i128 {
        i64::MAX
    } else if scaled < i64::MIN as i128 {
        i64::MIN
    } else {
        scaled as i64
    }
}

/// A three-component fixed-point vector, used for both positions and
/// velocities.
///
/// The unit is [`FIX_ONE`] sub-units of one world unit (metres in the rest of
/// the crate's spatial contracts). Y is up.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MoveVec {
    /// X component.
    pub x: i64,
    /// Y component; positive is up.
    pub y: i64,
    /// Z component.
    pub z: i64,
}

impl MoveVec {
    /// The zero vector.
    pub const ZERO: Self = Self::new(0, 0, 0);

    /// Creates a vector from its three components.
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    /// Component-wise saturating addition.
    pub const fn saturating_add(self, other: Self) -> Self {
        Self {
            x: self.x.saturating_add(other.x),
            y: self.y.saturating_add(other.y),
            z: self.z.saturating_add(other.z),
        }
    }

    /// Component-wise saturating subtraction.
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self {
            x: self.x.saturating_sub(other.x),
            y: self.y.saturating_sub(other.y),
            z: self.z.saturating_sub(other.z),
        }
    }

    /// Returns whether all three components are zero.
    pub const fn is_zero(self) -> bool {
        self.x == 0 && self.y == 0 && self.z == 0
    }

    /// Chebyshev length: the largest absolute component.
    ///
    /// Chosen over the Euclidean length because it is exact in integers (no
    /// square root, no rounding) and because it bounds each axis
    /// independently, which is what both the speed cap and the deviation
    /// tolerance need.
    pub const fn chebyshev(self) -> i64 {
        let x = abs_sat(self.x);
        let y = abs_sat(self.y);
        let z = abs_sat(self.z);
        let flat = if x > z { x } else { z };
        if y > flat {
            y
        } else {
            flat
        }
    }

    /// Chebyshev length of the horizontal (X/Z) projection.
    pub const fn horizontal_chebyshev(self) -> i64 {
        let x = abs_sat(self.x);
        let z = abs_sat(self.z);
        if x > z {
            x
        } else {
            z
        }
    }

    /// Clamps the vector into the Chebyshev unit box `[-FIX_ONE, FIX_ONE]³`.
    ///
    /// This is the server-side answer to a client that sends a direction of
    /// `(1000, 0, 0)`: the axis ratios are preserved exactly (integer
    /// truncation, documented above) and the longest axis is brought to
    /// `FIX_ONE`, so no direction vector can request more than the speed cap.
    /// No square root is involved, so the result is bit-identical everywhere.
    pub fn clamped_to_unit(self) -> Self {
        let longest = self.chebyshev();
        if longest <= FIX_ONE {
            return self;
        }
        Self {
            x: scale_axis(self.x, FIX_ONE, longest),
            y: scale_axis(self.y, FIX_ONE, longest),
            z: scale_axis(self.z, FIX_ONE, longest),
        }
    }

    /// Component-wise `self * num / den`, truncating toward zero.
    pub fn mul_div(self, num: i64, den: i64) -> Self {
        Self {
            x: scale_axis(self.x, num, den),
            y: scale_axis(self.y, num, den),
            z: scale_axis(self.z, num, den),
        }
    }

    /// Component-wise clamp to `[-limit, limit]`.
    pub const fn clamped(self, limit: i64) -> Self {
        Self {
            x: clamp_axis(self.x, limit),
            y: clamp_axis(self.y, limit),
            z: clamp_axis(self.z, limit),
        }
    }
}

/// What the host's world says about one candidate step.
///
/// The validator never builds terrain; it only asks. A host that does not want
/// to model floors can answer [`Surface::Open`] with `rise: 0` for everything
/// and rely on the speed cap alone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Surface {
    /// The step is open and the floor under `to` is `rise` above the floor
    /// under `from` (negative when stepping down).
    Open {
        /// Vertical floor change, in [`FIX_ONE`] sub-units.
        rise: i64,
    },
    /// The step is open and the mover lands: `to`'s floor is at the absolute
    /// height `floor`, which clears the vertical velocity.
    Land {
        /// Absolute floor height, in [`FIX_ONE`] sub-units.
        floor: i64,
    },
    /// The step is blocked by geometry: a wall, a ceiling, the world edge.
    Blocked,
}

/// The host-supplied world query the validator depends on.
///
/// Implementors answer one question: "may a mover go from `from` to `to`, and
/// what does the floor do in between?" They must be pure functions of their
/// arguments — a nondeterministic implementation makes the whole validator
/// nondeterministic.
pub trait MoveWorld {
    /// Classifies the straight step from `from` to `to`.
    fn probe(&self, from: MoveVec, to: MoveVec) -> Surface;
}

/// One frame's movement intent, in fixed-point units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveIntent {
    /// Desired direction. Clamped to the Chebyshev unit box before use; the Y
    /// component is ignored by the horizontal target, so a client cannot fly by
    /// pointing up.
    pub dir: MoveVec,
    /// Whether the axis throttle is held.
    pub accelerate: bool,
    /// Whether jump was pressed this frame.
    pub jump: bool,
}

impl MoveIntent {
    /// The intent the validator synthesises for a missing tick: no input, no
    /// jump, so the mover coasts and friction applies.
    pub const COAST: Self = Self::new(MoveVec::ZERO, false, false);

    /// Creates an intent.
    pub const fn new(dir: MoveVec, accelerate: bool, jump: bool) -> Self {
        Self {
            dir,
            accelerate,
            jump,
        }
    }
}

/// Authoritative (or declared) kinematic state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveState {
    /// Position, in [`FIX_ONE`] sub-units.
    pub position: MoveVec,
    /// Velocity per tick, in [`FIX_ONE`] sub-units.
    pub velocity: MoveVec,
    /// Whether the mover is standing on a floor.
    pub grounded: bool,
}

impl MoveState {
    /// The origin, at rest, grounded.
    pub const ZERO: Self = Self::new(MoveVec::ZERO);

    /// Creates a state at `position`, at rest, grounded.
    pub const fn new(position: MoveVec) -> Self {
        Self {
            position,
            velocity: MoveVec::ZERO,
            grounded: true,
        }
    }

    /// Chebyshev distance between two positions.
    pub const fn deviation_from(self, other: Self) -> i64 {
        self.position.saturating_sub(other.position).chebyshev()
    }
}

/// One classified way a movement claim can be wrong or abusive.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Violation {
    /// The declared position is further from the authoritative position than
    /// [`MoveAuthPolicy::tolerance`] allows: the client claims more distance
    /// than the speed cap can produce.
    Overspeed,
    /// The integrated step crossed geometry the host reports as blocked.
    WallPass,
    /// The integrated step climbed a floor change steeper than
    /// [`MoveAuthPolicy::max_slope_basis_points`] or taller than
    /// [`MoveAuthPolicy::max_step_rise`].
    UnclimbableSlope,
    /// The declared position jumped further in one frame than
    /// [`MoveAuthPolicy::teleport_limit`].
    Teleport,
    /// The client tick is further ahead of the authoritative tick than
    /// [`MoveAuthPolicy::max_lead_ticks`]: the client is running its clock
    /// faster than the server.
    Frequency,
    /// The velocity was clamped at the speed cap while the intent still asked
    /// for acceleration, for more than
    /// [`MoveAuthPolicy::max_saturation_streak`] consecutive frames.
    SaturationAbuse,
    /// The client tick equals the last one already submitted.
    DuplicateTick,
    /// The client tick is behind the next expected tick.
    TickRollback,
    /// The client tick skipped more ticks than
    /// [`MoveAuthPolicy::max_fill_ticks`], so the validator refuses to invent
    /// that much simulated time.
    GapTooLarge,
    /// The declared position is further from the authority than
    /// [`MoveAuthPolicy::resync_threshold`]: the two sides do not share a
    /// causal history any more.
    Divergence,
    /// A field is outside its declared range (currently only `declared_yaw`).
    MalformedInput,
}

impl Violation {
    /// Number of distinct violations.
    pub const COUNT: usize = 11;

    /// Dense index used by the per-violation counter array.
    pub const fn index(self) -> usize {
        match self {
            Self::Overspeed => 0,
            Self::WallPass => 1,
            Self::UnclimbableSlope => 2,
            Self::Teleport => 3,
            Self::Frequency => 4,
            Self::SaturationAbuse => 5,
            Self::DuplicateTick => 6,
            Self::TickRollback => 7,
            Self::GapTooLarge => 8,
            Self::Divergence => 9,
            Self::MalformedInput => 10,
        }
    }

    /// Inverse of [`Violation::index`].
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Overspeed),
            1 => Some(Self::WallPass),
            2 => Some(Self::UnclimbableSlope),
            3 => Some(Self::Teleport),
            4 => Some(Self::Frequency),
            5 => Some(Self::SaturationAbuse),
            6 => Some(Self::DuplicateTick),
            7 => Some(Self::TickRollback),
            8 => Some(Self::GapTooLarge),
            9 => Some(Self::Divergence),
            10 => Some(Self::MalformedInput),
            _ => None,
        }
    }

    /// Stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Overspeed => "overspeed",
            Self::WallPass => "wall_pass",
            Self::UnclimbableSlope => "unclimbable_slope",
            Self::Teleport => "teleport",
            Self::Frequency => "frequency",
            Self::SaturationAbuse => "saturation_abuse",
            Self::DuplicateTick => "duplicate_tick",
            Self::TickRollback => "tick_rollback",
            Self::GapTooLarge => "gap_too_large",
            Self::Divergence => "divergence",
            Self::MalformedInput => "malformed_input",
        }
    }

    /// The response this crate applies to the violation.
    ///
    /// The table is hard-coded so that the policy is data, not a comment, and
    /// [`Violation::policy`] can be asserted against it in a test.
    pub const fn policy(self) -> ViolationPolicy {
        match self {
            // Legitimate intent, exaggerated distance: keep the authority, hand
            // the client the truth back.
            Self::Overspeed => ViolationPolicy::Correct,
            // The world's geometry forbids it; honouring the intent would put
            // the authority inside solid matter.
            Self::WallPass | Self::UnclimbableSlope => ViolationPolicy::Reject,
            // The clamp already bounds the movement, so nothing can be cheated
            // yet; the streak is only a fingerprint worth recording.
            Self::SaturationAbuse => ViolationPolicy::Flag,
            // The two sides no longer share a causal history, or the client is
            // so far off that only a full state snap can restore agreement.
            Self::Teleport
            | Self::GapTooLarge
            | Self::Divergence
            | Self::Frequency
            | Self::TickRollback => ViolationPolicy::Resync,
            // A frame that cannot belong to this stream at all.
            Self::DuplicateTick | Self::MalformedInput => ViolationPolicy::Reject,
        }
    }
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The response a violation triggers, ordered by severity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ViolationPolicy {
    /// Admit the frame unchanged (no violation).
    Accept,
    /// Admit the frame, but mark it suspicious.
    Flag,
    /// Admit the intent, then overwrite the client's position with the
    /// authoritative one.
    Correct,
    /// Discard the frame; the authoritative state does not move.
    Reject,
    /// Discard the frame *and* send the authoritative state to the client.
    Resync,
}

impl ViolationPolicy {
    /// Stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accept => "accept",
            Self::Flag => "flag",
            Self::Correct => "correct",
            Self::Reject => "reject",
            Self::Resync => "resync",
        }
    }

    /// Monotone severity rank; the verdict of a frame is its most severe mark.
    pub const fn rank(self) -> u8 {
        match self {
            Self::Accept => 0,
            Self::Flag => 1,
            Self::Correct => 2,
            Self::Reject => 3,
            Self::Resync => 4,
        }
    }
}

/// A set of violations observed on one frame.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ViolationMask(u16);

impl ViolationMask {
    /// No violation.
    pub const NONE: Self = Self(0);

    /// Inserts one violation.
    pub fn insert(&mut self, violation: Violation) {
        self.0 |= 1 << violation.index();
    }

    /// Returns whether the violation is set.
    pub const fn contains(self, violation: Violation) -> bool {
        self.0 & (1 << violation.index()) != 0
    }

    /// Returns whether no violation is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Number of distinct violations set.
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    /// The most severe policy among the set marks.
    pub fn severity(self) -> ViolationPolicy {
        let mut worst = ViolationPolicy::Accept;
        let mut index = 0;
        while index < Violation::COUNT {
            let set = Violation::from_index(index).filter(|violation| self.contains(*violation));
            if let Some(violation) = set {
                let policy = violation.policy();
                if policy.rank() > worst.rank() {
                    worst = policy;
                }
            }
            index += 1;
        }
        worst
    }

    /// Iterates the set marks in [`Violation::index`] order.
    pub fn iter(self) -> impl Iterator<Item = Violation> {
        (0..Violation::COUNT).filter_map(move |index| {
            let violation = Violation::from_index(index)?;
            self.contains(violation).then_some(violation)
        })
    }
}

/// The verdict for one frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoveVerdict {
    /// No violation: the frame was applied as sent.
    Accepted,
    /// Applied, but marked suspicious.
    Flagged {
        /// The violations observed.
        marks: ViolationMask,
    },
    /// Applied, then the client's position was overwritten by the authority.
    Corrected {
        /// The violations observed.
        marks: ViolationMask,
    },
    /// The authoritative state did not move for this frame.
    Rejected {
        /// The violations observed.
        marks: ViolationMask,
    },
    /// A [`ResyncSignal`] was produced and the queue was dropped.
    ResyncRequired {
        /// The violations observed.
        marks: ViolationMask,
    },
}

impl MoveVerdict {
    /// The violations observed, empty for [`MoveVerdict::Accepted`].
    pub const fn marks(self) -> ViolationMask {
        match self {
            Self::Accepted => ViolationMask::NONE,
            Self::Flagged { marks }
            | Self::Corrected { marks }
            | Self::Rejected { marks }
            | Self::ResyncRequired { marks } => marks,
        }
    }

    /// The severity class of the verdict.
    pub fn severity(self) -> ViolationPolicy {
        match self {
            Self::Accepted => ViolationPolicy::Accept,
            Self::Flagged { .. } => ViolationPolicy::Flag,
            Self::Corrected { .. } => ViolationPolicy::Correct,
            Self::Rejected { .. } => ViolationPolicy::Reject,
            Self::ResyncRequired { .. } => ViolationPolicy::Resync,
        }
    }

    /// Returns whether the frame was applied (cleanly, flagged, or corrected).
    pub const fn applied(self) -> bool {
        matches!(
            self,
            Self::Accepted | Self::Flagged { .. } | Self::Corrected { .. }
        )
    }

    /// Returns whether the client must be resynced.
    pub const fn requires_resync(self) -> bool {
        matches!(self, Self::ResyncRequired { .. })
    }
}

/// One movement input frame as it arrives from the client.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveInput {
    /// Client tick. Strictly increasing per connection, see
    /// [`MoveAuthority::submit`].
    pub tick: u64,
    /// What the client wants to do this tick.
    pub intent: MoveIntent,
    /// Where the client believes it is at the end of this tick.
    pub declared_pos: MoveVec,
    /// Facing, in `0..`[`YAW_TURN`] steps.
    pub declared_yaw: i64,
}

impl MoveInput {
    /// Creates a frame.
    pub const fn new(
        tick: u64,
        intent: MoveIntent,
        declared_pos: MoveVec,
        declared_yaw: i64,
    ) -> Self {
        Self {
            tick,
            intent,
            declared_pos,
            declared_yaw,
        }
    }

    /// Encoded size of this frame, in bytes.
    pub const fn wire_bytes(&self) -> usize {
        MOVE_INPUT_BYTES
    }
}

/// Kinematic ceilings and tolerance bands.
///
/// Every field is public so a host can derive a policy with a struct update
/// (`MoveAuthPolicy { max_speed: 8 * FIX_ONE, ..MoveAuthPolicy::DEFAULT }`)
/// instead of a thirteen-argument constructor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveAuthPolicy {
    /// Hard horizontal speed cap, per tick.
    pub max_speed: i64,
    /// Largest velocity change the intent may request in one tick.
    pub max_accel: i64,
    /// Ground friction numerator, applied as `v * num / den` when coasting.
    pub friction_num: i64,
    /// Ground friction denominator; must be `>= friction_num` so friction never
    /// accelerates.
    pub friction_den: i64,
    /// Vertical velocity granted by a jump.
    pub jump_speed: i64,
    /// Gravity applied to the vertical velocity while airborne.
    pub gravity: i64,
    /// Terminal fall speed (positive magnitude).
    pub max_fall_speed: i64,
    /// Tallest floor rise a single step may climb.
    pub max_step_rise: i64,
    /// Steepest climbable slope, in basis points of `rise / run`.
    ///
    /// 10000 is 45°, 4500 is about 24°. Compared by cross-multiplication, so the
    /// rounding rule is exact.
    pub max_slope_basis_points: i64,
    /// Allowed deviation between the declared and the authoritative position
    /// before the frame counts as overspeed.
    pub tolerance: i64,
    /// Largest declared single-frame displacement before the frame is a
    /// teleport.
    pub teleport_limit: i64,
    /// Deviation above which the client is resynced instead of corrected.
    pub resync_threshold: i64,
    /// How far the client tick may lead the authoritative tick.
    pub max_lead_ticks: u64,
    /// How many missing ticks the validator will synthesise.
    pub max_fill_ticks: u64,
    /// Consecutive saturated-acceleration frames tolerated before flagging.
    pub max_saturation_streak: u32,
}

impl MoveAuthPolicy {
    /// Stock policy: 6 units/tick top speed, 2 units/tick² acceleration, 3/4
    /// ground friction per tick, 4 units/tick jump under 1 unit/tick² gravity,
    /// 1-unit steps up to a 24° slope, 1-unit position tolerance, 12-unit
    /// teleport limit, 4-unit resync threshold, 8-tick clock lead, 2 filled
    /// ticks, 4 saturated frames.
    ///
    /// The bands are nested on purpose (`tolerance < resync_threshold <
    /// teleport_limit`) so the classification order is unambiguous: a deviation
    /// can exceed only one of them at a time except through a teleport, which is
    /// checked first.
    pub const DEFAULT: Self = Self {
        max_speed: 6 * FIX_ONE,
        max_accel: 2 * FIX_ONE,
        friction_num: 3,
        friction_den: 4,
        jump_speed: 4 * FIX_ONE,
        gravity: FIX_ONE,
        max_fall_speed: 8 * FIX_ONE,
        max_step_rise: FIX_ONE,
        max_slope_basis_points: 4500,
        tolerance: FIX_ONE,
        teleport_limit: 2 * 6 * FIX_ONE,
        resync_threshold: 4 * FIX_ONE,
        max_lead_ticks: 8,
        max_fill_ticks: 2,
        max_saturation_streak: 4,
    };

    /// Check that every field is usable, before a single frame is accepted.
    pub fn validate(&self) -> Result<(), MoveAuthError> {
        let checks: [(&'static str, i64, i64); 9] = [
            ("max_speed", self.max_speed, 1),
            ("max_accel", self.max_accel, 1),
            ("jump_speed", self.jump_speed, 1),
            ("gravity", self.gravity, 1),
            ("max_fall_speed", self.max_fall_speed, 1),
            ("max_step_rise", self.max_step_rise, 0),
            ("tolerance", self.tolerance, 0),
            ("teleport_limit", self.teleport_limit, 1),
            ("resync_threshold", self.resync_threshold, 0),
        ];
        for (field, requested, minimum) in checks {
            if requested < minimum {
                return Err(MoveAuthError::InvalidPolicy {
                    field,
                    minimum,
                    requested,
                });
            }
        }
        if self.friction_num <= 0 || self.friction_den <= 0 || self.friction_num > self.friction_den
        {
            return Err(MoveAuthError::InvalidPolicy {
                field: "friction",
                minimum: 1,
                requested: self.friction_num,
            });
        }
        if self.max_slope_basis_points <= 0 || self.max_slope_basis_points > 10_000 {
            return Err(MoveAuthError::InvalidPolicy {
                field: "max_slope_basis_points",
                minimum: 1,
                requested: self.max_slope_basis_points,
            });
        }
        if self.teleport_limit <= self.max_speed {
            // A limit at or below one frame of top speed can never be exceeded,
            // so teleport detection would be dead code.
            return Err(MoveAuthError::InvalidPolicy {
                field: "teleport_limit",
                minimum: self.max_speed.saturating_add(1),
                requested: self.teleport_limit,
            });
        }
        if self.resync_threshold < self.tolerance {
            return Err(MoveAuthError::InvalidPolicy {
                field: "resync_threshold",
                minimum: self.tolerance,
                requested: self.resync_threshold,
            });
        }
        if self.max_lead_ticks == 0 || self.max_saturation_streak == 0 {
            return Err(MoveAuthError::InvalidPolicy {
                field: "max_lead_ticks",
                minimum: 1,
                requested: self.max_lead_ticks as i64,
            });
        }
        Ok(())
    }

    /// Returns whether a step with `rise` over horizontal `run` is climbable.
    fn climbable(&self, rise: i64, run: i64) -> bool {
        if rise <= 0 {
            return true;
        }
        if rise > self.max_step_rise || run <= 0 {
            return false;
        }
        (rise as i128) * 10_000 <= (self.max_slope_basis_points as i128) * (run as i128)
    }
}

/// Which of the four per-tick budgets refused a frame.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MoveBudgetKind {
    /// Input frames validated in one server tick.
    Frames,
    /// Ticks queued but not yet integrated.
    InflightTicks,
    /// Encoded bytes accepted in one server tick.
    Bytes,
    /// Work units spent in one server tick.
    Work,
}

impl MoveBudgetKind {
    /// Number of distinct kinds.
    pub const COUNT: usize = 4;

    /// Dense index used by the per-kind counter array.
    pub const fn index(self) -> usize {
        match self {
            Self::Frames => 0,
            Self::InflightTicks => 1,
            Self::Bytes => 2,
            Self::Work => 3,
        }
    }

    /// Stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frames => "frames",
            Self::InflightTicks => "inflight_ticks",
            Self::Bytes => "bytes",
            Self::Work => "work",
        }
    }
}

impl fmt::Display for MoveBudgetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The four ceilings that bound the work one peer can cause.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveAuthBudget {
    max_frames_per_tick: usize,
    max_inflight_ticks: usize,
    max_bytes_per_tick: usize,
    max_work_per_tick: usize,
}

impl MoveAuthBudget {
    /// Default budget: 4 frames, 8 queued ticks, 512 bytes, and 64 work units
    /// per server tick.
    ///
    /// 4 frames is one authoritative frame plus three redundant or retransmitted
    /// copies; 8 queued ticks is `max_lead_ticks` from
    /// [`MoveAuthPolicy::DEFAULT`], so a client that uses the full clock lead
    /// still fits; 512 bytes is 7 maximal frames of [`MOVE_INPUT_BYTES`]; 64
    /// work units is 5 fully filled frames.
    pub const DEFAULT: Self = Self::new(4, 8, 512, 64);

    /// Absolute ceiling a host may configure.
    pub const CEILING: Self = Self::new(64, 256, 64 * 1024, 64 * 1024);

    /// Creates a budget from its four ceilings.
    pub const fn new(
        max_frames_per_tick: usize,
        max_inflight_ticks: usize,
        max_bytes_per_tick: usize,
        max_work_per_tick: usize,
    ) -> Self {
        Self {
            max_frames_per_tick,
            max_inflight_ticks,
            max_bytes_per_tick,
            max_work_per_tick,
        }
    }

    /// Frames allowed per server tick.
    pub const fn max_frames_per_tick(&self) -> usize {
        self.max_frames_per_tick
    }

    /// Queued ticks allowed at once.
    pub const fn max_inflight_ticks(&self) -> usize {
        self.max_inflight_ticks
    }

    /// Bytes allowed per server tick.
    pub const fn max_bytes_per_tick(&self) -> usize {
        self.max_bytes_per_tick
    }

    /// Work units allowed per server tick.
    pub const fn max_work_per_tick(&self) -> usize {
        self.max_work_per_tick
    }

    /// Ceiling of one dimension.
    pub const fn ceiling(&self, kind: MoveBudgetKind) -> usize {
        match kind {
            MoveBudgetKind::Frames => self.max_frames_per_tick,
            MoveBudgetKind::InflightTicks => self.max_inflight_ticks,
            MoveBudgetKind::Bytes => self.max_bytes_per_tick,
            MoveBudgetKind::Work => self.max_work_per_tick,
        }
    }

    /// Check that every ceiling is non-zero and inside [`MoveAuthBudget::CEILING`].
    pub fn validate(&self) -> Result<(), MoveAuthError> {
        let pairs = [
            (
                MoveBudgetKind::Frames,
                self.max_frames_per_tick,
                Self::CEILING.max_frames_per_tick,
            ),
            (
                MoveBudgetKind::InflightTicks,
                self.max_inflight_ticks,
                Self::CEILING.max_inflight_ticks,
            ),
            (
                MoveBudgetKind::Bytes,
                self.max_bytes_per_tick,
                Self::CEILING.max_bytes_per_tick,
            ),
            (
                MoveBudgetKind::Work,
                self.max_work_per_tick,
                Self::CEILING.max_work_per_tick,
            ),
        ];
        for (kind, requested, ceiling) in pairs {
            if requested == 0 || requested > ceiling {
                return Err(MoveAuthError::InvalidBudget {
                    kind,
                    minimum: 1,
                    requested,
                });
            }
        }
        Ok(())
    }
}

/// Current per-tick usage of the four budgets.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetUsage {
    /// Frames validated in this server tick.
    pub frames: usize,
    /// Ticks queued and not yet integrated.
    pub inflight: usize,
    /// Bytes validated in this server tick.
    pub bytes: usize,
    /// Work units spent in this server tick.
    pub work: usize,
}

impl BudgetUsage {
    /// Usage of one dimension.
    pub const fn of(&self, kind: MoveBudgetKind) -> usize {
        match kind {
            MoveBudgetKind::Frames => self.frames,
            MoveBudgetKind::InflightTicks => self.inflight,
            MoveBudgetKind::Bytes => self.bytes,
            MoveBudgetKind::Work => self.work,
        }
    }
}

/// Diagnostic counters.
///
/// Every rejection path moves exactly one counter here and nothing else, which
/// is what makes "a refused frame left the ledger untouched" testable: the
/// fingerprint of the state never includes these numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveAuthStats {
    submitted: u64,
    queued: u64,
    simulated: u64,
    filled: u64,
    accepted: u64,
    flagged: u64,
    corrected: u64,
    rejected: u64,
    resyncs: u64,
    violations: [u64; Violation::COUNT],
    budget_rejects: [u64; MoveBudgetKind::COUNT],
    peak_inflight: usize,
    peak_saturation_streak: u32,
    peak_deviation: i64,
    resync_tick: Option<u64>,
    resync_client_tick: Option<u64>,
    converged_tick: Option<u64>,
}

impl MoveAuthStats {
    const EMPTY: Self = Self {
        submitted: 0,
        queued: 0,
        simulated: 0,
        filled: 0,
        accepted: 0,
        flagged: 0,
        corrected: 0,
        rejected: 0,
        resyncs: 0,
        violations: [0; Violation::COUNT],
        budget_rejects: [0; MoveBudgetKind::COUNT],
        peak_inflight: 0,
        peak_saturation_streak: 0,
        peak_deviation: 0,
        resync_tick: None,
        resync_client_tick: None,
        converged_tick: None,
    };

    /// Frames handed to [`MoveAuthority::submit`], including refused ones.
    pub const fn submitted(&self) -> u64 {
        self.submitted
    }

    /// Frames admitted to the queue.
    pub const fn queued(&self) -> u64 {
        self.queued
    }

    /// Frames integrated, including synthesised fill frames.
    pub const fn simulated(&self) -> u64 {
        self.simulated
    }

    /// Missing ticks the validator synthesised.
    pub const fn filled(&self) -> u64 {
        self.filled
    }

    /// Frames applied with no violation.
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Frames applied but flagged.
    pub const fn flagged(&self) -> u64 {
        self.flagged
    }

    /// Frames applied and then corrected to the authority.
    pub const fn corrected(&self) -> u64 {
        self.corrected
    }

    /// Frames rejected.
    pub const fn rejected(&self) -> u64 {
        self.rejected
    }

    /// Resync signals produced, from any cause.
    pub const fn resyncs(&self) -> u64 {
        self.resyncs
    }

    /// Count of one violation class.
    pub const fn violations(&self, violation: Violation) -> u64 {
        self.violations[violation.index()]
    }

    /// Sum over all violation classes.
    pub const fn violation_total(&self) -> u64 {
        let mut total = 0;
        let mut index = 0;
        while index < Violation::COUNT {
            total += self.violations[index];
            index += 1;
        }
        total
    }

    /// Budget refusals of one kind.
    pub const fn budget_rejects(&self, kind: MoveBudgetKind) -> u64 {
        self.budget_rejects[kind.index()]
    }

    /// Sum over all budget kinds.
    pub const fn budget_reject_total(&self) -> u64 {
        let mut total = 0;
        let mut index = 0;
        while index < MoveBudgetKind::COUNT {
            total += self.budget_rejects[index];
            index += 1;
        }
        total
    }

    /// Largest queue depth observed.
    pub const fn peak_inflight(&self) -> usize {
        self.peak_inflight
    }

    /// Longest saturated-acceleration streak observed.
    pub const fn peak_saturation_streak(&self) -> u32 {
        self.peak_saturation_streak
    }

    /// Largest declared-versus-authoritative deviation observed.
    pub const fn peak_deviation(&self) -> i64 {
        self.peak_deviation
    }

    /// Server tick of the last resync, if any.
    pub const fn resync_tick(&self) -> Option<u64> {
        self.resync_tick
    }

    /// Client tick of the first clean frame after the last resync.
    pub const fn converged_tick(&self) -> Option<u64> {
        self.converged_tick
    }

    /// How many client ticks the last resync took to converge.
    ///
    /// `Some(1)` means the frame immediately after the resync was clean, which
    /// is the guarantee the resync exists to provide; `None` means the client
    /// has not produced a clean frame since (or there was no resync).
    pub const fn convergence_ticks(&self) -> Option<u64> {
        match (self.resync_client_tick, self.converged_tick) {
            (Some(triggered), Some(converged)) => Some(converged.saturating_sub(triggered)),
            _ => None,
        }
    }
}

/// Failure raised before the authority accepts any frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoveAuthError {
    /// A policy field is out of range.
    InvalidPolicy {
        /// Field name.
        field: &'static str,
        /// Smallest allowed value.
        minimum: i64,
        /// Rejected value.
        requested: i64,
    },
    /// A budget ceiling is zero or above [`MoveAuthBudget::CEILING`].
    InvalidBudget {
        /// Which ceiling.
        kind: MoveBudgetKind,
        /// Smallest allowed value.
        minimum: usize,
        /// Rejected value.
        requested: usize,
    },
}

impl fmt::Display for MoveAuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy {
                field,
                minimum,
                requested,
            } => write!(f, "policy field {field} is {requested}, minimum {minimum}"),
            Self::InvalidBudget {
                kind,
                minimum,
                requested,
            } => write!(f, "budget {kind} is {requested}, minimum {minimum}"),
        }
    }
}

/// What [`MoveAuthority::submit`] did with a frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubmitVerdict {
    /// The frame (and any synthesised fill frames) entered the queue.
    Queued {
        /// Client tick of the admitted frame.
        tick: u64,
        /// Missing ticks synthesised before it.
        filled: u64,
    },
    /// The frame was refused by a sequence, clock, or field rule.
    Refused {
        /// Client tick of the refused frame.
        tick: u64,
        /// Why.
        violation: Violation,
    },
    /// The frame was refused by a budget, before any state change.
    BudgetRefused {
        /// Client tick of the refused frame.
        tick: u64,
        /// Which ceiling refused it.
        kind: MoveBudgetKind,
    },
}

impl SubmitVerdict {
    /// Client tick of the frame the verdict is about.
    pub const fn tick(&self) -> u64 {
        match self {
            Self::Queued { tick, .. }
            | Self::Refused { tick, .. }
            | Self::BudgetRefused { tick, .. } => *tick,
        }
    }

    /// Returns whether the frame entered the queue.
    pub const fn queued(&self) -> bool {
        matches!(self, Self::Queued { .. })
    }
}

/// The authoritative state a desynchronised client must adopt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResyncSignal {
    /// Client tick whose frame triggered the resync.
    pub client_tick: u64,
    /// Server tick the resync was decided on.
    pub server_tick: u64,
    /// Authoritative state to snap to.
    pub authoritative: MoveState,
}

/// One frame's outcome inside a [`MoveTickReport`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameOutcome {
    /// Client tick the frame belonged to.
    pub tick: u64,
    /// What the validator decided.
    pub verdict: MoveVerdict,
    /// Authoritative state after the frame.
    pub authoritative: MoveState,
}

/// What one [`MoveAuthority::simulate_tick`] produced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MoveTickReport {
    /// Server tick that was integrated.
    pub tick: u64,
    /// Outcomes in ascending client tick.
    pub outcomes: Vec<FrameOutcome>,
    /// Resync signal, if one was produced.
    pub resync: Option<ResyncSignal>,
}

impl MoveTickReport {
    /// Number of integrated frames.
    pub fn len(&self) -> usize {
        self.outcomes.len()
    }

    /// Returns whether nothing was integrated.
    pub fn is_empty(&self) -> bool {
        self.outcomes.is_empty()
    }

    /// Aggregate of every mark in the report.
    pub fn violations(&self) -> ViolationMask {
        let mut mask = ViolationMask::NONE;
        for outcome in &self.outcomes {
            for violation in outcome.verdict.marks().iter() {
                mask.insert(violation);
            }
        }
        mask
    }

    /// Returns whether the tick produced no violation at all.
    pub fn is_clean(&self) -> bool {
        self.outcomes
            .iter()
            .all(|outcome| outcome.verdict.marks().is_empty())
    }
}

/// One queued item: a real input frame, or a synthesised coast frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PendingFrame {
    /// A tick the validator invented to keep prediction in lockstep.
    Fill,
    /// A frame the client submitted.
    Input(MoveInput),
}

/// Result of integrating one intent against the authoritative state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StepOutcome {
    state: MoveState,
    marks: ViolationMask,
    saturated: bool,
}

/// Server-authoritative movement validator.
///
/// Owns the authoritative kinematic state, the per-connection tick sequence, the
/// pending queue, and the diagnostic counters for one peer. A host creates one
/// per connection, calls [`MoveAuthority::submit`] for every frame that arrives,
/// and [`MoveAuthority::simulate_tick`] once per server tick.
///
/// ```
/// use prism_world_network::{
///     MoveAuthBudget, MoveAuthPolicy, MoveAuthority, MoveInput, MoveIntent, MoveVec, MoveWorld,
///     Surface,
/// };
///
/// struct Flat;
/// impl MoveWorld for Flat {
///     fn probe(&self, _from: MoveVec, to: MoveVec) -> Surface {
///         if to.y <= 0 { Surface::Land { floor: 0 } } else { Surface::Open { rise: 0 } }
///     }
/// }
///
/// let Ok(mut authority) =
///     MoveAuthority::new(MoveAuthPolicy::DEFAULT, MoveAuthBudget::DEFAULT, Flat)
/// else {
///     return;
/// };
///
/// // An honest client predicts its own acceleration exactly: one accel step of
/// // 2048 sub-units along +X.
/// let input = MoveInput::new(
///     1,
///     MoveIntent::new(MoveVec::new(1024, 0, 0), true, false),
///     MoveVec::new(2048, 0, 0),
///     0,
/// );
/// assert!(authority.submit(input).queued());
/// let report = authority.simulate_tick();
/// assert!(report.is_clean());
/// assert_eq!(authority.authoritative().position.x, 2048);
/// // A declaration three units ahead of the server is corrected, not accepted.
/// let liar = MoveInput::new(
///     2,
///     MoveIntent::new(MoveVec::new(1024, 0, 0), true, false),
///     MoveVec::new(6144 + 3000, 0, 0),
///     0,
/// );
/// assert!(authority.submit(liar).queued());
/// let report = authority.simulate_tick();
/// assert!(!report.is_clean());
/// assert_eq!(authority.authoritative().position.x, 6144);
/// ```
pub struct MoveAuthority<W: MoveWorld> {
    policy: MoveAuthPolicy,
    budget: MoveAuthBudget,
    world: W,
    state: MoveState,
    authoritative_tick: u64,
    last_client_tick: Option<u64>,
    last_declared: Option<MoveVec>,
    pending: BTreeMap<u64, PendingFrame>,
    frames_this_tick: usize,
    bytes_this_tick: usize,
    work_this_tick: usize,
    saturation_streak: u32,
    last_deviation: i64,
    resync_pending: Option<ResyncSignal>,
    stats: MoveAuthStats,
}

impl<W: MoveWorld> MoveAuthority<W> {
    /// Creates a validator at the origin.
    ///
    /// Both the policy and the budget are validated here, so a running
    /// validator always has usable ceilings and the hot path never has to
    /// re-check them.
    pub fn new(
        policy: MoveAuthPolicy,
        budget: MoveAuthBudget,
        world: W,
    ) -> Result<Self, MoveAuthError> {
        policy.validate()?;
        budget.validate()?;
        Ok(Self {
            policy,
            budget,
            world,
            state: MoveState::ZERO,
            authoritative_tick: 0,
            last_client_tick: None,
            last_declared: None,
            pending: BTreeMap::new(),
            frames_this_tick: 0,
            bytes_this_tick: 0,
            work_this_tick: 0,
            saturation_streak: 0,
            last_deviation: 0,
            resync_pending: None,
            stats: MoveAuthStats::EMPTY,
        })
    }

    /// The policy in force.
    pub const fn policy(&self) -> &MoveAuthPolicy {
        &self.policy
    }

    /// The budget in force.
    pub const fn budget(&self) -> &MoveAuthBudget {
        &self.budget
    }

    /// The authoritative state.
    pub const fn authoritative(&self) -> MoveState {
        self.state
    }

    /// The server tick the next [`MoveAuthority::simulate_tick`] will serve.
    pub const fn authoritative_tick(&self) -> u64 {
        self.authoritative_tick
    }

    /// Frames queued and not yet integrated.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Current per-tick budget usage.
    pub fn budget_usage(&self) -> BudgetUsage {
        BudgetUsage {
            frames: self.frames_this_tick,
            inflight: self.pending.len(),
            bytes: self.bytes_this_tick,
            work: self.work_this_tick,
        }
    }

    /// Diagnostic counters.
    pub const fn stats(&self) -> &MoveAuthStats {
        &self.stats
    }

    /// Deviation of the last integrated input frame.
    pub const fn last_deviation(&self) -> i64 {
        self.last_deviation
    }

    /// Returns whether the client and the authority agree right now.
    ///
    /// True means: no resync is outstanding, nothing is queued (so nothing is
    /// in flight to disagree about), and the last deviation is inside
    /// [`MoveAuthPolicy::tolerance`].
    pub fn converged(&self) -> bool {
        self.resync_pending.is_none()
            && self.pending.is_empty()
            && self.last_deviation <= self.policy.tolerance
    }

    /// Takes the outstanding resync signal, if any.
    ///
    /// The host must call this each tick and send the signal; until it does,
    /// [`MoveAuthority::converged`] stays `false`.
    pub fn take_resync(&mut self) -> Option<ResyncSignal> {
        self.resync_pending.take()
    }

    /// Validates and queues one input frame.
    ///
    /// The order is fixed and every step is a pure check:
    ///
    /// 1. **Fields** — `declared_yaw` must be in `0..`[`YAW_TURN`].
    /// 2. **Clock lead** — `tick` may not exceed
    ///    `authoritative_tick + max_lead_ticks`; a client that claims a tick
    ///    seconds in the future is running its clock too fast
    ///    ([`Violation::Frequency`]).
    /// 3. **Sequence** — the expected tick is `last_client_tick + 1` (or
    ///    `authoritative_tick + 1` for the first frame). Equal to the last tick
    ///    is [`Violation::DuplicateTick`]; behind the expected tick is
    ///    [`Violation::TickRollback`]; ahead is a gap.
    /// 4. **Gap** — at most [`MoveAuthPolicy::max_fill_ticks`] missing ticks are
    ///    synthesised as coast frames; more is [`Violation::GapTooLarge`] and a
    ///    resync.
    /// 5. **Budget** — frames, in-flight ticks (including the fills), bytes, and
    ///    work, in that order, each refused with
    ///    [`MoveAuthority::budget_usage`] untouched.
    ///
    /// Only a frame that passes all five mutates anything.
    pub fn submit(&mut self, input: MoveInput) -> SubmitVerdict {
        self.stats.submitted += 1;
        let tick = input.tick;

        if input.declared_yaw < 0 || input.declared_yaw >= YAW_TURN {
            return self.refuse(tick, Violation::MalformedInput);
        }
        if tick
            > self
                .authoritative_tick
                .saturating_add(self.policy.max_lead_ticks)
        {
            return self.refuse(tick, Violation::Frequency);
        }

        let expected = match self.last_client_tick {
            Some(last) => last.saturating_add(1),
            None => self.authoritative_tick.saturating_add(1),
        };
        if tick < expected {
            let violation = if self.last_client_tick == Some(tick) {
                Violation::DuplicateTick
            } else {
                Violation::TickRollback
            };
            return self.refuse(tick, violation);
        }

        let filled = tick - expected;
        if filled > self.policy.max_fill_ticks {
            return self.refuse(tick, Violation::GapTooLarge);
        }

        let fills = filled as usize;
        let work = WORK_SEQUENCE + WORK_INTEGRATE + fills * WORK_FILL;
        let inflight = 1 + fills;
        if self.frames_this_tick + 1 > self.budget.max_frames_per_tick {
            return self.refuse_budget(tick, MoveBudgetKind::Frames);
        }
        if self.pending.len() + inflight > self.budget.max_inflight_ticks {
            return self.refuse_budget(tick, MoveBudgetKind::InflightTicks);
        }
        if self.bytes_this_tick + MOVE_INPUT_BYTES > self.budget.max_bytes_per_tick {
            return self.refuse_budget(tick, MoveBudgetKind::Bytes);
        }
        if self.work_this_tick + work > self.budget.max_work_per_tick {
            return self.refuse_budget(tick, MoveBudgetKind::Work);
        }

        for missing in expected..tick {
            self.pending.insert(missing, PendingFrame::Fill);
        }
        self.pending.insert(tick, PendingFrame::Input(input));
        self.frames_this_tick += 1;
        self.bytes_this_tick += MOVE_INPUT_BYTES;
        self.work_this_tick += work;
        self.last_client_tick = Some(tick);
        self.stats.queued += 1;
        self.stats.filled += filled;
        if self.pending.len() > self.stats.peak_inflight {
            self.stats.peak_inflight = self.pending.len();
        }
        SubmitVerdict::Queued { tick, filled }
    }

    /// Integrates every queued frame for one server tick.
    ///
    /// Frames are drained in ascending client tick, so the result does not
    /// depend on the order in which they arrived. A [`ViolationPolicy::Resync`]
    /// verdict drops the remaining queue: those frames were predicted from a
    /// position the server has just rejected, so replaying them would only
    /// re-derive the same disagreement.
    pub fn simulate_tick(&mut self) -> MoveTickReport {
        let served = self.authoritative_tick;
        let mut outcomes = Vec::with_capacity(self.pending.len());
        let mut resync = None;
        let mut stop = false;

        let ticks: Vec<u64> = self.pending.keys().copied().collect();
        for tick in ticks {
            if stop {
                self.pending.remove(&tick);
                continue;
            }
            let Some(pending) = self.pending.remove(&tick) else {
                continue;
            };
            match pending {
                PendingFrame::Fill => {
                    let step = self.step(self.state, MoveIntent::COAST);
                    self.state = step.state;
                    self.stats.simulated += 1;
                    outcomes.push(FrameOutcome {
                        tick,
                        verdict: MoveVerdict::Accepted,
                        authoritative: self.state,
                    });
                }
                PendingFrame::Input(input) => {
                    let step = self.step(self.state, input.intent);
                    self.state = step.state;
                    self.stats.simulated += 1;

                    let mut marks = step.marks;
                    if step.saturated && input.intent.accelerate {
                        self.saturation_streak = self.saturation_streak.saturating_add(1);
                        if self.saturation_streak > self.stats.peak_saturation_streak {
                            self.stats.peak_saturation_streak = self.saturation_streak;
                        }
                        if self.saturation_streak > self.policy.max_saturation_streak {
                            marks.insert(Violation::SaturationAbuse);
                        }
                    } else {
                        self.saturation_streak = 0;
                    }

                    let deviation = input
                        .declared_pos
                        .saturating_sub(self.state.position)
                        .chebyshev();
                    self.last_deviation = deviation;
                    if deviation > self.stats.peak_deviation {
                        self.stats.peak_deviation = deviation;
                    }
                    let moved = match self.last_declared {
                        Some(previous) => input.declared_pos.saturating_sub(previous).chebyshev(),
                        None => 0,
                    };
                    self.last_declared = Some(input.declared_pos);

                    // Teleport first: a single-frame jump is a stronger claim
                    // than a deviation and must not be reported as both.
                    if moved > self.policy.teleport_limit {
                        marks.insert(Violation::Teleport);
                    } else if deviation > self.policy.resync_threshold {
                        marks.insert(Violation::Divergence);
                    } else if deviation > self.policy.tolerance {
                        marks.insert(Violation::Overspeed);
                    }

                    let verdict = self.classify(marks);
                    // Convergence is about *state agreement*, not about a spotless
                    // frame: a client that keeps its throttle pinned is flagged
                    // every frame yet agrees with the server exactly, so a
                    // diagnostic flag must not postpone convergence. A frame
                    // that forces another resync, or whose declared position is
                    // still outside the tolerance band, does postpone it.
                    let converged = !verdict.requires_resync()
                        && deviation <= self.policy.tolerance
                        && self.stats.resync_tick.is_some()
                        && self.stats.converged_tick.is_none();
                    if converged {
                        self.stats.converged_tick = Some(tick);
                    }

                    for violation in marks.iter() {
                        self.stats.violations[violation.index()] += 1;
                    }
                    match verdict {
                        MoveVerdict::Accepted => self.stats.accepted += 1,
                        MoveVerdict::Flagged { .. } => self.stats.flagged += 1,
                        MoveVerdict::Corrected { .. } => self.stats.corrected += 1,
                        MoveVerdict::Rejected { .. } => self.stats.rejected += 1,
                        MoveVerdict::ResyncRequired { .. } => {
                            self.stats.rejected += 1;
                            let signal = ResyncSignal {
                                client_tick: tick,
                                server_tick: served,
                                authoritative: self.state,
                            };
                            self.stats.resyncs += 1;
                            self.stats.resync_tick = Some(served);
                            self.stats.resync_client_tick = Some(tick);
                            self.stats.converged_tick = None;
                            self.resync_pending = Some(signal);
                            resync = Some(signal);
                            // Re-anchor the teleport baseline on the snapshot
                            // the client is about to adopt. Without this the
                            // client's first post-resync frame is measured
                            // against its own bogus declaration and reports a
                            // second, spurious teleport.
                            self.last_declared = Some(self.state.position);
                            stop = true;
                        }
                    }
                    outcomes.push(FrameOutcome {
                        tick,
                        verdict,
                        authoritative: self.state,
                    });
                }
            }
        }

        self.authoritative_tick = self.authoritative_tick.saturating_add(1);
        self.frames_this_tick = 0;
        self.bytes_this_tick = 0;
        self.work_this_tick = 0;
        MoveTickReport {
            tick: served,
            outcomes,
            resync,
        }
    }

    /// Turns a mark set into a verdict, keeping the most severe class.
    fn classify(&self, marks: ViolationMask) -> MoveVerdict {
        match marks.severity() {
            ViolationPolicy::Accept => MoveVerdict::Accepted,
            ViolationPolicy::Flag => MoveVerdict::Flagged { marks },
            ViolationPolicy::Correct => MoveVerdict::Corrected { marks },
            ViolationPolicy::Reject => MoveVerdict::Rejected { marks },
            ViolationPolicy::Resync => MoveVerdict::ResyncRequired { marks },
        }
    }

    /// Counts a refused frame. Only the diagnostics move.
    fn refuse(&mut self, tick: u64, violation: Violation) -> SubmitVerdict {
        self.stats.violations[violation.index()] += 1;
        if violation.policy() == ViolationPolicy::Resync {
            let signal = ResyncSignal {
                client_tick: tick,
                server_tick: self.authoritative_tick,
                authoritative: self.state,
            };
            self.stats.resyncs += 1;
            self.stats.resync_tick = Some(self.authoritative_tick);
            self.stats.resync_client_tick = Some(tick);
            self.stats.converged_tick = None;
            self.resync_pending = Some(signal);
        }
        SubmitVerdict::Refused { tick, violation }
    }

    /// Counts a budget refusal. No budget counter and no queue entry moves.
    fn refuse_budget(&mut self, tick: u64, kind: MoveBudgetKind) -> SubmitVerdict {
        self.stats.budget_rejects[kind.index()] += 1;
        SubmitVerdict::BudgetRefused { tick, kind }
    }

    /// Integrates one intent against `state` without mutating `self`.
    ///
    /// The ramp is deliberately fixed:
    ///
    /// 1. clamp the direction to the Chebyshev unit box, derive the target
    ///    velocity from [`MoveAuthPolicy::max_speed`];
    /// 2. move the velocity toward the target by at most
    ///    [`MoveAuthPolicy::max_accel`] per component;
    /// 3. jump (overrides gravity on the frame it is pressed) or apply gravity;
    /// 4. apply ground friction when grounded, coasting, and not accelerating;
    /// 5. clamp the horizontal speed to the cap, recording saturation;
    /// 6. ask the world about the candidate step and apply it, land on it, or
    ///    freeze.
    fn step(&self, state: MoveState, intent: MoveIntent) -> StepOutcome {
        let policy = &self.policy;
        let dir = intent.dir.clamped_to_unit();
        let target = dir.mul_div(policy.max_speed, FIX_ONE);
        let mut velocity = state.velocity;

        if intent.accelerate {
            let delta = target.saturating_sub(velocity).clamped(policy.max_accel);
            velocity = velocity.saturating_add(delta);
        }

        let mut grounded = state.grounded;
        if intent.jump && grounded {
            velocity.y = policy.jump_speed;
            grounded = false;
        } else if !grounded {
            let fallen = velocity.y.saturating_sub(policy.gravity);
            velocity.y = if fallen < -policy.max_fall_speed {
                -policy.max_fall_speed
            } else {
                fallen
            };
        }

        if grounded && !intent.accelerate && dir.is_zero() {
            velocity.x = scale_axis(velocity.x, policy.friction_num, policy.friction_den);
            velocity.z = scale_axis(velocity.z, policy.friction_num, policy.friction_den);
        }

        // Saturation is observed from the *previous* velocity: the integrator is
        // pinned at the cap while the intent still asks for more speed. The
        // direct speed clamp below stays as the belt-and-braces branch for a
        // mutable velocity that arrives already over the cap.
        let requested_speed = state
            .velocity
            .horizontal_chebyshev()
            .saturating_add(policy.max_accel);
        let speed = velocity.horizontal_chebyshev();
        let mut saturated = false;
        if speed > policy.max_speed {
            velocity.x = scale_axis(velocity.x, policy.max_speed, speed);
            velocity.z = scale_axis(velocity.z, policy.max_speed, speed);
            saturated = true;
        } else if intent.accelerate
            && speed >= policy.max_speed
            && requested_speed > policy.max_speed
        {
            saturated = true;
        }

        let candidate = state.position.saturating_add(velocity);
        let mut marks = ViolationMask::NONE;
        match self.world.probe(state.position, candidate) {
            Surface::Blocked => {
                // No normal projection: sliding along a wall is a world-geometry
                // decision, so the validator stops instead of guessing a plane.
                marks.insert(Violation::WallPass);
                StepOutcome {
                    state: MoveState {
                        position: state.position,
                        velocity: MoveVec::ZERO,
                        grounded: state.grounded,
                    },
                    marks,
                    saturated,
                }
            }
            Surface::Land { floor } => StepOutcome {
                state: MoveState {
                    position: MoveVec::new(candidate.x, floor, candidate.z),
                    velocity: MoveVec::new(velocity.x, 0, velocity.z),
                    grounded: true,
                },
                marks,
                saturated,
            },
            Surface::Open { rise } => {
                let run = candidate
                    .saturating_sub(state.position)
                    .horizontal_chebyshev();
                if !policy.climbable(rise, run) {
                    marks.insert(Violation::UnclimbableSlope);
                    return StepOutcome {
                        state: MoveState {
                            position: state.position,
                            velocity: MoveVec::ZERO,
                            grounded: state.grounded,
                        },
                        marks,
                        saturated,
                    };
                }
                StepOutcome {
                    state: MoveState {
                        position: candidate,
                        velocity,
                        grounded: state.grounded && rise == 0 && velocity.y <= 0,
                    },
                    marks,
                    saturated,
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../text/unit/move_auth_tests.rs"]
mod move_auth_tests;
