//! Deterministic impairment simulation for the end-to-end session driver.
//!
//! The simulator models one unidirectional link in host ticks. The sender offers
//! encoded bytes, the simulator decides loss, duplication, and reordering from a
//! split-mix generator seeded by the caller, and the receiver drains whatever has
//! arrived by a given tick.
//!
//! Two runs with the same seed therefore deliver the exact same bytes in the
//! exact same order, while two different seeds diverge in their injection
//! decisions. Every probability is expressed in basis points so the profile is
//! integer arithmetic end to end and never depends on floating point.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Basis points in one whole (100 percent).
pub const BASIS_POINTS: u32 = 10_000;

/// Split-mix increment, the golden ratio in odd 64-bit form.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// First split-mix multiplier.
const MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;

/// Second split-mix multiplier.
const MIX_B: u64 = 0x94D0_49BB_1331_11EB;

/// A deterministic 64-bit generator.
///
/// The recurrence is split-mix, so the state is the whole seed and replaying the
/// same seed replays the same stream on every platform and in every build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Creates a generator seeded with `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the raw generator state.
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Returns the next 64-bit draw.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(MIX_A);
        z = (z ^ (z >> 27)).wrapping_mul(MIX_B);
        z ^ (z >> 31)
    }

    /// Returns an unbiased-by-modulus draw below `bound`, or zero when it is zero.
    pub fn next_below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        self.next_u64() % bound
    }

    /// Returns a draw in `0..`[`BASIS_POINTS`].
    pub fn next_basis_points(&mut self) -> u32 {
        let draw = self.next_u64() % u64::from(BASIS_POINTS);
        u32::try_from(draw).unwrap_or(0)
    }
}

/// Fail-closed configuration error of the impairment simulator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransportSimError {
    /// A probability exceeded one whole.
    RateOutOfRange {
        /// Stable name of the offending field.
        field: &'static str,
        /// The rejected value in basis points.
        value: u32,
    },
}

impl TransportSimError {
    /// Returns the stable field name of the rejected value.
    pub const fn field(&self) -> &'static str {
        match self {
            Self::RateOutOfRange { field, .. } => field,
        }
    }
}

/// How badly one link misbehaves.
///
/// `base_delay_ticks` is the minimum transit time and `max_extra_delay_ticks` is
/// the largest additional delay a reordered packet may take, so
/// `base_delay_ticks == 0` with no reordering means same-tick delivery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImpairmentProfile {
    loss_basis_points: u32,
    duplicate_basis_points: u32,
    reorder_basis_points: u32,
    base_delay_ticks: u64,
    max_extra_delay_ticks: u64,
}

impl ImpairmentProfile {
    /// A link that drops, duplicates, reorders, and delays nothing.
    pub const LOSSLESS: Self = Self::new(0, 0, 0, 0, 0);

    /// The hostile profile the convergence evidence uses.
    ///
    /// One offer in five is dropped, one in ten is duplicated, three in ten take
    /// one or two extra ticks, and nothing is delayed on the base path.
    pub const HOSTILE: Self = Self::new(2_000, 1_000, 3_000, 0, 2);

    /// Creates a profile from explicit probabilities and delays.
    ///
    /// Probabilities are accepted as given; call [`Self::validate`] before using
    /// a hand-built profile.
    pub const fn new(
        loss_basis_points: u32,
        duplicate_basis_points: u32,
        reorder_basis_points: u32,
        base_delay_ticks: u64,
        max_extra_delay_ticks: u64,
    ) -> Self {
        Self {
            loss_basis_points,
            duplicate_basis_points,
            reorder_basis_points,
            base_delay_ticks,
            max_extra_delay_ticks,
        }
    }

    /// Validates the profile.
    ///
    /// # Errors
    ///
    /// Returns [`TransportSimError::RateOutOfRange`] when any probability
    /// exceeds one whole.
    pub const fn validate(&self) -> Result<(), TransportSimError> {
        if self.loss_basis_points > BASIS_POINTS {
            return Err(TransportSimError::RateOutOfRange {
                field: "loss_basis_points",
                value: self.loss_basis_points,
            });
        }
        if self.duplicate_basis_points > BASIS_POINTS {
            return Err(TransportSimError::RateOutOfRange {
                field: "duplicate_basis_points",
                value: self.duplicate_basis_points,
            });
        }
        if self.reorder_basis_points > BASIS_POINTS {
            return Err(TransportSimError::RateOutOfRange {
                field: "reorder_basis_points",
                value: self.reorder_basis_points,
            });
        }
        Ok(())
    }

    /// Returns the loss probability in basis points.
    pub const fn loss_basis_points(&self) -> u32 {
        self.loss_basis_points
    }

    /// Returns the duplication probability in basis points.
    pub const fn duplicate_basis_points(&self) -> u32 {
        self.duplicate_basis_points
    }

    /// Returns the reordering probability in basis points.
    pub const fn reorder_basis_points(&self) -> u32 {
        self.reorder_basis_points
    }

    /// Returns the minimum transit time in ticks.
    pub const fn base_delay_ticks(&self) -> u64 {
        self.base_delay_ticks
    }

    /// Returns the largest additional reordering delay in ticks.
    pub const fn max_extra_delay_ticks(&self) -> u64 {
        self.max_extra_delay_ticks
    }
}

/// What happened to one offered packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeliveryOutcome {
    /// The simulator dropped the packet.
    Dropped,
    /// The simulator scheduled one or more copies.
    Scheduled {
        /// Tick of the first copy.
        deliver_tick: u64,
        /// Number of scheduled copies, including the original.
        copies: u8,
    },
}

impl DeliveryOutcome {
    /// Returns whether the packet was dropped.
    pub const fn is_dropped(&self) -> bool {
        matches!(self, Self::Dropped)
    }

    /// Returns the tick of the first copy, when the packet was scheduled.
    pub const fn deliver_tick(&self) -> Option<u64> {
        match self {
            Self::Dropped => None,
            Self::Scheduled { deliver_tick, .. } => Some(*deliver_tick),
        }
    }

    /// Returns the number of scheduled copies, zero when dropped.
    pub const fn copies(&self) -> u8 {
        match self {
            Self::Dropped => 0,
            Self::Scheduled { copies, .. } => *copies,
        }
    }
}

/// One packet the receiver can drain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimPacket {
    sequence: u64,
    deliver_tick: u64,
    duplicate: bool,
    bytes: Vec<u8>,
}

impl SimPacket {
    /// Returns the offer sequence of the packet.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the tick the packet becomes visible.
    pub const fn deliver_tick(&self) -> u64 {
        self.deliver_tick
    }

    /// Returns whether this copy is a duplicate of an earlier offer.
    pub const fn is_duplicate(&self) -> bool {
        self.duplicate
    }

    /// Returns the delivered bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Cumulative counters of one link.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SimCounters {
    offered: u64,
    dropped: u64,
    duplicated: u64,
    reordered: u64,
    scheduled: u64,
    delivered: u64,
}

impl SimCounters {
    /// Returns the number of offered packets.
    pub const fn offered(&self) -> u64 {
        self.offered
    }

    /// Returns the number of dropped packets.
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Returns the number of duplicated packets.
    pub const fn duplicated(&self) -> u64 {
        self.duplicated
    }

    /// Returns the number of packets that took extra delay.
    pub const fn reordered(&self) -> u64 {
        self.reordered
    }

    /// Returns the number of scheduled copies.
    pub const fn scheduled(&self) -> u64 {
        self.scheduled
    }

    /// Returns the number of drained copies.
    pub const fn delivered(&self) -> u64 {
        self.delivered
    }
}

/// One deterministic lossy link.
///
/// The offer order is the caller's tick order. Each offer draws exactly four
/// values from the generator, so a decision never shifts the stream of a later
/// offer even when an earlier packet is dropped.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PacketSimulator {
    profile: ImpairmentProfile,
    rng: DeterministicRng,
    pending: BTreeMap<u64, Vec<SimPacket>>,
    counters: SimCounters,
    decisions: Vec<u8>,
    next_sequence: u64,
}

impl PacketSimulator {
    /// Creates a link with an explicit seed and profile.
    pub const fn new(seed: u64, profile: ImpairmentProfile) -> Self {
        Self {
            profile,
            rng: DeterministicRng::new(seed),
            pending: BTreeMap::new(),
            counters: SimCounters {
                offered: 0,
                dropped: 0,
                duplicated: 0,
                reordered: 0,
                scheduled: 0,
                delivered: 0,
            },
            decisions: Vec::new(),
            next_sequence: 0,
        }
    }

    /// Returns the profile.
    pub const fn profile(&self) -> ImpairmentProfile {
        self.profile
    }

    /// Returns the cumulative counters.
    pub const fn counters(&self) -> SimCounters {
        self.counters
    }

    /// Returns one byte per offer: `0` for scheduled, `1` for dropped.
    ///
    /// This is the replay signature of the link. Two seeds that produce
    /// different injection sequences produce different bytes here.
    pub fn decisions(&self) -> &[u8] {
        &self.decisions
    }

    /// Returns the number of scheduled copies that have not been drained yet.
    pub fn in_flight(&self) -> usize {
        self.pending.values().map(Vec::len).sum()
    }

    /// Returns the number of offers so far.
    pub const fn offered_count(&self) -> u64 {
        self.next_sequence
    }

    /// Offers one packet at `tick`.
    pub fn send(&mut self, tick: u64, bytes: &[u8]) -> DeliveryOutcome {
        let loss_roll = self.rng.next_basis_points();
        let duplicate_roll = self.rng.next_basis_points();
        let reorder_roll = self.rng.next_basis_points();
        let extra_roll = self.rng.next_below(self.profile.max_extra_delay_ticks);

        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);
        self.counters.offered = self.counters.offered.saturating_add(1);

        if loss_roll < self.profile.loss_basis_points {
            self.counters.dropped = self.counters.dropped.saturating_add(1);
            self.decisions.push(1);
            return DeliveryOutcome::Dropped;
        }
        self.decisions.push(0);

        let mut copies: u8 = 1;
        if duplicate_roll < self.profile.duplicate_basis_points {
            copies = 2;
            self.counters.duplicated = self.counters.duplicated.saturating_add(1);
        }
        let extra = if reorder_roll < self.profile.reorder_basis_points
            && self.profile.max_extra_delay_ticks > 0
        {
            self.counters.reordered = self.counters.reordered.saturating_add(1);
            extra_roll.max(1)
        } else {
            0
        };
        let first_tick = tick
            .saturating_add(self.profile.base_delay_ticks)
            .saturating_add(extra);
        for copy in 0..copies {
            let deliver_tick = first_tick.saturating_add(u64::from(copy));
            let packet = SimPacket {
                sequence,
                deliver_tick,
                duplicate: copy > 0,
                bytes: bytes.to_vec(),
            };
            self.pending.entry(deliver_tick).or_default().push(packet);
            self.counters.scheduled = self.counters.scheduled.saturating_add(1);
        }
        DeliveryOutcome::Scheduled {
            deliver_tick: first_tick,
            copies,
        }
    }

    /// Drains every copy with `deliver_tick <= tick`, in delivery order.
    pub fn deliver(&mut self, tick: u64) -> Vec<SimPacket> {
        let later = self.pending.split_off(&tick.saturating_add(1));
        let due = core::mem::take(&mut self.pending);
        self.pending = later;
        let mut drained = Vec::new();
        for (_, batch) in due {
            drained.extend(batch);
        }
        let count = u64::try_from(drained.len()).unwrap_or(u64::MAX);
        self.counters.delivered = self.counters.delivered.saturating_add(count);
        drained
    }

    /// Discards every copy still in flight.
    ///
    /// A reconnect starts a new link: a copy of the dead link must never be
    /// delivered into the new one, because its sequence numbers belong to a
    /// different stream.
    pub fn discard(&mut self) {
        self.pending.clear();
    }

    /// Drains every scheduled copy regardless of its delivery tick.
    pub fn flush(&mut self) -> Vec<SimPacket> {
        let all = core::mem::take(&mut self.pending);
        let mut drained = Vec::new();
        for (_, batch) in all {
            drained.extend(batch);
        }
        let count = u64::try_from(drained.len()).unwrap_or(u64::MAX);
        self.counters.delivered = self.counters.delivered.saturating_add(count);
        drained
    }
}

#[cfg(test)]
#[path = "../text/unit/transport_sim_tests.rs"]
mod transport_sim_tests;
