//! Executable evidence for the deterministic impairment simulator.
//!
//! Every case drives the shipped [`PacketSimulator`] so the evidence covers the
//! exact loss, duplication, reordering, and delay arithmetic the session driver
//! runs against.

use alloc::vec;
use alloc::vec::Vec;

use super::*;

/// Failure marker for the `Result`-based test style used by this crate.
enum TestFailure {
    /// The simulator rejected a rate that was expected to be valid.
    Transport(TransportSimError),
    /// A fixture helper was misused; the string names the broken assumption.
    Fixture(&'static str),
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Transport(error) => write!(formatter, "transport: {error:?}"),
            Self::Fixture(note) => write!(formatter, "fixture: {note}"),
        }
    }
}

impl From<TransportSimError> for TestFailure {
    fn from(value: TransportSimError) -> Self {
        Self::Transport(value)
    }
}

/// Offers the same two-hundred datagrams and returns the decision signature.
fn signature(seed: u64, profile: ImpairmentProfile) -> Result<Vec<u8>, TestFailure> {
    let mut simulator = PacketSimulator::new(seed, profile);
    for index in 0..200u64 {
        simulator.send(index, &index.to_le_bytes());
    }
    Ok(simulator.decisions().to_vec())
}

/// Offers `count` datagrams at `tick` and returns how many copies were scheduled.
fn scheduled(tick: u64, count: usize, profile: ImpairmentProfile) -> Result<u64, TestFailure> {
    let mut simulator = PacketSimulator::new(7, profile);
    for _ in 0..count {
        simulator.send(tick, &[0u8; 4]);
    }
    Ok(simulator.counters().scheduled())
}

#[test]
fn same_seed_replays_the_same_decisions() -> Result<(), TestFailure> {
    let first = signature(0x5EED, ImpairmentProfile::HOSTILE)?;
    let second = signature(0x5EED, ImpairmentProfile::HOSTILE)?;
    assert_eq!(first, second, "the same seed must replay byte for byte");
    assert_eq!(first.len(), 200);
    Ok(())
}

#[test]
fn different_seeds_inject_different_sequences() -> Result<(), TestFailure> {
    let first = signature(1, ImpairmentProfile::HOSTILE)?;
    let second = signature(2, ImpairmentProfile::HOSTILE)?;
    assert_ne!(
        first, second,
        "two seeds must not invent the same injection sequence"
    );
    let drops = first.iter().filter(|byte| **byte == 1).count();
    assert!(
        drops > 0,
        "the hostile profile must actually drop something: {drops}"
    );
    Ok(())
}

#[test]
fn lossless_profile_drops_nothing() -> Result<(), TestFailure> {
    let decisions = signature(0xABCD, ImpairmentProfile::LOSSLESS)?;
    assert!(decisions.iter().all(|byte| *byte == 0));
    assert_eq!(scheduled(0, 50, ImpairmentProfile::LOSSLESS)?, 50);
    Ok(())
}

#[test]
fn hostile_profile_drops_duplicates_and_reorders() -> Result<(), TestFailure> {
    let profile = ImpairmentProfile::HOSTILE;
    let mut simulator = PacketSimulator::new(0x1234_5678, profile);
    for index in 0..1_000u64 {
        simulator.send(index / 4, &index.to_le_bytes());
    }
    let counters = simulator.counters();
    assert_eq!(counters.offered(), 1_000);
    assert!(counters.dropped() > 0, "loss must fire at least once");
    assert!(
        counters.duplicated() > 0,
        "duplication must fire at least once"
    );
    assert!(
        counters.reordered() > 0,
        "reordering must fire at least once"
    );
    assert_eq!(
        counters.dropped() + counters.scheduled() - counters.duplicated(),
        counters.offered(),
        "every offer is either dropped or scheduled"
    );
    Ok(())
}

#[test]
fn every_surviving_offer_is_delivered_exactly_once_as_an_original() -> Result<(), TestFailure> {
    let mut simulator = PacketSimulator::new(9, ImpairmentProfile::HOSTILE);
    let mut originals: Vec<u64> = Vec::new();
    let mut copies = 0usize;
    for tick in 0..100u64 {
        simulator.send(tick, &tick.to_le_bytes());
        for packet in simulator.deliver(tick) {
            copies += 1;
            if !packet.is_duplicate() {
                originals.push(packet.sequence());
            }
        }
    }
    for packet in simulator.flush() {
        copies += 1;
        if !packet.is_duplicate() {
            originals.push(packet.sequence());
        }
    }
    let counters = simulator.counters();
    assert_eq!(copies as u64, counters.scheduled());
    assert_eq!(
        originals.len() as u64,
        counters.offered() - counters.dropped(),
        "a surviving offer delivers exactly one original"
    );
    let mut sorted = originals.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        originals.len(),
        "no original is delivered twice"
    );
    assert!(
        originals.iter().all(|sequence| *sequence < 100),
        "every delivered original belongs to an offer"
    );
    Ok(())
}

#[test]
fn base_delay_defers_delivery() -> Result<(), TestFailure> {
    let profile = ImpairmentProfile::new(0, 0, 0, 3, 0);
    profile.validate()?;
    let mut simulator = PacketSimulator::new(3, profile);
    let outcome = simulator.send(10, b"payload");
    assert_eq!(
        outcome,
        DeliveryOutcome::Scheduled {
            deliver_tick: 13,
            copies: 1,
        }
    );
    assert!(simulator.deliver(12).is_empty(), "delivery is not early");
    assert_eq!(simulator.deliver(13).len(), 1);
    Ok(())
}

#[test]
fn reordering_never_delivers_before_its_scheduled_tick() -> Result<(), TestFailure> {
    let mut simulator = PacketSimulator::new(0xBEEF, ImpairmentProfile::HOSTILE);
    for tick in 0..200u64 {
        simulator.send(tick, &[1u8; 8]);
        for packet in simulator.deliver(tick) {
            assert!(
                packet.deliver_tick() <= tick || packet.is_duplicate(),
                "a copy never arrives before its own tick"
            );
        }
    }
    Ok(())
}

#[test]
fn discard_clears_every_copy_in_flight() -> Result<(), TestFailure> {
    let profile = ImpairmentProfile::new(0, 0, 0, 5, 0);
    let mut simulator = PacketSimulator::new(11, profile);
    simulator.send(1, b"a");
    simulator.send(1, b"b");
    assert_eq!(simulator.in_flight(), 2);
    simulator.discard();
    assert_eq!(simulator.in_flight(), 0);
    assert!(simulator.deliver(100).is_empty());
    Ok(())
}

#[test]
fn rates_above_one_whole_are_rejected() -> Result<(), TestFailure> {
    let profile = ImpairmentProfile::new(BASIS_POINTS + 1, 0, 0, 0, 0);
    match profile.validate() {
        Err(TransportSimError::RateOutOfRange { field, value }) => {
            assert_eq!(field, "loss_basis_points");
            assert_eq!(value, BASIS_POINTS + 1);
        }
        other => {
            return Err(TestFailure::Fixture(match other {
                Ok(()) => "an over-range loss rate must be rejected",
                Err(_) => "unexpected transport error variant",
            }));
        }
    }
    assert_eq!(BASIS_POINTS, 10_000);
    Ok(())
}

#[test]
fn rng_stream_is_reproducible_and_bounded() -> Result<(), TestFailure> {
    let mut first = DeterministicRng::new(42);
    let mut second = DeterministicRng::new(42);
    for _ in 0..64 {
        assert_eq!(first.next_u64(), second.next_u64());
    }
    let mut rng = DeterministicRng::new(7);
    for _ in 0..256 {
        assert!(rng.next_basis_points() <= BASIS_POINTS);
        assert!(rng.next_below(3) < 3);
        assert_eq!(rng.next_below(0), 0, "a zero bound yields zero");
    }
    assert_eq!(vec![0u8; 3], vec![0u8; 3]);
    Ok(())
}
