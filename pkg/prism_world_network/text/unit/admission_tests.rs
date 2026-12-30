//! Admission evidence: all four ceilings are checked before any allocation, and
//! the "one below the limit is refused, with an unchanged state fingerprint"
//! property holds for each level.

use super::*;

use alloc::vec;
use alloc::vec::Vec;

const A: SessionId = SessionId(1);
const B: SessionId = SessionId(2);
const C: SessionId = SessionId(3);

fn budget() -> ConnectionBudget {
    // Two connections, three in-flight chunks each, 100 assembly bytes each,
    // 150 bytes globally: every level binds in a small deterministic test.
    ConnectionBudget::new(2, 3, 100, 150)
}

/// Everything that describes admitted work, excluding the rejection counters
/// (which are diagnostics and must move).
fn fingerprint(
    ledger: &AssemblyLedger,
    ids: &[SessionId],
) -> (usize, usize, Vec<(usize, usize)>, u64, u64) {
    let per_connection = ids
        .iter()
        .map(|id| {
            (
                ledger.chunks_in_flight(*id).unwrap_or_default(),
                ledger.assembly_bytes(*id).unwrap_or_default(),
            )
        })
        .collect();
    let stats = ledger.stats();
    (
        ledger.len(),
        ledger.global_assembly_bytes(),
        per_connection,
        stats.reserved_chunks(),
        stats.reserved_bytes(),
    )
}

#[test]
fn budget_validation_rejects_every_degenerate_level() {
    assert_eq!(
        ConnectionBudget::new(0, 3, 100, 150).validate(),
        Err(AdmissionError::InvalidBudget {
            kind: ConnectionBudgetKind::Connections,
            minimum: 1,
            requested: 0,
        })
    );
    assert_eq!(
        ConnectionBudget::new(2, 0, 100, 150).validate(),
        Err(AdmissionError::InvalidBudget {
            kind: ConnectionBudgetKind::InflightChunks,
            minimum: 1,
            requested: 0,
        })
    );
    assert_eq!(
        ConnectionBudget::new(2, 3, 0, 150).validate(),
        Err(AdmissionError::InvalidBudget {
            kind: ConnectionBudgetKind::ConnectionAssemblyBytes,
            minimum: 1,
            requested: 0,
        })
    );
    assert_eq!(
        ConnectionBudget::new(2, 3, 100, 0).validate(),
        Err(AdmissionError::InvalidBudget {
            kind: ConnectionBudgetKind::GlobalAssemblyBytes,
            minimum: 1,
            requested: 0,
        })
    );
    assert_eq!(
        ConnectionBudget::new(2, 3, 200, 150).validate(),
        Err(AdmissionError::InvalidBudget {
            kind: ConnectionBudgetKind::GlobalAssemblyBytes,
            minimum: 200,
            requested: 150,
        })
    );
    assert!(budget().validate().is_ok());
    assert!(ConnectionBudget::DEFAULT.validate().is_ok());
    assert_eq!(ConnectionBudget::DEFAULT.max_connections(), 256);
    assert_eq!(
        ConnectionBudget::DEFAULT.limit(ConnectionBudgetKind::GlobalAssemblyBytes),
        32 * 1024 * 1024
    );
}

#[test]
fn the_connection_level_refuses_one_below_the_limit() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    ledger.register(A).unwrap();
    ledger.register(B).unwrap();
    assert_eq!(ledger.len(), 2);
    let before = fingerprint(&ledger, &[A, B, C]);

    assert_eq!(
        ledger.register(C),
        Err(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::Connections,
            limit: 2,
            requested: 3,
        })
    );
    assert_eq!(fingerprint(&ledger, &[A, B, C]), before);
    assert_eq!(
        ledger.stats().rejected(ConnectionBudgetKind::Connections),
        1
    );
    assert_eq!(ledger.stats().opened(), 2);
}

#[test]
fn the_inflight_chunk_level_refuses_one_below_the_limit() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    ledger.register(A).unwrap();
    for _ in 0..3 {
        ledger.reserve_chunk(A, 1).unwrap();
    }
    assert_eq!(ledger.chunks_in_flight(A), Some(3));
    let before = fingerprint(&ledger, &[A]);
    assert_eq!(
        ledger.reserve_chunk(A, 1),
        Err(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::InflightChunks,
            limit: 3,
            requested: 4,
        })
    );
    assert_eq!(fingerprint(&ledger, &[A]), before);
    assert_eq!(
        ledger
            .stats()
            .rejected(ConnectionBudgetKind::InflightChunks),
        1
    );
    assert_eq!(ledger.stats().rejected_chunks(), 1);
    assert_eq!(ledger.stats().peak_connection_bytes(), 3);
}

#[test]
fn the_per_connection_assembly_level_refuses_one_byte_below_the_limit() {
    let mut ledger = AssemblyLedger::new(ConnectionBudget::new(2, 8, 100, 150)).unwrap();
    ledger.register(A).unwrap();
    ledger.reserve_chunk(A, 50).unwrap();
    ledger.reserve_chunk(A, 49).unwrap();
    assert_eq!(ledger.assembly_bytes(A), Some(99));
    assert_eq!(
        ledger.reserve_chunk(A, 2),
        Err(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::ConnectionAssemblyBytes,
            limit: 100,
            requested: 101,
        })
    );
    assert_eq!(ledger.assembly_bytes(A), Some(99));
    // The chunk and global ceilings are still free, so exactly one byte fits.
    ledger.reserve_chunk(A, 1).unwrap();
    assert_eq!(ledger.assembly_bytes(A), Some(100));
    assert_eq!(ledger.chunks_in_flight(A), Some(3));
    assert_eq!(ledger.global_assembly_bytes(), 100);
    assert_eq!(
        ledger
            .stats()
            .rejected(ConnectionBudgetKind::ConnectionAssemblyBytes),
        1
    );
}

#[test]
fn the_global_assembly_level_refuses_one_byte_below_the_limit() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    ledger.register(A).unwrap();
    ledger.register(B).unwrap();
    ledger.reserve_chunk(A, 100).unwrap();
    ledger.reserve_chunk(B, 50).unwrap();
    assert_eq!(ledger.global_assembly_bytes(), 150);
    let before = fingerprint(&ledger, &[A, B]);
    assert_eq!(
        ledger.reserve_chunk(B, 1),
        Err(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::GlobalAssemblyBytes,
            limit: 150,
            requested: 151,
        })
    );
    assert_eq!(fingerprint(&ledger, &[A, B]), before);
    assert_eq!(
        ledger
            .stats()
            .rejected(ConnectionBudgetKind::GlobalAssemblyBytes),
        1
    );
    assert_eq!(ledger.stats().peak_global_bytes(), 150);
}

#[test]
fn releasing_returns_every_level_to_zero() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    ledger.register(A).unwrap();
    ledger.reserve_chunk(A, 100).unwrap();
    assert_eq!(ledger.global_assembly_bytes(), 100);
    assert!(ledger.release_chunk(A, 100));
    assert_eq!(ledger.global_assembly_bytes(), 0);
    assert_eq!(ledger.assembly_bytes(A), Some(0));
    assert_eq!(ledger.chunks_in_flight(A), Some(0));
    // A double release saturates instead of underflowing.
    assert!(ledger.release_chunk(A, 100));
    assert_eq!(ledger.global_assembly_bytes(), 0);
    assert_eq!(ledger.stats().released_chunks(), 2);
}

#[test]
fn unregistering_releases_the_reservation() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    ledger.register(A).unwrap();
    ledger.register(B).unwrap();
    ledger.reserve_chunk(A, 60).unwrap();
    ledger.reserve_chunk(B, 40).unwrap();
    assert_eq!(ledger.global_assembly_bytes(), 100);
    assert!(ledger.unregister(A));
    assert_eq!(ledger.global_assembly_bytes(), 40);
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger.stats().closed(), 1);
    assert!(!ledger.unregister(A));
    // The freed connection slot can be reused.
    ledger.register(C).unwrap();
    assert_eq!(ledger.len(), 2);
}

#[test]
fn unknown_and_duplicate_connections_are_fail_closed() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    assert_eq!(
        ledger.reserve_chunk(A, 10),
        Err(AdmissionError::UnknownConnection(A))
    );
    assert_eq!(ledger.global_assembly_bytes(), 0);
    ledger.register(A).unwrap();
    let before = fingerprint(&ledger, &[A]);
    assert_eq!(
        ledger.register(A),
        Err(AdmissionError::AlreadyRegistered(A))
    );
    assert_eq!(fingerprint(&ledger, &[A]), before);
    assert_eq!(ledger.stats().rejected_total(), 0);
}

#[test]
fn an_oversized_single_chunk_is_refused_before_any_allocation() {
    let mut ledger = AssemblyLedger::new(budget()).unwrap();
    ledger.register(A).unwrap();
    let before = fingerprint(&ledger, &[A]);
    // A declared chunk larger than the whole global budget must not be
    // allocated, not even partially.
    assert_eq!(
        ledger.reserve_chunk(A, 4096),
        Err(AdmissionError::Rejected {
            kind: ConnectionBudgetKind::ConnectionAssemblyBytes,
            limit: 100,
            requested: 4096,
        })
    );
    assert_eq!(fingerprint(&ledger, &[A]), before);
    assert_eq!(ledger.stats().rejected_bytes(), 4096);
}

#[test]
fn two_identical_runs_produce_identical_state() {
    let run = || {
        let mut ledger = AssemblyLedger::new(budget()).unwrap();
        let mut verdicts = Vec::new();
        for id in [A, B, C] {
            verdicts.push(ledger.register(id).is_ok());
        }
        for (id, bytes) in [(A, 50), (A, 50), (A, 1), (B, 50), (B, 1), (C, 10)] {
            verdicts.push(ledger.reserve_chunk(id, bytes).is_ok());
        }
        verdicts.push(ledger.release_chunk(A, 50));
        verdicts.push(ledger.unregister(B));
        (
            verdicts,
            ledger.stats(),
            ledger.global_assembly_bytes(),
            ledger.len(),
        )
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
    assert_eq!(
        first.0,
        vec![true, true, false, true, true, false, true, false, false, true, true]
    );
    assert_eq!(first.1.rejected(ConnectionBudgetKind::Connections), 1);
    assert_eq!(
        first
            .1
            .rejected(ConnectionBudgetKind::ConnectionAssemblyBytes),
        1
    );
    assert_eq!(
        first.1.rejected(ConnectionBudgetKind::GlobalAssemblyBytes),
        1
    );
    assert_eq!(first.1.rejected(ConnectionBudgetKind::InflightChunks), 0);
    // The unknown-connection refusal is not a budget rejection, so it does not
    // appear in the rejection classification.
    assert_eq!(first.1.rejected_total(), 3);
    assert_eq!(first.2, 50);
    assert_eq!(first.3, 1);
}
