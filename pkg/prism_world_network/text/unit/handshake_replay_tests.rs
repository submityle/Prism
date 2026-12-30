//! Anti-replay evidence for the PSK handshake: freshness window, nonce memory,
//! and the one-hour capture-replay sweep.

use super::*;

fn nonce(seed: u64) -> [u8; NONCE_BYTES] {
    let mut value = [0u8; NONCE_BYTES];
    for (index, slot) in value.iter_mut().enumerate() {
        *slot = (seed as u32).to_le_bytes()[index % 4] ^ (index as u8).wrapping_mul(31);
    }
    value
}

fn hello(psk: [u8; 32], session_id: u128, epoch: u64, nonce: [u8; NONCE_BYTES]) -> ClientHello {
    ClientHandshake::start_with_nonce(psk, session_id, epoch, nonce)
        .hello()
        .clone()
}

const PSK: [u8; 32] = [0x5a; 32];

#[test]
fn freshness_window_is_inclusive_on_both_edges() {
    let now = 10_000u64;
    assert_eq!(freshness(now, now), Ok(()));
    assert_eq!(
        freshness(now, now - HANDSHAKE_FRESHNESS_PAST_EPOCHS),
        Ok(()),
        "the oldest accepted epoch is exactly PAST behind now"
    );
    assert_eq!(
        freshness(now, now - HANDSHAKE_FRESHNESS_PAST_EPOCHS - 1),
        Err(HandshakeError::ReplayTooOld {
            observed: now - HANDSHAKE_FRESHNESS_PAST_EPOCHS - 1,
            current: now,
        })
    );
    assert_eq!(
        freshness(now, now + HANDSHAKE_FRESHNESS_FUTURE_EPOCHS),
        Ok(()),
        "the newest accepted epoch is exactly FUTURE ahead of now"
    );
    assert_eq!(
        freshness(now, now + HANDSHAKE_FRESHNESS_FUTURE_EPOCHS + 1),
        Err(HandshakeError::ReplayTooNew {
            observed: now + HANDSHAKE_FRESHNESS_FUTURE_EPOCHS + 1,
            current: now,
        })
    );
    // Extreme inputs must not overflow the saturating arithmetic.
    assert!(freshness(u64::MAX, u64::MAX).is_ok());
    assert!(matches!(
        freshness(u64::MAX, 0),
        Err(HandshakeError::ReplayTooOld { .. })
    ));
    assert!(matches!(
        freshness(0, u64::MAX),
        Err(HandshakeError::ReplayTooNew { .. })
    ));
}

#[test]
fn window_constants_keep_freshness_inside_the_nonce_memory() {
    // The module carries the structural half of this guarantee as a
    // `const` assertion (`PAST + FUTURE <= NONCE_WINDOW`); here the numbers are
    // pinned so a silent retune of the window cannot pass review unnoticed.
    assert_eq!(HANDSHAKE_EPOCH_TICKS_PER_SECOND, 1);
    assert_eq!(HANDSHAKE_FRESHNESS_PAST_EPOCHS, 300);
    assert_eq!(HANDSHAKE_FRESHNESS_FUTURE_EPOCHS, 300);
    // One hour of captures, expressed in epochs, is the replay window.
    assert_eq!(HANDSHAKE_NONCE_WINDOW_EPOCHS, 3_600);
    assert_eq!(
        HANDSHAKE_NONCE_WINDOW_EPOCHS / HANDSHAKE_EPOCH_TICKS_PER_SECOND,
        3_600
    );
}

#[test]
fn every_capture_from_the_last_hour_is_rejected_on_replay() {
    let now = 100_000u64;
    let mut acceptor = HandshakeAcceptor::with_epoch(PSK, now);
    let mut fresh_accepted = 0u64;
    let mut stale_rejected = 0u64;
    let mut replay_rejected = 0u64;

    for offset in 0..=HANDSHAKE_NONCE_WINDOW_EPOCHS {
        let capture = hello(PSK, 7, now - offset, nonce(offset));
        let first = acceptor.accept(&capture);
        let pointer_before = acceptor.remembered_nonces();
        if offset <= HANDSHAKE_FRESHNESS_PAST_EPOCHS {
            assert!(
                first.is_ok(),
                "a genuine hello {offset} epochs old must be accepted, got {:?}",
                first.err()
            );
            fresh_accepted += 1;
            let replayed = acceptor.accept(&capture);
            assert!(
                matches!(replayed, Err(HandshakeError::ReplayDetected { .. })),
                "replaying the capture from offset {offset} must be rejected, got {:?}",
                replayed.err()
            );
            assert_eq!(
                acceptor.remembered_nonces(),
                pointer_before,
                "a rejected replay must not grow the cache"
            );
            replay_rejected += 1;
        } else {
            assert!(
                matches!(first, Err(HandshakeError::ReplayTooOld { .. })),
                "a capture {offset} epochs old must be rejected as stale, got {:?}",
                first.err()
            );
            assert_eq!(acceptor.remembered_nonces(), pointer_before);
            stale_rejected += 1;
        }
    }

    assert_eq!(fresh_accepted, HANDSHAKE_FRESHNESS_PAST_EPOCHS + 1);
    assert_eq!(
        stale_rejected,
        HANDSHAKE_NONCE_WINDOW_EPOCHS - HANDSHAKE_FRESHNESS_PAST_EPOCHS
    );
    assert_eq!(replay_rejected, fresh_accepted);

    let stats = acceptor.replay_stats();
    assert_eq!(stats.accepted(), fresh_accepted);
    assert_eq!(stats.rejected_too_old(), stale_rejected);
    assert_eq!(stats.rejected_replay(), replay_rejected);
    assert_eq!(stats.rejected_too_new(), 0);
    assert_eq!(stats.rejected_cache_full(), 0);
    assert_eq!(
        stats.presented(),
        HANDSHAKE_NONCE_WINDOW_EPOCHS + 1 + replay_rejected
    );
    assert_eq!(stats.rejected(), stale_rejected + replay_rejected);
    assert_eq!(acceptor.remembered_nonces(), fresh_accepted as usize);
}

#[test]
fn reordered_and_drifting_hellos_inside_the_window_are_not_falsely_rejected() {
    let now = 50_000u64;
    let mut acceptor = HandshakeAcceptor::with_epoch(PSK, now);
    // Arrival order is deliberately not epoch order: +120, -250, +40, -100, 0,
    // +299, -300. All of them are inside the window, so every distinct nonce
    // must be accepted even though the epochs jump around.
    let offsets = [120i64, -250, 40, -100, 0, 299, -300];
    for (index, offset) in offsets.iter().enumerate() {
        let epoch = now.saturating_add_signed(*offset);
        let capture = hello(PSK, 9, epoch, nonce(1_000 + index as u64));
        assert!(
            acceptor.accept(&capture).is_ok(),
            "offset {offset} inside the window must not be falsely rejected"
        );
    }
    let stats = acceptor.replay_stats();
    assert_eq!(stats.accepted(), offsets.len() as u64);
    assert_eq!(stats.rejected(), 0);
    assert_eq!(acceptor.remembered_nonces(), offsets.len());
}

#[test]
fn a_duplicate_nonce_is_rejected_even_at_a_different_epoch() {
    let now = 20_000u64;
    let mut acceptor = HandshakeAcceptor::with_epoch(PSK, now);
    let reused = nonce(77);
    assert!(acceptor.accept(&hello(PSK, 3, now - 10, reused)).is_ok());
    // Same nonce, replayed with a rewound but still fresh epoch: the cache is
    // keyed on the nonce, not on the epoch, so this is still a replay.
    let attack = acceptor.accept(&hello(PSK, 3, now - 20, reused));
    assert_eq!(
        attack.err(),
        Some(HandshakeError::ReplayDetected {
            first_seen: now - 10
        })
    );
    assert_eq!(acceptor.replay_stats().rejected_replay(), 1);
    assert_eq!(acceptor.replay_stats().accepted(), 1);
}

#[test]
fn unauthenticated_hellos_cannot_poison_the_nonce_cache() {
    let now = 30_000u64;
    let mut attacker = HandshakeAcceptor::with_epoch([0x11; 32], now);
    let victim_nonce = nonce(5);
    let forged = hello(PSK, 4, now, victim_nonce);
    for _ in 0..3 {
        assert_eq!(
            attacker.accept(&forged).err(),
            Some(HandshakeError::AuthenticationFailed)
        );
    }
    assert_eq!(attacker.remembered_nonces(), 0);
    assert_eq!(attacker.replay_stats().presented(), 0);

    // The genuine client with that nonce is unaffected.
    let mut server = HandshakeAcceptor::with_epoch(PSK, now);
    assert!(server.accept(&forged).is_ok());
    assert_eq!(server.replay_stats().accepted(), 1);
}

#[test]
fn nonce_memory_expires_but_the_stale_hello_stays_rejected() {
    let mut guard = HandshakeReplayGuard::new(0);
    let old_nonce = nonce(9);
    assert_eq!(guard.admit(0, &old_nonce), Ok(()));
    assert_eq!(guard.remembered(), 1);
    assert_eq!(
        guard.admit(0, &old_nonce),
        Err(HandshakeError::ReplayDetected { first_seen: 0 })
    );

    // The oldest epoch that can still pass the freshness check is
    // `current - HANDSHAKE_FRESHNESS_PAST_EPOCHS`; while that epoch is still in
    // range the nonce must still be remembered, so a replay is caught as a
    // duplicate and not mistaken for a stale hello.
    guard
        .advance_epoch(HANDSHAKE_FRESHNESS_PAST_EPOCHS)
        .unwrap();
    assert_eq!(guard.remembered(), 1);
    assert_eq!(
        guard.admit(0, &old_nonce),
        Err(HandshakeError::ReplayDetected { first_seen: 0 })
    );
    // One epoch later that hello can no longer be fresh, so the cache drops it
    // and the same hello is now rejected as stale instead of as a duplicate: the
    // guarantee has no hole at the seam.
    guard
        .advance_epoch(HANDSHAKE_FRESHNESS_PAST_EPOCHS + 1)
        .unwrap();
    assert_eq!(guard.remembered(), 0);
    assert_eq!(guard.stats().pruned_nonces(), 1);
    assert_eq!(
        guard.admit(0, &old_nonce),
        Err(HandshakeError::ReplayTooOld {
            observed: 0,
            current: HANDSHAKE_FRESHNESS_PAST_EPOCHS + 1,
        })
    );
}

#[test]
fn advancing_backwards_is_rejected_without_changing_state() {
    let mut guard = HandshakeReplayGuard::new(500);
    assert!(guard.admit(500, &nonce(1)).is_ok());
    let stats = guard.stats();
    assert_eq!(guard.advance_epoch(499), Err(HandshakeError::InvalidState));
    assert_eq!(guard.epoch(), 500);
    assert_eq!(guard.stats(), stats);
    assert_eq!(guard.remembered(), 1);
    // Re-advancing to the same epoch is allowed and idempotent.
    assert_eq!(guard.advance_epoch(500), Ok(()));
    assert_eq!(guard.stats(), stats);
}

#[test]
fn hello_version_gate_rejects_the_pre_epoch_wire_format() {
    let capture = hello(PSK, 12, 0, nonce(3));
    let mut legacy = *capture.as_bytes();
    legacy[4] = 1;
    assert_eq!(
        ClientHello::decode(&legacy),
        Err(HandshakeError::UnsupportedVersion(1))
    );
    // Framing errors stay distinct from version errors.
    assert_eq!(
        ClientHello::decode(&legacy[..CLIENT_HELLO_BYTES - 1]),
        Err(HandshakeError::InvalidMessage)
    );
    let mut wrong_magic = legacy;
    wrong_magic[0] = b'X';
    assert_eq!(
        ClientHello::decode(&wrong_magic),
        Err(HandshakeError::InvalidMessage)
    );
    // The epoch survives a serialize/parse round trip.
    let parsed = ClientHello::decode(capture.as_bytes()).unwrap();
    assert_eq!(parsed.epoch(), 0);
    assert_eq!(parsed, capture);
}

#[test]
fn accept_records_epochs_and_nonces_deterministically() {
    let script = [
        (900u64, 1u64),
        (899, 2),
        (950, 3),
        (899, 2),
        (1_400, 4),
        (599, 5),
    ];
    let run = |psk: [u8; 32]| {
        let mut acceptor = HandshakeAcceptor::with_epoch(psk, 900);
        let mut verdicts = Vec::new();
        for (epoch, seed) in script {
            verdicts.push(
                acceptor
                    .accept(&hello(psk, 21, epoch, nonce(seed)))
                    .map(|_| ()),
            );
        }
        (
            verdicts,
            acceptor.replay_stats(),
            acceptor.remembered_nonces(),
        )
    };
    let first = run(PSK);
    let second = run(PSK);
    assert_eq!(first, second, "two identical runs must be bit-identical");
    assert_eq!(first.0[0], Ok(()));
    assert_eq!(first.0[1], Ok(()));
    assert_eq!(first.0[2], Ok(()));
    assert_eq!(
        first.0[3],
        Err(HandshakeError::ReplayDetected { first_seen: 899 })
    );
    assert_eq!(
        first.0[4],
        Err(HandshakeError::ReplayTooNew {
            observed: 1_400,
            current: 900,
        })
    );
    assert_eq!(
        first.0[5],
        Err(HandshakeError::ReplayTooOld {
            observed: 599,
            current: 900,
        })
    );
    assert_eq!(first.1.accepted(), 3);
    assert_eq!(first.1.rejected_replay(), 1);
    assert_eq!(first.1.rejected_too_new(), 1);
    assert_eq!(first.1.rejected_too_old(), 1);
    assert_eq!(first.2, 3);
}
