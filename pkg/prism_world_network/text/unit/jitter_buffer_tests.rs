//! Tests for the receive-side jitter buffer.
//!
//! The invariants under test are the ones the module documentation promises:
//! out-of-order frames are held until the hole fills, only the contiguous prefix
//! is playable, the playout cursor is monotonic so a released sequence can never
//! be re-inserted, capacity is fail-closed on all three dimensions (and on an
//! empty payload), and the same push sequence produces the same buffer twice.

use super::*;

/// Builds a buffer with the crate defaults starting at sequence zero.
fn buffer() -> JitterBuffer {
    JitterBuffer::new(JitterLimits::DEFAULT, 0).expect("default limits are valid")
}

/// Pushes a one-byte frame, panicking on any refusal.
fn push_one(buffer: &mut JitterBuffer, sequence: u64) -> JitterPushOutcome {
    let payload = [sequence as u8];
    buffer
        .push(sequence, &payload)
        .expect("a single-byte frame inside the window is accepted")
}

/// Drains the playable prefix and returns the sequence numbers played.
fn drain(buffer: &mut JitterBuffer) -> Vec<u64> {
    let mut frames = Vec::new();
    buffer.drain_playable(&mut frames);
    frames.iter().map(JitterFrame::sequence).collect()
}

#[test]
fn contiguous_pushes_are_playable_immediately() {
    let mut buffer = buffer();
    for sequence in 0..4 {
        let outcome = push_one(&mut buffer, sequence);
        assert_eq!(
            outcome,
            JitterPushOutcome::Buffered {
                sequence,
                playable_len: usize::try_from(sequence).expect("small sequence") + 1,
            }
        );
    }
    assert_eq!(buffer.playable_len(), 4);
    assert_eq!(buffer.len(), 4);
    assert_eq!(drain(&mut buffer), Vec::from([0u64, 1, 2, 3]));
    assert!(buffer.is_empty());
    assert_eq!(buffer.next_expected(), 4);
}

#[test]
fn out_of_order_frames_wait_for_the_hole_to_fill() {
    let mut buffer = buffer();
    push_one(&mut buffer, 3);
    push_one(&mut buffer, 2);
    // Sequences 0 and 1 are both missing, so nothing is playable yet.
    assert_eq!(buffer.playable_len(), 0);
    assert_eq!(buffer.playable_upper_bound(), 0);
    assert_eq!(buffer.len(), 2);

    // Filling the head exposes one playable frame, but the hole at 1 still blocks
    // the two deeper frames: the upper bound is a contiguous prefix, not a count.
    push_one(&mut buffer, 0);
    assert_eq!(buffer.playable_len(), 1);
    assert_eq!(buffer.playable_upper_bound(), 1);
    assert_eq!(buffer.len(), 3);

    let outcome = push_one(&mut buffer, 1);
    assert_eq!(
        outcome,
        JitterPushOutcome::Buffered {
            sequence: 1,
            playable_len: 4,
        }
    );
    assert_eq!(buffer.playable_upper_bound(), 4);
    assert_eq!(drain(&mut buffer), Vec::from([0u64, 1, 2, 3]));
}

#[test]
fn drain_plays_the_prefix_and_advances_the_cursor() {
    let mut buffer = buffer();
    for sequence in [0u64, 1, 3] {
        push_one(&mut buffer, sequence);
    }
    assert_eq!(drain(&mut buffer), Vec::from([0u64, 1]));
    assert_eq!(buffer.next_expected(), 2);
    assert!(!buffer.is_empty(), "sequence 3 must stay buffered");
    assert_eq!(buffer.len(), 1);
    assert_eq!(buffer.stats().played(), 2);
}

#[test]
fn late_frame_is_dropped_and_counted_without_moving_the_cursor() {
    let mut buffer = buffer();
    for sequence in 0..4 {
        push_one(&mut buffer, sequence);
    }
    drain(&mut buffer);
    assert_eq!(buffer.next_expected(), 4);
    let signature = buffer.signature();
    let bytes_used = buffer.bytes_used();

    let outcome = push_one(&mut buffer, 2);
    assert_eq!(
        outcome,
        JitterPushOutcome::Late {
            sequence: 2,
            next_expected: 4,
        }
    );
    assert_eq!(buffer.stats().late(), 1);
    assert_eq!(buffer.stats().accepted(), 4);
    assert_eq!(buffer.next_expected(), 4);
    assert_eq!(buffer.bytes_used(), bytes_used);
    assert_eq!(buffer.signature(), signature);
}

#[test]
fn released_index_cannot_be_reinserted() {
    let mut buffer = buffer();
    push_one(&mut buffer, 0);
    drain(&mut buffer);

    for sequence in [0u64, 0, 0] {
        assert!(matches!(
            push_one(&mut buffer, sequence),
            JitterPushOutcome::Late { .. }
        ));
    }
    assert!(!buffer.contains(0));
    assert_eq!(buffer.playable_len(), 0);
    assert_eq!(buffer.stats().late(), 3);
    assert_eq!(buffer.stats().accepted(), 1);

    // Skipping is the other way the cursor moves forward; it closes the sequence
    // just as firmly.
    push_one(&mut buffer, 5);
    assert_eq!(buffer.skip_through(4), 4);
    assert_eq!(buffer.next_expected(), 5);
    assert!(matches!(
        push_one(&mut buffer, 4),
        JitterPushOutcome::Late { .. }
    ));
    assert!(!buffer.contains(4));
}

#[test]
fn duplicate_inside_the_window_is_counted_and_stored_once() {
    let mut buffer = buffer();
    push_one(&mut buffer, 2);
    let signature = buffer.signature();
    let bytes_used = buffer.bytes_used();

    let outcome = push_one(&mut buffer, 2);
    assert_eq!(outcome, JitterPushOutcome::Duplicate { sequence: 2 });
    assert_eq!(buffer.stats().duplicates(), 1);
    assert_eq!(buffer.stats().accepted(), 1);
    assert_eq!(buffer.len(), 1);
    assert_eq!(buffer.bytes_used(), bytes_used);
    assert_eq!(buffer.signature(), signature);
}

#[test]
fn sequence_at_the_span_limit_is_refused_and_one_below_is_accepted() {
    let limits = JitterLimits::new(8, 64, 4);
    let mut buffer = JitterBuffer::new(limits, 0).expect("limits are valid");
    let payload = [1u8];

    // The last acceptable distance is `max_span - 1`.
    buffer
        .push(3, &payload)
        .expect("distance 3 is inside the span");
    let signature = buffer.signature();

    let error = buffer
        .push(4, &payload)
        .expect_err("distance 4 equals the span limit and is refused");
    assert_eq!(
        error,
        JitterError::SequenceOutOfWindow {
            limit: 4,
            distance: 4,
        }
    );
    assert_eq!(error.kind(), Some(JitterBudgetKind::Span));
    assert_eq!(buffer.len(), 1);
    assert_eq!(buffer.signature(), signature);
    assert_eq!(buffer.stats().rejected_span(), 1);
}

#[test]
fn slot_limit_rejects_one_more_frame_and_leaves_state_untouched() {
    let limits = JitterLimits::new(2, 64, 1024);
    let mut buffer = JitterBuffer::new(limits, 0).expect("limits are valid");
    push_one(&mut buffer, 1);
    push_one(&mut buffer, 2);
    let signature = buffer.signature();
    let bytes_used = buffer.bytes_used();

    let error = push_one_error(&mut buffer, 3);
    assert_eq!(
        error,
        JitterError::QueueFull {
            limit: 2,
            requested: 3,
        }
    );
    assert_eq!(error.kind(), Some(JitterBudgetKind::Slots));
    assert_eq!(buffer.len(), 2);
    assert_eq!(buffer.bytes_used(), bytes_used);
    assert_eq!(buffer.signature(), signature);
    assert_eq!(buffer.stats().rejected_full(), 1);
    assert_eq!(buffer.stats().accepted(), 2);
}

/// Pushes a one-byte frame and returns the refusal, panicking on acceptance.
fn push_one_error(buffer: &mut JitterBuffer, sequence: u64) -> JitterError {
    let payload = [sequence as u8];
    buffer
        .push(sequence, &payload)
        .expect_err("the push must be refused")
}

#[test]
fn byte_limit_rejects_one_more_frame() {
    let limits = JitterLimits::new(4, 8, 1024);
    let mut buffer = JitterBuffer::new(limits, 0).expect("limits are valid");
    buffer
        .push(0, &[0u8; 8])
        .expect("exactly the byte limit fits");
    assert_eq!(buffer.bytes_used(), 8);
    let signature = buffer.signature();

    let error = buffer
        .push(1, &[1u8])
        .expect_err("one more byte is refused");
    assert_eq!(
        error,
        JitterError::ByteLimitExceeded {
            limit: 8,
            requested: 9,
        }
    );
    assert_eq!(error.kind(), Some(JitterBudgetKind::Bytes));
    assert_eq!(buffer.bytes_used(), 8);
    assert_eq!(buffer.len(), 1);
    assert_eq!(buffer.signature(), signature);
    assert_eq!(buffer.stats().rejected_bytes(), 1);
}

#[test]
fn byte_accounting_tracks_insertions_and_drains() {
    let mut buffer = buffer();
    buffer.push(0, &[0u8; 5]).expect("fits");
    buffer.push(1, &[0u8; 3]).expect("fits");
    assert_eq!(buffer.bytes_used(), 8);
    buffer.push(4, &[0u8; 2]).expect("fits");
    assert_eq!(buffer.bytes_used(), 10);

    let mut frames = Vec::new();
    buffer.drain_playable(&mut frames);
    assert_eq!(frames.len(), 2);
    assert_eq!(buffer.bytes_used(), 2, "the hole at 2/3 keeps 4 buffered");

    buffer.clear();
    assert_eq!(buffer.bytes_used(), 0);
    assert!(buffer.is_empty());
    assert_eq!(buffer.next_expected(), 2, "clear must not move the cursor");
}

#[test]
fn limits_reject_each_dimension_reduced_to_zero() {
    let cases = [
        (JitterLimits::new(0, 64, 64), "max_slots"),
        (JitterLimits::new(4, 0, 64), "max_bytes"),
        (JitterLimits::new(4, 64, 0), "max_span"),
    ];
    for (limits, field) in cases {
        let error = limits.validate().expect_err("the limits are out of range");
        assert_eq!(error.field(), Some(field));
        assert!(JitterBuffer::new(limits, 0).is_err());
    }
}

#[test]
fn empty_payload_is_refused() {
    let mut buffer = buffer();
    let error = buffer
        .push(0, &[])
        .expect_err("a zero-byte frame would occupy a slot for nothing");
    assert_eq!(error, JitterError::EmptyPayload);
    assert_eq!(error.field(), None);
    assert!(buffer.is_empty());
    assert_eq!(buffer.bytes_used(), 0);
    assert_eq!(buffer.stats().rejected_empty(), 1);
    assert_eq!(buffer.stats().accepted(), 0);
}

#[test]
fn skip_through_advances_the_cursor_and_drops_stale_frames() {
    let mut buffer = buffer();
    push_one(&mut buffer, 3);
    push_one(&mut buffer, 4);
    let bytes_before = buffer.bytes_used();
    assert_eq!(bytes_before, 2);

    // Give up on sequences 0 and 1: the cursor jumps to 2, and nothing buffered
    // was below the new cursor, so the frames survive.
    assert_eq!(buffer.skip_through(1), 2);
    assert_eq!(buffer.next_expected(), 2);
    assert_eq!(buffer.len(), 2);
    assert_eq!(buffer.stats().skipped(), 2);

    // Now give up on sequence 2 as well; the cursor lands on 3 and both frames
    // become playable.
    assert_eq!(buffer.skip_through(2), 1);
    assert_eq!(buffer.next_expected(), 3);
    assert_eq!(buffer.playable_len(), 2);
    assert_eq!(drain(&mut buffer), Vec::from([3u64, 4]));
}

#[test]
fn skip_through_never_moves_the_cursor_backward() {
    let mut buffer = buffer();
    push_one(&mut buffer, 0);
    assert_eq!(buffer.skip_through(5), 6);
    assert_eq!(buffer.next_expected(), 6);
    let bytes_used = buffer.bytes_used();

    // Every one of these is at or behind the cursor, so all are no-ops.
    for through in [0u64, 2, 5] {
        assert_eq!(buffer.skip_through(through), 0);
        assert_eq!(buffer.next_expected(), 6);
    }
    assert_eq!(buffer.bytes_used(), bytes_used);
    assert_eq!(buffer.playable_len(), 0);
}

#[test]
fn playable_upper_bound_is_exclusive() {
    let mut buffer = buffer();
    push_one(&mut buffer, 1);
    push_one(&mut buffer, 2);
    assert_eq!(buffer.playable_upper_bound(), 0, "0 is still missing");

    push_one(&mut buffer, 0);
    assert_eq!(buffer.playable_len(), 3);
    assert_eq!(buffer.playable_upper_bound(), 3);
    assert_eq!(drain(&mut buffer), Vec::from([0u64, 1, 2]));
    assert_eq!(buffer.playable_upper_bound(), 3, "nothing more is playable");
    assert_eq!(buffer.next_expected(), 3);
}

#[test]
fn terminal_cursor_refuses_every_later_sequence() {
    let limits = JitterLimits::new(4, 64, 1024);
    let mut buffer = JitterBuffer::new(limits, u64::MAX).expect("limits are valid");
    assert!(!buffer.is_terminal());
    push_one(&mut buffer, u64::MAX);
    assert_eq!(buffer.playable_len(), 1);

    let mut frames = Vec::new();
    assert_eq!(buffer.drain_playable(&mut frames), 1);
    assert!(buffer.is_terminal());
    assert_eq!(buffer.next_expected(), u64::MAX);

    // The last representable sequence is released; it must not come back.
    assert!(matches!(
        push_one(&mut buffer, u64::MAX),
        JitterPushOutcome::Late { .. }
    ));
    assert!(!buffer.contains(u64::MAX));
    assert_eq!(buffer.playable_len(), 0);
}

#[test]
fn payload_bytes_are_copied_not_borrowed() {
    let mut buffer = buffer();
    let mut source = [7u8; 4];
    buffer.push(0, &source).expect("fits");
    source[0] = 0;
    source[3] = 0;

    let mut frames = Vec::new();
    buffer.drain_playable(&mut frames);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].bytes(), &[7, 7, 7, 7]);
    assert_ne!(
        frames[0].bytes(),
        source.as_slice(),
        "the frame must not alias the mutated source"
    );
    assert_eq!(source[0], 0, "the source really was mutated");
    assert_eq!(frames[0].len(), 4);
    assert!(!frames[0].is_empty());
}

#[test]
fn same_push_sequence_replays_bit_identical() {
    // A deterministic LCG replaces the jitter of a real link; the point is that
    // the buffer is a pure function of the push order it is given.
    fn scripted(len: usize) -> Vec<(u64, u8)> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut script = Vec::new();
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let sequence = (state >> 33) % 24;
            let value = u8::try_from((state >> 17) % 251).expect("fits in a byte");
            script.push((sequence, value));
        }
        script
    }

    let run = |script: &[(u64, u8)]| {
        let mut buffer = buffer();
        let mut outcomes = Vec::new();
        let mut signatures = Vec::new();
        for (index, (sequence, value)) in script.iter().enumerate() {
            let payload = [*value];
            outcomes.push(buffer.push(*sequence, &payload));
            if index % 7 == 6 {
                let mut frames = Vec::new();
                buffer.drain_playable(&mut frames);
                signatures.push(buffer.signature());
            }
            signatures.push(buffer.signature());
        }
        let mut frames = Vec::new();
        buffer.drain_playable(&mut frames);
        (buffer.signature(), signatures, outcomes, buffer.stats())
    };

    let script = scripted(48);
    let first = run(&script);
    let second = run(&script);
    assert_eq!(first, second);

    // Guard the test itself: a script that pushed nothing through the buffer
    // would prove nothing about replay, and one without a late frame would leave
    // the late path unexercised. Both numbers are far from the observed
    // 19 accepted / 3 late.
    let stats = first.3;
    assert!(stats.accepted() >= 10, "script must buffer frames");
    assert!(stats.late() > 0, "script must exercise the late path");
    assert!(stats.duplicates() > 0, "script must exercise duplicates");
}

#[test]
fn signature_is_sensitive_to_payload_content() {
    // Content is part of the buffer state: two buffers holding the same sequence
    // with different bytes must not look identical to a replay comparison.
    let mut first = buffer();
    push_one(&mut first, 0);
    let mut second = buffer();
    second
        .push(0, &[0xFF])
        .expect("a fresh buffer accepts the first frame");
    assert_eq!(first.len(), second.len());
    assert_ne!(first.signature(), second.signature());
}
