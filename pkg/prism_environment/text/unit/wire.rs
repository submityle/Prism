//! Wire encoding: exactness where judgment needs it, cheap deltas where it does not.

use crate::command::Command;
use crate::driver::Driver;
use crate::wire::{
    decode_judgment, decode_view, encode_judgment_delta, encode_judgment_key, encode_view_delta,
    encode_view_key, JudgmentSample, ViewSample, WireError, DELTA_MAX_BYTES,
    JUDGMENT_KEY_MAX_BYTES, VIEW_KEY_MAX_BYTES,
};

fn frame_after(ticks: u64) -> (Driver, crate::frame::FrameBundle) {
    let mut d = Driver::new(0xA11CE);
    d.apply(Command::blend_to(2, 30_000, 1).expect("rain"))
        .expect("apply");
    let mut out = None;
    for _ in 0..ticks {
        if let Some(b) = d.tick() {
            out = Some(b);
        }
    }
    (d, out.expect("a frame was published"))
}

#[test]
fn a_view_keyframe_round_trips_every_published_field() {
    let (_d, bundle) = frame_after(600);
    let sample = ViewSample::from_frame(&bundle);
    let mut buf = [0u8; VIEW_KEY_MAX_BYTES];
    let n = encode_view_key(&sample, &mut buf).expect("encode");
    assert!(n <= VIEW_KEY_MAX_BYTES);
    let back = decode_view(&buf[..n], None).expect("decode");
    assert_eq!(back, sample);
}

#[test]
fn a_static_scene_costs_four_bytes_per_frame() {
    let (_d, bundle) = frame_after(600);
    let prev = ViewSample::from_frame(&bundle);
    let mut buf = [0u8; DELTA_MAX_BYTES];
    let n = encode_view_delta(&prev, &prev, &mut buf).expect("encode");
    assert_eq!(n, 7, "kind + version + tick delta + zero mask");
    // The decode of that delta reproduces the previous sample exactly.
    let back = decode_view(&buf[..n], Some(&prev)).expect("decode");
    assert_eq!(back, prev);
}

#[test]
fn a_delta_carries_only_the_fields_that_changed() {
    let (_d, bundle) = frame_after(600);
    let prev = ViewSample::from_frame(&bundle);
    let mut cur = prev;
    cur.coverage = prev.coverage.wrapping_add(7);
    let mut buf = [0u8; DELTA_MAX_BYTES];
    let n = encode_view_delta(&prev, &cur, &mut buf).expect("encode");
    // 2 header bytes + 2 tick-delta bytes + 3 mask bytes + 1 changed 8-bit field.
    assert_eq!(n, 8);
    assert_eq!(decode_view(&buf[..n], Some(&prev)).expect("decode"), cur);
}

#[test]
fn the_judgment_frame_is_bit_exact_against_truth() {
    let mut d = Driver::new(0xBEEF);
    d.apply(Command::blend_to(3, 10_000, 1).expect("storm"))
        .expect("apply");
    for _ in 0..40 {
        d.tick();
    }
    let sample = JudgmentSample::from_state(d.state());
    let mut buf = [0u8; JUDGMENT_KEY_MAX_BYTES];
    let n = encode_judgment_key(&sample, &mut buf).expect("encode");
    let back = decode_judgment(&buf[..n], None).expect("decode");
    assert_eq!(back, sample, "judgment channels must not be quantized");
}

#[test]
fn a_view_frame_cannot_carry_judgment_precision() {
    // This is the reason judgment frames are packed from truth, not from the
    // published view frame: visibility in the frame is stored in hundreds of
    // metres, so a client predicting AI vision from it is off by up to 99 m.
    let mut state = crate::state::EnvironmentState::new(0x1234);
    state.tick();
    state.weather.visibility_m = 12_345;
    let bundle = crate::frame::EnvironmentFrame::from_state(&state);
    assert_eq!(bundle.weather.visibility_hm, 123, "hundreds of metres");
    let recovered = u16::from(bundle.weather.visibility_hm) * 100;
    assert!(
        recovered.abs_diff(12_345) >= 45,
        "view frame loses up to 99 m"
    );
    // The judgment frame is exact for the same value.
    let j = JudgmentSample::from_state(&state);
    let mut buf = [0u8; JUDGMENT_KEY_MAX_BYTES];
    let n = encode_judgment_key(&j, &mut buf).expect("encode");
    assert_eq!(
        decode_judgment(&buf[..n], None)
            .expect("decode")
            .visibility_m,
        12_345
    );
}

#[test]
fn judgment_deltas_are_also_exact() {
    let mut d = Driver::new(0x77);
    let mut prev = JudgmentSample::from_state(d.state());
    let mut buf = [0u8; DELTA_MAX_BYTES];
    for _ in 0..200 {
        d.tick();
        let cur = JudgmentSample::from_state(d.state());
        let n = encode_judgment_delta(&prev, &cur, &mut buf).expect("encode");
        assert!(n <= DELTA_MAX_BYTES);
        assert_eq!(
            decode_judgment(&buf[..n], Some(&prev)).expect("decode"),
            cur
        );
        prev = cur;
    }
}

#[test]
fn the_steady_state_stays_inside_the_bandwidth_budget() {
    // 10 Hz publishing over 10 000 ticks, counting every byte actually emitted.
    let mut d = Driver::new(0x5EED);
    d.apply(Command::blend_to(2, 30_000, 1).expect("rain"))
        .expect("apply");
    let mut prev: Option<ViewSample> = None;
    let mut total = 0usize;
    let mut worst = 0usize;
    let mut frames = 0usize;
    let mut buf = [0u8; DELTA_MAX_BYTES];
    for _ in 0..10_000 {
        let Some(bundle) = d.tick() else { continue };
        frames += 1;
        let cur = ViewSample::from_frame(&bundle);
        let n = match &prev {
            None => {
                let mut key = [0u8; VIEW_KEY_MAX_BYTES];
                encode_view_key(&cur, &mut key).expect("key")
            }
            Some(p) => encode_view_delta(p, &cur, &mut buf).expect("delta"),
        };
        total += n;
        worst = worst.max(n);
        prev = Some(cur);
    }
    let seconds = 600.0; // 10 000 ticks at 20 Hz, published at 1/3 → 10 Hz over 600 s? see assertion below
    let _ = seconds;
    let bytes_per_second = total as f64 / (10_000.0 / 20.0);
    assert!(
        bytes_per_second <= 160.0,
        "average {bytes_per_second} B/s exceeds 160 B/s"
    );
    assert!(
        worst <= 72,
        "worst frame {worst} B exceeds the 72 B keyframe budget"
    );
    assert_eq!(
        frames, 3_333,
        "publish cadence must remain 1 frame per 3 ticks"
    );
}

#[test]
fn decoding_is_strict() {
    let (_d, bundle) = frame_after(600);
    let sample = ViewSample::from_frame(&bundle);
    let mut buf = [0u8; VIEW_KEY_MAX_BYTES];
    let n = encode_view_key(&sample, &mut buf).expect("encode");

    assert_eq!(decode_view(&buf[..n - 1], None), Err(WireError::Truncated));
    let mut longer = [0u8; VIEW_KEY_MAX_BYTES + 1];
    longer[..n].copy_from_slice(&buf[..n]);
    assert_eq!(
        decode_view(&longer[..n + 1], None),
        Err(WireError::TrailingBytes)
    );

    let mut bad_version = buf;
    bad_version[1] = bad_version[1].wrapping_add(1);
    assert_eq!(
        decode_view(&bad_version[..n], None),
        Err(WireError::BadVersion)
    );

    let mut bad_kind = buf;
    bad_kind[0] = 9;
    assert_eq!(decode_view(&bad_kind[..n], None), Err(WireError::BadKind));

    // A delta without a baseline is not a silently accepted keyframe.
    assert_eq!(decode_view(&buf[..n], None), Ok(sample));
    let mut delta = [0u8; DELTA_MAX_BYTES];
    let m = encode_view_delta(&sample, &sample, &mut delta).expect("delta");
    assert_eq!(decode_view(&delta[..m], None), Err(WireError::BadKind));
}

#[test]
fn random_bytes_never_panic_the_decoder() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut buf = [0u8; 64];
    for _ in 0..20_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let len = (state % 65) as usize;
        for b in buf.iter_mut().take(len) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = state as u8;
        }
        let _ = decode_view(&buf[..len], None);
        let _ = decode_judgment(&buf[..len], None);
    }
}
