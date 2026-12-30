//! Unit tests for the `audio` module (migrated from `src/audio.rs`).
//!
//! `CODE_RULES` §8.3 keeps test bodies out of `src/`: the block below used to be
//! an inline `#[cfg(test)] mod tests` at the tail of `src/audio.rs`. Test
//! bodies, assertions and test names are unchanged; only the module path moved,
//! so the old `super::`-relative imports are now explicit `crate::…` paths.
use crate::audio::*;

#[test]
fn descriptor_keeps_explicit_route_data() {
    let source = AudioSourceNode::new(7, 11)
        .with_playing(false)
        .with_looping(true)
        .with_gain(0.25);
    assert_eq!(source.bank_id, 7);
    assert_eq!(source.entry_id, 11);
    assert!(!source.playing);
    assert!(source.looping);
    assert_eq!(source.gain(), 0.25);
}

#[test]
fn gain_sanitizes_negative_and_non_finite_authored_values() {
    assert_eq!(AudioSourceNode::new(1, 2).with_gain(-1.0).gain(), 0.0);
    assert_eq!(AudioSourceNode::new(1, 2).with_gain(f32::NAN).gain(), 0.0);
    assert_eq!(
        AudioSourceNode::new(1, 2).with_gain(f32::INFINITY).gain(),
        0.0
    );
    assert_eq!(
        AudioSourceNode::new(1, 2)
            .with_gain(f32::NEG_INFINITY)
            .gain(),
        0.0
    );
}
