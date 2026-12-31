//! The harness's own tests.
//!
//! Two kinds of test live here, and they are deliberately different in
//! strength:
//!
//! * a **smoke** run of every measurement with tiny sample counts, which only
//!   proves the harness wires the engine up correctly;
//! * **strict** assertions on the two results that are machine independent:
//!   the determinism hash and the blend-weight invariant.
//!
//! No test asserts a timing threshold. A shared runner cannot promise 120 µs,
//! and a test that pretends otherwise would either be flaky or be disabled the
//! first time it was inconvenient.

use prism_anim_acceptance::metrics::{self, BLEND_TOLERANCE, CROWD_SIZE, MATCH_K};
use prism_anim_acceptance::{render, run, Options};

#[test]
fn smoke_report_completes() {
    let options = Options::smoke();
    let rows = run(&options).expect("the smoke report must produce a table");
    assert_eq!(rows.len(), 9, "every measurement contributes a row");

    for row in &rows {
        assert!(!row.metric.is_empty(), "a row lost its metric name");
        assert!(!row.value.is_empty(), "{} has no value", row.metric);
        assert!(!row.budget.is_empty(), "{} has no budget", row.metric);
    }

    let table = render(&rows);
    for name in [
        "evaluate_hero",
        "evaluate_48_npc",
        "compress_decode",
        "compress_encode",
        "mm_query",
        "ik_two_bone",
        "ik_foot",
        "determinism_300",
        "fx_blend_sum",
    ] {
        assert!(table.contains(name), "the table is missing {name}");
    }
    assert!(table.contains("PASS") || table.contains("FAIL"));
}

#[test]
fn hero_frame_is_measured() {
    let options = Options::smoke();
    let hero = metrics::evaluate_hero(&options).expect("the hero frame must evaluate");
    assert_eq!(hero.frames, options.hero_samples);
    assert_eq!(hero.characters, 1);
    assert!(hero.summary.median.is_finite() && hero.summary.median > 0.0);
    assert!(hero.summary.p99 >= hero.summary.median);
}

#[test]
fn crowd_frame_runs_every_member() {
    let options = Options::smoke();
    let crowd = metrics::evaluate_crowd(&options).expect("the crowd frame must evaluate");
    assert_eq!(crowd.frames, options.crowd_samples);
    assert_eq!(crowd.characters, CROWD_SIZE);
    assert!(crowd.summary.median.is_finite() && crowd.summary.median > 0.0);
}

#[test]
fn compression_round_trips() {
    let options = Options::smoke();
    let compression = metrics::compress_decode(&options).expect("the clip must round trip");
    assert!(compression.encoded_bytes > 0, "the encoder wrote nothing");
    assert!(compression.source_bytes > compression.encoded_bytes);
    assert!(compression.keys > 0);
    assert!(compression.decode.median > 0.0);
    assert!(compression.decode_clip_seconds_per_second() > 0.0);
}

#[test]
fn match_query_returns_k_matches() {
    let options = Options::smoke();
    let matches = metrics::match_query(&options).expect("the query must run");
    assert_eq!(matches.dimension, 48);
    assert_eq!(matches.k, MATCH_K);
    assert_eq!(
        matches.results, MATCH_K,
        "a 20 000-frame database has k matches"
    );
    assert!(matches.summary.median > 0.0);
}

#[test]
fn ik_probe_does_real_work() {
    let options = Options::smoke();
    let ik = metrics::ik_solve(&options).expect("both IK kernels must run");
    assert!(ik.two_bone.is_finite() && ik.two_bone > 0.0);
    assert!(ik.foot.is_finite() && ik.foot > 0.0);
    assert!(
        ik.foot_applied,
        "the foot probe is posed below the ground, so it must be corrected"
    );
    assert!(
        ik.foot_correction > 0.0,
        "the probe must request a lift, got {}",
        ik.foot_correction
    );
}

/// REL-04/REL-05: the same timeline through two fresh evaluators must produce
/// bit-identical poses for 300 frames. This is a hard gate, not a budget.
#[test]
fn determinism_is_bit_identical_over_300_frames() {
    let options = Options {
        replay_frames: 300,
        ..Options::smoke()
    };
    let replayed = metrics::replay(&options).expect("the replay must evaluate");
    assert_eq!(replayed.frames, 300);
    assert_eq!(
        replayed.first, replayed.second,
        "the two replays diverged: {:#018x} vs {:#018x}",
        replayed.first, replayed.second
    );
    assert!(replayed.equal);
}

/// FX-04: an eight-way blend's weights sum to one, the kernel consumes one
/// total weight, and a 1D blend-space pick interpolates its two neighbours.
#[test]
fn blend_weights_sum_to_one() {
    let options = Options {
        blend_trials: 5_000,
        ..Options::smoke()
    };
    let blend = metrics::blend_invariant(&options).expect("the blend invariant must run");
    assert!(
        blend.max_sum_deviation <= BLEND_TOLERANCE,
        "weights drift by {:e}, over the {:e} budget",
        blend.max_sum_deviation,
        BLEND_TOLERANCE
    );
    assert!(
        blend.max_kernel_deviation <= BLEND_TOLERANCE,
        "the blend kernel drifts by {:e}",
        blend.max_kernel_deviation
    );
    assert!(
        blend.max_interpolation_deviation <= BLEND_TOLERANCE,
        "the two-pose blend drifts by {:e} from a plain lerp",
        blend.max_interpolation_deviation
    );
    assert!(
        blend.min_weight >= 0.0,
        "a blend produced a negative weight: {}",
        blend.min_weight
    );
    assert!(blend.is_ok());
}

/// The smoke options must stay cheap: the harness's own test suite cannot take
/// longer than the thing it measures.
#[test]
fn smoke_options_are_small() {
    let smoke = Options::smoke();
    let full = Options::full();
    assert!(smoke.hero_samples < full.hero_samples);
    assert!(smoke.clip_seconds < full.clip_seconds);
    assert!(smoke.match_queries < full.match_queries);
    assert!(smoke.blend_trials < full.blend_trials);
}
