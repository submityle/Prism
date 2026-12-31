//! Tests for the deterministic congestion controller.
//!
//! The invariants under test are the ones the module documentation promises: the
//! additive-increase law in both phases, the multiplicative decrease on loss, the
//! multiplicative decrease plus floor collapse on timeout, recovery after a loss,
//! the integer RFC 6298 smoother evaluated step by step, bit-identical replay of a
//! whole observation sequence, fail-closed rejection that leaves the state
//! byte-identical, and a narrowing adapter that can only ever take budget away.

use super::*;

/// Builds a controller from the crate defaults, which every test that does not
/// care about tuning uses.
fn controller() -> CongestionController {
    CongestionController::new(CongestionConfig::DEFAULT).expect("default config is valid")
}

/// Feeds one observation that only carries an RTT sample.
///
/// The sample array is a local so the observation can borrow it: the controller
/// copies what it needs, which is exactly the property a borrowed batch relies on.
fn observe_rtt(
    controller: &mut CongestionController,
    sample_nanos: u64,
) -> Result<CongestionReport, CongestionError> {
    let samples = [sample_nanos];
    controller.observe(&CongestionObservation::new(0, 0).with_rtt_samples(&samples))
}

/// Returns the packet count that acknowledges a full window at `window_bytes`.
fn full_window_acks(window_bytes: usize) -> u32 {
    u32::try_from(window_bytes.div_ceil(1024)).expect("window is a small packet count")
}

/// Drives `rounds` lossless rounds that each acknowledge the full current window.
///
/// Full-window acknowledgement is what makes slow start *double*: the additive
/// rule credits `mss` per delivered packet, so the growth equals the window only
/// when every byte of the window is acknowledged.
fn grow(controller: &mut CongestionController, rounds: usize) {
    for _ in 0..rounds {
        let sent = full_window_acks(controller.window_bytes());
        controller
            .observe(&CongestionObservation::lossless(sent))
            .expect("lossless observation is valid");
    }
}

#[test]
fn slow_start_adds_one_segment_per_delivered_packet() {
    let mut controller = controller();
    assert_eq!(controller.window_bytes(), 4096);
    assert!(controller.phase().is_slow_start());

    // Four delivered packets at 1 KiB each add four segments to the window.
    let report = controller
        .observe(&CongestionObservation::lossless(4))
        .expect("lossless observation is valid");
    assert_eq!(report.window_bytes(), 4096 + 4 * 1024);
    assert_eq!(report.round(), 1);
    assert!(report.phase().is_slow_start());

    // One delivered packet adds exactly one segment.
    let report = controller
        .observe(&CongestionObservation::lossless(1))
        .expect("lossless observation is valid");
    assert_eq!(report.window_bytes(), 8192 + 1024);
}

#[test]
fn slow_start_doubles_the_window_each_round_when_fully_acked() {
    let mut controller = controller();
    let mut expected = 4096usize;
    for _ in 0..3 {
        let sent = full_window_acks(expected);
        let report = controller
            .observe(&CongestionObservation::lossless(sent))
            .expect("lossless observation is valid");
        expected *= 2;
        assert_eq!(report.window_bytes(), expected);
    }
    // 4096 -> 8192 -> 16384 -> 32768; the next doubling would hit the ceiling.
    assert_eq!(controller.window_bytes(), 32768);
}

#[test]
fn slow_start_switches_to_congestion_avoidance_at_the_threshold() {
    // The threshold starts at the ceiling, so a window that reaches the ceiling
    // lands exactly on it and the derived phase flips.
    let config = CongestionConfig::new(1024, 700, 4096, 8192);
    let mut controller = CongestionController::new(config).expect("config is valid");
    assert_eq!(controller.ssthresh_bytes(), 8192);
    assert_eq!(controller.phase(), CongestionPhase::SlowStart);

    let report = controller
        .observe(&CongestionObservation::lossless(4))
        .expect("lossless observation is valid");
    assert_eq!(report.window_bytes(), 8192);
    assert_eq!(report.ssthresh_bytes(), 8192);
    assert_eq!(report.phase(), CongestionPhase::CongestionAvoidance);
    assert_eq!(report.phase().as_str(), "congestion_avoidance");
}

#[test]
fn congestion_avoidance_adds_one_segment_per_round() {
    // Force the threshold down with one loss so the next rounds are additive.
    let mut controller = controller();
    controller
        .observe(&CongestionObservation::new(4, 1))
        .expect("one loss is a valid observation");
    let reduced = controller.window_bytes();
    assert_eq!(reduced, 4096 * 700 / 1000);
    assert_eq!(controller.phase(), CongestionPhase::CongestionAvoidance);

    // Acknowledging a full window is `mss * credited / window` with
    // `credited == window`, so the increment is exactly one segment.
    let mut previous = reduced;
    for _ in 0..3 {
        let sent = full_window_acks(previous);
        let report = controller
            .observe(&CongestionObservation::lossless(sent))
            .expect("lossless observation is valid");
        assert_eq!(report.window_bytes(), previous + 1024);
        previous = report.window_bytes();
    }
}

#[test]
fn loss_multiplies_the_window_down_by_beta() {
    let mut controller = controller();
    grow(&mut controller, 2);
    assert_eq!(controller.window_bytes(), 16384);

    let report = controller
        .observe(&CongestionObservation::new(16, 1))
        .expect("one loss is a valid observation");
    assert_eq!(report.window_bytes(), 11468);
    assert_eq!(report.ssthresh_bytes(), 11468);
    assert_eq!(report.loss_events(), 1);
    assert_eq!(report.phase(), CongestionPhase::CongestionAvoidance);
    assert_eq!(report.allowance_bytes(), 11468);
}

#[test]
fn one_observation_cuts_the_window_once_regardless_of_how_many_packets_are_lost() {
    let mut single = controller();
    grow(&mut single, 2);
    single
        .observe(&CongestionObservation::new(16, 1))
        .expect("one loss is a valid observation");

    let mut burst = controller();
    grow(&mut burst, 2);
    burst
        .observe(&CongestionObservation::new(16, 15))
        .expect("fifteen losses are a valid observation");

    // A burst must not compound the factor: the window after 15 losses equals the
    // window after one, because the reduction is per round, not per packet.
    assert_eq!(single.window_bytes(), burst.window_bytes());
    assert_eq!(single.signature(), burst.signature());
}

#[test]
fn timeout_collapses_the_window_to_the_floor_and_doubles_the_rto() {
    let mut controller = controller();
    grow(&mut controller, 2);
    let before = controller.window_bytes();
    let rto_before = controller.rto_nanos();
    let floor = controller.config().window_floor();
    assert_eq!(floor, 1024);

    let report = controller
        .observe(&CongestionObservation::timeout())
        .expect("a timeout observation is valid");
    assert_eq!(report.window_bytes(), floor);
    assert_eq!(report.ssthresh_bytes(), before * 700 / 1000);
    assert_eq!(report.timeouts(), 1);
    assert_eq!(report.loss_events(), 1);
    assert_eq!(report.rto_nanos(), rto_before * 2);
    assert!(report.phase().is_slow_start());

    // A second timeout doubles the backed-off timeout again.
    let report = controller
        .observe(&CongestionObservation::timeout())
        .expect("a timeout observation is valid");
    assert_eq!(report.rto_nanos(), rto_before * 4);
    assert_eq!(report.timeouts(), 2);
}

#[test]
fn window_regrows_after_a_loss_and_returns_above_the_pre_loss_level() {
    let mut controller = controller();
    grow(&mut controller, 2);
    let pre_loss = controller.window_bytes();
    controller
        .observe(&CongestionObservation::new(16, 1))
        .expect("one loss is a valid observation");
    let post_loss = controller.window_bytes();
    assert!(post_loss < pre_loss);

    let mut previous = post_loss;
    for _ in 0..8 {
        let sent = full_window_acks(previous);
        let report = controller
            .observe(&CongestionObservation::lossless(sent))
            .expect("lossless observation is valid");
        assert!(
            report.window_bytes() > previous,
            "window must grow after recovery: {} -> {}",
            previous,
            report.window_bytes()
        );
        previous = report.window_bytes();
    }
    assert!(
        controller.window_bytes() > pre_loss,
        "recovered window {} must exceed the pre-loss window {}",
        controller.window_bytes(),
        pre_loss
    );
}

#[test]
fn rtt_samples_follow_the_integer_rfc6298_sequence() {
    let mut controller = controller();

    observe_rtt(&mut controller, 100_000_000).expect("valid");
    assert_eq!(controller.srtt_nanos(), Some(100_000_000));
    assert_eq!(controller.rttvar_nanos(), 50_000_000);
    assert_eq!(controller.rto_nanos(), 300_000_000);

    observe_rtt(&mut controller, 120_000_000).expect("valid");
    assert_eq!(controller.srtt_nanos(), Some(102_500_000));
    assert_eq!(controller.rttvar_nanos(), 42_500_000);
    assert_eq!(controller.rto_nanos(), 272_500_000);

    // RTTVAR uses the previous SRTT: (3 * 42.5ms + 12.5ms) / 4 = 35ms.
    observe_rtt(&mut controller, 90_000_000).expect("valid");
    assert_eq!(controller.srtt_nanos(), Some(100_937_500));
    assert_eq!(controller.rttvar_nanos(), 35_000_000);
    assert_eq!(controller.rto_nanos(), 240_937_500);
    assert_eq!(controller.samples_seen(), 3);
    assert_eq!(
        controller.retained_samples(),
        &[100_000_000, 120_000_000, 90_000_000]
    );
}

#[test]
fn rto_is_clamped_to_the_configured_bounds() {
    let mut floor_clamped = controller();
    observe_rtt(&mut floor_clamped, 1).expect("valid");
    assert_eq!(floor_clamped.rto_nanos(), DEFAULT_MIN_RTO_NANOS);

    let mut ceiling_clamped = controller();
    observe_rtt(&mut ceiling_clamped, DEFAULT_MAX_RTO_NANOS).expect("valid");
    assert_eq!(ceiling_clamped.rto_nanos(), DEFAULT_MAX_RTO_NANOS);
}

#[test]
fn same_observation_sequence_replays_bit_identical() {
    // A fixed script touching every transition: slow start, congestion avoidance,
    // single loss, loss with samples, timeout, recovery, RTT-only rounds. A
    // `None` sample with nothing sent and nothing lost means a timeout.
    let script: [(u32, u32, Option<u64>); 16] = [
        (4, 0, None),
        (8, 0, Some(40_000_000)),
        (16, 0, Some(45_000_000)),
        (16, 1, None),
        (14, 0, None),
        (15, 0, Some(60_000_000)),
        (0, 0, None),
        (15, 2, Some(70_000_000)),
        (0, 0, None),
        (15, 0, None),
        (15, 0, Some(55_000_000)),
        (0, 0, None),
        (15, 15, None),
        (1, 0, None),
        (0, 0, None),
        (4, 0, Some(50_000_000)),
    ];

    let run = |script: &[(u32, u32, Option<u64>)]| {
        let mut controller = controller();
        let mut reports = Vec::new();
        for (sent, lost, sample) in script {
            // The sample array lives for the whole iteration so the observation can
            // borrow it; the controller copies what it needs.
            let samples = [sample.unwrap_or(0)];
            let observation = if sample.is_some() {
                CongestionObservation::new(*sent, *lost).with_rtt_samples(&samples)
            } else if *sent == 0 && *lost == 0 {
                CongestionObservation::timeout()
            } else {
                CongestionObservation::new(*sent, *lost)
            };
            reports.push(
                controller
                    .observe(&observation)
                    .expect("script observations are valid"),
            );
        }
        (reports, controller.snapshot(), controller.signature())
    };

    let (first_reports, first_state, first_signature) = run(&script);
    let (second_reports, second_state, second_signature) = run(&script);
    assert_eq!(first_reports, second_reports);
    assert_eq!(first_state, second_state);
    assert_eq!(first_signature, second_signature);

    // The signature is sensitive to the trajectory, not just the final window. The
    // perturbation has to survive the script: the two timeouts inside it reset the
    // window to the floor, so a window-only perturbation converges back to the same
    // state. RTT smoothing never resets, so one different sample keeps every later
    // round distinct.
    let mut perturbed = script;
    perturbed[1].2 = Some(41_000_000);
    let (perturbed_reports, _, perturbed_signature) = run(&perturbed);
    assert_ne!(perturbed_reports, first_reports);
    assert_ne!(perturbed_signature, first_signature);
    // The window law does not read RTT, so only the smoothed path may differ: the
    // same windows with different smoothed RTT prove the sample really landed.
    for (perturbed_report, first_report) in perturbed_reports.iter().zip(first_reports.iter()) {
        assert_eq!(perturbed_report.window_bytes(), first_report.window_bytes());
    }
    assert_ne!(
        perturbed_reports[script.len() - 1].srtt_nanos(),
        first_reports[script.len() - 1].srtt_nanos()
    );
}

#[test]
fn a_rejected_observation_leaves_the_controller_byte_identical() {
    let mut controller = controller();
    grow(&mut controller, 2);
    let before = controller.snapshot();
    let signature = controller.signature();

    let too_many_packets = controller.config().max_packets_per_observation() + 1;
    let two_samples = [1_000_000u64, 2_000_000];
    let zero_sample = [0u64];
    let huge_sample = [DEFAULT_MAX_RTO_NANOS + 1];
    let cases = [
        CongestionObservation::new(4, 5),
        CongestionObservation::lossless(too_many_packets),
        CongestionObservation::new(4, 0).with_rtt_samples(&two_samples),
        CongestionObservation::new(0, 0).with_rtt_samples(&zero_sample),
        CongestionObservation::new(0, 0).with_rtt_samples(&huge_sample),
        CongestionObservation::new(0, 0),
    ];
    for observation in &cases {
        let error = controller
            .observe(observation)
            .expect_err("the observation is out of contract");
        assert_eq!(controller.snapshot(), before);
        assert_eq!(controller.signature(), signature);
        assert!(
            matches!(
                error,
                CongestionError::InvalidObservation { .. }
                    | CongestionError::NoEvidence
                    | CongestionError::SampleCapacityExceeded { .. }
            ),
            "unexpected refusal: {error:?}"
        );
    }
    assert_eq!(controller.rounds(), 2);
}

#[test]
fn observation_packet_limit_accepts_the_limit_and_rejects_one_more() {
    let config = CongestionConfig::DEFAULT.with_max_packets_per_observation(8);
    let mut controller = CongestionController::new(config).expect("config is valid");

    controller
        .observe(&CongestionObservation::lossless(8))
        .expect("exactly the limit is allowed");

    let error = controller
        .observe(&CongestionObservation::lossless(9))
        .expect_err("one more than the limit is refused");
    assert_eq!(
        error,
        CongestionError::InvalidObservation {
            field: "sent_packets",
            limit: 8,
            value: 9,
        }
    );
    assert_eq!(error.kind(), Some(CongestionBudgetKind::Packets));
    assert_eq!(controller.rounds(), 1);
}

#[test]
fn sample_capacity_accepts_the_limit_and_rejects_one_more() {
    let config = CongestionConfig::DEFAULT.with_sample_limits(4, 2);
    let mut controller = CongestionController::new(config).expect("config is valid");
    let limit_samples = [1_000_000u64, 1_000_000];
    let over_limit = [1_000_000u64, 1_000_000, 1_000_000];

    controller
        .observe(&CongestionObservation::new(0, 0).with_rtt_samples(&limit_samples))
        .expect("exactly the sample limit is allowed");
    let before = controller.snapshot();

    let error = controller
        .observe(&CongestionObservation::new(0, 0).with_rtt_samples(&over_limit))
        .expect_err("one more sample than the limit is refused");
    assert_eq!(
        error,
        CongestionError::SampleCapacityExceeded {
            limit: 2,
            requested: 3,
        }
    );
    assert_eq!(error.kind(), Some(CongestionBudgetKind::Samples));
    assert_eq!(controller.snapshot(), before);
}

#[test]
fn retained_samples_are_a_bounded_ring_that_evicts_the_oldest() {
    let config = CongestionConfig::DEFAULT.with_sample_limits(3, 1);
    let mut controller = CongestionController::new(config).expect("config is valid");
    for sample in [10_000_000u64, 20_000_000, 30_000_000, 40_000_000] {
        observe_rtt(&mut controller, sample).expect("valid");
    }
    assert_eq!(
        controller.retained_samples(),
        &[20_000_000, 30_000_000, 40_000_000]
    );
    assert_eq!(controller.samples_seen(), 4);
    assert_eq!(controller.config().max_samples(), 3);
}

#[test]
fn every_config_dimension_rejects_one_below_its_minimum() {
    let cases = [
        (CongestionConfig::new(0, 700, 4096, 65536), "mss_bytes"),
        (
            CongestionConfig::new(1, 700, MIN_TICK_BYTES, MIN_TICK_BYTES - 1),
            "max_window_bytes",
        ),
        (
            CongestionConfig::new(1, 700, MIN_TICK_BYTES - 1, 65536),
            "initial_window_bytes",
        ),
        (
            CongestionConfig::new(1024, 700, 16384, 8192),
            "initial_window_bytes",
        ),
        (
            CongestionConfig::DEFAULT.with_sample_limits(0, 0),
            "max_samples",
        ),
        (
            CongestionConfig::DEFAULT.with_sample_limits(4, 0),
            "max_samples_per_observation",
        ),
        (
            CongestionConfig::DEFAULT.with_sample_limits(2, 3),
            "max_samples_per_observation",
        ),
        (
            CongestionConfig::DEFAULT.with_max_packets_per_observation(0),
            "max_packets_per_observation",
        ),
        (
            CongestionConfig::DEFAULT.with_rto_bounds(1_000_000, 0, 60_000_000_000),
            "min_rto_nanos",
        ),
        (
            CongestionConfig::DEFAULT.with_rto_bounds(1_000_000, 2_000_000, 1_000_000),
            "min_rto_nanos",
        ),
        (
            CongestionConfig::DEFAULT.with_rto_bounds(1, 2_000_000, 60_000_000_000),
            "initial_rto_nanos",
        ),
    ];
    for (config, field) in cases {
        let error = config.validate().expect_err("the config is out of range");
        assert_eq!(error.field(), Some(field), "{} must be refused", field);
        assert!(
            controller_result(config).is_err(),
            "a refused config must never produce a controller"
        );
    }
}

/// Returns the constructor result so the config test can assert that a refused
/// configuration never produces a controller.
fn controller_result(config: CongestionConfig) -> Result<CongestionController, CongestionError> {
    CongestionController::new(config)
}

#[test]
fn beta_outside_the_open_unit_interval_is_refused() {
    for beta in [0u32, 1000, 1001] {
        let config = CongestionConfig::new(1024, beta, 4096, 65536);
        let error = config.validate().expect_err("beta is out of range");
        assert_eq!(error.field(), Some("beta_per_mille"));
    }
}

#[test]
fn allowance_only_ever_narrows_a_base_budget() {
    let mut controller = controller();
    grow(&mut controller, 2);
    let allowance = controller.allowance_bytes();
    assert_eq!(allowance, 16384);

    for base in [
        MIN_TICK_BYTES,
        MIN_TICK_BYTES + 1,
        4096,
        16384,
        16385,
        1 << 20,
    ] {
        let narrowed = controller.narrow_tick_bytes(base);
        assert!(narrowed <= base, "narrowing must never widen {base}");
        assert_eq!(narrowed, base.min(allowance));
    }

    // The budget adapter copies the other three dimensions verbatim.
    let base = ReplicationBudget::new(64, 256, 1024, 32);
    let narrowed = controller
        .narrow_replication_budget(&base)
        .expect("narrowing a valid budget stays valid");
    assert_eq!(narrowed.max_connections(), base.max_connections());
    assert_eq!(narrowed.max_interest(), base.max_interest());
    assert_eq!(narrowed.max_pending(), base.max_pending());
    assert_eq!(
        narrowed.max_tick_bytes(),
        base.max_tick_bytes().min(allowance)
    );
    narrowed
        .validate()
        .expect("the narrowed budget is still valid");
}

#[test]
fn narrowing_refuses_a_base_budget_that_is_already_invalid() {
    let controller = controller();
    let invalid = ReplicationBudget::new(0, 0, 0, 0);
    let error = controller
        .narrow_replication_budget(&invalid)
        .expect_err("an invalid base budget must not be repaired");
    assert!(matches!(error, CongestionError::BaseBudget(_)));
}

#[test]
fn window_floor_keeps_a_narrowed_budget_legal_even_for_a_tiny_mss() {
    // A 1-byte segment puts the floor at MIN_TICK_BYTES, so a collapsed window is
    // still a budget that can carry one op.
    let config = CongestionConfig::new(1, 700, MIN_TICK_BYTES, 65536);
    assert_eq!(config.window_floor(), MIN_TICK_BYTES);
    let mut controller = CongestionController::new(config).expect("config is valid");

    let report = controller
        .observe(&CongestionObservation::timeout())
        .expect("a timeout observation is valid");
    assert_eq!(report.window_bytes(), MIN_TICK_BYTES);

    let base = ReplicationBudget::DEFAULT;
    let narrowed = controller
        .narrow_replication_budget(&base)
        .expect("the floor window still narrows to a legal budget");
    assert!(narrowed.max_tick_bytes() >= MIN_TICK_BYTES);
    assert_eq!(narrowed.max_tick_bytes(), MIN_TICK_BYTES);
}

#[test]
fn window_never_exceeds_the_configured_ceiling() {
    let mut controller = controller();
    for _ in 0..64 {
        controller
            .observe(&CongestionObservation::lossless(64))
            .expect("lossless observation is valid");
        assert!(controller.window_bytes() <= controller.config().max_window_bytes());
    }
    assert_eq!(
        controller.window_bytes(),
        controller.config().max_window_bytes()
    );
}

#[test]
fn empty_observation_is_refused_and_a_timeout_is_not() {
    let mut controller = controller();
    let before = controller.snapshot();
    let error = controller
        .observe(&CongestionObservation::new(0, 0))
        .expect_err("an observation with no evidence cannot justify a transition");
    assert_eq!(error, CongestionError::NoEvidence);
    assert_eq!(error.field(), None);
    assert_eq!(controller.snapshot(), before);

    controller
        .observe(&CongestionObservation::timeout())
        .expect("a timeout is evidence even with nothing sent");
    assert_eq!(controller.timeouts(), 1);
}
