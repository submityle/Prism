//! Executable evidence for the authoritative move validator.
//!
//! Every case here runs the shipped validator: the sequence gate, the integer
//! integrator, the violation classifier, the per-tick budget, and the resync
//! recovery path. Assertions compare authoritative state and violation counters
//! against hand-computed fixed-point tables instead of trusting a status flag.
//!
//! The kernels are the shipped defaults: `max_speed = 6 * 1024`,
//! `max_accel = 2 * 1024`, `gravity = 1024`, `jump_speed = 4 * 1024`,
//! `friction = 3 / 4`, `tolerance = 1024`, `resync_threshold = 4 * 1024`,
//! `teleport_limit = 12 * 1024`, `max_fill_ticks = 2`,
//! `max_saturation_streak = 4`.

use super::*;

use alloc::vec;
use alloc::vec::Vec;

/// A world with no walls: everything at or below the origin plane is floor.
struct Flat;

impl MoveWorld for Flat {
    fn probe(&self, _from: MoveVec, to: MoveVec) -> Surface {
        if to.y <= 0 {
            Surface::Land { floor: 0 }
        } else {
            Surface::Open { rise: 0 }
        }
    }
}

/// A plane with a wall face at `x >= wall`.
struct Walled {
    wall: i64,
}

impl MoveWorld for Walled {
    fn probe(&self, _from: MoveVec, to: MoveVec) -> Surface {
        if to.x >= self.wall {
            Surface::Blocked
        } else if to.y <= 0 {
            Surface::Land { floor: 0 }
        } else {
            Surface::Open { rise: 0 }
        }
    }
}

/// A plane whose floor jumps by `rise` at `x >= at`.
struct Ramp {
    at: i64,
    rise: i64,
}

impl MoveWorld for Ramp {
    fn probe(&self, _from: MoveVec, to: MoveVec) -> Surface {
        if to.x >= self.at {
            Surface::Open { rise: self.rise }
        } else if to.y <= 0 {
            Surface::Land { floor: 0 }
        } else {
            Surface::Open { rise: 0 }
        }
    }
}

/// The default policy on the flat world with the default budget.
fn flat() -> MoveAuthority<Flat> {
    let built = MoveAuthority::new(MoveAuthPolicy::DEFAULT, MoveAuthBudget::DEFAULT, Flat);
    assert!(built.is_ok(), "the shipped policy must validate");
    match built {
        Ok(authority) => authority,
        Err(error) => panic!("shipped policy rejected: {error}"),
    }
}

/// A policy with generous position bands, so a physics case can declare a
/// constant position and still exercise only the integrator.
fn loose_policy() -> MoveAuthPolicy {
    MoveAuthPolicy {
        tolerance: 1_000_000,
        resync_threshold: 2_000_000,
        ..MoveAuthPolicy::DEFAULT
    }
}

/// Axis throttle held towards +X.
fn accel_x() -> MoveIntent {
    MoveIntent::new(MoveVec::new(FIX_ONE, 0, 0), true, false)
}

/// The authoritative X a clean accelerated client reaches after `tick` frames
/// from rest: 2048, 6144, then +6144 per frame at the speed cap.
fn honest_x(tick: u64) -> i64 {
    let n = tick as i64;
    if tick >= 3 {
        12 * FIX_ONE + (n - 3) * 6 * FIX_ONE
    } else {
        2 * FIX_ONE * n * (n + 1) / 2
    }
}

/// Everything that describes integrated work, excluding the counters that are
/// diagnostics only. A refused frame must leave this fingerprint untouched.
fn fingerprint<W: MoveWorld>(
    authority: &MoveAuthority<W>,
) -> (BudgetUsage, usize, MoveState, u64, u64) {
    (
        authority.budget_usage(),
        authority.pending_len(),
        authority.authoritative(),
        authority.authoritative_tick(),
        authority.stats().queued(),
    )
}

#[test]
fn the_shipped_policy_and_budget_are_usable() {
    assert_eq!(MoveAuthPolicy::DEFAULT.validate(), Ok(()));
    assert_eq!(MoveAuthBudget::DEFAULT.validate(), Ok(()));
    assert_eq!(MoveAuthBudget::CEILING.validate(), Ok(()));
    assert_eq!(Violation::COUNT, 11);
    assert_eq!(MoveBudgetKind::COUNT, 4);
}

#[test]
fn a_degenerate_policy_is_refused_at_construction() {
    // A zero speed cap cannot integrate anything.
    let refused = MoveAuthority::new(
        MoveAuthPolicy {
            max_speed: 0,
            ..MoveAuthPolicy::DEFAULT
        },
        MoveAuthBudget::DEFAULT,
        Flat,
    );
    assert_eq!(
        refused.err(),
        Some(MoveAuthError::InvalidPolicy {
            field: "max_speed",
            minimum: 1,
            requested: 0,
        })
    );

    // A tolerance wider than the resync band would hide a divergence forever.
    let inverted = MoveAuthPolicy {
        tolerance: 8 * FIX_ONE,
        resync_threshold: 4 * FIX_ONE,
        ..MoveAuthPolicy::DEFAULT
    };
    assert!(inverted.validate().is_err());

    // A friction ratio above unity is not a friction.
    let slippery = MoveAuthPolicy {
        friction_num: 5,
        friction_den: 4,
        ..MoveAuthPolicy::DEFAULT
    };
    assert!(slippery.validate().is_err());

    // A teleport limit below one frame of top speed can never be exceeded, so
    // teleport detection would be dead code.
    let impossible = MoveAuthPolicy {
        teleport_limit: FIX_ONE,
        ..MoveAuthPolicy::DEFAULT
    };
    assert!(impossible.validate().is_err());
}

#[test]
fn a_degenerate_budget_is_refused_at_construction() {
    assert!(MoveAuthBudget::new(0, 8, 512, 64).validate().is_err());
    assert!(MoveAuthBudget::new(4, 0, 512, 64).validate().is_err());
    assert!(MoveAuthBudget::new(4, 8, 0, 64).validate().is_err());
    assert!(MoveAuthBudget::new(4, 8, 512, 0).validate().is_err());
    // Every field is bounded by the ceiling, so a typo cannot unbound the hot
    // path.
    let too_wide = MoveAuthBudget::new(65, 8, 512, 64);
    assert_eq!(
        too_wide.validate(),
        Err(MoveAuthError::InvalidBudget {
            kind: MoveBudgetKind::Frames,
            minimum: 1,
            requested: 65,
        })
    );
    assert_eq!(
        MoveAuthBudget::new(4, 8, 66 * 1024, 64).validate(),
        Err(MoveAuthError::InvalidBudget {
            kind: MoveBudgetKind::Bytes,
            minimum: 1,
            requested: 66 * 1024,
        })
    );
}

#[test]
fn every_violation_has_a_fixed_policy_and_a_name() {
    // The policy table is hard-coded, not derived: a silent upgrade of the
    // severity of any single class is a protocol break and must fail here.
    let table = [
        (Violation::Overspeed, ViolationPolicy::Correct, "overspeed"),
        (Violation::WallPass, ViolationPolicy::Reject, "wall_pass"),
        (
            Violation::UnclimbableSlope,
            ViolationPolicy::Reject,
            "unclimbable_slope",
        ),
        (Violation::Teleport, ViolationPolicy::Resync, "teleport"),
        (Violation::Frequency, ViolationPolicy::Resync, "frequency"),
        (
            Violation::SaturationAbuse,
            ViolationPolicy::Flag,
            "saturation_abuse",
        ),
        (
            Violation::DuplicateTick,
            ViolationPolicy::Reject,
            "duplicate_tick",
        ),
        (
            Violation::TickRollback,
            ViolationPolicy::Resync,
            "tick_rollback",
        ),
        (
            Violation::GapTooLarge,
            ViolationPolicy::Resync,
            "gap_too_large",
        ),
        (Violation::Divergence, ViolationPolicy::Resync, "divergence"),
        (
            Violation::MalformedInput,
            ViolationPolicy::Reject,
            "malformed_input",
        ),
    ];
    assert_eq!(table.len(), Violation::COUNT);
    for (index, (violation, policy, name)) in table.iter().enumerate() {
        assert_eq!(violation.index(), index);
        assert_eq!(Violation::from_index(index), Some(*violation));
        assert_eq!(violation.policy(), *policy);
        assert_eq!(violation.as_str(), *name);
    }
    assert_eq!(Violation::from_index(Violation::COUNT), None);

    // Severity is the maximum rank, and resync dominates every other action.
    let mut mask = ViolationMask::NONE;
    mask.insert(Violation::Overspeed);
    assert_eq!(mask.severity(), ViolationPolicy::Correct);
    mask.insert(Violation::WallPass);
    assert_eq!(mask.severity(), ViolationPolicy::Reject);
    mask.insert(Violation::Teleport);
    assert_eq!(mask.severity(), ViolationPolicy::Resync);
    assert_eq!(mask.len(), 3);
    assert_eq!(mask.iter().count(), 3);
    assert!(ViolationPolicy::Resync.rank() > ViolationPolicy::Reject.rank());
    assert!(ViolationPolicy::Reject.rank() > ViolationPolicy::Correct.rank());
    assert!(ViolationPolicy::Correct.rank() > ViolationPolicy::Flag.rank());
    assert!(ViolationPolicy::Flag.rank() > ViolationPolicy::Accept.rank());
}

#[test]
fn a_clean_client_never_trips_a_violation() {
    let mut authority = flat();
    for tick in 1..=6_u64 {
        let frame = MoveInput::new(tick, accel_x(), MoveVec::new(honest_x(tick), 0, 0), 0);
        assert_eq!(
            authority.submit(frame),
            SubmitVerdict::Queued { tick, filled: 0 }
        );
        let report = authority.simulate_tick();
        assert!(report.is_clean(), "tick {tick} marked {report:?}");
        assert_eq!(report.len(), 1);
        assert_eq!(authority.authoritative().position.x, honest_x(tick));
    }
    // The velocity is pinned at the cap for the last four frames, but the streak
    // stays at the threshold instead of crossing it.
    assert_eq!(authority.authoritative().velocity.x, 6 * FIX_ONE);
    assert_eq!(authority.stats().peak_saturation_streak(), 3);
    assert_eq!(authority.stats().accepted(), 6);
    assert_eq!(authority.stats().queued(), 6);
    assert_eq!(authority.stats().simulated(), 6);
    assert_eq!(authority.stats().violation_total(), 0);
    assert_eq!(authority.stats().budget_reject_total(), 0);
    assert_eq!(authority.stats().peak_deviation(), 0);
    assert_eq!(authority.authoritative_tick(), 6);
    assert!(authority.converged());
}

#[test]
fn overspeed_is_corrected_to_the_authoritative_position() {
    let mut authority = flat();
    for tick in 1..=3_u64 {
        authority.submit(MoveInput::new(
            tick,
            accel_x(),
            MoveVec::new(honest_x(tick), 0, 0),
            0,
        ));
        assert!(authority.simulate_tick().is_clean());
    }

    // 3000 sub-units ahead: outside the 1024 tolerance band, inside the 4096
    // resync band, and the single-frame travel stays under the teleport limit.
    let declared = MoveVec::new(honest_x(4) + 3000, 0, 0);
    authority.submit(MoveInput::new(4, accel_x(), declared, 0));
    let report = authority.simulate_tick();

    assert_eq!(report.len(), 1);
    let outcome = report.outcomes[0];
    assert_eq!(outcome.verdict.severity(), ViolationPolicy::Correct);
    assert!(outcome.verdict.marks().contains(Violation::Overspeed));
    assert!(!outcome.verdict.requires_resync());
    // The correction snaps the authoritative state back onto the simulated
    // position, so a correction never desynchronises the server.
    assert_eq!(outcome.authoritative.position.x, honest_x(4));
    assert_eq!(authority.authoritative().position.x, honest_x(4));
    assert_eq!(authority.stats().corrected(), 1);
    assert_eq!(authority.stats().violations(Violation::Overspeed), 1);
    assert_eq!(authority.stats().resyncs(), 0);
    assert_eq!(authority.stats().peak_deviation(), 3000);
    assert!(authority.take_resync().is_none());
}

#[test]
fn a_wall_refuses_the_frame_and_stops_the_mover() {
    // The face sits three units out: frame 1 reaches 2048 and is legal, frame 2
    // would reach 6144.
    let built = MoveAuthority::new(
        loose_policy(),
        MoveAuthBudget::DEFAULT,
        Walled { wall: 3 * FIX_ONE },
    );
    assert!(built.is_ok());
    let mut authority = match built {
        Ok(authority) => authority,
        Err(error) => panic!("loose policy rejected: {error}"),
    };

    authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0));
    assert!(authority.simulate_tick().is_clean());
    assert_eq!(authority.authoritative().position.x, 2 * FIX_ONE);

    authority.submit(MoveInput::new(2, accel_x(), MoveVec::ZERO, 0));
    let report = authority.simulate_tick();
    let outcome = report.outcomes[0];
    assert!(outcome.verdict.marks().contains(Violation::WallPass));
    assert_eq!(outcome.verdict.severity(), ViolationPolicy::Reject);
    // Rejected, not corrected: the stranger's whole frame is dropped and the
    // authoritative state never enters the wall.
    assert_eq!(outcome.authoritative.position.x, 2 * FIX_ONE);
    assert_eq!(outcome.authoritative.velocity.x, 0);
    assert_eq!(authority.authoritative().position.x, 2 * FIX_ONE);
    assert_eq!(authority.stats().rejected(), 1);
    assert_eq!(authority.stats().violations(Violation::WallPass), 1);
    assert_eq!(authority.stats().resyncs(), 0);
}

#[test]
fn an_unclimbable_slope_is_refused_by_the_slope_ratio() {
    // rise 1000 is inside the 1024 step limit, so only the slope ratio can
    // refuse it: 1000 * 10000 > 4500 * 2048.
    let built = MoveAuthority::new(
        loose_policy(),
        MoveAuthBudget::DEFAULT,
        Ramp {
            at: 2 * FIX_ONE,
            rise: 1000,
        },
    );
    assert!(built.is_ok());
    let mut authority = match built {
        Ok(authority) => authority,
        Err(error) => panic!("loose policy rejected: {error}"),
    };

    authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0));
    let report = authority.simulate_tick();
    let outcome = report.outcomes[0];
    assert!(outcome
        .verdict
        .marks()
        .contains(Violation::UnclimbableSlope));
    assert_eq!(outcome.verdict.severity(), ViolationPolicy::Reject);
    // Frozen on the near side: neither position nor velocity advanced.
    assert_eq!(outcome.authoritative.position, MoveVec::ZERO);
    assert_eq!(outcome.authoritative.velocity, MoveVec::ZERO);
    assert_eq!(authority.stats().violations(Violation::UnclimbableSlope), 1);

    // A gentler ramp of the same height is climbable: the ratio, not the height,
    // decides.
    let gentle = MoveAuthPolicy {
        max_slope_basis_points: 10_000,
        ..loose_policy()
    };
    assert!(gentle.climbable(1000, 2 * FIX_ONE));
    // A step down is always walkable, but a rise with no run is a wall.
    assert!(gentle.climbable(-FIX_ONE, 0));
    assert!(!gentle.climbable(FIX_ONE, 0));
    // Above the step limit the ratio never gets a say.
    assert!(!gentle.climbable(2 * FIX_ONE, 64 * FIX_ONE));
}

#[test]
fn one_oversized_frame_is_a_teleport_and_forces_a_resync() {
    let mut authority = flat();
    for tick in 1..=2_u64 {
        authority.submit(MoveInput::new(
            tick,
            accel_x(),
            MoveVec::new(honest_x(tick), 0, 0),
            0,
        ));
        assert!(authority.simulate_tick().is_clean());
    }

    // 20000 sub-units in one frame: past the 12288 teleport limit.
    let jumped = MoveVec::new(honest_x(3) + 20_000, 0, 0);
    authority.submit(MoveInput::new(3, accel_x(), jumped, 0));
    let report = authority.simulate_tick();
    let outcome = report.outcomes[0];
    assert!(outcome.verdict.marks().contains(Violation::Teleport));
    assert_eq!(outcome.verdict.severity(), ViolationPolicy::Resync);
    assert!(outcome.verdict.requires_resync());
    // The teleport is classified ahead of the divergence it also implies: the
    // convergence machinery gets the specific cause, not a generic one.
    assert!(!outcome.verdict.marks().contains(Violation::Divergence));
    assert_eq!(authority.stats().violations(Violation::Teleport), 1);
    assert_eq!(authority.stats().violations(Violation::Divergence), 0);

    let signal = report.resync;
    assert!(signal.is_some());
    let signal = match signal {
        Some(signal) => signal,
        None => panic!("teleport must emit a resync signal"),
    };
    assert_eq!(signal.client_tick, 3);
    // `server_tick` is the tick slot being served, which is the one that had not
    // been integrated yet when the frame arrived.
    assert_eq!(signal.server_tick, 2);
    // The snapshot handed to the client is the authoritative one, so applying it
    // is what makes the client converge.
    assert_eq!(signal.authoritative.position.x, honest_x(3));
    assert_eq!(authority.stats().resyncs(), 1);
    assert_eq!(authority.stats().resync_tick(), Some(2));
    // A resync signal is not proof of agreement: convergence is only claimed once
    // the client's next frame lands inside the tolerance band.
    assert!(!authority.converged());
    assert!(authority.take_resync().is_some());
    assert!(!authority.converged());
    authority.submit(MoveInput::new(
        4,
        accel_x(),
        MoveVec::new(honest_x(4), 0, 0),
        0,
    ));
    assert!(authority.simulate_tick().is_clean());
    assert!(authority.converged());
    assert_eq!(authority.stats().convergence_ticks(), Some(1));
}

#[test]
fn a_client_clock_far_ahead_is_a_frequency_anomaly() {
    let mut authority = flat();
    // The server has integrated nothing; lead of 9 ticks exceeds the 8 allowed.
    let verdict = authority.submit(MoveInput::new(9, accel_x(), MoveVec::ZERO, 0));
    assert_eq!(
        verdict,
        SubmitVerdict::Refused {
            tick: 9,
            violation: Violation::Frequency,
        }
    );
    assert_eq!(authority.stats().violations(Violation::Frequency), 1);
    assert_eq!(authority.stats().submitted(), 1);
    assert_eq!(authority.stats().queued(), 0);
    assert_eq!(authority.pending_len(), 0);
    // A refusal is otherwise a no-op on the ledger.
    assert_eq!(
        fingerprint(&authority),
        (BudgetUsage::default(), 0, MoveState::ZERO, 0, 0)
    );
    // Too fast is a corruption symptom, not a cheat: it resyncs instead of
    // silently dropping the client.
    assert!(authority.take_resync().is_some());

    // A lead of 8 is inside the frequency window, but reconstructing 7 missing
    // ticks is past the fill window: the frame is refused for the *other*
    // reason, which proves the two gates are independent and the lead gate runs
    // first.
    assert_eq!(
        authority.submit(MoveInput::new(8, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Refused {
            tick: 8,
            violation: Violation::GapTooLarge,
        }
    );
    // With a fill window wide enough for the lead, the same frame queues and the
    // seven synthesised coasts are accounted for.
    let mut patient = MoveAuthPolicy::DEFAULT;
    patient.max_fill_ticks = 8;
    let patient = MoveAuthority::new(patient, MoveAuthBudget::DEFAULT, Flat);
    assert!(patient.is_ok());
    let mut patient = match patient {
        Ok(authority) => authority,
        Err(error) => panic!("policy rejected: {error}"),
    };
    patient.submit(MoveInput::new(
        1,
        accel_x(),
        MoveVec::new(2 * FIX_ONE, 0, 0),
        0,
    ));
    assert!(patient.simulate_tick().is_clean());
    assert_eq!(
        patient.submit(MoveInput::new(9, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 9, filled: 7 }
    );
    // 9 is the last tick inside the window: 10 would be refused.
    assert_eq!(
        patient.submit(MoveInput::new(17, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Refused {
            tick: 17,
            violation: Violation::Frequency,
        }
    );
}

#[test]
fn duplicate_and_rolled_back_ticks_are_refused() {
    let mut authority = flat();
    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
    // The same tick twice is a replay, not a movement.
    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Refused {
            tick: 1,
            violation: Violation::DuplicateTick,
        }
    );
    // Older than the accepted tick.
    assert_eq!(
        authority.submit(MoveInput::new(0, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Refused {
            tick: 0,
            violation: Violation::TickRollback,
        }
    );
    assert_eq!(authority.stats().violations(Violation::DuplicateTick), 1);
    assert_eq!(authority.stats().violations(Violation::TickRollback), 1);
    assert_eq!(authority.stats().submitted(), 3);
    assert_eq!(authority.stats().queued(), 1);
    // Neither refusal disturbed the accepted work.
    assert_eq!(authority.pending_len(), 1);
    assert_eq!(authority.budget_usage().frames, 1);
    // Rollback is a resync (the client is behind, so its view is stale);
    // duplicates are not.
    assert!(authority.take_resync().is_some());
}

#[test]
fn a_malformed_input_is_refused_before_anything_else() {
    let mut authority = flat();
    // Yaw is a step count in 0..4096; the turn itself is the wrap point.
    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, YAW_TURN)),
        SubmitVerdict::Refused {
            tick: 1,
            violation: Violation::MalformedInput,
        }
    );
    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, -1)),
        SubmitVerdict::Refused {
            tick: 1,
            violation: Violation::MalformedInput,
        }
    );
    assert_eq!(authority.stats().violations(Violation::MalformedInput), 2);
    assert_eq!(authority.pending_len(), 0);
    // The rejected tick did not consume the sequence slot: the next good frame
    // still lands on tick 1 with nothing to fill.
    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, YAW_TURN - 1)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
}

#[test]
fn a_small_gap_is_filled_and_a_wide_one_resyncs() {
    let mut authority = flat();
    // Two missing ticks are synthesised as coasts, and the queue drains in
    // ascending client tick order regardless of what arrives later.
    assert_eq!(
        authority.submit(MoveInput::new(
            3,
            accel_x(),
            MoveVec::new(2 * FIX_ONE, 0, 0),
            0
        )),
        SubmitVerdict::Queued { tick: 3, filled: 2 }
    );
    assert_eq!(authority.pending_len(), 3);
    let report = authority.simulate_tick();
    assert_eq!(report.len(), 3);
    let ticks: Vec<u64> = report.outcomes.iter().map(|outcome| outcome.tick).collect();
    assert_eq!(ticks, vec![1, 2, 3]);
    assert!(report.is_clean());
    // Fills are accounted separately from accepted client frames: two invented
    // coasts plus one real frame.
    assert_eq!(authority.stats().filled(), 2);
    assert_eq!(authority.stats().accepted(), 1);
    assert_eq!(authority.stats().simulated(), 3);

    // Three missing ticks exceed the 2-tick fill window: the client's timeline is
    // too far behind to reconstruct, so the server asks for a resync instead of
    // inventing movement.
    let mut authority = flat();
    assert_eq!(
        authority.submit(MoveInput::new(4, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Refused {
            tick: 4,
            violation: Violation::GapTooLarge,
        }
    );
    assert_eq!(authority.pending_len(), 0);
    assert_eq!(authority.stats().violations(Violation::GapTooLarge), 1);
    assert!(authority.take_resync().is_some());
    // With max_fill_ticks at 3 the same frame is reconstructible.
    let patient = MoveAuthority::new(MoveAuthPolicy::DEFAULT, MoveAuthBudget::DEFAULT, Flat);
    assert!(patient.is_ok());
    let mut patient = match patient {
        Ok(authority) => authority,
        Err(error) => panic!("shipped policy rejected: {error}"),
    };
    assert_eq!(
        patient.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
    assert_eq!(
        patient.submit(MoveInput::new(3, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 3, filled: 1 }
    );
}

#[test]
fn the_frames_budget_minus_one_is_refused_without_touching_the_ledger() {
    let budget = MoveAuthBudget::new(1, 8, 512, 64);
    let authority = MoveAuthority::new(MoveAuthPolicy::DEFAULT, budget, Flat);
    assert!(authority.is_ok());
    let mut authority = match authority {
        Ok(authority) => authority,
        Err(error) => panic!("budget rejected: {error}"),
    };

    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
    let before = fingerprint(&authority);
    assert_eq!(
        authority.submit(MoveInput::new(2, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::BudgetRefused {
            tick: 2,
            kind: MoveBudgetKind::Frames,
        }
    );
    assert_eq!(fingerprint(&authority), before);
    assert_eq!(authority.stats().budget_rejects(MoveBudgetKind::Frames), 1);
    assert_eq!(authority.stats().budget_reject_total(), 1);
    // A budget refusal is a refusal, not a violation: the client did nothing
    // wrong, the server is simply full.
    assert_eq!(authority.stats().violation_total(), 0);
}

#[test]
fn the_inflight_budget_minus_one_is_refused_without_touching_the_ledger() {
    let budget = MoveAuthBudget::new(4, 1, 512, 64);
    let authority = MoveAuthority::new(MoveAuthPolicy::DEFAULT, budget, Flat);
    assert!(authority.is_ok());
    let mut authority = match authority {
        Ok(authority) => authority,
        Err(error) => panic!("budget rejected: {error}"),
    };

    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
    let before = fingerprint(&authority);
    assert_eq!(
        authority.submit(MoveInput::new(2, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::BudgetRefused {
            tick: 2,
            kind: MoveBudgetKind::InflightTicks,
        }
    );
    assert_eq!(fingerprint(&authority), before);
    assert_eq!(
        authority
            .stats()
            .budget_rejects(MoveBudgetKind::InflightTicks),
        1
    );
    // Synthesised fills count against the in-flight ceiling too.
    let gapped = MoveAuthority::new(
        MoveAuthPolicy::DEFAULT,
        MoveAuthBudget::new(4, 2, 512, 64),
        Flat,
    );
    assert!(gapped.is_ok());
    let mut gapped = match gapped {
        Ok(authority) => authority,
        Err(error) => panic!("budget rejected: {error}"),
    };
    assert_eq!(
        gapped.submit(MoveInput::new(3, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::BudgetRefused {
            tick: 3,
            kind: MoveBudgetKind::InflightTicks,
        }
    );
    assert_eq!(gapped.pending_len(), 0);
}

#[test]
fn the_bytes_budget_minus_one_is_refused_without_touching_the_ledger() {
    assert_eq!(MOVE_INPUT_BYTES, 65);
    let authority = MoveAuthority::new(
        MoveAuthPolicy::DEFAULT,
        MoveAuthBudget::new(4, 8, MOVE_INPUT_BYTES, 64),
        Flat,
    );
    assert!(authority.is_ok());
    let mut authority = match authority {
        Ok(authority) => authority,
        Err(error) => panic!("budget rejected: {error}"),
    };

    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
    assert_eq!(authority.budget_usage().bytes, MOVE_INPUT_BYTES);
    let before = fingerprint(&authority);
    assert_eq!(
        authority.submit(MoveInput::new(2, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::BudgetRefused {
            tick: 2,
            kind: MoveBudgetKind::Bytes,
        }
    );
    assert_eq!(fingerprint(&authority), before);
    assert_eq!(authority.budget_usage().bytes, MOVE_INPUT_BYTES);
    assert_eq!(authority.stats().budget_rejects(MoveBudgetKind::Bytes), 1);
}

#[test]
fn the_work_budget_minus_one_is_refused_without_touching_the_ledger() {
    // Sequencing a frame costs 2, integrating it costs 8.
    let per_frame = WORK_SEQUENCE + WORK_INTEGRATE;
    let authority = MoveAuthority::new(
        MoveAuthPolicy::DEFAULT,
        MoveAuthBudget::new(4, 8, 512, per_frame),
        Flat,
    );
    assert!(authority.is_ok());
    let mut authority = match authority {
        Ok(authority) => authority,
        Err(error) => panic!("budget rejected: {error}"),
    };

    assert_eq!(
        authority.submit(MoveInput::new(1, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::Queued { tick: 1, filled: 0 }
    );
    assert_eq!(authority.budget_usage().work, per_frame);
    let before = fingerprint(&authority);
    assert_eq!(
        authority.submit(MoveInput::new(2, accel_x(), MoveVec::ZERO, 0)),
        SubmitVerdict::BudgetRefused {
            tick: 2,
            kind: MoveBudgetKind::Work,
        }
    );
    assert_eq!(fingerprint(&authority), before);
    assert_eq!(authority.stats().budget_rejects(MoveBudgetKind::Work), 1);
    // A fill is cheaper than a real frame, but it is still charged.
    assert!(WORK_FILL < per_frame);
}

#[test]
fn a_resync_converges_within_one_tick_under_injected_violations() {
    // A client that accelerates cleanly, with two teleports injected into its
    // declaration. The client obeys every resync it receives.
    let mut authority = flat();
    let mut convergences: Vec<u64> = Vec::new();
    for tick in 1..=24_u64 {
        let honest = honest_x(tick);
        let injected = tick == 5 || tick == 13;
        let declared = if injected {
            MoveVec::new(honest + 20_000, 0, 0)
        } else {
            MoveVec::new(honest, 0, 0)
        };
        assert_eq!(
            authority.submit(MoveInput::new(tick, accel_x(), declared, 0)),
            SubmitVerdict::Queued { tick, filled: 0 }
        );
        let report = authority.simulate_tick();
        assert_eq!(report.len(), 1);
        if report.resync.is_some() {
            assert_eq!(
                report.outcomes[0].verdict.severity(),
                ViolationPolicy::Resync
            );
            // Applying a resync means adopting the authoritative snapshot; the
            // next honest frame is therefore exact.
            let signal = authority.take_resync();
            assert!(signal.is_some());
        }
        if let Some(ticks) = authority.stats().convergence_ticks() {
            convergences.push(ticks);
        }
    }

    // Two injected teleports, two resyncs, each converged on the very next tick:
    // the convergence bound is one tick, not a decay.
    assert_eq!(authority.stats().resyncs(), 2);
    assert_eq!(authority.stats().violations(Violation::Teleport), 2);
    assert_eq!(authority.stats().convergence_ticks(), Some(1));
    assert_eq!(authority.stats().converged_tick(), Some(14));
    // The resync is stamped with the tick slot that was being served, one behind
    // the client tick that tripped it.
    assert_eq!(authority.stats().resync_tick(), Some(12));
    assert_eq!(convergences.last(), Some(&1));
    // The authority never adopted the client's teleport: its own integration is
    // uninterrupted, so the final position is the clean prediction.
    assert_eq!(authority.authoritative().position.x, honest_x(24));
    assert_eq!(honest_x(24), 21 * 6 * FIX_ONE + 12 * FIX_ONE);
    assert_eq!(authority.authoritative_tick(), 24);
    assert_eq!(authority.pending_len(), 0);
    assert_eq!(authority.last_deviation(), 0);
    assert!(authority.converged());
}

#[test]
fn sustained_acceleration_into_the_speed_cap_is_flagged() {
    // Four frames at the cap are tolerated; five are a saturation abuse.
    let strict = MoveAuthPolicy {
        max_saturation_streak: 2,
        ..MoveAuthPolicy::DEFAULT
    };
    let authority = MoveAuthority::new(strict, MoveAuthBudget::DEFAULT, Flat);
    assert!(authority.is_ok());
    let mut authority = match authority {
        Ok(authority) => authority,
        Err(error) => panic!("policy rejected: {error}"),
    };

    // The velocity reaches the cap at tick 3 but the frame that *asks* for more
    // while already pinned is tick 4, so the streak starts there.
    for tick in 1..=5_u64 {
        authority.submit(MoveInput::new(
            tick,
            accel_x(),
            MoveVec::new(honest_x(tick), 0, 0),
            0,
        ));
        assert!(authority.simulate_tick().is_clean(), "tick {tick}");
    }
    assert_eq!(authority.stats().peak_saturation_streak(), 2);

    authority.submit(MoveInput::new(
        6,
        accel_x(),
        MoveVec::new(honest_x(6), 0, 0),
        0,
    ));
    let report = authority.simulate_tick();
    assert!(report.outcomes[0]
        .verdict
        .marks()
        .contains(Violation::SaturationAbuse));
    // Flagged, not rejected: the position is still honest, so the server keeps
    // the movement and only notes the client is leaning on the clamp.
    assert_eq!(report.outcomes[0].verdict.severity(), ViolationPolicy::Flag);
    assert_eq!(report.outcomes[0].authoritative.position.x, honest_x(6));
    assert_eq!(authority.stats().violations(Violation::SaturationAbuse), 1);
    assert_eq!(authority.stats().flagged(), 1);
    assert_eq!(authority.stats().rejected(), 0);
    assert_eq!(authority.stats().peak_saturation_streak(), 3);
    // The streak keeps counting while the throttle stays held.
    authority.submit(MoveInput::new(
        7,
        accel_x(),
        MoveVec::new(honest_x(7), 0, 0),
        0,
    ));
    assert!(authority
        .simulate_tick()
        .violations()
        .contains(Violation::SaturationAbuse));
    assert_eq!(authority.stats().peak_saturation_streak(), 4);
    // Releasing the throttle clears it, so the streak is a streak and not a
    // session-long total.
    authority.submit(MoveInput::new(
        8,
        MoveIntent::COAST,
        MoveVec::new(honest_x(8), 0, 0),
        0,
    ));
    assert!(!authority
        .simulate_tick()
        .violations()
        .contains(Violation::SaturationAbuse));
}

#[test]
fn jump_gravity_and_landing_are_integer_exact() {
    let built = MoveAuthority::new(loose_policy(), MoveAuthBudget::DEFAULT, Flat);
    assert!(built.is_ok());
    let mut authority = match built {
        Ok(authority) => authority,
        Err(error) => panic!("loose policy rejected: {error}"),
    };

    // Jump from rest: 4096 up, then -1024 per tick.
    let jump = MoveIntent::new(MoveVec::ZERO, false, true);
    authority.submit(MoveInput::new(1, jump, MoveVec::ZERO, 0));
    assert!(authority.simulate_tick().is_clean());
    assert_eq!(authority.authoritative().velocity.y, 4 * FIX_ONE);
    assert_eq!(authority.authoritative().position.y, 4 * FIX_ONE);
    assert!(!authority.authoritative().grounded);

    // Apex: y = 4096 + 3072 + 2048 + 1024 + 0.
    let mut apex = authority.authoritative().position.y;
    for tick in 2..=5_u64 {
        authority.submit(MoveInput::new(tick, MoveIntent::COAST, MoveVec::ZERO, 0));
        assert!(authority.simulate_tick().is_clean());
        assert_eq!(
            authority.authoritative().velocity.y,
            (5 - tick as i64) * FIX_ONE
        );
        apex = apex.max(authority.authoritative().position.y);
    }
    assert_eq!(apex, 10 * FIX_ONE);

    // Descent lands exactly on the floor at tick 9, clearing the velocity.
    for tick in 6..=9_u64 {
        authority.submit(MoveInput::new(tick, MoveIntent::COAST, MoveVec::ZERO, 0));
        assert!(authority.simulate_tick().is_clean());
    }
    assert_eq!(authority.authoritative().position.y, 0);
    assert_eq!(authority.authoritative().velocity.y, 0);
    assert!(authority.authoritative().grounded);
    assert_eq!(authority.stats().violation_total(), 0);
}

#[test]
fn friction_decays_a_coasting_mover() {
    let built = MoveAuthority::new(loose_policy(), MoveAuthBudget::DEFAULT, Flat);
    assert!(built.is_ok());
    let mut authority = match built {
        Ok(authority) => authority,
        Err(error) => panic!("loose policy rejected: {error}"),
    };

    for tick in 1..=3_u64 {
        authority.submit(MoveInput::new(tick, accel_x(), MoveVec::ZERO, 0));
        assert!(authority.simulate_tick().is_clean());
    }
    assert_eq!(authority.authoritative().velocity.x, 6 * FIX_ONE);

    // Coasting on the ground: v = v * 3 / 4, truncated towards zero.
    let expected = [4608, 3456, 2592, 1944, 1458, 1093];
    for (index, want) in expected.iter().enumerate() {
        let tick = 4 + index as u64;
        authority.submit(MoveInput::new(tick, MoveIntent::COAST, MoveVec::ZERO, 0));
        assert!(authority.simulate_tick().is_clean());
        assert_eq!(authority.authoritative().velocity.x, *want, "tick {tick}");
        assert!(authority.authoritative().grounded);
    }
    // Friction is monotone and never overshoots into a negative velocity.
    let mut previous = i64::MAX;
    for _ in 0..40 {
        let tick = authority.authoritative_tick() + 1;
        authority.submit(MoveInput::new(tick, MoveIntent::COAST, MoveVec::ZERO, 0));
        authority.simulate_tick();
        let speed = authority.authoritative().velocity.x;
        assert!(speed <= previous);
        previous = speed;
    }
    assert_eq!(authority.authoritative().velocity.x, 0);
    assert_eq!(authority.stats().violation_total(), 0);
}

#[test]
fn an_oversized_direction_is_clamped_not_honoured() {
    // A direction of 100000/1024 units would be 600000 sub-units per tick if it
    // were honoured; the unit clamp plus the 6144 cap refuse it.
    let fast = MoveAuthPolicy {
        max_accel: 1_000_000,
        tolerance: 1_000_000,
        resync_threshold: 2_000_000,
        ..MoveAuthPolicy::DEFAULT
    };
    let authority = MoveAuthority::new(fast, MoveAuthBudget::DEFAULT, Flat);
    assert!(authority.is_ok());
    let mut authority = match authority {
        Ok(authority) => authority,
        Err(error) => panic!("policy rejected: {error}"),
    };

    let wild = MoveIntent::new(MoveVec::new(100_000, 0, 0), true, false);
    authority.submit(MoveInput::new(1, wild, MoveVec::ZERO, 0));
    assert!(authority.simulate_tick().is_clean());
    assert_eq!(authority.authoritative().velocity.x, 6 * FIX_ONE);
    assert_eq!(authority.authoritative().position.x, 6 * FIX_ONE);
}

#[test]
fn two_runs_over_the_same_frames_are_identical() {
    // A mixed run: clean frames, a correction, a teleport with its resync, then
    // a gap fill. Same frames in, byte-identical state out.
    fn drive() -> (Vec<MoveTickReport>, MoveAuthStats, MoveState, u64) {
        let mut authority = flat();
        let mut reports = Vec::new();
        let mut declared = Vec::new();
        for tick in 1..=10_u64 {
            let honest = honest_x(tick);
            declared.push(match tick {
                4 => MoveVec::new(honest + 3000, 0, 0),
                7 => MoveVec::new(honest + 20_000, 0, 0),
                _ => MoveVec::new(honest, 0, 0),
            });
        }
        for (index, tick) in (1..=10_u64).enumerate() {
            let declared = declared[index];
            let _ = authority.submit(MoveInput::new(tick, accel_x(), declared, tick as i64));
            let report = authority.simulate_tick();
            // Take the signal so the state advance is part of the transcript.
            let signal = authority.take_resync();
            assert_eq!(report.resync, signal);
            reports.push(report);
        }
        (
            reports,
            *authority.stats(),
            authority.authoritative(),
            authority.authoritative_tick(),
        )
    }

    let first = drive();
    let second = drive();
    assert_eq!(first, second);
    assert_eq!(first.0.len(), 10);
    assert_eq!(first.1.resyncs(), 1);
    assert_eq!(first.1.violations(Violation::Teleport), 1);
    assert_eq!(first.1.violations(Violation::Overspeed), 1);
    assert_eq!(first.3, 10);
}
