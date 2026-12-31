//! Unit tests for the `PRSMG1` writer and parser.
//!
//! Kept in their own file so the format module stays within the workspace's
//! 1200-line guidance; the tests exercise the format end to end and share the
//! `rich()` fixture, which is deliberately the busiest legal montage the
//! validator accepts.

use super::*;
use crate::montage::{MAX_NAME_LEN, MAX_SECTIONS};

fn rich() -> MontageAsset {
    let mut montage = MontageAsset::new(
        "swing",
        ClipId::new(7),
        Tick::new(1_200_000),
        Tick::new(10_000),
    );
    let a = montage.push_section(
        MontageSection::new("windup", Tick::new(0), Tick::new(300_000), LoopMode::Once)
            .with_link(1),
    );
    let b = montage.push_section(
        MontageSection::new(
            "strike",
            Tick::new(300_000),
            Tick::new(600_000),
            LoopMode::Once,
        )
        .with_link(2),
    );
    let c = montage.push_section(MontageSection::new(
        "chain",
        Tick::new(600_000),
        Tick::new(1_200_000),
        LoopMode::Loop,
    ));
    montage.sections[b as usize].unaligned_start = true;
    montage.push_slot(SlotBinding::new(
        SlotIndex::new(2),
        SlotAsset::new(ClipId::new(11), Tick::new(600_000))
            .with_rate(2, 3)
            .expect("rate")
            .with_inertialize(InertializeSettings {
                duration: Tick::new(180_000),
                max_duration: Tick::new(600_000),
                min_duration: Tick::new(32_000),
                velocity_threshold: 0.05,
            }),
    ));
    montage.push_transition(TransitionRule::new(
        a,
        c,
        Tick::new(60_000),
        TransitionCondition::on_input("cancel"),
    ));
    montage.push_transition(TransitionRule::new(
        b,
        a,
        Tick::new(60_000),
        TransitionCondition::on_bool("charged", true),
    ));
    montage.push_transition(TransitionRule::new(
        c,
        a,
        Tick::new(30_000),
        TransitionCondition::on_notify("hit"),
    ));
    montage.push_track({
        let mut track = NotifyTrack::new("combat");
        track.push(AnimNotify::new(
            Tick::new(250_000),
            NotifyKind::Gameplay,
            "hit",
        ));
        track.push(
            AnimNotify::new(Tick::new(400_000), NotifyKind::Cosmetic, "spark")
                .with_payload(NotifyPayload::Scalar(-0.0)),
        );
        track.push(
            AnimNotify::new(Tick::new(650_000), NotifyKind::Gameplay, "chain_hit")
                .with_payload(NotifyPayload::Point([1.5, -2.25, 0.0])),
        );
        track.push(
            AnimNotify::new(Tick::new(700_000), NotifyKind::Cosmetic, "cue")
                .with_payload(NotifyPayload::Tag("vfx.slash".into())),
        );
        track
    });
    montage.push_track({
        let mut track = NotifyTrack::new("audio");
        track.push(AnimNotify::new(
            Tick::new(100_000),
            NotifyKind::Cosmetic,
            "swoosh",
        ));
        track
    });
    montage
}

#[test]
fn roundtrip_is_byte_identical() {
    let montage = rich();
    let text = montage.to_text().expect("writes");
    let parsed = MontageAsset::from_text(&text).expect("parses");
    assert_eq!(parsed, montage);
    let again = parsed.to_text().expect("writes");
    assert_eq!(again.as_bytes(), text.as_bytes());
    // A second generation must not drift either.
    let third = MontageAsset::from_text(&again)
        .expect("parses")
        .to_text()
        .expect("writes");
    assert_eq!(third.as_bytes(), text.as_bytes());
}

#[test]
fn rich_fixture_validates_and_keeps_hex_payloads() {
    let text = rich().to_text().expect("writes");
    assert!(
        text.contains("payload=scalar:0x80000000"),
        "negative zero preserved"
    );
    let parsed = MontageAsset::from_text(&text).expect("parses");
    assert!(parsed.validate().is_ok());
    let scalar = &parsed.notify_tracks[0].notifies[1].payload;
    match scalar {
        NotifyPayload::Scalar(value) => assert!(value.is_sign_negative() && *value == 0.0),
        other => panic!("unexpected payload {other:?}"),
    }
    let point = &parsed.notify_tracks[0].notifies[2].payload;
    assert_eq!(point, &NotifyPayload::Point([1.5, -2.25, 0.0]));
}

#[test]
fn canonical_text_is_stable_and_readable() {
    let text = rich().to_text().expect("writes");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], MAGIC);
    assert_eq!(
        lines[1],
        "montage name=swing clip=7 duration=1200000 frame=10000"
    );
    assert!(lines[2].starts_with(
        "section id=0 name=windup start=0 end=300000 loop=once align=frame fallback=-"
    ));
    assert!(lines.contains(&"link section=0 target=1"));
    assert!(lines[3].contains("align=free"));
    assert_eq!(lines[lines.len() - 1], "end");
}

#[test]
fn header_and_terminator_are_enforced() {
    assert_eq!(
        MontageAsset::from_text("PRSMG2\nend\n").unwrap_err(),
        AuthoringError::Header
    );
    assert_eq!(
        MontageAsset::from_text("").unwrap_err(),
        AuthoringError::Truncated { line: 1 }
    );
    let text = rich().to_text().expect("writes");
    let without_end = text.replace("end\n", "");
    assert!(matches!(
        MontageAsset::from_text(&without_end),
        Err(AuthoringError::Truncated { .. })
    ));
    let without_newline = text.trim_end_matches('\n').to_string() + "\n";
    let mut truncated = text.clone();
    truncated.pop();
    assert!(matches!(
        MontageAsset::from_text(&truncated),
        Err(AuthoringError::Truncated { .. })
    ));
    assert!(MontageAsset::from_text(&without_newline).is_ok());
}

#[test]
fn unknown_record_is_rejected() {
    let text = rich().to_text().expect("writes");
    let broken = text.replace("end\n", "bogus a=1\n");
    assert!(matches!(
        MontageAsset::from_text(&broken),
        Err(AuthoringError::UnknownRecord { name }) if &*name == "bogus"
    ));
}

#[test]
fn unknown_key_is_rejected() {
    let text = rich().to_text().expect("writes");
    let broken = text.replacen("name=swing", "name=swing extra=1", 1);
    assert_eq!(
        MontageAsset::from_text(&broken).unwrap_err(),
        AuthoringError::UnknownKey {
            key: "extra".into()
        }
    );
}

#[test]
fn duplicate_key_is_rejected() {
    let text = rich().to_text().expect("writes");
    let broken = text.replacen("montage name=swing", "montage name=swing name=other", 1);
    assert_eq!(
        MontageAsset::from_text(&broken).unwrap_err(),
        AuthoringError::DuplicateKey { key: "name".into() }
    );
}

#[test]
fn missing_field_is_rejected() {
    let text = rich().to_text().expect("writes");
    let broken = text.replacen(" duration=1200000", "", 1);
    assert_eq!(
        MontageAsset::from_text(&broken).unwrap_err(),
        AuthoringError::MissingField { key: "duration" }
    );
}

#[test]
fn non_canonical_numbers_are_rejected() {
    for number in ["+1", "007", "-0", "1_0", "0x10", "", "99999999999999999999"] {
        let text = format!("{MAGIC}\nmontage name=a clip=1 duration={number} frame=1\nend\n");
        assert!(
            MontageAsset::from_text(&text).is_err(),
            "accepted {number:?}"
        );
    }
    // Out of range for the field width.
    let text = format!("{MAGIC}\nmontage name=a clip=4294967296 duration=1 frame=1\nend\n");
    assert!(matches!(
        MontageAsset::from_text(&text),
        Err(AuthoringError::Number { key: "clip", .. })
    ));
}

#[test]
fn record_order_is_enforced() {
    let text = format!("{MAGIC}\nend\nmontage name=a clip=1 duration=1 frame=1\n");
    assert!(matches!(
        MontageAsset::from_text(&text),
        Err(AuthoringError::TrailingGarbage { line: 3 })
    ));
    let text = format!(
        "{MAGIC}\nmontage name=a clip=1 duration=10 frame=1\nlink section=0 target=0\nend\n"
    );
    assert!(matches!(
        MontageAsset::from_text(&text),
        Err(AuthoringError::UnknownSection { .. })
    ));
    let text = format!(
        "{MAGIC}\nmontage name=a clip=1 duration=10 frame=1\nsection id=1 name=a start=0 end=1 loop=once align=frame fallback=-\nend\n"
    );
    assert!(matches!(
        MontageAsset::from_text(&text),
        Err(AuthoringError::RecordOrder {
            record: "section",
            index: 1
        })
    ));
    let text = format!("{MAGIC}\ntrack id=0 name=a\nend\n");
    assert!(matches!(
        MontageAsset::from_text(&text),
        Err(AuthoringError::RecordOrder {
            record: "montage",
            ..
        })
    ));
}

#[test]
fn trailing_garbage_after_end_is_rejected() {
    let text = rich().to_text().expect("writes");
    let broken = text.clone() + "montage name=x clip=1 duration=1 frame=1\n";
    assert!(matches!(
        MontageAsset::from_text(&broken),
        Err(AuthoringError::TrailingGarbage { .. })
    ));
    let broken = text + "\n";
    assert!(matches!(
        MontageAsset::from_text(&broken),
        Err(AuthoringError::TrailingGarbage { .. })
    ));
}

#[test]
fn line_and_count_limits_hold() {
    let mut text = String::from(MAGIC);
    text.push('\n');
    for _ in 0..=MAX_TEXT_LINES {
        text.push_str("end\n");
    }
    assert!(matches!(
        MontageAsset::from_text(&text),
        Err(AuthoringError::Limit { what: "lines", .. })
    ));
    let long = format!("{MAGIC}\nmontage name={}\nend\n", "x".repeat(600));
    assert!(matches!(
        MontageAsset::from_text(&long),
        Err(AuthoringError::Limit {
            what: "line_bytes",
            ..
        })
    ));
    let _ = MAX_SECTIONS;
    let _ = MAX_NAME_LEN;
}

#[test]
fn invalid_tokens_and_conditions_are_rejected() {
    for condition in [
        "on_notify:",
        "on_notify:bad name",
        "on_bool:charged:2",
        "on_bool:charged",
        "on_end:extra",
        "on_tick:1",
        "on_notify:a:b",
    ] {
        let text = format!(
            "{MAGIC}\nmontage name=a clip=1 duration=10 frame=1\nsection id=0 name=a start=0 end=10 loop=once align=frame fallback=-\ntransition from=0 to=0 duration=1 cond={condition}\nend\n"
        );
        assert!(
            MontageAsset::from_text(&text).is_err(),
            "accepted {condition:?}"
        );
    }
    let text = format!(
        "{MAGIC}\nmontage name=a clip=1 duration=10 frame=1\nsection id=0 name=a start=0 end=10 loop=once align=frame fallback=-\ntransition from=0 to=0 duration=1 cond=on_end\nend\n"
    );
    assert!(MontageAsset::from_text(&text).is_ok());
}

#[test]
fn payload_variants_roundtrip() {
    let payloads = [
        NotifyPayload::Empty,
        NotifyPayload::Scalar(0.05),
        NotifyPayload::Scalar(-0.0),
        NotifyPayload::Point([0.0, f32::MIN_POSITIVE, 1234.5]),
        NotifyPayload::Tag("sfx.hit".into()),
    ];
    for payload in payloads {
        let text = payload_text(&payload).expect("writes");
        assert_eq!(parse_payload(&text).expect("parses"), payload);
    }
    for bad in [
        "scalar:0x7f800000",
        "scalar:0xff800000",
        "scalar:0x7fc00000",
        "point:0x3f800000,0x3f800000",
        "tag:bad name",
        "empty:1",
        "scalar:0X3F800000",
    ] {
        assert!(parse_payload(bad).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn writer_refuses_non_finite_payloads() {
    let mut montage = rich();
    montage.notify_tracks[0].notifies[0].payload = NotifyPayload::Scalar(f32::INFINITY);
    assert_eq!(
        montage.to_text().unwrap_err(),
        AuthoringError::NonFinite {
            field: "notify.payload"
        }
    );
}

#[test]
fn malformed_corpus_maps_to_stable_codes() {
    let good = rich().to_text().expect("writes");
    let mut cases: Vec<(String, &'static str)> = alloc::vec![
        (String::new(), "AUTH_PARSE_TRUNCATED"),
        (String::from("PRSMG2\nend\n"), "AUTH_PARSE_HEADER"),
        (good.replace("end\n", ""), "AUTH_PARSE_TRUNCATED"),
        (
            good.clone() + "montage name=x clip=1 duration=1 frame=1\n",
            "AUTH_PARSE_TRAILING_GARBAGE"
        ),
        (good.replace("end\n", "bogus a=1\n"), "AUTH_PARSE_RECORD"),
        (
            good.replacen("name=swing", "name=swing extra=1", 1),
            "AUTH_PARSE_UNKNOWN_KEY"
        ),
        (
            good.replacen("montage name=swing", "montage name=swing name=x", 1),
            "AUTH_PARSE_DUPLICATE_KEY"
        ),
        (
            good.replacen(" duration=1200000", "", 1),
            "AUTH_PARSE_MISSING_FIELD"
        ),
        (
            good.replacen("duration=1200000", "duration=+1200000", 1),
            "AUTH_PARSE_NUMBER"
        ),
        (
            good.replacen("duration=1200000", "duration=99999999999999999999", 1),
            "AUTH_PARSE_NUMBER"
        ),
        (
            good.replacen("duration=1200000", "duration=007", 1),
            "AUTH_PARSE_NUMBER"
        ),
        (
            good.replacen("clip=7", "clip=99999999999", 1),
            "AUTH_PARSE_NUMBER"
        ),
        (
            good.replacen("loop=once", "loop=pingpong", 1),
            "AUTH_INVALID_TOKEN"
        ),
        (
            good.replacen("payload=scalar:0x80000000", "payload=scalar:0x7fc00000", 1),
            "AUTH_NON_FINITE"
        ),
        (
            good.replacen(
                "montage name=swing",
                &alloc::format!("montage name={}", "x".repeat(600)),
                1
            ),
            "AUTH_LIMIT_EXCEEDED"
        ),
    ];
    let mut many = String::from("PRSMG1\n");
    for _ in 0..=MAX_TEXT_LINES {
        many.push_str("end\n");
    }
    cases.push((many, "AUTH_LIMIT_EXCEEDED"));

    for (text, expected) in cases {
        let error = MontageAsset::from_text(&text)
            .err()
            .unwrap_or_else(|| panic!("accepted malformed asset expecting {expected}"));
        assert_eq!(
            error.code(),
            expected,
            "wrong code for malformed asset: {error}"
        );
    }
}

#[test]
fn pristine_text_parses_and_validates() {
    let text = rich().to_text().expect("writes");
    let asset = MontageAsset::from_text(&text).expect("parses");
    assert!(asset.validate().is_ok());
    assert_eq!(asset.to_text().expect("writes"), text);
}
