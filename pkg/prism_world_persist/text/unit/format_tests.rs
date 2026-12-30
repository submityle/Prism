//! Version semantics of the on-disk archive formats.
//!
//! The tests here pin the three-way contract every reader relies on: the
//! current version, the readable window, and the unreadable versions — split
//! into "too old" and "written by a newer build", because those two demand
//! opposite responses (reject, or migrate) and a guess would be unrecoverable.
//!
//! The frame-level cases below build their inputs from the real encoders and
//! then rewrite only the header words the version bump moved, so the bytes fed
//! to the decoder are exactly the bytes a historical writer produced.

use std::error::Error;

use super::{
    FormatError, FormatTag, FormatVersion, UnsupportedVersion, VersionRange, VersionRejection,
    VersionVerdict,
};

use crate::archive_fixtures::{
    current_scene_frame, legacy_scene_frame, legacy_snapshot_frame, sample_scene, scene_frame_at,
    snapshot_frame_at, LEGACY_SNAPSHOT_KIND,
};
use crate::{
    decode_scene_frame_versioned, decode_snapshot, decode_snapshot_frame, encode_snapshot,
    CodecError, FieldId, FieldOverride, OverrideDelta, OverrideValue, PersistentId,
    SceneSegmentBudget, SceneSegmentError, Snapshot, WorldState,
};

/// Result of one test body.
type TestResult = Result<(), Box<dyn Error>>;

fn check(condition: bool, message: &str) -> TestResult {
    if condition {
        Ok(())
    } else {
        Err(std::io::Error::other(message.to_string()).into())
    }
}

/// Wraps a codec error, which carries no `Error` impl of its own.
fn codec<T>(result: Result<T, CodecError>) -> Result<T, Box<dyn Error>> {
    result.map_err(|error| std::io::Error::other(std::format!("{error:?}")).into())
}

/// Wraps a scene-segment error the same way.
fn scene_error<T>(result: Result<T, SceneSegmentError>) -> Result<T, Box<dyn Error>> {
    result.map_err(|error| std::io::Error::other(std::format!("{error:?}")).into())
}

fn sample_state() -> WorldState {
    let mut state = WorldState::new();
    let delta = OverrideDelta::new(vec![
        FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Integer(17),
        },
        FieldOverride {
            field: FieldId(2),
            value: OverrideValue::Boolean(true),
        },
    ])
    .expect("valid delta");
    state.apply_delta(PersistentId(1), &delta);
    state
}

fn sample_snapshot() -> Snapshot {
    Snapshot::new(4, sample_state())
}

#[test]
fn policies_pin_current_version_and_readable_window() -> TestResult {
    let snapshot = FormatTag::Snapshot.policy();
    let scene = FormatTag::Scene.policy();

    check(
        snapshot.current() == FormatVersion::new(2),
        "snapshot current",
    )?;
    check(
        snapshot.min_readable() == FormatVersion::FIRST,
        "snapshot floor",
    )?;
    check(scene.current() == FormatVersion::new(2), "scene current")?;
    check(scene.min_readable() == FormatVersion::FIRST, "scene floor")?;
    check(
        snapshot.readable() == VersionRange::new(FormatVersion::FIRST, FormatVersion::new(2)),
        "readable window",
    )?;
    check(snapshot.readable().len() == 2, "readable length")?;
    check(!snapshot.readable().is_empty(), "readable not empty")?;
    check(snapshot.is_writable(FormatVersion::new(2)), "writes v2")?;
    check(
        !snapshot.is_writable(FormatVersion::FIRST),
        "does not write v1",
    )?;
    check(FormatTag::Snapshot.label() == "snapshot", "snapshot label")?;
    check(FormatTag::Scene.label() == "scene segment", "scene label")?;
    Ok(())
}

#[test]
fn classify_separates_current_readable_too_old_and_newer() -> TestResult {
    let policy = FormatTag::Snapshot.policy();

    check(
        policy.classify(FormatVersion::new(2)) == VersionVerdict::Current,
        "v2 is current",
    )?;
    check(
        policy.classify(FormatVersion::new(1)) == VersionVerdict::Readable,
        "v1 is readable",
    )?;
    check(
        policy.classify(FormatVersion::new(0)) == VersionVerdict::TooOld,
        "v0 is too old",
    )?;
    check(
        policy.classify(FormatVersion::new(9)) == VersionVerdict::FromNewer,
        "v9 is from a newer build",
    )?;
    check(
        policy.classify(FormatVersion::FIRST).is_readable(),
        "v1 readable",
    )?;
    check(
        !policy.classify(FormatVersion::new(9)).is_readable(),
        "v9 unreadable",
    )?;

    check(
        policy.rejection(FormatVersion::FIRST).is_none(),
        "v1 accepted",
    )?;
    check(
        policy.rejection(FormatVersion::new(2)).is_none(),
        "v2 accepted",
    )?;
    let too_old = policy
        .rejection(FormatVersion::new(0))
        .ok_or("v0 must be rejected")?;
    check(too_old.reason() == VersionRejection::TooOld, "v0 reason")?;
    let newer = policy
        .rejection(FormatVersion::new(3))
        .ok_or("v3 must be rejected")?;
    check(newer.reason() == VersionRejection::FromNewer, "v3 reason")?;
    check(newer.found() == FormatVersion::new(3), "found version")?;
    check(
        newer.supported() == VersionRange::new(FormatVersion::FIRST, FormatVersion::new(2)),
        "supported range",
    )?;
    check(newer.tag() == FormatTag::Snapshot, "tag")?;
    Ok(())
}

#[test]
fn check_reports_format_error_with_reason() -> TestResult {
    let policy = FormatTag::Scene.policy();
    check(
        policy.check(FormatVersion::FIRST) == Ok(VersionVerdict::Readable),
        "v1 accepted",
    )?;
    let error = policy
        .check(FormatVersion::new(7))
        .err()
        .ok_or("v7 must be rejected")?;
    let unsupported = error.unsupported().ok_or("unsupported detail")?;
    check(
        unsupported.reason() == VersionRejection::FromNewer,
        "reason",
    )?;
    check(error.tag() == FormatTag::Scene, "error tag")?;
    Ok(())
}

#[test]
fn unsupported_version_message_names_old_and_newer_cases() -> TestResult {
    let supported = VersionRange::new(FormatVersion::FIRST, FormatVersion::new(2));
    let newer = UnsupportedVersion::new(
        FormatTag::Snapshot,
        FormatVersion::new(3),
        supported,
        VersionRejection::FromNewer,
    );
    let text = std::format!("{newer}");
    check(
        text.contains("snapshot format v3 is not supported"),
        "names artifact and version",
    )?;
    check(text.contains("newer Prism build"), "says newer build")?;
    check(text.contains("v1..=v2"), "names supported window")?;

    let old = UnsupportedVersion::new(
        FormatTag::Scene,
        FormatVersion::new(0),
        supported,
        VersionRejection::TooOld,
    );
    let text = std::format!("{old}");
    check(text.contains("older than"), "says too old")?;
    check(
        text.contains("scene segment format v0"),
        "names scene version",
    )?;

    let not_writable = FormatError::NotWritable {
        tag: FormatTag::Snapshot,
        requested: FormatVersion::FIRST,
        current: FormatVersion::new(2),
    };
    let text = std::format!("{not_writable}");
    check(text.contains("v1"), "names requested version")?;
    check(
        not_writable.unsupported().is_none(),
        "not an unsupported error",
    )?;
    Ok(())
}

#[test]
fn version_ranges_and_versions_are_total() -> TestResult {
    let range = VersionRange::new(FormatVersion::FIRST, FormatVersion::new(3));
    check(range.len() == 3, "length")?;
    check(range.contains(FormatVersion::new(2)), "contains v2")?;
    check(!range.contains(FormatVersion::new(4)), "excludes v4")?;
    check(std::format!("{range}") == "v1..=v3", "range display")?;
    check(
        VersionRange::new(FormatVersion::new(2), FormatVersion::new(1)).is_empty(),
        "inverted range is empty",
    )?;
    check(
        FormatVersion::new(3).next() == Some(FormatVersion::new(4)),
        "next",
    )?;
    check(
        FormatVersion::new(3).previous() == Some(FormatVersion::new(2)),
        "previous",
    )?;
    check(
        FormatVersion::FIRST.previous().is_none(),
        "no version below v1",
    )?;
    check(FormatVersion::new(u16::MAX).next().is_none(), "no overflow")?;
    check(
        std::format!("{}", FormatVersion::new(2)) == "v2",
        "version display",
    )?;
    Ok(())
}

#[test]
fn legacy_snapshot_frame_reads_as_first_version() -> TestResult {
    let snapshot = sample_snapshot();
    let legacy = legacy_snapshot_frame(&snapshot);
    check(&legacy[..4] == b"PWP1", "legacy magic")?;
    check(legacy[4] == LEGACY_SNAPSHOT_KIND, "legacy kind")?;

    let frame = codec(decode_snapshot_frame(&legacy))?;
    check(frame.version() == FormatVersion::FIRST, "reports v1")?;
    check(frame.snapshot() == &snapshot, "payload preserved")?;

    let plain = codec(decode_snapshot(&legacy))?;
    check(plain == snapshot, "legacy decodes without version")?;
    check(
        codec(decode_snapshot(&current_snapshot_bytes(&snapshot)))? == snapshot,
        "current decodes too",
    )?;
    Ok(())
}

fn current_snapshot_bytes(snapshot: &Snapshot) -> Vec<u8> {
    encode_snapshot(snapshot).expect("encode current snapshot")
}

#[test]
fn current_snapshot_frame_declares_current_version() -> TestResult {
    let snapshot = sample_snapshot();
    let bytes = current_snapshot_bytes(&snapshot);
    let frame = codec(decode_snapshot_frame(&bytes))?;
    check(
        frame.version() == FormatTag::Snapshot.current(),
        "reports v2",
    )?;
    check(frame.snapshot() == &snapshot, "payload preserved")?;
    Ok(())
}

#[test]
fn snapshot_from_newer_build_is_refused_not_downgraded() -> TestResult {
    let snapshot = sample_snapshot();
    let newer = snapshot_frame_at(&snapshot, 3);
    match decode_snapshot_frame(&newer) {
        Err(CodecError::UnsupportedVersion(unsupported)) => {
            check(
                unsupported.reason() == VersionRejection::FromNewer,
                "reason",
            )?;
            check(unsupported.found() == FormatVersion::new(3), "found")?;
            check(unsupported.tag() == FormatTag::Snapshot, "tag")?;
        }
        other => return Err(std::format!("unexpected result: {other:?}").into()),
    }
    check(
        decode_snapshot(&newer).is_err(),
        "plain decode also refuses",
    )?;

    let ancient = snapshot_frame_at(&snapshot, 0);
    match decode_snapshot_frame(&ancient) {
        Err(CodecError::UnsupportedVersion(unsupported)) => {
            check(unsupported.reason() == VersionRejection::TooOld, "too old")?;
        }
        other => return Err(std::format!("unexpected result: {other:?}").into()),
    }
    Ok(())
}

#[test]
fn scene_marker_dispatches_legacy_and_current_frames() -> TestResult {
    let scene = sample_scene(5);
    let budget = SceneSegmentBudget::DEFAULT;

    let legacy = legacy_scene_frame(&scene);
    check(&legacy[..4] == b"PWS1", "legacy marker")?;
    let (decoded, version) = scene_error(decode_scene_frame_versioned(&legacy, budget))?;
    check(decoded == scene, "legacy scene preserved")?;
    check(version == FormatVersion::FIRST, "reports v1")?;

    let current = current_scene_frame(&scene);
    check(&current[..4] == b"PWS2", "current marker")?;
    let (decoded, version) = scene_error(decode_scene_frame_versioned(&current, budget))?;
    check(decoded == scene, "current scene preserved")?;
    check(version == FormatTag::Scene.current(), "reports v2")?;
    Ok(())
}

#[test]
fn scene_from_newer_build_is_refused_not_downgraded() -> TestResult {
    let scene = sample_scene(6);
    let newer = scene_frame_at(&scene, 3);
    match decode_scene_frame_versioned(&newer, SceneSegmentBudget::DEFAULT) {
        Err(SceneSegmentError::UnsupportedVersion(unsupported)) => {
            check(
                unsupported.reason() == VersionRejection::FromNewer,
                "reason",
            )?;
            check(unsupported.found() == FormatVersion::new(3), "found")?;
            check(unsupported.tag() == FormatTag::Scene, "tag")?;
        }
        other => return Err(std::format!("unexpected result: {other:?}").into()),
    }
    Ok(())
}

#[test]
fn legacy_scene_version_byte_other_than_one_is_refused() -> TestResult {
    let scene = sample_scene(7);
    let mut bytes = legacy_scene_frame(&scene);
    bytes[4] = 2;
    match decode_scene_frame_versioned(&bytes, SceneSegmentBudget::DEFAULT) {
        Err(SceneSegmentError::UnsupportedVersion(unsupported)) => {
            check(
                unsupported.reason() == VersionRejection::FromNewer,
                "reason",
            )?;
            check(unsupported.found() == FormatVersion::new(2), "found")?;
        }
        other => return Err(std::format!("unexpected result: {other:?}").into()),
    }
    Ok(())
}

#[test]
fn unknown_scene_marker_is_a_magic_error() -> TestResult {
    let scene = sample_scene(8);
    let mut bytes = current_scene_frame(&scene);
    bytes[..4].copy_from_slice(b"PWX9");
    match decode_scene_frame_versioned(&bytes, SceneSegmentBudget::DEFAULT) {
        Err(SceneSegmentError::InvalidMagic) => Ok(()),
        other => Err(std::format!("unexpected result: {other:?}").into()),
    }
}
