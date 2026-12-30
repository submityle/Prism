//! Format-version migration of a committed world archive.
//!
//! Each test drives the real store against the real filesystem, starting from a
//! hand-written version-1 archive (see `archive_fixtures`). The invariants under
//! test are the ones a migration path owes its callers:
//!
//! * a migrated archive is byte-identical to one written directly at the current
//!   version, and the old generation is never rewritten in place;
//! * a rejected migration — a missing step, a failing step, a budget one unit
//!   short, an archive from a newer build — leaves the directory byte-for-byte
//!   unchanged;
//! * the in-memory result of a migration is a *staged* archive, a type that
//!   cannot be presented as a commit.

use std::error::Error;
use std::fs;

use super::{
    ArchivePhase, ArchiveShape, ArchiveState, ArchiveVersions, CommittedArchive, InvariantKind,
    MigrationBudget, MigrationError, MigrationLimit, MigrationOutcome, MigrationRegistry,
    MigrationStep, StagedArchive,
};
use crate::archive_fixtures::{
    current_scene_frame, current_snapshot_frame, sample_scene, scene_frame_at, snapshot_frame_at,
    write_generation, write_legacy_archive, DirSnapshot, Scratch,
};
use crate::{
    CheckpointError, CheckpointStore, FieldId, FieldOverride, FormatError, FormatTag,
    FormatVersion, OverrideDelta, OverrideValue, PersistentId, Snapshot, VersionRejection,
    WorldState,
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

/// Builds a small state so a fixture archive is never empty.
fn sample_state() -> WorldState {
    let mut state = WorldState::new();
    let delta = OverrideDelta::new(vec![
        FieldOverride {
            field: FieldId(1),
            value: OverrideValue::Integer(17),
        },
        FieldOverride {
            field: FieldId(2),
            value: OverrideValue::Bytes(vec![1, 2, 3]),
        },
    ])
    .expect("valid delta");
    state.apply_delta(PersistentId(1), &delta);
    state
}

fn sample_snapshot(sequence: u64) -> Snapshot {
    Snapshot::new(sequence, sample_state())
}

/// A step that always fails, standing in for an injected mid-chain fault.
struct FailingStep {
    tag: FormatTag,
    from: FormatVersion,
    to: FormatVersion,
}

impl MigrationStep for FailingStep {
    fn artifact(&self) -> FormatTag {
        self.tag
    }

    fn source_version(&self) -> FormatVersion {
        self.from
    }

    fn target_version(&self) -> FormatVersion {
        self.to
    }

    fn migrate(&self, _state: &ArchiveState) -> Result<ArchiveState, MigrationError> {
        Err(MigrationError::InvariantFailed {
            kind: InvariantKind::FrameRoundTrip,
            tag: self.tag,
        })
    }
}

/// Wraps a migration error, which carries no `Error` impl of its own.
fn migration<T>(result: Result<T, MigrationError>) -> Result<T, Box<dyn Error>> {
    result.map_err(|error| std::io::Error::other(std::format!("{error:?}")).into())
}

/// Marker implemented only for the committed half of the typestate.
///
/// `accepts_committed` therefore accepts a [`CommittedArchive`] and rejects a
/// [`StagedArchive`] at compile time: a staged migration cannot be passed where
/// a commit is required.
trait CommitMarker {}

impl CommitMarker for CommittedArchive {}

fn accepts_committed<T: CommitMarker>(_committed: &T) {}

#[test]
fn legacy_archive_migrates_to_byte_identical_current_generation() -> TestResult {
    let scratch = Scratch::new("migrate-identical");
    let scene = sample_scene(3);
    let snapshot = sample_snapshot(3);
    write_legacy_archive(&scratch, 3, &snapshot, Some(&scene));

    let old_generation = fs::read(scratch.generation_path(1))?;
    let store = CheckpointStore::new(scratch.base());

    let loaded = store.load()?.ok_or("legacy archive must load")?;
    check(
        loaded.snapshot_version() == FormatVersion::FIRST,
        "legacy snapshot reports v1",
    )?;
    check(
        loaded.scene_version() == Some(FormatVersion::FIRST),
        "legacy scene reports v1",
    )?;
    check(
        !loaded.versions().is_current(),
        "legacy archive is not current",
    )?;

    let outcome = store.migrate(MigrationBudget::default_limits())?;
    let committed = outcome.committed().ok_or("migration must commit")?;
    check(committed.generation() == 2, "writes the next generation")?;
    check(committed.sequence() == 3, "keeps the sequence")?;

    let mut expected = current_snapshot_frame(&snapshot);
    expected.extend_from_slice(&current_scene_frame(&scene));
    let written = fs::read(scratch.generation_path(2))?;
    check(
        written == expected,
        "migrated generation is byte-identical to a direct current write",
    )?;
    check(
        committed.bytes_written() == expected.len() as u64,
        "reports the encoded length",
    )?;
    check(
        fs::read(scratch.generation_path(1))? == old_generation,
        "old generation is never rewritten in place",
    )?;

    let reloaded = store.load()?.ok_or("migrated archive must load")?;
    check(reloaded.versions().is_current(), "archive is current now")?;
    check(reloaded.snapshot() == &snapshot, "state survives migration")?;
    check(reloaded.scene() == Some(&scene), "scene survives migration")?;
    check(reloaded.generation() == 2, "new generation is committed")?;
    check(
        scratch.entries()
            == vec![
                "world.ckpt.g1".to_string(),
                "world.ckpt.g2".to_string(),
                "world.ckpt.manifest".to_string(),
            ],
        "both generations are retained",
    )?;
    Ok(())
}

#[test]
fn dry_run_plans_the_chain_and_writes_nothing() -> TestResult {
    let scratch = Scratch::new("migrate-dry-run");
    let scene = sample_scene(5);
    write_legacy_archive(&scratch, 5, &sample_snapshot(5), Some(&scene));
    let before = DirSnapshot::capture(scratch.path());
    let store = CheckpointStore::new(scratch.base());

    let plan = store.migrate_dry_run(MigrationBudget::default_limits())?;
    check(plan.steps().len() == 2, "one step per artifact")?;
    check(
        plan.targets() == ArchiveVersions::new(FormatVersion::new(2), Some(FormatVersion::new(2))),
        "targets are the current versions",
    )?;
    check(plan.usage().steps() == 2, "usage counts the steps")?;
    check(!plan.is_empty(), "plan is not empty")?;
    check(
        before.difference(scratch.path()).is_empty(),
        "dry run must not touch the directory",
    )?;

    let outcome = store.migrate(MigrationBudget::default_limits())?;
    check(!outcome.is_noop(), "migration wrote a generation")?;
    check(
        !before.difference(scratch.path()).is_empty(),
        "the real migration does write",
    )?;
    Ok(())
}

#[test]
fn missing_step_blocks_a_jump_and_writes_nothing() -> TestResult {
    let scratch = Scratch::new("migrate-missing-step");
    write_legacy_archive(&scratch, 2, &sample_snapshot(2), None);
    let before = DirSnapshot::capture(scratch.path());

    let registry = MigrationRegistry::with_standard_steps();
    let source = ArchiveVersions::new(FormatVersion::FIRST, None);
    let targets = ArchiveVersions::new(FormatVersion::new(3), None);
    let shape = ArchiveShape::new(1, 2, 0, 0, 0);
    match registry.plan_to(source, targets, shape, MigrationBudget::default_limits()) {
        Err(MigrationError::MissingStep {
            tag,
            from,
            to,
            expected_next,
        }) => {
            check(
                tag == FormatTag::Snapshot,
                "jump is refused on the snapshot",
            )?;
            check(from == FormatVersion::new(2), "chain stopped after v2")?;
            check(to == FormatVersion::new(3), "target was v3")?;
            check(
                expected_next == FormatVersion::new(3),
                "the missing edge is v2 -> v3",
            )?;
        }
        other => {
            return Err(std::format!("unexpected plan result: {other:?}").into());
        }
    }
    check(
        before.difference(scratch.path()).is_empty(),
        "a refused plan writes nothing",
    )?;
    let store = CheckpointStore::new(scratch.base());
    check(
        store
            .load()?
            .ok_or("archive still loads")?
            .snapshot_version()
            == FormatVersion::FIRST,
        "archive still at v1",
    )?;
    Ok(())
}

#[test]
fn failed_step_leaves_generation_and_manifest_byte_identical() -> TestResult {
    let scratch = Scratch::new("migrate-failed-step");
    write_legacy_archive(&scratch, 4, &sample_snapshot(4), None);
    let before = DirSnapshot::capture(scratch.path());

    let mut registry = MigrationRegistry::new();
    migration(registry.register(Box::new(FailingStep {
        tag: FormatTag::Snapshot,
        from: FormatVersion::FIRST,
        to: FormatVersion::new(2),
    })))?;

    let store = CheckpointStore::new(scratch.base());
    match store.migrate_with(&registry, MigrationBudget::default_limits()) {
        Err(CheckpointError::Migration(MigrationError::InvariantFailed { kind, tag })) => {
            check(kind == InvariantKind::FrameRoundTrip, "failure kind")?;
            check(tag == FormatTag::Snapshot, "failure tag")?;
        }
        other => {
            return Err(std::format!("unexpected migration result: {other:?}").into());
        }
    }
    let difference = before.difference(scratch.path());
    check(
        difference.is_empty(),
        &std::format!("a failed step must not write: {difference:?}"),
    )?;
    Ok(())
}

#[test]
fn archive_from_newer_build_is_refused_and_not_downgraded() -> TestResult {
    let scratch = Scratch::new("migrate-newer");
    let snapshot = sample_snapshot(6);
    let scene = sample_scene(6);
    let mut bytes = snapshot_frame_at(&snapshot, 3);
    bytes.extend_from_slice(&scene_frame_at(&scene, 3));
    write_generation(&scratch, 1, 6, &bytes);
    let before = DirSnapshot::capture(scratch.path());

    let store = CheckpointStore::new(scratch.base());
    match store.load() {
        Err(CheckpointError::Format(FormatError::Unsupported(unsupported))) => {
            check(
                unsupported.reason() == VersionRejection::FromNewer,
                "the archive is from a newer build",
            )?;
            check(unsupported.found() == FormatVersion::new(3), "found v3")?;
            check(unsupported.tag() == FormatTag::Snapshot, "snapshot refused")?;
            let text = std::format!("{unsupported}");
            check(
                text.contains("newer Prism build"),
                "message says newer build",
            )?;
            check(
                text.contains("not downgraded"),
                "message refuses to downgrade",
            )?;
        }
        other => {
            return Err(std::format!("unexpected load result: {other:?}").into());
        }
    }
    // A save must not silently replace the newer archive with an older one.
    match store.save(&snapshot) {
        Err(CheckpointError::Format(_)) => {}
        other => {
            return Err(std::format!("unexpected save result: {other:?}").into());
        }
    }
    let difference = before.difference(scratch.path());
    check(
        difference.is_empty(),
        &std::format!("a newer archive must not be rewritten: {difference:?}"),
    )?;
    Ok(())
}

#[test]
fn staged_migration_is_not_a_commit() -> TestResult {
    let scratch = Scratch::new("migrate-staged");
    write_legacy_archive(&scratch, 7, &sample_snapshot(7), None);
    let before = DirSnapshot::capture(scratch.path());
    let store = CheckpointStore::new(scratch.base());
    let registry = MigrationRegistry::with_standard_steps();

    let loaded = store.load()?.ok_or("legacy archive must load")?;
    let state = ArchiveState::new(loaded.snapshot().clone(), loaded.scene().cloned());
    let shape = ArchiveShape::of(&state);
    let plan =
        migration(registry.plan(loaded.versions(), shape, MigrationBudget::default_limits()))?;
    let staged: StagedArchive =
        migration(registry.execute(&state, &plan, shape, MigrationBudget::default_limits()))?;

    check(
        !StagedArchive::COMMITTED,
        "a staged archive is not a commit",
    )?;
    check(
        CommittedArchive::COMMITTED,
        "a committed archive is a commit",
    )?;
    check(
        staged.versions().is_current(),
        "the staged archive already reports current versions",
    )?;
    check(
        staged.snapshot() == loaded.snapshot(),
        "the staged archive holds the migrated state",
    )?;
    check(
        before.difference(scratch.path()).is_empty(),
        "applying steps in memory writes nothing",
    )?;

    // Only a real commit can be handed to code that demands one; passing
    // `staged` to `accepts_committed` would not compile.
    let outcome = store.migrate(MigrationBudget::default_limits())?;
    let committed = outcome.committed().ok_or("migration must commit")?;
    accepts_committed(committed);
    Ok(())
}

#[test]
fn budget_one_unit_short_fails_closed_before_any_write() -> TestResult {
    let scratch = Scratch::new("migrate-budget");
    let scene = sample_scene(8);
    let snapshot = sample_snapshot(8);
    write_legacy_archive(&scratch, 8, &snapshot, Some(&scene));
    let before = DirSnapshot::capture(scratch.path());
    let store = CheckpointStore::new(scratch.base());
    let limits = MigrationBudget::default_limits();

    let plan = store.migrate_dry_run(limits)?;
    let usage = plan.usage();
    check(usage.steps() == 2, "two steps planned")?;

    let short_steps =
        MigrationBudget::new(usage.steps() - 1, limits.max_work(), limits.max_bytes());
    match store.migrate_dry_run(short_steps) {
        Err(CheckpointError::Migration(MigrationError::BudgetExceeded {
            limit,
            used,
            allowed,
        })) => {
            check(limit == MigrationLimit::Steps, "step budget")?;
            check(used == usage.steps(), "used steps")?;
            check(allowed == usage.steps() - 1, "allowed steps")?;
        }
        other => {
            return Err(std::format!("unexpected step budget result: {other:?}").into());
        }
    }

    let short_work = MigrationBudget::new(limits.max_steps(), usage.work() - 1, limits.max_bytes());
    match store.migrate_dry_run(short_work) {
        Err(CheckpointError::Migration(MigrationError::BudgetExceeded { limit, .. })) => {
            check(limit == MigrationLimit::Work, "work budget")?;
        }
        other => {
            return Err(std::format!("unexpected work budget result: {other:?}").into());
        }
    }

    // The write-stage byte budget is checked against the real encoded length,
    // not the planning estimate, and still before the first write.
    let mut expected = current_snapshot_frame(&snapshot);
    expected.extend_from_slice(&current_scene_frame(&scene));
    let real_bytes = expected.len() as u64;
    let short_bytes = MigrationBudget::new(limits.max_steps(), limits.max_work(), real_bytes - 1);
    match store.migrate(short_bytes) {
        Err(CheckpointError::Migration(MigrationError::BudgetExceeded {
            limit,
            used,
            allowed,
        })) => {
            check(limit == MigrationLimit::Bytes, "byte budget")?;
            check(
                used == real_bytes,
                &std::format!("measured encoded length: used {used}, expected {real_bytes}"),
            )?;
            check(
                allowed == real_bytes - 1,
                &std::format!("allowed bytes: {allowed} versus {real_bytes}"),
            )?;
        }
        other => {
            return Err(std::format!("unexpected byte budget result: {other:?}").into());
        }
    }
    let difference = before.difference(scratch.path());
    check(
        difference.is_empty(),
        &std::format!("an over-budget migration must not write: {difference:?}"),
    )?;
    Ok(())
}

#[test]
fn current_archive_migration_is_a_no_op() -> TestResult {
    let scratch = Scratch::new("migrate-current");
    let scene = sample_scene(9);
    let snapshot = sample_snapshot(9);
    let mut bytes = current_snapshot_frame(&snapshot);
    bytes.extend_from_slice(&current_scene_frame(&scene));
    write_generation(&scratch, 1, 9, &bytes);
    let before = DirSnapshot::capture(scratch.path());
    let store = CheckpointStore::new(scratch.base());

    let plan = store.migrate_dry_run(MigrationBudget::default_limits())?;
    check(plan.is_empty(), "no steps are needed")?;
    check(plan.usage().steps() == 0, "no usage")?;

    let outcome: MigrationOutcome = store.migrate(MigrationBudget::default_limits())?;
    check(outcome.is_noop(), "outcome is a no-op")?;
    check(outcome.committed().is_none(), "nothing was committed")?;
    check(outcome.versions().is_current(), "versions are current")?;
    check(
        before.difference(scratch.path()).is_empty(),
        "a no-op migration writes nothing",
    )?;
    Ok(())
}
