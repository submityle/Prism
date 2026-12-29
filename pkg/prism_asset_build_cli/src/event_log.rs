//! Bounded, append-only invocation logs. Each complete record is synced before
//! stdout delivery. This is event replay, not build resumption or a transaction
//! with CURRENT: a crash can commit a revision without logging its acknowledgement.
//! Replay tolerates only an incomplete final record; complete corrupt records
//! fail closed. No implicit truncation, rotation, append-to-old-log or build retry.

use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

pub const MAX_EVENT_BYTES: usize = 1024 * 1024;
pub const MAX_LOG_BYTES: u64 = 64 * 1024 * 1024;

struct BoundedLine(Vec<u8>);
impl Write for BoundedLine {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_EVENT_BYTES.saturating_sub(self.0.len() + 1) {
            return Err(io::Error::other("event exceeds 1 MiB record budget"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn encode_line(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut out = BoundedLine(Vec::new());
    serde_json::to_writer(&mut out, value).map_err(io::Error::other)?;
    Ok(out.0)
}

pub struct EventLog {
    file: File,
    bytes: u64,
    failed: bool,
}

impl EventLog {
    /// create_new rejects existing files and symlinks; never overwrite an input.
    /// The parent must already exist. Sync its directory before starting work.
    pub fn create(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        sync_file(&file)?;
        #[cfg(unix)]
        {
            let parent = File::open(
                path.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
            )?;
            #[cfg(test)]
            testing::check(testing::Point::DirectorySync)?;
            parent.sync_all()?;
            #[cfg(test)]
            testing::check(testing::Point::DirectorySynced)?;
        }
        Ok(Self {
            file,
            bytes: 0,
            failed: false,
        })
    }

    pub fn append(&mut self, line: &[u8]) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other(
                "event log disabled after previous failure",
            ));
        }
        let result = (|| {
            if line.len() > MAX_EVENT_BYTES || line.len() as u64 > MAX_LOG_BYTES - self.bytes {
                return Err(io::Error::other(
                    "event log exceeds record/64 MiB invocation budget",
                ));
            }
            #[cfg(test)]
            testing::check(testing::Point::Write)?;
            self.file.write_all(line)?;
            sync_file(&self.file)?;
            self.bytes += line.len() as u64;
            Ok(())
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

fn sync_file(file: &File) -> io::Result<()> {
    #[cfg(test)]
    testing::check(testing::Point::FileSync)?;
    file.sync_all()?;
    #[cfg(test)]
    testing::check(testing::Point::FileSynced)?;
    Ok(())
}

/// Read a fixed-size snapshot of a log; concurrent appends belong to a later
/// replay. Memory is bounded to one record. A partial tail at the admitted end
/// is ignored, never repaired; EOF before that end is a truncation error. An
/// interrupted build is not reported as failed or rolled back.
pub fn replay(path: &Path, after: Option<u64>, writer: &mut impl Write) -> io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() || metadata.len() > MAX_LOG_BYTES {
        return Err(io::Error::other(
            "replay requires a regular, non-symlink log at most 64 MiB",
        ));
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > MAX_LOG_BYTES {
        return Err(io::Error::other(
            "opened event log exceeds admission bounds",
        ));
    }
    replay_prefix(file, metadata.len(), after, writer)
}

fn replay_prefix(
    input: impl Read,
    frozen_len: u64,
    after: Option<u64>,
    writer: &mut impl Write,
) -> io::Result<()> {
    let mut reader = BufReader::new(input.take(frozen_len));
    let mut consumed = 0u64;
    let mut expected = 0u64;
    let mut terminal = false;
    let mut command = None;
    loop {
        let mut line = Vec::new();
        consumed += (&mut reader)
            .take(MAX_EVENT_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)? as u64;
        if line.len() > MAX_EVENT_BYTES {
            return Err(io::Error::other("event record exceeds 1 MiB"));
        }
        if line.is_empty() || !line.ends_with(b"\n") {
            if consumed != frozen_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "event log truncated before its admitted end",
                ));
            }
            break;
        }
        let event: serde_json::Value = serde_json::from_slice(&line).map_err(io::Error::other)?;
        let kind = event["event"]
            .as_str()
            .ok_or_else(|| io::Error::other("missing event kind"))?;
        if terminal
            || event["schema_version"].as_u64() != Some(1)
            || event["sequence"].as_u64() != Some(expected)
            || (expected == 0 && kind != "command_started")
            || (expected != 0 && kind == "command_started")
        {
            return Err(io::Error::other(
                "invalid event log sequence or terminal boundary",
            ));
        }
        validate_envelope(&event, kind)?;
        if expected == 0 {
            command = Some(event["command"].clone());
        } else if command.as_ref() != Some(&event["command"]) {
            return Err(io::Error::other(
                "event log changes command within an invocation",
            ));
        }
        terminal = matches!(kind, "command_succeeded" | "command_failed");
        if after.is_none_or(|sequence| expected > sequence) {
            writer.write_all(&line)?;
            writer.flush()?;
        }
        expected += 1;
    }
    Ok(())
}

// Validate the common v1 envelope, not the command-specific result schema.
// Otherwise a complete but damaged success/error record could be replayed as
// an acknowledgement merely because its sequence survived corruption.
fn validate_envelope(event: &serde_json::Value, kind: &str) -> io::Result<()> {
    let invalid = || io::Error::other("invalid version 1 event envelope");
    let command = event.get("command").ok_or_else(invalid)?;
    let result = event.get("result").ok_or_else(invalid)?;
    let error = event.get("error").ok_or_else(invalid)?;
    let exit = event.get("exit_code").ok_or_else(invalid)?;
    if !(command.is_null() || command.is_string()) || kind.is_empty() {
        return Err(invalid());
    }
    let valid = match kind {
        "command_started" => result.is_null() && error.is_null() && exit.is_null(),
        "command_succeeded" => result.is_object() && error.is_null() && exit.as_u64() == Some(0),
        "command_failed" => {
            result.is_null()
                && error.get("code").is_some_and(serde_json::Value::is_string)
                && error
                    .get("message")
                    .is_some_and(serde_json::Value::is_string)
                && matches!(exit.as_u64(), Some(1 | 2))
        }
        _ => result.is_object() && error.is_null() && exit.is_null(),
    };
    if valid {
        Ok(())
    } else {
        Err(invalid())
    }
}

// Deterministic, current-thread-only I/O faults. Successful sync markers are
// recorded after the real system call, allowing stdout ordering assertions.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum Point {
        Write,
        FileSync,
        FileSynced,
        DirectorySync,
        DirectorySynced,
        StdoutWrite,
    }

    struct State {
        fault: Option<(Point, usize)>,
        triggered: bool,
        events: Vec<Point>,
    }
    thread_local! { static STATE: RefCell<Option<State>> = const { RefCell::new(None) }; }

    pub struct Guard;
    impl Guard {
        pub fn fail(point: Point, skip: usize) -> Self {
            Self::start(Some((point, skip)))
        }
        pub fn trace() -> Self {
            Self::start(None)
        }
        fn start(fault: Option<(Point, usize)>) -> Self {
            STATE.with_borrow_mut(|state| {
                assert!(state.is_none(), "event log fault guards cannot nest");
                *state = Some(State {
                    fault,
                    triggered: false,
                    events: Vec::new(),
                });
            });
            Self
        }
        pub fn events(&self) -> Vec<Point> {
            STATE.with_borrow(|state| state.as_ref().unwrap().events.clone())
        }
        pub fn assert_triggered(&self) {
            STATE.with_borrow(|state| assert!(state.as_ref().unwrap().triggered));
        }
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            STATE.with_borrow_mut(|state| *state = None);
        }
    }
    pub fn check(point: Point) -> io::Result<()> {
        STATE.with_borrow_mut(|state| {
            let Some(state) = state else {
                return Ok(());
            };
            state.events.push(point);
            if let Some((target, skip)) = &mut state.fault {
                if *target == point {
                    if *skip == 0 {
                        state.fault = None;
                        state.triggered = true;
                        return Err(io::Error::other(format!(
                            "injected event log {point:?} failure"
                        )));
                    }
                    *skip -= 1;
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn start() -> Value {
        json!({"schema_version":1,"sequence":0,"event":"command_started",
            "command":"build","result":null,"error":null,"exit_code":null})
    }

    fn record(sequence: u64, event: &str) -> Value {
        json!({"schema_version":1,"sequence":sequence,"event":event,
            "command":"build","result":{},"error":null,
            "exit_code":if event == "command_succeeded" { json!(0) } else { Value::Null }})
    }

    fn lines(events: &[Value]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for event in events {
            bytes.extend(serde_json::to_vec(event).unwrap());
            bytes.push(b'\n');
        }
        bytes
    }

    #[test]
    fn bounded_serialization_and_log_capacity_are_sticky() {
        assert!(encode_line(&"x".repeat(MAX_EVENT_BYTES)).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let mut log = EventLog::create(&path).unwrap();
        log.bytes = MAX_LOG_BYTES;
        assert!(log.append(b"{}\n").is_err());
        log.bytes = 0;
        assert!(log.append(b"{}\n").is_err());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        assert!(EventLog::create(&path).is_err());
    }

    #[test]
    fn record_budget_includes_newline_and_rejects_oversized_partial_tails() {
        // JSON string quotes and the terminating newline also consume budget.
        let exact = encode_line(&"x".repeat(MAX_EVENT_BYTES - 3)).unwrap();
        assert_eq!(exact.len() + 1, MAX_EVENT_BYTES);
        assert!(encode_line(&"x".repeat(MAX_EVENT_BYTES - 2)).is_err());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let mut event = start();
        let base_len = serde_json::to_vec(&event).unwrap().len() + 1;
        event["command"] = json!("x".repeat(MAX_EVENT_BYTES - base_len + "build".len()));
        let exact = lines(&[event]);
        assert_eq!(exact.len(), MAX_EVENT_BYTES);
        std::fs::write(&path, &exact).unwrap();
        let mut replayed = Vec::new();
        replay(&path, None, &mut replayed).unwrap();
        assert_eq!(replayed, exact);

        let mut oversized = exact.clone();
        oversized.insert(oversized.len() - 1, b' ');
        std::fs::write(&path, &oversized).unwrap();
        assert!(replay(&path, None, &mut Vec::new()).is_err());
        // An incomplete tail is ignorable only while it fits the same bound.
        oversized.pop();
        oversized.push(b' ');
        std::fs::write(&path, &oversized).unwrap();
        assert!(replay(&path, None, &mut Vec::new()).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), oversized);
    }

    #[test]
    fn replay_validates_skipped_records_and_terminal_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let progress = record(1, "build_started");
        let end = record(2, "command_succeeded");
        let mut missing_result = progress.clone();
        missing_result.as_object_mut().unwrap().remove("result");
        let mut changed_command = progress.clone();
        changed_command["command"] = json!("inspect");
        let mut wrong_schema = progress.clone();
        wrong_schema["schema_version"] = json!(2);
        let mut wrong_type = progress.clone();
        wrong_type["sequence"] = json!("1");
        let mut invalid_error = record(1, "command_failed");
        invalid_error["exit_code"] = json!(1);
        let mut invalid_success = record(1, "command_succeeded");
        invalid_success["exit_code"] = json!(1);
        let mut invalid_command = progress.clone();
        invalid_command["command"] = json!(7);
        let mut terminal_exit = progress.clone();
        terminal_exit["exit_code"] = json!(0);
        let mut bad_kind = progress.clone();
        bad_kind["event"] = Value::Null;
        let mut restarted = start();
        restarted["sequence"] = json!(1);
        let cases = vec![
            vec![start(), record(2, "build_started")], // gap
            vec![start(), record(0, "build_started")], // duplicate
            vec![start(), restarted],
            vec![start(), missing_result],
            vec![start(), changed_command],
            vec![start(), wrong_schema],
            vec![start(), wrong_type],
            vec![start(), invalid_error],
            vec![start(), invalid_success],
            vec![start(), invalid_command],
            vec![start(), terminal_exit],
            vec![start(), bad_kind],
            vec![
                start(),
                progress.clone(),
                end.clone(),
                record(3, "node_ready"),
            ],
            vec![progress.clone()],
        ];
        for events in cases {
            let bytes = lines(&events);
            std::fs::write(&path, &bytes).unwrap();
            let mut stdout = Vec::new();
            assert!(
                replay(&path, Some(u64::MAX), &mut stdout).is_err(),
                "{events:?}"
            );
            assert!(stdout.is_empty());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
        std::fs::write(&path, lines(&[start(), progress, end])).unwrap();
        let mut stdout = Vec::new();
        replay(&path, Some(u64::MAX), &mut stdout).unwrap();
        assert!(stdout.is_empty());
    }

    #[test]
    fn corrupt_complete_record_never_reaches_stdout_but_valid_prefix_may() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let prefix = lines(&[start()]);
        let mut corrupt = prefix.clone();
        corrupt.extend_from_slice(b"not-json\n");
        std::fs::write(&path, &corrupt).unwrap();
        let mut stdout = Vec::new();
        assert!(replay(&path, None, &mut stdout).is_err());
        assert_eq!(stdout, prefix);
        assert_eq!(std::fs::read(&path).unwrap(), corrupt);
    }

    #[test]
    fn replay_freezes_file_length_even_when_writer_appends_during_delivery() {
        struct AppendOnWrite {
            path: std::path::PathBuf,
            output: Vec<u8>,
            appended: bool,
        }
        impl Write for AppendOnWrite {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if !self.appended {
                    self.appended = true;
                    OpenOptions::new()
                        .append(true)
                        .open(&self.path)?
                        .write_all(&lines(&[record(1, "command_succeeded")]))?;
                }
                self.output.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let initial = lines(&[start()]);
        std::fs::write(&path, &initial).unwrap();
        let mut writer = AppendOnWrite {
            path: path.clone(),
            output: Vec::new(),
            appended: false,
        };
        replay(&path, None, &mut writer).unwrap();
        assert!(writer.appended);
        assert_eq!(writer.output, initial);
        let mut later = Vec::new();
        replay(&path, None, &mut later).unwrap();
        assert_eq!(later, std::fs::read(&path).unwrap());
        assert!(later.len() > initial.len());
    }

    #[test]
    fn replay_rejects_early_eof_even_at_a_record_boundary_or_in_a_skipped_tail() {
        let prefix = lines(&[start()]);
        let mut partial = prefix.clone();
        partial.extend_from_slice(b"{\"sequence\":1");
        for bytes in [Vec::new(), prefix.clone(), partial.clone()] {
            for after in [None, Some(u64::MAX)] {
                let mut stdout = Vec::new();
                let error = replay_prefix(
                    io::Cursor::new(&bytes),
                    bytes.len() as u64 + 1,
                    after,
                    &mut stdout,
                )
                .unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
                assert_eq!(
                    stdout,
                    if after.is_none() && bytes.starts_with(&prefix) {
                        prefix.clone()
                    } else {
                        Vec::new()
                    },
                );
            }
        }
        // Only an incomplete tail at the exact admitted end is ignorable.
        let mut stdout = Vec::new();
        replay_prefix(
            io::Cursor::new(&partial),
            partial.len() as u64,
            None,
            &mut stdout,
        )
        .unwrap();
        assert_eq!(stdout, prefix);
    }

    #[test]
    fn replay_detects_file_truncation_during_stdout_delivery() {
        struct TruncateOnWrite {
            path: std::path::PathBuf,
            output: Vec<u8>,
            truncated: bool,
        }
        impl Write for TruncateOnWrite {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if !self.truncated {
                    self.truncated = true;
                    OpenOptions::new()
                        .write(true)
                        .open(&self.path)?
                        .set_len(bytes.len() as u64)?;
                }
                self.output.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let mut progress = record(1, "build_started");
        // More than BufReader's prefetch, so truncation cannot be hidden by
        // bytes already buffered when the first record reaches stdout.
        progress["result"] = json!({"data":"x".repeat(32 * 1024)});
        std::fs::write(&path, lines(&[start(), progress])).unwrap();
        let mut writer = TruncateOnWrite {
            path: path.clone(),
            output: Vec::new(),
            truncated: false,
        };
        assert_eq!(
            replay(&path, None, &mut writer).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof,
        );
        assert!(writer.truncated);
        let prefix = lines(&[start()]);
        assert_eq!(writer.output, prefix);
        // Replay itself never repairs or rewrites the source.
        assert_eq!(std::fs::read(path).unwrap(), prefix);
    }

    #[test]
    fn replay_propagates_write_and_flush_failures_without_modifying_log() {
        struct Failure {
            flush: bool,
            writes: usize,
            flushes: usize,
        }
        impl Write for Failure {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.writes += 1;
                if self.flush {
                    Ok(bytes.len())
                } else {
                    Err(io::ErrorKind::BrokenPipe.into())
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                self.flushes += 1;
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events");
        let bytes = lines(&[start(), record(1, "command_succeeded")]);
        std::fs::write(&path, &bytes).unwrap();
        for flush in [false, true] {
            let mut writer = Failure {
                flush,
                writes: 0,
                flushes: 0,
            };
            assert_eq!(
                replay(&path, None, &mut writer).unwrap_err().kind(),
                io::ErrorKind::BrokenPipe
            );
            assert_eq!(writer.writes, 1);
            assert_eq!(writer.flushes, usize::from(flush));
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }

    #[test]
    fn log_creation_requires_file_and_parent_sync_before_admission() {
        use testing::{Guard, Point};
        let dir = tempfile::tempdir().unwrap();
        let mut points = vec![Point::FileSync];
        if cfg!(unix) {
            points.push(Point::DirectorySync);
        }
        for point in points {
            let path = dir.path().join(format!("{point:?}"));
            let guard = Guard::fail(point, 0);
            assert!(EventLog::create(&path).is_err());
            guard.assert_triggered();
            // Never silently delete or reuse a log whose durability is unknown.
            assert_eq!(std::fs::read(&path).unwrap(), b"");
            assert!(EventLog::create(&path).is_err());
        }
    }
}
