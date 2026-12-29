//! Command-line entry point for the local Prism asset-build vertical slice.
//!
//! The CLI deliberately delegates identity, graph execution, caching, and
//! publication to `prism_asset_build_core`; it contains no second build
//! implementation or format-specific cache logic.

mod args;
mod cache;
mod commands;
mod editable;
mod editable_diff;
mod error;
mod event_log;
mod execution_events;
mod mapping;
mod output;
mod patch;
mod pipeline;
mod query;
mod scene_cooker;

use argh::FromArgs;
use std::ffi::OsString;
use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            // A broken output stream cannot carry its own terminal event. Do
            // not rerun a command: publication may already have committed.
            let _ = writeln!(
                io::stderr().lock(),
                "prism asset build output failed: {error}"
            );
            ExitCode::FAILURE
        }
    }
}

fn run() -> io::Result<u8> {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    // --json is a top-level switch, before the subcommand. Inspect only that
    // prefix so an option value spelled "--json" never enables output mode.
    let mut prefix = arguments.iter();
    let mut json = false;
    while let Some(argument) = prefix.next() {
        if argument == "--json" {
            json = true;
        } else if argument == "--event-log" {
            prefix.next();
        } else {
            break;
        }
    }
    let hint = command_hint(&arguments);
    let stdout = io::stdout();
    let mut output = output::Output::new(stdout.lock(), json);

    let Some(strings) = arguments
        .iter()
        .map(|arg| arg.to_str())
        .collect::<Option<Vec<_>>>()
    else {
        output.started(hint)?;
        output.failed(
            hint,
            "invalid_arguments",
            "command-line arguments must be valid UTF-8",
            2,
        )?;
        return Ok(2);
    };
    let cli = match args::PrismAssetBuild::from_args(&["prism_asset_build_cli"], &strings) {
        Ok(cli) => cli,
        Err(early) => {
            output.started(hint)?;
            if early.status.is_ok() {
                output.succeeded(hint, &output::CommandResult::Help { help: early.output })?;
                return Ok(0);
            }
            output.failed(hint, "invalid_arguments", &early.output, 2)?;
            return Ok(2);
        }
    };
    debug_assert_eq!(json, cli.json);
    if let args::Command::ReplayEvents(replay) = &cli.command {
        if cli.event_log.is_some() {
            output.started(Some("replay-events"))?;
            output.failed(
                Some("replay-events"),
                "invalid_input",
                "replay-events cannot create another event log",
                1,
            )?;
            return Ok(1);
        }
        // Replay preserves original command and sequence; no wrapper records.
        // Disconnect recovery replays events only, never reruns the operation.
        return match event_log::replay(&replay.log, replay.after_sequence, &mut io::stdout().lock())
        {
            Ok(()) => Ok(0),
            Err(error) => {
                let _ = writeln!(io::stderr().lock(), "event replay failed: {error}");
                Ok(1)
            }
        };
    }
    if let Some(path) = &cli.event_log {
        match event_log::EventLog::create(path) {
            Ok(log) => output = output.with_log(log),
            Err(error) => {
                output.started(hint)?;
                output.failed(
                    hint,
                    "io_error",
                    &format!("cannot create event log: {error}"),
                    1,
                )?;
                return Ok(1);
            }
        }
    }
    output.started(hint)?;
    let command = Some(cli.command.name());
    let code = match commands::run(cli.command, &mut output) {
        Ok(result) => {
            output.succeeded(command, &result)?;
            0
        }
        Err(error) => {
            if let Err(sink) = output.failed(command, error.code(), &error.to_string(), 1) {
                let _ = writeln!(io::stderr().lock(), "primary {}: {error}", error.code());
                return Err(sink);
            }
            // Keep the typed command error primary even if event delivery failed.
            if let Some(sink) = output.take_sink_error() {
                let _ = writeln!(io::stderr().lock(), "primary {}: {error}", error.code());
                return Err(sink);
            }
            1
        }
    };
    if let Some(error) = output.take_sink_error() {
        return Err(error);
    }
    Ok(code)
}

fn command_hint(arguments: &[OsString]) -> Option<&'static str> {
    let mut remaining = arguments.iter();
    let first = loop {
        let argument = remaining.next()?;
        if argument == "--json" {
            continue;
        }
        if argument == "--event-log" {
            remaining.next()?;
            continue;
        }
        break argument;
    };
    let command = if first == "--" {
        remaining.next()?
    } else {
        first
    };
    match command.to_str()? {
        "plan" => Some("plan"),
        "editable-plan" => Some("editable-plan"),
        "editable-build" => Some("editable-build"),
        "editable-diff" => Some("editable-diff"),
        "import" => Some("import"),
        "build" => Some("build"),
        "package" => Some("package"),
        "patch" => Some("patch"),
        "validate" => Some("validate"),
        "inspect" => Some("inspect"),
        "why" => Some("why"),
        "graph" => Some("graph"),
        "diff" => Some("diff"),
        "cache" => Some("cache"),
        "replay-events" => Some("replay-events"),
        _ => None,
    }
}
