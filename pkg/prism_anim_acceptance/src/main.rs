//! `anim_report`: prints the animation engine's acceptance table.
//!
//! Run it in release; the budgets are quoted for a release build.
//!
//! ```text
//! cargo run --release -p prism_anim_acceptance --bin anim_report
//! ```
//!
//! The exit status is `1` when a budget fails, so the report can gate CI. A
//! `FAIL` row is a result, not a crash: read the table, not just the status.

use std::process::ExitCode;

use prism_anim_acceptance::{render, run, tally, Options};

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "printing the table is this binary's entire purpose"
)]
fn main() -> ExitCode {
    let options = Options::full();
    println!(
        "prism animation acceptance — {} samples, {} frame replay, {:.0} s clip at {} fps",
        options.hero_samples, options.replay_frames, options.clip_seconds, options.fps,
    );

    let rows = match run(&options) {
        Ok(rows) => rows,
        Err(error) => {
            eprintln!("anim_report could not complete a measurement: {error}");
            return ExitCode::FAILURE;
        }
    };

    print!("{}", render(&rows));
    let (pass, fail, info) = tally(&rows);
    println!("{pass} pass, {fail} fail, {info} info");
    if fail > 0 {
        println!("at least one budget was missed; the verdict column says which");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
