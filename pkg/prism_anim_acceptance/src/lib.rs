//! Acceptance evidence for Prism's animation engine.
//!
//! This crate is not part of the engine. It is the harness that turns the
//! design's budgets (§17 performance, §19 FX, §25 acceptance gates) into
//! numbers a reviewer can reproduce on their own machine. Nothing here is
//! imported by the engine, and nothing here would be worth shipping: the
//! harness exists so that "the engine is fast enough" is a measurement rather
//! than a claim.
//!
//! # What it measures
//!
//! | metric | what it is |
//! |---|---|
//! | [`metrics::evaluate_hero`] | one 60-joint character, 3-clip blend + additive + mask + inertialize, per frame |
//! | [`metrics::evaluate_crowd`] | 48 characters at different phase offsets, same graph, per frame |
//! | [`metrics::compress_decode`] | Q1 encode and whole-stream decode of a 60-joint clip |
//! | [`metrics::match_query`] | one `k = 8` query against a 20 000-frame database |
//! | [`metrics::ik_solve`] | two-bone and foot-placement kernels, per call |
//! | [`metrics::replay`] | 300 frames replayed twice through fresh evaluators, hashed |
//! | [`metrics::blend_invariant`] | §19 FX-04 blend-weight arithmetic |
//!
//! # What is asserted and what is reported
//!
//! Only two results are hard gates, because they do not depend on the machine:
//! [`metrics::replay`] must produce identical hashes and
//! [`metrics::blend_invariant`] must stay within [`metrics::BLEND_TOLERANCE`].
//! `tests/report.rs` asserts both strictly. Every timing metric is reported
//! with its budget and its verdict, but a verdict is evidence from one run on
//! one machine, not a proof.
//!
//! # Running it
//!
//! ```text
//! cargo run --release -p prism_anim_acceptance --bin anim_report
//! ```
//!
//! The report must be taken in a release build: debug timings are off by an
//! order of magnitude and would make every budget look broken. See `README.md`
//! for the budget table and for what each number excludes.

#![forbid(unsafe_code)]

pub mod measure;
pub mod metrics;
pub mod report;
pub mod scene;

/// Result alias for the harness.
///
/// The measurements touch four crates with four error types; boxing keeps every
/// call site at one `?` instead of a per-crate match.
pub type MetricResult<T> = Result<T, Box<dyn std::error::Error>>;

pub use measure::{black_box, sample_calls, sample_mean, summarize, Summary};
pub use metrics::{
    blend_invariant, compress_decode, evaluate_crowd, evaluate_hero, ik_solve, match_query, replay,
    run, BlendInvariant, Compression, FrameCost, IkCost, MatchCost, Options, Replay,
};
pub use report::{render, tally, Row, Verdict};
