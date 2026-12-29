//! Frame-shape gates for the production AOV capture.
//!
//! The capture is decided once per output graph, from the graph's
//! [`OutputShape`], because every lighting pass of one output must composite with
//! the same pipeline variant. These tests drive that decision directly: they do
//! not need a composite — or a GPU — to prove that a graph which cannot be
//! captured says so instead of capturing half of itself.
//!
//! Three refusals matter here, and each is asserted with its reason so a
//! regression cannot pass as "some skip happened":
//!
//! 1. more than one camera view, because each view owns its own target,
//! 2. a view target that does not cover the output extent, because its planes
//!    would not share the canonical pass's stride,
//! 3. a second output graph of the same frame, because one frame exports one
//!    file.
//!
//! A refusal that is permanent (1 and 2) becomes [`AovStatus::Unavailable`]; a
//! refusal that simply means "this frame does not export" leaves the status
//! alone. Either way [`AovCapture::last_skip`] carries the reason.

use crate::aov::export::{AovCapture, AovStatus, OutputShape};
use prism_render_driver::Extent3d;
use prism_render_driver_null::NullInstance;
use prism_render_runtime::RenderRuntime;

/// A unique scratch directory so parallel test binaries cannot collide.
fn scratch(label: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    std::env::temp_dir().join(format!("prism-aov-shape-{label}-{nonce}"))
}

/// A headless runtime: the decision runs on the device before any shading, so
/// the reference backend is enough to prove which variant a graph gets.
fn headless() -> RenderRuntime<NullInstance> {
    RenderRuntime::headless(NullInstance::new(), Extent3d::new_2d(64, 32))
        .expect("the null runtime always comes up")
}

/// The shape of an output that one camera view covers exactly.
fn single_view(width: u32, height: u32) -> OutputShape {
    OutputShape {
        width,
        height,
        lit_views: 1,
        views_cover_output: true,
    }
}

#[test]
fn a_multi_view_output_refuses_the_capture_with_a_reason() {
    let runtime = headless();
    let mut capture = AovCapture::new(scratch("multi-view")).expect("a prepared output path");
    capture.begin_frame();
    let stack = capture.begin_output(
        runtime.device(),
        runtime.device_generation(),
        OutputShape {
            width: 64,
            height: 32,
            lit_views: 2,
            views_cover_output: true,
        },
    );
    assert!(stack.is_none(), "two views cannot share one plane stack");
    let reason = capture
        .last_skip()
        .expect("a refusal is recorded, not silent")
        .to_owned();
    assert!(
        reason.contains("each view owns its own render target"),
        "the reason must name the cause: {reason}"
    );
    assert!(
        reason.contains("only one of them"),
        "the reason must say the stack serves one view: {reason}"
    );
    match capture.status() {
        AovStatus::Unavailable { reason } => assert!(
            reason.contains("2 camera views"),
            "the status must count the views: {reason}"
        ),
        other => panic!("a frame shape that can never capture must say so: {other:?}"),
    }
}

#[test]
fn a_view_that_does_not_cover_the_output_refuses_the_capture_with_a_reason() {
    let runtime = headless();
    let mut capture = AovCapture::new(scratch("scaled-view")).expect("a prepared output path");
    capture.begin_frame();
    let stack = capture.begin_output(
        runtime.device(),
        runtime.device_generation(),
        OutputShape {
            width: 64,
            height: 32,
            lit_views: 1,
            views_cover_output: false,
        },
    );
    assert!(
        stack.is_none(),
        "a view of another extent cannot write the output's planes"
    );
    let reason = capture
        .last_skip()
        .expect("a refusal is recorded")
        .to_owned();
    assert!(
        reason.contains("does not cover the 64x32 output"),
        "the reason must name the mismatch: {reason}"
    );
    assert!(
        matches!(capture.status(), AovStatus::Unavailable { .. }),
        "an extent mismatch is not transient: {:?}",
        capture.status()
    );
}

#[test]
fn only_the_first_output_graph_of_a_frame_owns_the_planes() {
    let runtime = headless();
    let mut capture = AovCapture::new(scratch("second-graph")).expect("a prepared output path");
    capture.begin_frame();
    assert!(
        capture
            .begin_output(
                runtime.device(),
                runtime.device_generation(),
                single_view(32, 16)
            )
            .is_some(),
        "a single view covering the output can capture"
    );
    assert!(
        capture
            .begin_output(
                runtime.device(),
                runtime.device_generation(),
                single_view(32, 16)
            )
            .is_none(),
        "the second graph of one frame must not write the same file"
    );
    assert!(
        capture
            .last_skip()
            .is_some_and(|skip| skip.contains("one frame exports one file")),
        "the skip must explain the one-file rule: {:?}",
        capture.last_skip()
    );
    capture.begin_frame();
    assert!(
        capture
            .begin_output(
                runtime.device(),
                runtime.device_generation(),
                single_view(32, 16)
            )
            .is_some(),
        "the next frame captures again"
    );
}

#[test]
fn a_clear_only_output_is_not_a_capture_failure() {
    let runtime = headless();
    let mut capture = AovCapture::new(scratch("clear-only")).expect("a prepared output path");
    capture.begin_frame();
    assert!(
        capture
            .begin_output(
                runtime.device(),
                runtime.device_generation(),
                OutputShape {
                    width: 32,
                    height: 16,
                    lit_views: 0,
                    views_cover_output: true,
                },
            )
            .is_none(),
        "an output no camera composites into has no channels to export"
    );
    assert!(
        capture
            .last_skip()
            .is_some_and(|skip| skip.contains("no camera view composites")),
        "the skip must name the cause: {:?}",
        capture.last_skip()
    );
    assert_eq!(
        *capture.status(),
        AovStatus::Idle,
        "a legitimate clear-only frame is not a capture failure"
    );
}
