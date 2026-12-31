//! Proof that the evaluation path does not allocate.
//!
//! Every buffer a frame needs is sized at plan build: the operand pool, the
//! static scalars, the patch cells, the pose slots and the inertializer state
//! are all boxes owned by the plan or the evaluator. This test installs a
//! counting global allocator, warms the evaluator up, and then asserts that the
//! next evaluations perform exactly zero allocations — a regression here would
//! show up as a spurious frame spike on a real device.
//!
//! The whole integration test file holds a single test on purpose: the counter is
//! process wide, so a sibling test running in parallel could allocate and make
//! this flaky.

#![allow(
    unsafe_code,
    reason = "a counting global allocator has to implement the unsafe GlobalAlloc trait"
)]

use std::alloc::{GlobalAlloc, Layout, System};
extern crate alloc;

use alloc::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use prism_anim_core::{
    ClipHeader, ClipId, HermiteCurve, JointIndex, JointMask, Key, NodeId, Pose, PoseHistory,
    Rational, Tick,
};
use prism_anim_runtime::{
    AnimGraph, ClipTrack, EvalContext, Evaluator, NodeDef, PlanBuilder, PoseClip, SlotPhases,
};
use prism_math::Vec3;

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every method forwards to the system allocator unchanged; the only
// added behaviour is an atomic counter increment, which cannot fail.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `layout` is the caller's layout, forwarded verbatim.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with the same `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ptr` came from this allocator and `layout` describes it.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const SECONDS: Tick = Tick::new(1_000_000);
const JOINTS: u16 = 4;
const JOINT_COUNT: usize = 4;

fn clip(name: &'static str, translation: Vec3) -> PoseClip {
    let header = ClipHeader::new(name, SECONDS, JOINTS).expect("header");
    let mut tracks = Vec::with_capacity(usize::from(JOINTS));
    for joint in 0..JOINTS {
        let curve = HermiteCurve::new(vec![
            Key::new(Tick::ZERO, translation),
            Key::new(SECONDS, translation + Vec3::new(0.0, 0.25, 0.0)),
        ])
        .expect("curve");
        tracks.push(ClipTrack::new(JointIndex::new(joint)).with_translation(curve));
    }
    PoseClip::new(header, tracks).expect("clip")
}

#[test]
fn evaluation_does_not_allocate() {
    let clips = vec![
        clip("walk", Vec3::ZERO),
        clip("run", Vec3::new(2.0, 0.0, 0.0)),
        clip("lean", Vec3::new(0.0, 0.0, 0.0)),
    ];
    let ids: Vec<ClipId> = (0..clips.len())
        .map(|index| ClipId::new(u32::try_from(index).unwrap_or(u32::MAX)))
        .collect();

    // A graph that touches every allocation-sensitive path: sampling, 1D and 2D
    // blending spaces, masking, an unknown pass-through and an inertializer.
    let mut graph = AnimGraph::new();
    graph
        .add(NodeDef::sample_clip(NodeId::new(1), ids[0]))
        .expect("walk");
    graph
        .add(NodeDef::sample_clip(NodeId::new(2), ids[1]))
        .expect("run");
    graph
        .add(NodeDef::blend(
            NodeId::new(3),
            vec![NodeId::new(1), NodeId::new(2)],
            vec![0.5, 0.5],
        ))
        .expect("blend");
    graph
        .add(NodeDef::sample_clip(NodeId::new(4), ids[2]))
        .expect("lean");
    graph
        .add(NodeDef::mask(
            NodeId::new(5),
            NodeId::new(3),
            NodeId::new(4),
            JointMask::all(JOINT_COUNT),
        ))
        .expect("mask");
    // Three samples on a plane in the middle of the parameter range, so every
    // frame resolves a triangle and blends three slots.
    graph
        .add(NodeDef::blend_space_2d(
            NodeId::new(6),
            &[
                ([0.0, 0.0], NodeId::new(5)),
                ([1.0, 0.0], NodeId::new(3)),
                ([0.0, 1.0], NodeId::new(4)),
            ],
            [0.3, 0.2],
        ))
        .expect("blend space");
    graph
        .add(NodeDef::unknown(
            NodeId::new(7),
            prism_anim_core::TypeId::new(4242),
            Some(NodeId::new(6)),
        ))
        .expect("unknown");
    graph
        .add(NodeDef::inertialize(NodeId::new(8), NodeId::new(7), 0.18))
        .expect("inertialize");
    graph
        .add(NodeDef::output(NodeId::new(9), NodeId::new(8)))
        .expect("output");

    let frozen = graph.freeze().expect("freeze");
    let mut builder = PlanBuilder::new(JOINT_COUNT).expect("builder");
    let compiled = frozen.compile(&mut builder, &ids).expect("compile");
    let patch = compiled.patch();
    let mut evaluator =
        Evaluator::new(compiled.template(), compiled.masks()).expect("evaluator");

    let mut history = PoseHistory::new(JOINT_COUNT);
    let mut phases = SlotPhases::default();
    let mut out = Pose::new(JOINT_COUNT);

    // Warm up: the first frames fill the history, prime the inertializer and let
    // any lazily built internal table settle.
    for frame in 0..8_i64 {
        let mut ctx = EvalContext {
            tick: Tick::new(frame * 16_667),
            delta: Tick::new(16_667),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        evaluator
            .evaluate(&patch, &clips, &mut ctx, &mut out)
            .expect("warm up");
    }

    const MEASURED_FRAMES: i64 = 32;
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for frame in 0..MEASURED_FRAMES {
        let mut ctx = EvalContext {
            tick: Tick::new((8 + frame) * 16_667),
            delta: Tick::new(16_667),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        evaluator
            .evaluate(&patch, &clips, &mut ctx, &mut out)
            .expect("steady state");
    }
    let allocated = ALLOCATIONS.load(Ordering::Relaxed).saturating_sub(before);

    assert_eq!(
        allocated, 0,
        "{allocated} allocations across {MEASURED_FRAMES} steady-state evaluations"
    );
    assert!(evaluator.stats().instructions > 0);

    // The owned-template constructor is the same interpreter: a per-character
    // component that keeps its plan behind an `Arc` must not allocate either.
    let shared_template = Arc::new(compiled.template().clone());
    let shared_masks: Arc<[JointMask]> = Arc::from(compiled.masks().to_vec().into_boxed_slice());
    let mut shared = Evaluator::new_shared(shared_template, shared_masks).expect("shared");
    let mut shared_history = PoseHistory::new(JOINT_COUNT);
    let mut shared_phases = SlotPhases::default();
    let mut shared_out = Pose::new(JOINT_COUNT);

    for frame in 0..8_i64 {
        let mut ctx = EvalContext {
            tick: Tick::new(frame * 16_667),
            delta: Tick::new(16_667),
            rate: Rational::ONE,
            history: &mut shared_history,
            phases: &mut shared_phases,
        };
        shared
            .evaluate(&patch, &clips, &mut ctx, &mut shared_out)
            .expect("shared warm up");
    }
    let shared_before = ALLOCATIONS.load(Ordering::Relaxed);
    for frame in 0..MEASURED_FRAMES {
        let mut ctx = EvalContext {
            tick: Tick::new((8 + frame) * 16_667),
            delta: Tick::new(16_667),
            rate: Rational::ONE,
            history: &mut shared_history,
            phases: &mut shared_phases,
        };
        shared
            .evaluate(&patch, &clips, &mut ctx, &mut shared_out)
            .expect("shared steady state");
    }
    let shared_allocated = ALLOCATIONS
        .load(Ordering::Relaxed)
        .saturating_sub(shared_before);
    assert_eq!(
        shared_allocated, 0,
        "{shared_allocated} allocations across {MEASURED_FRAMES} owned-template evaluations"
    );
}
