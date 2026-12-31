//! Proof that the per-frame facial pipeline does not allocate.
//!
//! Every buffer a frame needs is sized when the rig, solver, corrective table
//! and drivers are constructed: the solver's weight/delta/position planes, the
//! corrective bitset, the RBF coefficient table and the viseme key array. This
//! test installs a counting global allocator, warms everything up, then asserts
//! that a full frame — blendshape solve with correctives, viseme sampling,
//! gaze, saccade, blink, amplitude jaw and jaw pose — performs exactly zero
//! allocations.
//!
//! The file holds a single test on purpose: the counter is process wide, so a
//! sibling test running in parallel could allocate and make this flaky.

#![allow(
    unsafe_code,
    reason = "a counting global allocator has to implement the unsafe GlobalAlloc trait"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use prism_anim_core::{FloatCurve, JointIndex, Key, Tick};
use prism_anim_facial::{
    AdditiveLayer, AmplitudeJaw, BlendInput, BlinkDriver, BlendshapeSolver, CorrectiveRule,
    CorrectiveTable, EyeLimits, EyeRig, FaceRig, GazeSolver, HeadFrame, JawBone, JawSolver,
    MorphId, MorphTarget, OverrideSet, RbfCorrective, RbfProbe, SaccadeDriver, TargetMask,
    VisemeTrack,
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

const MS: i64 = 1_000;

fn ms(value: i64) -> Tick {
    Tick::new(value * MS)
}

/// A four-vertex, four-target face with a jaw bone and both eye bones.
fn build_rig() -> FaceRig {
    let neutral = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.1, 0.0, 0.0),
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::new(0.0, 0.0, 0.1),
    ];
    let mut rig = FaceRig::new(neutral).unwrap();
    let jaw_delta = [
        Vec3::new(0.0, -0.01, 0.0),
        Vec3::new(0.0, -0.02, 0.0),
        Vec3::new(0.0, -0.03, 0.0),
        Vec3::new(0.0, -0.04, 0.0),
    ];
    let smile_delta = [
        Vec3::new(0.01, 0.0, 0.0),
        Vec3::new(0.02, 0.0, 0.0),
        Vec3::new(0.03, 0.0, 0.0),
        Vec3::new(0.04, 0.0, 0.0),
    ];
    let blink_delta = [
        Vec3::new(0.0, 0.005, 0.0),
        Vec3::new(0.0, 0.006, 0.0),
        Vec3::new(0.0, 0.007, 0.0),
        Vec3::new(0.0, 0.008, 0.0),
    ];
    let brow_delta = [
        Vec3::new(0.0, 0.02, 0.0),
        Vec3::new(0.0, 0.03, 0.0),
        Vec3::new(0.0, 0.04, 0.0),
        Vec3::new(0.0, 0.05, 0.0),
    ];
    rig.add_target("jaw_open", &jaw_delta).unwrap();
    rig.add_target("smile", &smile_delta).unwrap();
    rig.add_target("blink", &blink_delta).unwrap();
    rig.add_target("brow", &brow_delta).unwrap();
    rig.set_jaw(JawBone::new(JointIndex::new(0), Vec3::Z, 26.0).unwrap());
    let limits = EyeLimits::new(25.0, 15.0).unwrap();
    rig.set_eyes(EyeRig::new(JointIndex::new(1), Some(JointIndex::new(2)), 0.064, limits).unwrap());
    rig
}

fn corrective_table(smile: MorphId, brow: MorphId) -> CorrectiveTable {
    let rule = CorrectiveRule::new(7, smile, 0.5, brow, 0.3);
    let table = CorrectiveTable::new(vec![rule]).unwrap();
    table.validate(&build_rig()).unwrap();
    table
}

fn rbf(rig: &FaceRig, brow: MorphId) -> RbfCorrective {
    let smile_delta = [
        Vec3::new(0.01, 0.0, 0.0),
        Vec3::new(0.02, 0.0, 0.0),
        Vec3::new(0.03, 0.0, 0.0),
        Vec3::new(0.04, 0.0, 0.0),
    ];
    let brow_delta = [
        Vec3::new(0.0, 0.02, 0.0),
        Vec3::new(0.0, 0.03, 0.0),
        Vec3::new(0.0, 0.04, 0.0),
        Vec3::new(0.0, 0.05, 0.0),
    ];
    let mut positions = Vec::with_capacity(4);
    for vertex in 0..4 {
        positions.push(
            rig.neutral_positions()[vertex] + smile_delta[vertex] * 0.8 + brow_delta[vertex] * 0.5,
        );
    }
    let weights = [0.0f32, 0.8, 0.0, 0.0];
    let probes = [RbfProbe::new(&weights, &positions)];
    RbfCorrective::fit(rig, &[brow], &probes, 2.0).unwrap()
}

#[test]
fn steady_state_frame_does_not_allocate() {
    let rig = build_rig();
    let ids: Vec<MorphId> = rig.targets().iter().map(MorphTarget::id).collect();
    let targets = rig.target_count();
    let mask = TargetMask::from_ids(targets, &[ids[0], ids[2]]);
    let table = corrective_table(ids[1], ids[3]);
    let rbf = rbf(&rig, ids[3]);
    let mut solver = BlendshapeSolver::new(&rig);

    let base = vec![0.1f32, 0.6, 0.0, 0.2];
    let layer_weights = vec![0.0f32, 0.5, 0.4, 0.0];
    let override_weights = vec![0.0f32, 0.0, 0.35, 0.0];
    let layers = [AdditiveLayer::new(&layer_weights, Some(&mask), 0.75)];
    let input = BlendInput::new(&base)
        .with_layers(&layers)
        .with_overrides(OverrideSet::new(&override_weights, None))
        .with_normalize(true);

    let eyes = rig.eyes().unwrap();
    let jaw = rig.jaw().unwrap();
    let head = HeadFrame::new(Vec3::new(0.0, 1.6, 0.0), Vec3::Z, Vec3::Y).unwrap();
    let target = Vec3::new(0.02, 1.58, 1.9);
    let blink = BlinkDriver::new(
        (Tick::new(3_000_000), Tick::new(6_000_000)),
        Tick::new(150_000),
        Tick::new(500_000),
        7,
    )
    .unwrap();
    let saccade = SaccadeDriver::new(11, 1.5, Tick::new(120_000), Tick::new(40_000)).unwrap();
    let track = VisemeTrack::from_phonemes(&[
        (Tick::ZERO, "SIL", 0.0),
        (ms(120), "AA1", 0.9),
        (ms(260), "M", 0.85),
        (ms(420), "IY", 0.7),
        (ms(600), "SIL", 0.0),
    ])
    .unwrap();
    let curve = FloatCurve::new(vec![Key::new(Tick::ZERO, 0.4f32), Key::new(ms(500), 1.0)]).unwrap();
    let mut amplitude = AmplitudeJaw::speech();
    let mut scratch = vec![0.0f32; targets];
    let mut fired = vec![0u64; table.fired_words()];

    // Warm up: the first solve touches no lazily allocated buffer, but a warm-up
    // keeps the measurement honest about one-time initialisation.
    let warm = VisemeTrack::sample(&track, Tick::ZERO);
    let _ = warm;
    solver
        .solve_with_correctives(&rig, &input, Some(&table), Some(&rbf))
        .unwrap();

    ALLOCATIONS.store(0, Ordering::SeqCst);
    let mut checksum = 0.0f32;
    let mut frame = 0i64;
    while frame < 64 {
        let tick = ms(frame * 16);
        solver
            .solve_with_correctives(&rig, &input, Some(&table), Some(&rbf))
            .unwrap();
        let mesh = solver.mesh();
        for position in mesh.positions() {
            checksum += position.x + position.y + position.z;
        }
        let weights = VisemeTrack::sample(&track, tick);
        checksum += weights.sum() + weights.dominant().map_or(0.0, |viseme| weights[viseme]);
        let solution = GazeSolver::solve(&eyes, &head, target).unwrap();
        checksum += solution.convergence_deg;
        let micro = SaccadeDriver::sample(&saccade, tick);
        checksum += micro.yaw_deg + micro.pitch_deg;
        checksum += blink.sample(tick);
        checksum += amplitude.update(0.35, 0.016);
        checksum += JawSolver::solve(&jaw, weights[prism_anim_facial::Viseme::Aa], Some(&curve), tick).open;
        scratch.copy_from_slice(solver.weights());
        let count = table.apply(&mut scratch, &mut fired);
        checksum += count as f32;
        rbf.apply(&mut scratch);
        checksum += scratch[0] + scratch[3];
        fired.fill(0);
        frame += 1;
    }
    let allocated = ALLOCATIONS.load(Ordering::SeqCst);
    assert!(
        checksum.is_finite(),
        "the steady-state frame produced a non-finite checksum"
    );
    assert_eq!(
        allocated, 0,
        "the steady-state frame allocated {allocated} times"
    );
}
