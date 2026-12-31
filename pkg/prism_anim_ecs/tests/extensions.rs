//! End-to-end tests for the two libraries the layer wires into the frame
//! pipeline: root motion extraction (`prism_anim_runtime::root_motion`) and
//! facial animation (`prism_anim_facial`).
//!
//! Every scene is built from real assets — a three-joint [`Skeleton`], a
//! [`PoseClip`] with Hermite curves authored for root motion, and a face rig
//! with targets, eyes and a jaw — and driven through the same nine-system
//! `PostUpdate` chain the plugin installs. Nothing is stubbed, so a passing test
//! means the ECS layer, the runtime extractor, the facial solvers and the
//! transform hierarchy all agree.
//!
//! The tests drive a bare [`World`] plus a hand-built [`Schedule`]: the systems
//! only need the resources the plugin installs, and a bare world makes the frame
//! order explicit.

use prism_anim_core::{
    ClipHeader, HermiteCurve, Joint, JointIndex, JointTransform, Key, NodeId, RootMotionMode,
    Skeleton, SlotIndex, Tick, TICKS_PER_SECOND,
};
use prism_anim_ecs::facial::{advance_facial_players, ensure_facial_outputs};
use prism_anim_ecs::prelude::*;
use prism_anim_ecs::root_motion::{
    apply_root_motion, ensure_root_motion_reports, extract_root_motion, suppress_root_joints,
};
use prism_anim_ecs::systems::{
    apply_slot_commands, begin_frame, ensure_evaluators, evaluate_players, finalize_frame,
    write_transforms,
};
use prism_anim_facial::{
    BlinkDriver, EyeLimits, EyeRig, FaceRig, HeadFrame, JawBone, JawPose, JawSolver, MorphId,
    VisemeTrack,
};
use prism_anim_runtime::{
    extract, AnimGraph, ClipTrack, CompiledPlan, NodeDef, PlanBuilder, PoseClip, RootMotionDelta,
};
use prism_ecs::prelude::{ChildOf, Entity, IntoSystemConfigs, Phase, Schedule, World};
use prism_math::Vec3;
use prism_transform::ecs::install;
use prism_transform::{GlobalTransform, Transform};

/// Joints per character: root -> spine -> head.
const JOINTS: u16 = 3;

/// One 60 Hz frame in animation ticks.
const FRAME: Tick = Tick::new(16_666);

/// Clip length: one second.
const SECOND: Tick = Tick::new(TICKS_PER_SECOND);

/// Root motion clip length: exactly sixty frames, so 300 frames are five whole
/// loops and the authored total is known without rounding.
const LOOP: Tick = Tick::new(60 * 16_666);

/// The joint the clips author and the root-motion player extracts.
const ROOT: JointIndex = JointIndex::new(0);

/// A world, its schedule and the single character living in it.
struct Scene {
    world: World,
    schedule: Schedule,
    character: Entity,
    joints: Vec<Entity>,
    clip: ClipHandle,
}

/// What the clip of a scene authors.
struct Options {
    /// Clip length.
    duration: Tick,
    /// Root translation at tick zero.
    from: Vec3,
    /// Root translation at the end of the clip.
    to: Vec3,
    /// Authored root-motion mode.
    mode: RootMotionMode,
    /// Whether the clip loops.
    looped: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            duration: SECOND,
            from: Vec3::ZERO,
            to: Vec3::new(1.0, 0.0, 0.0),
            mode: RootMotionMode::Extract,
            looped: true,
        }
    }
}

/// Builds a three-joint hierarchy skeleton.
fn skeleton() -> Skeleton {
    Skeleton::new(vec![
        Joint::new(None, "root", JointTransform::IDENTITY),
        Joint::new(Some(JointIndex::new(0)), "spine", JointTransform::IDENTITY),
        Joint::new(Some(JointIndex::new(1)), "head", JointTransform::IDENTITY),
    ])
    .expect("skeleton")
}

/// Builds a clip whose root joint translates `from -> to` and whose other joints
/// stay at rest, authored for `options.mode`.
fn clip(name: &str, options: &Options) -> PoseClip {
    let header = ClipHeader::new(name, options.duration, JOINTS)
        .expect("clip header")
        .with_root_motion(options.mode)
        .with_looped(options.looped);
    let mut tracks = Vec::with_capacity(usize::from(JOINTS));
    let root = HermiteCurve::new(vec![
        Key::new(Tick::ZERO, options.from),
        Key::new(options.duration, options.to),
    ])
    .expect("root curve");
    tracks.push(ClipTrack::new(ROOT).with_translation(root));
    for joint in 1..JOINTS {
        let rest = Vec3::ZERO;
        let curve = HermiteCurve::new(vec![
            Key::new(Tick::ZERO, rest),
            Key::new(options.duration, rest),
        ])
        .expect("rest curve");
        tracks.push(ClipTrack::new(JointIndex::new(joint)).with_translation(curve));
    }
    PoseClip::new(header, tracks).expect("clip")
}

/// Plan with one `SampleClip` wired to the output.
fn compile_single(joints: usize) -> CompiledPlan {
    let mut graph = AnimGraph::new();
    graph
        .add(NodeDef::sample_clip(
            NodeId::new(1),
            prism_anim_core::ClipId::new(0),
        ))
        .expect("sample node");
    graph
        .add(NodeDef::output(NodeId::new(2), NodeId::new(1)))
        .expect("output node");
    let frozen = graph.freeze().expect("freeze");
    let mut builder = PlanBuilder::new(joints).expect("builder");
    frozen
        .compile(&mut builder, &[prism_anim_core::ClipId::new(0)])
        .expect("compile")
}

/// Builds one character, its clip and the full nine-system chain.
fn build(options: &Options) -> Scene {
    let mut world = World::new();
    install(&mut world);

    let mut assets = AnimationAssets::new();
    let skeleton_handle = assets
        .add_skeleton("character", skeleton())
        .expect("skeleton");
    let clip = assets
        .add_clip("stride", clip("stride", options), skeleton_handle)
        .expect("clip");
    let plan = assets
        .add_plan("main", compile_single(usize::from(JOINTS)), skeleton_handle)
        .expect("plan");

    let skeleton_asset = assets.skeleton(skeleton_handle).expect("skeleton asset");
    let template = assets.plan(plan).expect("plan asset").template();

    let mut joints = Vec::new();
    let mut parent: Option<Entity> = None;
    for _ in 0..JOINTS {
        let joint = world.spawn((Transform::IDENTITY, GlobalTransform::IDENTITY));
        if let Some(parent) = parent {
            world.add_relation::<ChildOf>(joint, parent);
        }
        parent = Some(joint);
        joints.push(joint);
    }

    let mut player =
        AnimationPlayer::new(skeleton_handle, plan, skeleton_asset, template).expect("player");
    player.bind_joints(joints.clone());
    let mut slots = AnimationSlots::new();
    slots.bind_slot(SlotIndex::new(0), clip).expect("bind slot");
    slots
        .play(SlotIndex::new(0), clip, LoopMode::Loop)
        .expect("play");
    let character = world.spawn((
        player,
        slots,
        Transform::IDENTITY,
        GlobalTransform::IDENTITY,
    ));

    world.insert_resource(assets);
    world.insert_resource(FacialAssets::new());
    world.insert_resource(AnimationConfig::default());
    world.insert_resource(AnimationDiagnostics::default());
    world.insert_resource(AnimationEvents::default());
    world.insert_resource(AnimationTime::new(Tick::ZERO, FRAME));
    ensure_evaluators(&mut world);

    let mut schedule = Schedule::new();
    schedule.add_systems(
        (
            begin_frame.in_set(AnimationSet::Prepare),
            apply_slot_commands.in_set(AnimationSet::Advance),
            extract_root_motion.in_set(AnimationSet::Advance),
            evaluate_players.in_set(AnimationSet::Evaluate),
            advance_facial_players.in_set(AnimationSet::Evaluate),
            apply_root_motion.in_set(AnimationSet::Resolve),
            suppress_root_joints.in_set(AnimationSet::Resolve),
            write_transforms.in_set(AnimationSet::Resolve),
            finalize_frame.in_set(AnimationSet::Finalize),
        )
            .chain()
            .in_phase(Phase::PostUpdate),
    );
    schedule.add_systems(
        prism_transform::ecs::transform_system
            .in_phase(Phase::PostUpdate)
            .after(AnimationSet::Finalize),
    );
    schedule.initialize(&mut world);

    Scene {
        world,
        schedule,
        character,
        joints,
        clip,
    }
}

impl Scene {
    /// Advances the fixed clock by one frame and runs the pipeline.
    fn tick(&mut self) {
        self.world.resource_mut::<AnimationTime>().advance(FRAME);
        self.schedule.run(&mut self.world);
    }

    /// Runs `frames` frames.
    fn tick_n(&mut self, frames: usize) {
        for _ in 0..frames {
            self.tick();
        }
    }

    /// Installs a root-motion player for the scene clip on the character.
    fn attach_root_motion(&mut self) {
        let player =
            RootMotionPlayer::new(self.world.resource::<AnimationAssets>(), self.clip, ROOT)
                .expect("root motion player");
        self.world.insert(self.character, player);
        ensure_root_motion_reports(&mut self.world);
    }

    /// The character's own transform.
    fn transform(&self) -> Transform {
        *self
            .world
            .get::<Transform>(self.character)
            .expect("character transform")
    }

    /// The local transform written for `joint`.
    fn joint_transform(&self, joint: usize) -> Transform {
        *self
            .world
            .get::<Transform>(self.joints[joint])
            .expect("joint transform")
    }

    /// This frame's root-motion report.
    fn report(&self) -> RootMotionReport {
        (*self
            .world
            .get::<RootMotionReport>(self.character)
            .expect("root motion report"))
        .clone()
    }

    /// Counters of the last frame plus the lifetime counters.
    fn diagnostics(&self) -> AnimationDiagnostics {
        *self.world.resource::<AnimationDiagnostics>()
    }

    /// The body's clip clock.
    fn body_tick(&self) -> Tick {
        self.world
            .get::<AnimationEvaluator>(self.character)
            .expect("evaluator")
            .tick()
    }

    /// The face output of the character.
    fn output(&self) -> FacialOutput {
        (*self
            .world
            .get::<FacialOutput>(self.character)
            .expect("facial output"))
        .clone()
    }

    /// The face state of the character.
    fn face(&self) -> FacialPlayer {
        (*self
            .world
            .get::<FacialPlayer>(self.character)
            .expect("facial player"))
        .clone()
    }
}

/// Bit pattern of a float, for exact comparisons.
fn bits(value: f32) -> u32 {
    value.to_bits()
}

/// Bit pattern of a whole transform.
fn transform_bits(transform: &Transform) -> ([u32; 3], [u32; 4], [u32; 3]) {
    (
        transform.translation.to_array().map(bits),
        transform.rotation.to_array().map(bits),
        transform.scale.to_array().map(bits),
    )
}

// -------------------------------------------------------------------------
// Root motion
// -------------------------------------------------------------------------

#[test]
fn root_motion_accumulates_the_authored_total_over_three_hundred_frames() {
    let options = Options {
        duration: LOOP,
        ..Options::default()
    };
    let mut scene = build(&options);
    scene.attach_root_motion();
    scene.tick_n(300);

    let authored = extract(
        scene
            .world
            .resource::<AnimationAssets>()
            .clip(scene.clip)
            .expect("clip asset"),
        ROOT,
        Tick::ZERO,
        LOOP,
    )
    .expect("extract")
    .translation();
    // 300 frames of 16_666 ticks are exactly five loops of a 999_960-tick clip.
    let expected = authored * 5.0;
    let actual = scene.transform().translation;
    let error = (actual - expected).length();
    assert!(
        error < 1.0e-4,
        "300 frames should reach five loops: expected {expected:?}, got {actual:?} \
         (error {error}, authored per loop {authored:?})"
    );
    assert!(
        scene.diagnostics().root_motion_writes > 0,
        "the layer reported no character write"
    );
}

#[test]
fn root_motion_is_bit_identical_between_two_worlds() {
    let options = Options {
        duration: LOOP,
        ..Options::default()
    };
    let mut first = build(&options);
    let mut second = build(&options);
    first.attach_root_motion();
    second.attach_root_motion();
    first.tick_n(300);
    second.tick_n(300);

    assert_eq!(
        transform_bits(&first.transform()),
        transform_bits(&second.transform()),
        "the character transform diverged between two identically fed worlds"
    );
    for joint in 0..usize::from(JOINTS) {
        assert_eq!(
            transform_bits(&first.joint_transform(joint)),
            transform_bits(&second.joint_transform(joint)),
            "joint {joint} diverged between two identically fed worlds"
        );
    }
    let (one, two) = (first.report().delta, second.report().delta);
    assert_eq!(
        (one.translation().to_array().map(bits), bits(one.yaw())),
        (two.translation().to_array().map(bits), bits(two.yaw())),
        "the last extracted delta diverged"
    );
}

#[test]
fn a_clip_without_extract_mode_is_rejected_and_counted() {
    let options = Options {
        mode: RootMotionMode::None,
        ..Options::default()
    };
    let mut scene = build(&options);
    scene.attach_root_motion();
    scene.tick();

    let report = scene.report();
    let error = report.error.expect("the runtime error is surfaced");
    assert!(
        error.to_string().contains("root_motion=Extract"),
        "the rejection must be the runtime's own error, got {error}"
    );
    assert_eq!(
        scene.diagnostics().root_motion_rejections,
        1,
        "one rejected extraction per frame"
    );
    assert!(!report.applied, "a rejected clip must not apply");
    assert!(
        report.delta.is_zero(),
        "a rejected clip reports a zero delta"
    );
    assert_eq!(
        scene.transform().translation,
        Vec3::ZERO,
        "a rejected clip must not move the character"
    );
}

#[test]
fn a_frozen_clock_writes_no_transform() {
    let options = Options {
        duration: LOOP,
        ..Options::default()
    };
    let mut scene = build(&options);
    scene.attach_root_motion();
    scene.tick_n(10);

    let character = transform_bits(&scene.transform());
    let root = transform_bits(&scene.joint_transform(0));
    scene
        .world
        .resource_mut::<AnimationTime>()
        .set_delta(Tick::ZERO);
    scene.tick();

    let diagnostics = scene.diagnostics();
    assert_eq!(
        diagnostics.joint_writes, 0,
        "a frozen clock rewrites no joint transform"
    );
    assert_eq!(
        diagnostics.root_motion_writes, 0,
        "a frozen clock applies no root motion"
    );
    assert!(
        diagnostics.root_motion_extractions == 1,
        "the system still runs, it just extracts nothing"
    );
    assert_eq!(transform_bits(&scene.transform()), character);
    assert_eq!(transform_bits(&scene.joint_transform(0)), root);
    let report = scene.report();
    assert!(!report.applied);
    assert!(report.delta.is_zero());
}

#[test]
fn an_inactive_root_motion_player_never_moves_the_character() {
    let options = Options {
        duration: LOOP,
        ..Options::default()
    };
    let mut scene = build(&options);
    scene.attach_root_motion();
    scene.tick_n(10);

    let before = transform_bits(&scene.transform());
    scene
        .world
        .get_mut::<RootMotionPlayer>(scene.character)
        .expect("root motion player")
        .active = false;
    scene.tick_n(5);

    assert_eq!(
        scene.diagnostics().root_motion_writes,
        0,
        "an inactive player writes no transform"
    );
    assert_eq!(
        transform_bits(&scene.transform()),
        before,
        "an inactive player leaves the character where it was"
    );
    assert!(!scene.report().applied);
}

#[test]
fn the_root_joint_is_suppressed_so_the_clip_does_not_double_apply() {
    let options = Options {
        duration: SECOND,
        ..Options::default()
    };
    let mut scene = build(&options);
    scene.attach_root_motion();
    scene.tick_n(90);

    let character = scene.transform().translation;
    assert!(
        character.x > 0.0,
        "root motion should have moved the character, got {character:?}"
    );
    let root = scene.joint_transform(0);
    assert_eq!(
        root.translation,
        Vec3::ZERO,
        "the root joint is reset to its rest pose: the clip authors the root \
         track, the layer owns the character transform"
    );
    assert_eq!(root.rotation, prism_math::Quat::IDENTITY);
    assert!(
        scene.diagnostics().root_joint_suppressions > 0,
        "the suppression must be observable in diagnostics"
    );
}

#[test]
fn a_reporter_only_player_leaves_the_root_joint_animated() {
    let options = Options {
        duration: SECOND,
        ..Options::default()
    };
    let mut scene = build(&options);
    scene.attach_root_motion();
    scene
        .world
        .get_mut::<RootMotionPlayer>(scene.character)
        .expect("root motion player")
        .apply_to_character = false;
    scene.tick_n(120);

    assert_eq!(
        scene.transform().translation,
        Vec3::ZERO,
        "a reporter-only player does not move the character"
    );
    assert!(
        scene.joint_transform(0).translation.x > 0.0,
        "with no owner for the character transform the root joint keeps its \
         authored track"
    );
    assert_eq!(scene.diagnostics().root_joint_suppressions, 0);
}

// -------------------------------------------------------------------------
// Facial animation
// -------------------------------------------------------------------------

/// A four-vertex face with two morph targets, eyes and a jaw.
fn face_rig() -> FaceRig {
    let mut rig = FaceRig::new(vec![
        Vec3::ZERO,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ])
    .expect("rig");
    rig.add_target(
        "jaw_open",
        &[
            Vec3::ZERO,
            Vec3::new(0.0, -0.2, 0.0),
            Vec3::ZERO,
            Vec3::ZERO,
        ],
    )
    .expect("jaw target");
    rig.add_target(
        "smile",
        &[Vec3::ZERO, Vec3::new(0.1, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO],
    )
    .expect("smile target");
    rig.set_eyes(
        EyeRig::new(
            JointIndex::new(1),
            Some(JointIndex::new(2)),
            0.065,
            EyeLimits::new(35.0, 25.0).expect("eye limits"),
        )
        .expect("eye rig"),
    );
    rig.set_jaw(JawBone::new(JointIndex::new(2), Vec3::new(0.0, 1.0, 0.0), 18.0).expect("jaw"));
    rig
}

/// Upper-body frame looking down +Z.
fn head_frame() -> HeadFrame {
    HeadFrame::new(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
    )
    .expect("head frame")
}

/// Attaches a fully configured face to the character of `scene`.
fn attach_face(scene: &mut Scene) -> RigHandle {
    let rig = face_rig();
    let handle = scene
        .world
        .resource_mut::<FacialAssets>()
        .add_rig("hero", rig)
        .expect("rig asset");
    let mut player = {
        let asset = scene
            .world
            .resource::<FacialAssets>()
            .rig(handle)
            .expect("rig");
        FacialPlayer::new(handle, asset)
    };
    player.set_base(&[0.25, 0.0]);
    player.viseme = Some(
        VisemeTrack::from_phonemes(&[(Tick::ZERO, "AA", 1.0), (Tick::new(500_000), "M", 1.0)])
            .expect("viseme track"),
    );
    player.map_viseme(prism_anim_facial::Viseme::Aa, Some(MorphId::new(0)));
    player.map_viseme(prism_anim_facial::Viseme::Pp, Some(MorphId::new(1)));
    player.blink = Some(
        BlinkDriver::new(
            (Tick::new(1_000_000), Tick::new(2_000_000)),
            Tick::new(100_000),
            Tick::ZERO,
            7,
        )
        .expect("blink driver"),
    );
    player.gaze = Some(FacialGaze::new(Vec3::new(0.3, 0.0, 1.0), head_frame()));
    player.jaw = Some(JawSolver);
    scene.world.insert(scene.character, player);
    ensure_facial_outputs(&mut scene.world);
    handle
}

/// Bit pattern of a face output, for exact comparisons.
fn output_bits(output: &FacialOutput) -> Vec<u64> {
    let mut bits: Vec<u64> = Vec::with_capacity(32);
    bits.push(output.tick.raw() as u64);
    bits.push(output.advances);
    bits.extend(output.weights.iter().map(|w| u64::from(w.to_bits())));
    bits.extend(
        output
            .visemes
            .as_slice()
            .iter()
            .map(|w| u64::from(w.to_bits())),
    );
    for eye in [output.left_eye, output.right_eye] {
        bits.push(u64::from(eye.yaw_deg().to_bits()));
        bits.push(u64::from(eye.pitch_deg().to_bits()));
    }
    bits.push(u64::from(output.jaw.open.to_bits()));
    bits.extend(
        output
            .jaw
            .rotation
            .to_array()
            .iter()
            .map(|w| u64::from(w.to_bits())),
    );
    bits.push(u64::from(output.blink.to_bits()));
    bits
}

#[test]
fn facial_output_is_identical_across_two_runs() {
    let mut first = build(&Options::default());
    let mut second = build(&Options::default());
    attach_face(&mut first);
    attach_face(&mut second);
    first.tick_n(90);
    second.tick_n(90);

    assert_eq!(
        output_bits(&first.output()),
        output_bits(&second.output()),
        "two identically fed worlds produced different faces"
    );
    assert!(
        !first.output().is_rest(),
        "the face must actually have been driven"
    );
}

#[test]
fn facial_animation_advances_exactly_once_per_tick() {
    let mut scene = build(&Options::default());
    attach_face(&mut scene);
    scene.tick_n(45);

    let output = scene.output();
    assert_eq!(
        output.advances, 45,
        "the face advances once per frame, never twice"
    );
    assert_eq!(
        output.tick,
        Tick::new(45 * FRAME.raw()),
        "the face clock follows `AnimationTime`"
    );
    assert_eq!(
        scene.face().advances(),
        45,
        "player and output agree on the advance count"
    );
    assert_eq!(scene.face().tick(), output.tick);

    let frozen = {
        scene
            .world
            .resource_mut::<AnimationTime>()
            .set_delta(Tick::ZERO);
        scene.tick();
        scene.output()
    };
    assert_eq!(frozen.advances, 46, "the system still ran");
    assert_eq!(frozen.tick, output.tick, "a frozen clock adds no time");
    assert_eq!(
        frozen.weights, output.weights,
        "a frozen clock leaves the morph weights where they were"
    );
}

#[test]
fn body_and_face_consume_the_same_tick_in_one_frame() {
    let mut scene = build(&Options::default());
    attach_face(&mut scene);
    scene.tick_n(30);

    let body = scene.body_tick();
    let face = scene.output().tick;
    assert_eq!(
        body, face,
        "body ({body:?}) and face ({face:?}) drifted apart within one frame"
    );
    assert_eq!(body, Tick::new(30 * FRAME.raw()));
}

#[test]
fn an_inactive_face_neither_advances_nor_writes() {
    let mut scene = build(&Options::default());
    attach_face(&mut scene);
    scene.tick_n(20);

    let before = output_bits(&scene.output());
    scene
        .world
        .get_mut::<FacialPlayer>(scene.character)
        .expect("facial player")
        .active = false;
    scene.tick_n(5);

    assert_eq!(
        output_bits(&scene.output()),
        before,
        "an inactive face publishes nothing new"
    );
    assert!(
        scene.diagnostics().facial_players_skipped >= 1,
        "the skip is counted, got {}",
        scene.diagnostics().facial_players_skipped
    );
    assert_eq!(scene.diagnostics().facial_players_advanced, 0);
}

#[test]
fn a_zero_weight_face_falls_back_to_the_base_weights() {
    let mut scene = build(&Options::default());
    attach_face(&mut scene);
    scene
        .world
        .get_mut::<FacialPlayer>(scene.character)
        .expect("facial player")
        .weight = 0.0;
    scene.tick_n(10);

    let output = scene.output();
    assert_eq!(
        output.weights,
        vec![0.25, 0.0],
        "with zero weight only the authored base weights apply"
    );
    assert_eq!(output.blink, 0.0, "blink is scaled by the face weight");
    assert_eq!(output.left_eye.yaw_deg(), 0.0);
    assert_eq!(output.right_eye.pitch_deg(), 0.0);
    assert_eq!(output.jaw, JawPose::CLOSED);
    assert!(
        output.visemes.sum() > 0.0,
        "the viseme track is still sampled and published"
    );
}

#[test]
fn a_face_without_a_rig_handle_is_counted_not_panicked() {
    let mut scene = build(&Options::default());
    let handle = attach_face(&mut scene);
    assert_eq!(handle, RigHandle::new(0));
    scene
        .world
        .get_mut::<FacialPlayer>(scene.character)
        .expect("facial player")
        .rig = RigHandle::new(9);
    scene.tick();

    assert!(
        scene.diagnostics().missing_assets >= 1,
        "an unknown rig handle is a missing asset, not a panic"
    );
}

#[test]
fn a_face_can_be_rebound_to_another_rig() {
    let mut scene = build(&Options::default());
    let handle = attach_face(&mut scene);
    scene.tick_n(5);

    let mut other = FaceRig::new(vec![Vec3::ZERO; 4]).expect("rig");
    other
        .add_target(
            "brow",
            &[Vec3::ZERO, Vec3::new(0.0, 0.1, 0.0), Vec3::ZERO, Vec3::ZERO],
        )
        .expect("target");
    let second = scene
        .world
        .resource_mut::<FacialAssets>()
        .add_rig("alt", other)
        .expect("rig asset");
    scene
        .world
        .get_mut::<FacialPlayer>(scene.character)
        .expect("facial player")
        .rig = second;
    scene.tick();

    let output = scene.output();
    assert_eq!(output.weights.len(), 1, "the output follows the new rig");
    assert!(
        scene.diagnostics().facial_rebuilds >= 1,
        "a rig change rebuilds the solver once and is counted"
    );
    assert_eq!(
        scene
            .world
            .get::<FacialPlayer>(scene.character)
            .expect("facial player")
            .rig,
        second
    );
    assert_ne!(handle, second);
}

/// The delta type is re-exported for hosts that consume the report.
#[test]
fn the_report_carries_the_runtime_delta_type() {
    let mut scene = build(&Options::default());
    scene.attach_root_motion();
    scene.tick_n(3);
    let report = scene.report();
    let delta: RootMotionDelta = report.delta;
    assert!(!delta.is_zero());
    assert!(delta.is_finite());
}
