//! End-to-end tests for the animation ECS layer.
//!
//! Every scene is built from real engine assets: a three-joint [`Skeleton`]
//! hierarchy, [`PoseClip`]s with Hermite translation curves, and a [`CompiledPlan`]
//! produced by [`AnimGraph`]. Nothing is faked, so a passing test means the ECS
//! layer, the runtime evaluator and the transform hierarchy all agree.
//!
//! The tests drive a bare [`World`] plus a hand-built [`Schedule`] rather than
//! [`prism_app::App`]: the layer's systems only need the resources the plugin
//! installs, and a bare world makes the frame order explicit.

use prism_anim_core::{
    ClipHeader, HermiteCurve, Joint, JointIndex, JointTransform, Key, NodeId, Skeleton, SlotIndex,
    Tick, Vec3Curve, TICKS_PER_SECOND,
};
use prism_anim_ecs::prelude::*;
use prism_anim_ecs::systems::{
    apply_slot_commands, begin_frame, ensure_evaluators, evaluate_players, finalize_frame,
    write_transforms,
};
use prism_anim_runtime::{AnimGraph, ClipTrack, CompiledPlan, NodeDef, PlanBuilder, PoseClip};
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

/// One character of the scene.
struct Character {
    /// Entity owning the player components.
    entity: Entity,
    /// Joint entities, root first.
    joints: Vec<Entity>,
}

/// A world, its schedule and the characters living in it.
struct Scene {
    world: World,
    schedule: Schedule,
    characters: Vec<Character>,
    plan: PlanHandle,
    alt_plan: Option<PlanHandle>,
    clips: Vec<ClipHandle>,
}

/// Options for [`build_scene`].
struct Options {
    /// `(from, to)` translation of each clip.
    clips: Vec<(&'static str, Vec3, Vec3)>,
    /// Whether the plan is a two-input blend fed by the slot weights.
    blend: bool,
    /// Number of characters to spawn.
    characters: usize,
    /// Notifies to attach, as `(clip index, name, tick)`.
    notifies: Vec<(usize, &'static str, Tick)>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            clips: vec![("walk", Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.5, 0.0))],
            blend: false,
            characters: 1,
            notifies: Vec::new(),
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

/// Builds a clip whose joint `j` translates from `from + j*0.2` to `to + j*0.2`.
fn clip(name: &str, from: Vec3, to: Vec3) -> PoseClip {
    let header = ClipHeader::new(name, SECOND, JOINTS).expect("clip header");
    let mut tracks = Vec::with_capacity(usize::from(JOINTS));
    for joint in 0..JOINTS {
        let lift = 0.2 * f32::from(joint);
        let start = Vec3::new(from.x, from.y + lift, from.z);
        let end = Vec3::new(to.x, to.y + lift, to.z);
        let curve: Vec3Curve =
            HermiteCurve::new(vec![Key::new(Tick::ZERO, start), Key::new(SECOND, end)])
                .expect("curve");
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

/// Plan blending two clips with the weights the slots write.
fn compile_blend(joints: usize) -> (CompiledPlan, NodeId) {
    let blend = NodeId::new(3);
    let mut graph = AnimGraph::new();
    graph
        .add(NodeDef::sample_clip(
            NodeId::new(1),
            prism_anim_core::ClipId::new(0),
        ))
        .expect("sample 0");
    graph
        .add(NodeDef::sample_clip(
            NodeId::new(2),
            prism_anim_core::ClipId::new(1),
        ))
        .expect("sample 1");
    graph
        .add(NodeDef::blend(
            blend,
            vec![NodeId::new(1), NodeId::new(2)],
            vec![0.5, 0.5],
        ))
        .expect("blend node");
    graph
        .add(NodeDef::output(NodeId::new(4), blend))
        .expect("output node");
    let frozen = graph.freeze().expect("freeze");
    let clips = [
        prism_anim_core::ClipId::new(0),
        prism_anim_core::ClipId::new(1),
    ];
    let mut builder = PlanBuilder::new(joints).expect("builder");
    let compiled = frozen.compile(&mut builder, &clips).expect("compile");
    (compiled, blend)
}

/// Builds a scene, its resources and its schedule.
fn build_scene(options: Options) -> Scene {
    let mut world = World::new();
    install(&mut world);

    let mut assets = AnimationAssets::new();
    let skeleton_handle = assets
        .add_skeleton("character", skeleton())
        .expect("skeleton");
    let mut clips = Vec::new();
    for (name, from, to) in &options.clips {
        let handle = assets
            .add_clip(*name, clip(name, *from, *to), skeleton_handle)
            .expect("clip");
        clips.push(handle);
    }
    for (index, name, at) in &options.notifies {
        let handle = clips[*index];
        assets
            .set_notifies(handle, vec![AnimNotify::gameplay(*name, *at)])
            .expect("notifies");
    }

    let (compiled, blend_node) = if options.blend {
        let (plan, node) = compile_blend(usize::from(JOINTS));
        (plan, Some(node))
    } else {
        (compile_single(usize::from(JOINTS)), None)
    };
    let plan = assets
        .add_plan("main", compiled, skeleton_handle)
        .expect("plan");
    let alt_plan = assets
        .add_plan("alt", compile_single(usize::from(JOINTS)), skeleton_handle)
        .ok();

    let skeleton_asset = assets.skeleton(skeleton_handle).expect("skeleton asset");
    let template = assets.plan(plan).expect("plan asset").template();

    let mut characters = Vec::new();
    for _ in 0..options.characters {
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
        if let Some(node) = blend_node {
            slots.bind_blend(node);
        }
        for (index, clip) in clips.iter().take(2).enumerate() {
            let slot = SlotIndex::new(u8::try_from(index).expect("slot"));
            slots.bind_slot(slot, *clip).expect("bind slot");
        }
        let entity = world.spawn((player, slots));
        characters.push(Character { entity, joints });
    }

    world.insert_resource(assets);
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
            evaluate_players.in_set(AnimationSet::Evaluate),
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
        characters,
        plan,
        alt_plan,
        clips,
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

    /// The player of `character`.
    fn player(&self, character: usize) -> &AnimationPlayer {
        self.world
            .get::<AnimationPlayer>(self.characters[character].entity)
            .expect("player")
    }

    /// Plays clip `clip` of the scene in slot 0 of `character`.
    fn play_clip(&mut self, character: usize, clip: usize) {
        let handle = self.clips[clip];
        let entity = self.characters[character].entity;
        let mut slots = self.world.get_mut::<AnimationSlots>(entity).expect("slots");
        slots
            .play(SlotIndex::new(0), handle, LoopMode::Loop)
            .expect("play");
    }

    /// Cross-fades slot `slot` of `character` to clip `clip`.
    fn transition_slot(
        &mut self,
        character: usize,
        slot: u8,
        clip: usize,
        settings: &prism_anim_runtime::InertializeSettings,
    ) {
        let handle = self.clips[clip];
        let entity = self.characters[character].entity;
        let mut slots = self.world.get_mut::<AnimationSlots>(entity).expect("slots");
        slots
            .transition_to(SlotIndex::new(slot), handle, settings)
            .expect("transition");
    }

    /// The local transform written for joint `joint` of `character`.
    fn joint_transform(&self, character: usize, joint: usize) -> Transform {
        let entity = self.characters[character].joints[joint];
        *self
            .world
            .get::<Transform>(entity)
            .expect("joint transform")
    }

    /// The propagated transform of joint `joint` of `character`.
    fn global_transform(&self, character: usize, joint: usize) -> GlobalTransform {
        let entity = self.characters[character].joints[joint];
        *self
            .world
            .get::<GlobalTransform>(entity)
            .expect("global transform")
    }

    /// Published events.
    fn events(&self) -> &AnimationEvents {
        self.world.resource::<AnimationEvents>()
    }

    /// Diagnostics.
    fn diagnostics(&self) -> &AnimationDiagnostics {
        self.world.resource::<AnimationDiagnostics>()
    }
}

/// Asserts every joint transform equals the pose the evaluator produced.
fn assert_transforms_match_pose(scene: &Scene) {
    for index in 0..scene.characters.len() {
        let pose = &scene.player(index).pose;
        for joint in 0..usize::from(JOINTS) {
            let expected = pose.get(JointIndex::new(joint as u16)).expect("pose joint");
            let actual = scene.joint_transform(index, joint);
            assert_eq!(
                (actual.translation, actual.rotation, actual.scale),
                (expected.translation, expected.rotation, expected.scale),
                "character {index} joint {joint} differs from the evaluated pose"
            );
        }
    }
}

/// Asserts world transforms equal the composition of the joint chain.
///
/// All test rotations are identity, so composition is translation addition.
fn assert_world_transforms_propagate(scene: &Scene) {
    for index in 0..scene.characters.len() {
        let root = scene.joint_transform(index, 0);
        let spine = scene.joint_transform(index, 1);
        let head = scene.joint_transform(index, 2);
        let expected_spine = Vec3::new(
            root.translation.x + spine.translation.x,
            root.translation.y + spine.translation.y,
            root.translation.z + spine.translation.z,
        );
        let expected_head = Vec3::new(
            expected_spine.x + head.translation.x,
            expected_spine.y + head.translation.y,
            expected_spine.z + head.translation.z,
        );
        assert_approx(
            scene.global_transform(index, 0).translation(),
            root.translation,
        );
        assert_approx(
            scene.global_transform(index, 1).translation(),
            expected_spine,
        );
        assert_approx(
            scene.global_transform(index, 2).translation(),
            expected_head,
        );
    }
}

/// Asserts two vectors are equal within `1e-5`.
fn assert_approx(actual: Vec3, expected: Vec3) {
    let delta = Vec3::new(
        (actual.x - expected.x).abs(),
        (actual.y - expected.y).abs(),
        (actual.z - expected.z).abs(),
    );
    assert!(
        delta.x < 1e-5 && delta.y < 1e-5 && delta.z < 1e-5,
        "expected {expected:?}, got {actual:?}"
    );
}

#[test]
fn transforms_follow_the_evaluated_pose_for_ninety_ticks() {
    let mut scene = build_scene(Options {
        characters: 2,
        ..Options::default()
    });
    scene.play_clip(0, 0);

    for frame in 0..90 {
        scene.tick();
        assert_transforms_match_pose(&scene);
        assert_world_transforms_propagate(&scene);
        assert_eq!(
            scene.diagnostics().players_evaluated,
            2,
            "frame {frame}: both characters evaluate"
        );
    }

    let walked = scene.joint_transform(0, 0).translation;
    assert!(walked.y > 0.0, "the character actually moved: {walked:?}");
}

#[test]
fn plan_change_rebuilds_the_evaluator_once() {
    let mut scene = build_scene(Options::default());
    let alt_plan = scene.alt_plan.expect("alt plan");
    scene.tick_n(4);
    let before = scene.diagnostics().evaluator_rebuilds;
    assert_eq!(before, 0, "no rebuild while the plan is stable");

    let entity = scene.characters[0].entity;
    scene
        .world
        .get_mut::<AnimationPlayer>(entity)
        .expect("player")
        .plan = alt_plan;
    scene.tick();
    assert_eq!(
        scene.diagnostics().evaluator_rebuilds,
        before + 1,
        "one rebuild after the plan changed"
    );
    scene.tick_n(5);
    assert_eq!(
        scene.diagnostics().evaluator_rebuilds,
        before + 1,
        "no further rebuild while the plan is stable"
    );
    assert_eq!(scene.player(0).plan, alt_plan);
}

#[test]
fn replay_is_bit_identical_over_three_hundred_ticks() {
    let record = || {
        let mut scene = build_scene(Options {
            clips: vec![
                ("walk", Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.5, 0.0)),
                ("run", Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.3, 1.5, 0.0)),
            ],
            blend: true,
            characters: 2,
            notifies: vec![(0, "footstep", Tick::new(TICKS_PER_SECOND / 2))],
        });
        scene.play_clip(0, 0);
        scene.play_clip(1, 0);
        let mut frames = Vec::new();
        for _ in 0..300 {
            scene.tick();
            let mut frame = Vec::new();
            for character in 0..scene.characters.len() {
                for joint in 0..usize::from(JOINTS) {
                    let transform = scene.joint_transform(character, joint);
                    frame.extend(
                        transform
                            .translation
                            .to_array()
                            .iter()
                            .map(|v| u64::from(v.to_bits())),
                    );
                    frame.extend(
                        transform
                            .rotation
                            .to_array()
                            .iter()
                            .map(|v| u64::from(v.to_bits())),
                    );
                    frame.extend(
                        transform
                            .scale
                            .to_array()
                            .iter()
                            .map(|v| u64::from(v.to_bits())),
                    );
                }
                frame.push(u64::from(
                    scene
                        .global_transform(character, 2)
                        .translation()
                        .y
                        .to_bits(),
                ));
            }
            for event in scene.events().iter() {
                frame.push(u64::from(event.sequence));
                frame.push(event.entity.to_bits());
                frame.push(fnv(event.name().as_bytes()));
            }
            frames.push(frame);
        }
        frames
    };

    let first = record();
    let second = record();
    assert_eq!(first.len(), 300);
    assert_eq!(first, second, "two fresh worlds diverge during replay");
    assert!(
        first.iter().any(|frame| !frame.is_empty()) && first.iter().any(|frame| frame.len() > 30),
        "the recording captured transforms and events"
    );
}

/// Small FNV-1a hash, used to fold a notify name into the replay recording.
fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[test]
fn missing_assets_and_joints_are_counted_not_panicked() {
    let mut scene = build_scene(Options::default());
    scene.tick();

    let entity = scene.characters[0].entity;
    scene
        .world
        .get_mut::<AnimationPlayer>(entity)
        .expect("player")
        .plan = PlanHandle::new(99);
    let before = scene.diagnostics().missing_assets;
    scene.tick();
    assert!(
        scene.diagnostics().missing_assets > before,
        "an unknown plan is reported"
    );

    let missing = scene.diagnostics().missing_assets;
    let empty = scene.world.spawn((GlobalTransform::IDENTITY,));
    scene
        .world
        .get_mut::<AnimationPlayer>(entity)
        .expect("player")
        .plan = scene.plan;
    let mut joints = scene
        .world
        .get::<AnimationPlayer>(entity)
        .expect("player")
        .joints
        .clone();
    joints[1] = empty;
    scene
        .world
        .get_mut::<AnimationPlayer>(entity)
        .expect("player")
        .joints = joints;
    scene.tick();
    assert!(
        scene.diagnostics().missing_assets > missing,
        "a joint without a Transform is reported"
    );

    let mut slots = AnimationSlots::new();
    assert!(
        slots
            .play(SlotIndex::new(0), ClipHandle::new(42), LoopMode::Loop)
            .is_err(),
        "an unbound clip is rejected"
    );
}

#[test]
fn notifies_fire_once_per_crossing() {
    let mut scene = build_scene(Options {
        notifies: vec![(0, "footstep", Tick::new(TICKS_PER_SECOND / 2))],
        ..Options::default()
    });
    scene.play_clip(0, 0);

    let mut counts = Vec::new();
    for _ in 0..250 {
        scene.tick();
        let fired = scene
            .events()
            .iter()
            .filter(|event| event.name() == "footstep")
            .count();
        assert!(fired <= 1, "a single frame fires a notify at most once");
        counts.push(fired);
    }
    let total: usize = counts.iter().sum();
    assert_eq!(
        total, 4,
        "4.16 seconds of a one-second loop crosses 4 times"
    );
}

#[test]
fn slot_transition_is_continuous() {
    let mut scene = build_scene(Options {
        clips: vec![
            ("idle", Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
            ("lean", Vec3::new(0.05, 0.0, 0.0), Vec3::new(0.05, 0.0, 0.0)),
        ],
        blend: true,
        ..Options::default()
    });
    scene.play_clip(0, 0);
    scene.tick_n(3);

    let settings = AnimationConfig::default()
        .with_transition_ticks(TICKS_PER_SECOND)
        .inertialize;
    scene.transition_slot(0, 1, 1, &settings);

    let mut previous = scene.joint_transform(0, 0).translation;
    let mut worst = 0.0_f32;
    for _ in 0..70 {
        scene.tick();
        let current = scene.joint_transform(0, 0).translation;
        let delta = Vec3::new(
            (current.x - previous.x).abs(),
            (current.y - previous.y).abs(),
            (current.z - previous.z).abs(),
        );
        worst = worst.max(delta.x).max(delta.y).max(delta.z);
        previous = current;
    }
    assert!(
        worst < 1e-3,
        "per-frame pose delta {worst} exceeds the continuity budget"
    );
    assert_approx(
        previous,
        scene
            .player(0)
            .pose
            .get(JointIndex::new(0))
            .expect("joint")
            .translation,
    );
}

#[test]
fn frozen_poses_do_not_rewrite_transforms() {
    let mut scene = build_scene(Options::default());
    scene.play_clip(0, 0);
    scene.tick_n(3);

    let before: Vec<Transform> = (0..usize::from(JOINTS))
        .map(|joint| scene.joint_transform(0, joint))
        .collect();
    scene
        .world
        .resource_mut::<AnimationTime>()
        .set_delta(Tick::ZERO);
    scene.tick();
    assert_eq!(
        scene.diagnostics().joint_writes,
        0,
        "a player whose clock did not advance rewrites nothing"
    );
    for (joint, then) in before.iter().enumerate() {
        let now = scene.joint_transform(0, joint);
        let then = *then;
        assert_eq!(now.translation, then.translation);
        assert_eq!(now.rotation, then.rotation);
        assert_eq!(now.scale, then.scale);
    }
}
