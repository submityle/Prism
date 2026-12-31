//! The one synthetic scene the report measures.
//!
//! Design §25.4 pins the A0 scene: a 60-joint hero evaluated through a graph
//! that blends three sampled clips, layers an additive delta through a joint
//! mask and passes the result through an inertialize slot. Every metric in
//! [`crate::metrics`] runs against this module so the numbers describe one
//! workload, not three unrelated microbenchmarks.
//!
//! Everything here is deterministic: the clips come from
//! [`prism_anim_compress::synthetic_clip`], the skeleton is a fixed chain, and
//! the graph is built in a fixed order.

use prism_anim_compress::{synthetic_clip, SourceClip, SourceTrack, SynthSpec};
use prism_anim_core::{
    AnimError, AnimResult, ClipHeader, ClipId, HermiteCurve, Joint, JointIndex, JointMask,
    JointTransform, Key, Pose, QuatCurve, Skeleton, Tick,
};
use prism_anim_runtime::{
    AnimGraph, ClipTrack, CompiledPlan, Evaluator, FrozenGraph, NodeDef, PlanBuilder, PlanPatch,
    PoseClip,
};
use prism_math::{Quat, Vec3};

/// Joints in the A0 hero.
pub const JOINT_COUNT: usize = 60;
/// Joints the mask and additive layers touch (an upper-body band).
pub const MASKED_JOINTS: usize = 12;
/// Ticks per A0 frame: 60 fps at [`prism_anim_core::TICKS_PER_SECOND`].
pub const FRAME_DELTA: Tick = Tick::new(16_667);

/// Per-clip authoring shapes: `(frames, duration seconds)`.
///
/// Three different durations and key counts keep the blend's three samplers
/// doing genuinely different work instead of sampling three copies of one
/// curve.
const CLIP_SHAPES: [(u32, f64); 3] = [(60, 2.0), (45, 1.5), (75, 2.5)];

/// Builds the 60-joint hero skeleton: a root plus a spine chain.
///
/// # Panics
///
/// Panics only when the literal joint table is invalid, which is a compile-time
/// property of this module, not a runtime input.
#[must_use]
pub fn skeleton() -> Skeleton {
    let mut joints = Vec::with_capacity(JOINT_COUNT);
    for index in 0..JOINT_COUNT {
        let parent = JointIndex::new(u16::try_from(index).unwrap_or(0));
        let (parent, rest) = if index == 0 {
            (None, JointTransform::IDENTITY)
        } else {
            (
                Some(JointIndex::new(parent.get().saturating_sub(1))),
                JointTransform::from_parts(Vec3::new(0.0, 0.12, 0.01), Quat::IDENTITY, Vec3::ONE),
            )
        };
        joints.push(Joint::new(parent, format!("joint_{index:02}"), rest));
    }
    Skeleton::new(joints).expect("the A0 joint table is static and valid")
}

/// Joints the upper-body mask covers: the middle third of the chain.
#[must_use]
pub fn masked_joints() -> Vec<JointIndex> {
    (JOINT_COUNT / 3..JOINT_COUNT / 3 + MASKED_JOINTS)
        .filter_map(|index| u16::try_from(index).ok())
        .map(JointIndex::new)
        .collect()
}

/// The upper-body joint mask.
#[must_use]
pub fn upper_body_mask() -> JointMask {
    JointMask::from_indices(JOINT_COUNT, &masked_joints())
}

/// Source clips for the three samplers.
#[must_use]
pub fn sources() -> Vec<SourceClip> {
    CLIP_SHAPES
        .iter()
        .map(|(frames, seconds)| {
            synthetic_clip(&SynthSpec {
                joints: u16::try_from(JOINT_COUNT).unwrap_or(u16::MAX),
                duration: Tick::from_seconds(*seconds),
                frames: *frames,
            })
        })
        .collect()
}

/// Converts one authoring clip into a runtime [`PoseClip`].
///
/// # Errors
///
/// Propagates the curve builders' and [`PoseClip::new`]'s validation.
pub fn pose_clip(name: &str, source: &SourceClip) -> AnimResult<PoseClip> {
    let joints = usize::from(source.joint_count);
    let mut tracks: Vec<ClipTrack> = (0..joints)
        .filter_map(|index| u16::try_from(index).ok())
        .map(|index| ClipTrack::new(JointIndex::new(index)))
        .collect();

    for track in &source.tracks {
        let index = usize::from(track.joint());
        let target = tracks.get_mut(index).ok_or(AnimError::Malformed {
            context: "clip track joint out of range",
        })?;
        match track {
            SourceTrack::Translation { keys, .. } => {
                let keys = keys
                    .iter()
                    .map(|key| Key::new(key.tick, key.value))
                    .collect();
                *target = target
                    .clone()
                    .with_translation(HermiteCurve::new(keys)?.with_auto_tangents());
            }
            SourceTrack::Rotation { keys, .. } => {
                *target = target.clone().with_rotation(QuatCurve::new(keys.clone())?);
            }
            SourceTrack::Scale { keys, .. } => {
                let keys = keys
                    .iter()
                    .map(|key| Key::new(key.tick, key.value))
                    .collect();
                *target = target
                    .clone()
                    .with_scale(HermiteCurve::new(keys)?.with_auto_tangents());
            }
        }
    }

    let header = ClipHeader::new(name, source.duration, source.joint_count)?;
    PoseClip::new(header, tracks)
}

/// The three runtime clips the graph samples.
///
/// # Errors
///
/// Propagates [`pose_clip`]'s validation.
pub fn pose_clips() -> AnimResult<Vec<PoseClip>> {
    sources()
        .iter()
        .enumerate()
        .map(|(index, source)| pose_clip(&format!("clip_{index}"), source))
        .collect()
}

/// Node ids used by the A0 graph, in evaluation order.
pub mod nodes {
    use prism_anim_core::NodeId;

    /// First sampled clip.
    pub const SAMPLE_A: NodeId = NodeId::new(0);
    /// Second sampled clip.
    pub const SAMPLE_B: NodeId = NodeId::new(1);
    /// Third sampled clip.
    pub const SAMPLE_C: NodeId = NodeId::new(2);
    /// Three-way blend of the samples.
    pub const BLEND: NodeId = NodeId::new(3);
    /// Additive layer over the blend.
    pub const ADDITIVE: NodeId = NodeId::new(4);
    /// Masked override of the additive result.
    pub const MASK: NodeId = NodeId::new(5);
    /// Inertialize slot over the mask.
    pub const INERTIALIZE: NodeId = NodeId::new(6);
    /// Graph output.
    pub const OUTPUT: NodeId = NodeId::new(7);
}

/// Clip ids in the order the evaluator's clip slice must hold them.
#[must_use]
pub fn clip_ids() -> [ClipId; 3] {
    [ClipId::new(0), ClipId::new(1), ClipId::new(2)]
}

/// Builds the A0 graph.
///
/// Shape: `sample A,B,C -> blend(0.5,0.3,0.2) -> additive(blend, B, C, 0.35,
/// mask) -> mask(additive, A, upper-body) -> inertialize(0.18 s) -> output`.
///
/// The additive node consumes three inputs exactly as
/// [`NodeDef::additive`] requires: base, additive sample and reference sample.
///
/// # Errors
///
/// Propagates the graph's structural validation.
pub fn graph() -> AnimResult<AnimGraph> {
    let mask = upper_body_mask();
    let [clip_a, clip_b, clip_c] = clip_ids();
    let mut graph = AnimGraph::new();
    graph.add(NodeDef::sample_clip(nodes::SAMPLE_A, clip_a))?;
    graph.add(NodeDef::sample_clip(nodes::SAMPLE_B, clip_b))?;
    graph.add(NodeDef::sample_clip(nodes::SAMPLE_C, clip_c))?;
    graph.add(NodeDef::blend(
        nodes::BLEND,
        vec![nodes::SAMPLE_A, nodes::SAMPLE_B, nodes::SAMPLE_C],
        vec![0.5, 0.3, 0.2],
    ))?;
    graph.add(NodeDef::additive(
        nodes::ADDITIVE,
        nodes::BLEND,
        nodes::SAMPLE_B,
        nodes::SAMPLE_C,
        0.35,
        mask.clone(),
    ))?;
    graph.add(NodeDef::mask(
        nodes::MASK,
        nodes::ADDITIVE,
        nodes::SAMPLE_A,
        mask,
    ))?;
    graph.add(NodeDef::inertialize(nodes::INERTIALIZE, nodes::MASK, 0.18))?;
    graph.add(NodeDef::output(nodes::OUTPUT, nodes::INERTIALIZE))?;
    Ok(graph)
}

/// The compiled A0 plan plus the clips it samples.
///
/// The plan is *not* cloneable on purpose: one evaluator per character is the
/// real usage, so the report builds a new evaluator per character and lets them
/// all borrow this one plan.
#[derive(Debug)]
pub struct HeroScene {
    /// The A0 skeleton.
    pub skeleton: Skeleton,
    /// The compiled graph.
    pub plan: CompiledPlan,
    /// The clips, indexed exactly like [`clip_ids`].
    pub clips: Vec<PoseClip>,
}

impl HeroScene {
    /// Builds the skeleton, clips and compiled plan.
    ///
    /// # Errors
    ///
    /// Propagates clip and graph validation.
    pub fn new() -> AnimResult<Self> {
        let skeleton = skeleton();
        let clips = pose_clips()?;
        let graph = graph()?;
        let frozen: FrozenGraph = graph.freeze()?;
        let mut builder = PlanBuilder::new(JOINT_COUNT)?;
        let plan = frozen.compile(&mut builder, &clip_ids())?;
        Ok(Self {
            skeleton,
            plan,
            clips,
        })
    }

    /// Creates a runtime patch seeded with the authored defaults.
    #[must_use]
    pub fn patch(&self) -> PlanPatch {
        self.plan.patch()
    }

    /// Creates one evaluator borrowing this scene's plan and mask table.
    ///
    /// # Errors
    ///
    /// Propagates the evaluator's slot allocation validation.
    pub fn evaluator(&self) -> AnimResult<Evaluator<'_>> {
        Evaluator::new(self.plan.template(), self.plan.masks())
    }

    /// A pose sized for the A0 skeleton.
    #[must_use]
    pub fn pose(&self) -> Pose {
        Pose::new(self.skeleton.len())
    }
}
