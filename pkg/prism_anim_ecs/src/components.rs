//! The per-character components.
//!
//! # Invariants
//!
//! - [`AnimationPlayer`] owns every piece of per-character animation state:
//!   the patch the evaluator reads, the pose it writes, the history the
//!   inertializer reads, the slot phases, and the entity list that maps a
//!   joint index to the entity carrying that joint's `Transform`.
//! - `pose.len() == history.len() == bind.len() == template.joint_count()` and
//!   every one of them is allocated once, at construction. No system resizes
//!   them, so evaluation never allocates.
//! - `joints.len()` may be shorter than `pose.len()` (a partially bound rig).
//!   Resolve writes `min(joints.len(), pose.len())` joints and never indexes
//!   past either.
//! - [`AnimationEvaluator`] is rebuilt only when its `last_plan` differs from
//!   the player's plan. A rebuild reallocates the evaluator's scratch, so it is
//!   the one allocation the layer performs at runtime — and the diagnostics
//!   counter `evaluator_rebuilds` makes it visible.
//! - The evaluator's `tick` is the *player's* clip clock. It exists because a
//!   frozen plan samples clips at `clip.local_tick(tick)` using `EvalContext::tick`,
//!   which is the same tick for every player in a world; giving each player its
//!   own clock is what lets two characters play at different speeds.
//! - [`DrivenBySim`] on a joint entity makes Resolve skip that joint: a physics
//!   or procedural simulator owns the transform for this frame (§23).
//! - `weight` fades the whole player toward the skeleton's rest pose. The rest
//!   pose is cached in `bind`, so a fade costs no allocation and no asset
//!   lookup; `weight == 1.0` skips the fade entirely.

use alloc::sync::Arc;

use prism_anim_core::{
    AnimError, AnimResult, JointIndex, JointMask, JointTransform, Pose, PoseHistory, Rational,
    Skeleton, Tick,
};
use prism_anim_runtime::{CompiledPlan, Evaluator, PlanPatch, PlanTemplate};
use prism_ecs::prelude::{Component, Entity};

use crate::handle::{PlanHandle, SkeletonHandle};

/// Animation state for one character.
pub struct AnimationPlayer {
    /// Skeleton this character is skinned to.
    pub skeleton: SkeletonHandle,
    /// Plan evaluated while the character is animated.
    pub plan: PlanHandle,
    /// Per-frame evaluator parameters, including the slot blend weights.
    pub patch: PlanPatch,
    /// Recent output poses, read by inertialization nodes.
    pub history: PoseHistory,
    /// Slot positions inside their clips.
    pub phases: prism_anim_runtime::SlotPhases,
    /// The pose produced by the last evaluation.
    pub pose: Pose,
    /// Entity carrying the `Transform` of joint `i`.
    pub joints: Vec<Entity>,
    /// Player contribution in `[0, 1]`, fading toward the rest pose.
    pub weight: f32,
    /// Playback speed applied to the world tick for this character.
    pub speed: Rational,
    /// When `false` the player keeps its pose but is not re-evaluated.
    pub active: bool,
    /// Cached rest pose used by [`AnimationPlayer::weight`].
    bind: Pose,
}

impl std::fmt::Debug for AnimationPlayer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AnimationPlayer")
            .field("skeleton", &self.skeleton)
            .field("plan", &self.plan)
            .field("joints", &self.joints.len())
            .field("weight", &self.weight)
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl AnimationPlayer {
    /// Builds a player for `skeleton` evaluated through `template`.
    ///
    /// # Errors
    ///
    /// `Malformed` when the skeleton's joint count differs from the plan's.
    pub fn new(
        skeleton: SkeletonHandle,
        plan: PlanHandle,
        skeleton_asset: &Skeleton,
        template: &PlanTemplate,
    ) -> AnimResult<Self> {
        let joints = skeleton_asset.len();
        if joints == 0 || joints != template.joint_count() {
            return Err(AnimError::malformed("player joint count"));
        }
        let bind = Pose::from_skeleton(skeleton_asset);
        Ok(Self {
            skeleton,
            plan,
            patch: PlanPatch::new(template),
            history: PoseHistory::new(joints),
            phases: prism_anim_runtime::SlotPhases::default(),
            pose: bind.clone(),
            joints: Vec::new(),
            weight: 1.0,
            speed: Rational::ONE,
            active: true,
            bind,
        })
    }

    /// Number of joints this player evaluates.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.pose.len()
    }

    /// The cached rest pose.
    #[must_use]
    pub fn bind_pose(&self) -> &Pose {
        &self.bind
    }

    /// Binds the entity of each joint, truncating to the pose length.
    pub fn bind_joints(&mut self, joints: Vec<Entity>) {
        let limit = self.pose.len();
        self.joints = joints;
        self.joints.truncate(limit);
    }

    /// Returns `true` when every joint has an entity.
    #[must_use]
    pub fn is_fully_bound(&self) -> bool {
        self.joints.len() == self.pose.len()
    }

    /// Number of joints Resolve may write for this player.
    #[must_use]
    pub fn writable_joints(&self) -> usize {
        self.joints.len().min(self.pose.len())
    }

    /// Clamps `weight` into `[0, 1]`.
    pub fn sanitize_weight(&mut self) {
        self.weight = if self.weight.is_finite() {
            self.weight.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    /// Blends the current pose toward the rest pose by `weight`.
    ///
    /// In place and allocation free. A weight of one leaves the pose untouched,
    /// which is the common case and costs a compare.
    pub fn apply_weight(&mut self) {
        let weight = self.weight.clamp(0.0, 1.0);
        if weight >= 1.0 {
            return;
        }
        let count = self.pose.len().min(self.bind.len());
        for index in 0..count {
            let joint = JointIndex::new(u16::try_from(index).unwrap_or(u16::MAX));
            let (Some(rest), Some(current)) = (self.bind.get(joint), self.pose.get(joint)) else {
                break;
            };
            self.pose.set(
                joint,
                JointTransform {
                    translation: rest.translation.lerp(current.translation, weight),
                    rotation: rest.rotation.slerp(current.rotation, weight),
                    scale: rest.scale.lerp(current.scale, weight),
                },
            );
        }
    }

    /// Returns the transform of one joint from the last evaluation.
    #[must_use]
    pub fn joint_transform(&self, index: usize) -> Option<JointTransform> {
        let joint = JointIndex::new(u16::try_from(index).ok()?);
        self.pose.get(joint)
    }
}

impl Component for AnimationPlayer {}

/// A live evaluator bound to one player's plan.
pub struct AnimationEvaluator {
    evaluator: Evaluator<'static>,
    last_plan: PlanHandle,
    tick: Tick,
}

impl std::fmt::Debug for AnimationEvaluator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AnimationEvaluator")
            .field("plan", &self.last_plan)
            .field("tick", &self.tick)
            .finish_non_exhaustive()
    }
}

impl AnimationEvaluator {
    /// Builds an evaluator for `compiled`.
    ///
    /// `masks` is the plan's mask table, taken from
    /// [`AnimationAssets::masks_shared`](crate::AnimationAssets::masks_shared).
    ///
    /// # Errors
    ///
    /// Propagates the runtime's construction errors (patch/index size mismatch).
    pub fn new(
        plan: PlanHandle,
        compiled: &CompiledPlan,
        masks: Arc<[JointMask]>,
    ) -> AnimResult<Self> {
        let template = Arc::new(compiled.template().clone());
        let evaluator = Evaluator::new_shared(template, masks)?;
        Ok(Self {
            evaluator,
            last_plan: plan,
            tick: Tick::ZERO,
        })
    }

    /// Rebinds the evaluator to another plan, allocating new scratch.
    ///
    /// # Errors
    ///
    /// Propagates the runtime's construction errors; on error the evaluator
    /// keeps its previous binding.
    pub fn rebuild(
        &mut self,
        plan: PlanHandle,
        compiled: &CompiledPlan,
        masks: Arc<[JointMask]>,
    ) -> AnimResult<()> {
        let template = Arc::new(compiled.template().clone());
        let evaluator = Evaluator::new_shared(template, masks)?;
        self.evaluator = evaluator;
        self.last_plan = plan;
        Ok(())
    }

    /// The plan this evaluator was built for.
    #[must_use]
    pub fn plan(&self) -> PlanHandle {
        self.last_plan
    }

    /// Returns `true` when the evaluator is already bound to `plan`.
    #[must_use]
    pub fn is_bound_to(&self, plan: PlanHandle) -> bool {
        self.last_plan == plan
    }

    /// The player-local clip clock.
    #[must_use]
    pub fn tick(&self) -> Tick {
        self.tick
    }

    /// Moves the clip clock forward, saturating.
    pub fn advance_tick(&mut self, delta: Tick) -> Tick {
        self.tick = self.tick.saturating_add(delta);
        self.tick
    }

    /// Places the clip clock at `tick`.
    pub fn set_tick(&mut self, tick: Tick) {
        self.tick = tick;
    }

    /// The underlying runtime evaluator.
    #[must_use]
    pub fn evaluator(&self) -> &Evaluator<'static> {
        &self.evaluator
    }

    /// The underlying runtime evaluator, mutably.
    pub fn evaluator_mut(&mut self) -> &mut Evaluator<'static> {
        &mut self.evaluator
    }
}

impl Component for AnimationEvaluator {}

/// Marks a joint entity whose transform a simulator owns this frame.
///
/// Resolve skips these joints instead of overwriting a physics or procedural
/// result. The component is a unit marker: the simulator that owns the joint is
/// responsible for the transform, and removing the marker returns the joint to
/// animation control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrivenBySim;

impl Component for DrivenBySim {}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::{ClipId, Joint, NodeId};
    use prism_anim_runtime::{AnimGraph, NodeDef, PlanBuilder};

    fn skeleton(joints: usize) -> Skeleton {
        let mut built = Vec::with_capacity(joints);
        for index in 0..joints {
            built.push(Joint::new(
                if index == 0 {
                    None
                } else {
                    Some(JointIndex::new(u16::try_from(index - 1).expect("index")))
                },
                format!("j{index}"),
                JointTransform::IDENTITY,
            ));
        }
        Skeleton::new(built).expect("skeleton")
    }

    /// A plan that samples clip 0 and outputs it: enough to size a patch.
    fn plan(joints: usize) -> CompiledPlan {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(NodeId::new(1), ClipId::new(0)))
            .expect("sample node")
            .add(NodeDef::output(NodeId::new(2), NodeId::new(1)))
            .expect("output node");
        let frozen = graph.freeze().expect("freeze");
        let mut builder = PlanBuilder::new(joints).expect("builder");
        frozen
            .compile(&mut builder, &[ClipId::new(0)])
            .expect("compile")
    }

    fn player(joints: usize) -> AnimationPlayer {
        let skeleton = skeleton(joints);
        let compiled = plan(joints);
        AnimationPlayer::new(
            SkeletonHandle::new(0),
            PlanHandle::new(0),
            &skeleton,
            compiled.template(),
        )
        .expect("player")
    }

    fn joint_entity() -> Entity {
        Entity::from_bits(1_u64 << 32).expect("entity")
    }

    #[test]
    fn weight_fades_toward_the_rest_pose() {
        let mut player = player(2);
        let joint = JointIndex::new(1);
        player.pose.set(
            joint,
            JointTransform {
                translation: prism_math::Vec3::new(4.0, 0.0, 0.0),
                ..JointTransform::IDENTITY
            },
        );
        player.weight = 0.5;
        player.apply_weight();
        let blended = player.pose.get(joint).expect("joint");
        assert!((blended.translation.x - 2.0).abs() < 1e-6);
        // Fully faded out returns the rest pose exactly.
        player.weight = 0.0;
        player.apply_weight();
        assert!(
            player
                .pose
                .get(joint)
                .expect("joint")
                .translation
                .length_squared()
                < 1e-12
        );
    }

    #[test]
    fn full_weight_keeps_the_evaluated_pose() {
        let mut player = player(3);
        let joint = JointIndex::new(2);
        let posed = JointTransform {
            translation: prism_math::Vec3::new(0.0, 7.0, 0.0),
            ..JointTransform::IDENTITY
        };
        player.pose.set(joint, posed);
        player.weight = 1.0;
        player.apply_weight();
        assert_eq!(player.pose.get(joint), Some(posed));
    }

    #[test]
    fn constructor_rejects_a_joint_count_mismatch() {
        let skeleton = skeleton(3);
        let compiled = plan(2);
        let error = AnimationPlayer::new(
            SkeletonHandle::new(0),
            PlanHandle::new(0),
            &skeleton,
            compiled.template(),
        )
        .expect_err("mismatch");
        assert_eq!(
            error.code(),
            AnimError::malformed("player joint count").code()
        );
    }

    #[test]
    fn binding_joints_truncates_to_the_pose() {
        let mut player = player(2);
        let entity = joint_entity();
        player.bind_joints(vec![entity, entity, entity]);
        assert_eq!(player.joints.len(), 2);
        assert!(player.is_fully_bound());
        assert_eq!(player.writable_joints(), 2);
    }

    #[test]
    fn evaluator_reports_its_binding() {
        let compiled = plan(2);
        let masks = Arc::from(compiled.masks().to_vec().into_boxed_slice());
        let evaluator =
            AnimationEvaluator::new(PlanHandle::new(7), &compiled, masks).expect("evaluator");
        assert_eq!(evaluator.plan(), PlanHandle::new(7));
        assert!(evaluator.is_bound_to(PlanHandle::new(7)));
        assert!(!evaluator.is_bound_to(PlanHandle::new(8)));
        assert_eq!(evaluator.tick(), Tick::ZERO);
    }

    #[test]
    fn evaluator_clock_advances_saturating() {
        let compiled = plan(2);
        let masks = Arc::from(compiled.masks().to_vec().into_boxed_slice());
        let mut evaluator = AnimationEvaluator::new(PlanHandle::new(0), &compiled, masks)
            .expect("evaluator");
        assert_eq!(evaluator.advance_tick(Tick::new(5)), Tick::new(5));
        evaluator.set_tick(Tick::new(i64::MAX));
        assert_eq!(evaluator.advance_tick(Tick::new(1)), Tick::new(i64::MAX));
    }
}
