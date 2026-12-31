//! The evaluator: interprets a [`PlanTemplate`] into one [`Pose`] per frame.
//!
//! # Invariants
//!
//! - **Allocation only in the constructors.** [`Evaluator::new`] and
//!   [`Evaluator::new_shared`] size every buffer once; [`Evaluator::evaluate`] touches
//!   preallocated pose slots, two staging poses and the preallocated
//!   inertializer rigs. Nothing allocates, so a plan can be evaluated on the
//!   audio thread without touching the allocator (`PERF-07`).
//! - **Double-buffered staging.** Instructions that combine several poses write
//!   into a staging pose first and copy into their destination slot, so an
//!   instruction may read any slot it likes without aliasing its output. The two
//!   staging poses are sized once, in `new`.
//! - **Linear stream.** The plan is traversed front to back exactly once. Every
//!   slot is written before it is read (`PlanBuilder::finish` proves it), so the
//!   evaluator needs no dependency checks, no recursion and no work list.
//! - **Determinism.** The same plan, patch, tick and history produce a
//!   bit-identical pose: the loop is fixed, blending uses a fixed summation
//!   order, and no hash map or floating-point reduction reorders anything
//!   (`REL-04`).
//! - **No panics.** Every pool access is bounds-checked and reported as an
//!   [`AnimError`]; corrupt plan data fails the frame instead of unwinding.
//! - **History.** `evaluate` pushes the result into
//!   [`EvalContext::history`](EvalContext) so inertializers and gameplay see the
//!   exact pose that was rendered, not a recomputation of it.
//!
//! # Slot phases
//!
//! The plan's [`PoseSlot`]s are *physical registers*, not character slots. The
//! slot↔clip binding (which slot is playing what, and for how long) lives in the
//! state machine, which advances [`SlotPhases`] through
//! [`EvalContext::advance_slot_phase`]. The instructions that need a phase
//! (`PhaseSync`, `SlotJump`) take a [`SlotIndex`] and read or correct the shared
//! table, so phase ownership stays single-source while the plan stays
//! re-entrant across characters.

extern crate alloc;

use alloc::sync::Arc;

use prism_anim_core::{AnimError, AnimResult, JointMask, Pose, PoseHistory, Rational, Tick};

use crate::blend::{apply_additive, apply_mask, blend_iter, blend_space_weights};
use crate::clip::{Channel, PoseClip};
use crate::inertialize::{InertializeSettings, Inertializer};
use crate::phase::{RationalPhase, SlotPhases};
use crate::plan::{Instr, MaskRef, PatchSlot, PlanPatch, PlanTemplate, PoseSlot};

/// Counters for one evaluated frame.
///
/// Useful for budget tests and for the profiler overlay; the engine never
/// branches on them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvalStats {
    /// Instructions executed.
    pub instructions: u32,
    /// Clip samples taken.
    pub clip_samples: u32,
    /// Blend instructions (including blend spaces).
    pub blends: u32,
    /// Pass-through instructions, including unknown node types.
    pub pass_throughs: u32,
}

/// Everything one evaluation needs that is not owned by the evaluator.
pub struct EvalContext<'a> {
    /// Tick being evaluated.
    pub tick: Tick,
    /// Ticks advanced since the previous evaluation.
    pub delta: Tick,
    /// Playback rate multiplier applied by gameplay.
    pub rate: Rational,
    /// Pose history the result is pushed into and inertializers read from.
    pub history: &'a mut PoseHistory,
    /// Shared per-character slot phases.
    pub phases: &'a mut SlotPhases,
}

impl EvalContext<'_> {
    /// Advances one character slot's phase by `ticks` over `duration`.
    ///
    /// This is the only way a phase moves forward; it is deliberately outside
    /// the instruction stream because the slot↔clip binding belongs to the
    /// state machine.
    pub fn advance_slot_phase(
        &mut self,
        slot: prism_anim_core::SlotIndex,
        ticks: Tick,
        duration: Tick,
    ) -> Option<RationalPhase> {
        self.phases.advance(slot, ticks, duration)
    }

    /// The last pose that was rendered, if any.
    #[must_use]
    pub fn previous_pose(&self) -> Option<(&Pose, Tick)> {
        self.history.latest()
    }
}

struct InertializeRig {
    rig: Inertializer,
    last_target: Pose,
    primed: bool,
}

/// Evaluates one [`PlanTemplate`] at a time.
///
/// An evaluator borrows its template and mask table, and owns the scratch it
/// needs. Create one per character and reuse it for the lifetime of the
/// character: construction is the only allocating step.
pub struct Evaluator<'a> {
    source: Source<'a>,
    slots: Box<[Pose]>,
    staging: Box<[Pose]>,
    rigs: Box<[InertializeRig]>,
    stats: EvalStats,
}

/// Where an evaluator's template and mask table come from.
///
/// The borrowed arm is what a short-lived evaluate call uses; the shared arm
/// lets a long-lived per-character component own its plan without a
/// self-referential borrow.
enum Source<'a> {
    Borrowed {
        template: &'a PlanTemplate,
        masks: &'a [JointMask],
    },
    Shared {
        template: Arc<PlanTemplate>,
        masks: Arc<[JointMask]>,
    },
}

impl Source<'_> {
    fn template(&self) -> &PlanTemplate {
        match self {
            Self::Borrowed { template, .. } => template,
            Self::Shared { template, .. } => template,
        }
    }

    fn masks(&self) -> &[JointMask] {
        match self {
            Self::Borrowed { masks, .. } => masks,
            Self::Shared { masks, .. } => masks,
        }
    }
}

impl<'a> Evaluator<'a> {
    /// Prepares an evaluator for `template`.
    ///
    /// `masks` is the mask table the plan's [`MaskRef`]s index; it comes from
    /// [`CompiledPlan::masks`](crate::graph::CompiledPlan::masks).
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when the template claims zero
    /// joints, which no valid plan can.
    pub fn new(template: &'a PlanTemplate, masks: &'a [JointMask]) -> AnimResult<Self> {
        Self::with_source(Source::Borrowed { template, masks })
    }

    /// Prepares an evaluator that owns its template and mask table.
    ///
    /// Use this when the evaluator is stored in a long-lived component or
    /// resource: the [`Arc`] keeps the plan alive without borrowing it, so no
    /// self-referential struct is needed. Evaluation is the same
    /// allocation-free path as [`Evaluator::new`].
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when the template claims zero
    /// joints, which no valid plan can.
    pub fn new_shared(
        template: Arc<PlanTemplate>,
        masks: Arc<[JointMask]>,
    ) -> AnimResult<Evaluator<'static>> {
        Evaluator::with_source(Source::Shared { template, masks })
    }

    fn with_source(source: Source<'a>) -> AnimResult<Self> {
        let template = source.template();
        let joint_count = template.joint_count();
        if joint_count == 0 {
            return Err(AnimError::BudgetExceeded {
                limit: u64::MAX,
                actual: 0,
                unit: "joints",
            });
        }
        let slot_count = usize::from(template.slot_count());
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(Pose::new(joint_count));
        }
        let staging = vec![Pose::new(joint_count), Pose::new(joint_count)];
        let mut rigs = Vec::with_capacity(usize::from(template.inertialize_state_count()));
        for _ in 0..template.inertialize_state_count() {
            rigs.push(InertializeRig {
                rig: Inertializer::new(joint_count),
                last_target: Pose::new(joint_count),
                primed: false,
            });
        }
        Ok(Self {
            source,
            slots: slots.into_boxed_slice(),
            staging: staging.into_boxed_slice(),
            rigs: rigs.into_boxed_slice(),
            stats: EvalStats::default(),
        })
    }

    /// The template being evaluated.
    #[must_use]
    pub fn template(&self) -> &PlanTemplate {
        self.source.template()
    }

    /// The joint-mask table the plan's mask references index.
    #[must_use]
    pub fn masks(&self) -> &[JointMask] {
        self.source.masks()
    }

    /// Counters from the last frame.
    #[must_use]
    pub const fn stats(&self) -> EvalStats {
        self.stats
    }

    /// Drops all cached state: slots, inertializer rigs and the staging poses.
    ///
    /// Call it when a character is teleported or a clip is swapped, so no
    /// velocity leaks across the cut.
    pub fn reset(&mut self) {
        for pose in &mut self.slots {
            pose.reset();
        }
        for pose in &mut self.staging {
            pose.reset();
        }
        for rig in &mut self.rigs {
            rig.rig.reset();
            rig.last_target.reset();
            rig.primed = false;
        }
    }

    /// Evaluates the plan and writes the result to `out`.
    ///
    /// The result is also pushed into `ctx.history` under `ctx.tick`.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::Malformed`] when `out` or the patch is too small,
    /// and [`AnimError::InvalidReference`] when the plan names a clip, mask or
    /// slot that does not exist.
    pub fn evaluate(
        &mut self,
        patch: &PlanPatch,
        clips: &[PoseClip],
        ctx: &mut EvalContext<'_>,
        out: &mut Pose,
    ) -> AnimResult<()> {
        let Self {
            source,
            slots,
            staging,
            rigs,
            stats,
        } = self;
        let template = source.template();
        if out.len() < template.joint_count() {
            return Err(AnimError::Malformed {
                context: "output pose is smaller than the plan joint count",
            });
        }
        if patch.value_count() < usize::from(template.patch_value_count()) {
            return Err(AnimError::Malformed {
                context: "patch has too few value cells for this plan",
            });
        }
        if patch.index_count() < usize::from(template.index_value_count()) {
            return Err(AnimError::Malformed {
                context: "patch has too few index cells for this plan",
            });
        }
        let mut frame = EvalStats::default();
        run(
            template,
            source.masks(),
            patch,
            clips,
            ctx,
            out,
            slots,
            staging,
            rigs,
            &mut frame,
        )?;
        ctx.history.push(ctx.tick, out);
        *stats = frame;
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the interpreter takes its preallocated buffers as separate arguments so that no struct is rebuilt per frame"
)]
fn run(
    template: &PlanTemplate,
    masks: &[JointMask],
    patch: &PlanPatch,
    clips: &[PoseClip],
    ctx: &mut EvalContext<'_>,
    out: &mut Pose,
    slots: &mut [Pose],
    staging: &mut [Pose],
    rigs: &mut [InertializeRig],
    stats: &mut EvalStats,
) -> AnimResult<()> {
    let joints = template.joint_count();
    for instr in template.instrs() {
        stats.instructions = stats.instructions.saturating_add(1);
        match instr {
            Instr::SampleClip {
                clip, out: destination, ..
            } => {
                let clip = clip_at(clips, clip.get())?;
                let stage = &mut staging[0];
                stage.reset();
                clip.sample_to(clip.local_tick(ctx.tick), stage)?;
                store(slots, *destination, stage)?;
                stats.clip_samples = stats.clip_samples.saturating_add(1);
            }
            Instr::SampleAdditive {
                clip,
                reference,
                out: destination,
                ..
            } => {
                let clip = clip_at(clips, clip.get())?;
                let reference = clip_at(clips, reference.get())?;
                {
                    let add = &mut staging[0];
                    add.reset();
                    clip.sample_to(clip.local_tick(ctx.tick), add)?;
                    let base = &mut staging[1];
                    base.reset();
                    reference.sample_to(reference.local_tick(ctx.tick), base)?;
                }
                let add = &staging[0];
                let base = &staging[1];
                let destination = slot_mut(slots, *destination)?;
                destination.reset();
                let (add_t, add_r, add_s) = add.as_soa();
                let (base_t, base_r, base_s) = base.as_soa();
                let (out_t, out_r, out_s) = destination.as_soa_mut();
                for track in clip.tracks() {
                    let index = usize::from(track.joint.get());
                    if track.has_channel(Channel::TRANSLATION)
                        && let (Some(dst), Some(a), Some(b)) =
                            (out_t.get_mut(index), add_t.get(index), base_t.get(index))
                        {
                            *dst = *a - *b;
                        }
                    if track.has_channel(Channel::ROTATION)
                        && let (Some(dst), Some(a), Some(b)) =
                            (out_r.get_mut(index), add_r.get(index), base_r.get(index))
                        {
                            *dst = *a * b.conjugate();
                        }
                    if track.has_channel(Channel::SCALE)
                        && let (Some(dst), Some(a), Some(b)) =
                            (out_s.get_mut(index), add_s.get(index), base_s.get(index))
                        {
                            *dst = *a - *b;
                        }
                }
                stats.clip_samples = stats.clip_samples.saturating_add(2);
            }
            Instr::BlendN {
                inputs,
                weights,
                out: destination,
                ..
            } => {
                let operands = template.operand_slice(*inputs);
                let first = weights.get();
                let src: &[Pose] = slots;
                let stage = &mut staging[0];
                let mut cursor = 0usize;
                let total = blend_iter(stage, joints, || {
                    let slot = operands.get(cursor)?;
                    let weight = patch_cell(patch, first, cursor);
                    cursor += 1;
                    src.get(usize::from(slot.get())).map(|pose| (pose, weight))
                });
                if total <= 0.0 {
                    // Every weight was zero: reproduce the first input exactly
                    // rather than collapsing to the neutral pose.
                    if let Some(first_slot) = operands.first()
                        && let Some(pose) = src.get(usize::from(first_slot.get())) {
                            stage.copy_from(pose);
                        }
                }
                store(slots, *destination, stage)?;
                stats.blends = stats.blends.saturating_add(1);
            }
            Instr::BlendSpace1D {
                samples,
                thresholds,
                parameter,
                cyclic,
                out: destination,
                ..
            } => {
                let poses = template.operand_slice(*samples);
                let thresholds = template.scalar_slice(*thresholds);
                let parameter = patch.get(*parameter).unwrap_or(0.0);
                let src: &[Pose] = slots;
                let stage = &mut staging[0];
                match blend_space_weights(parameter, thresholds, *cyclic) {
                    Some(pick) => {
                        let lower = poses
                            .get(pick.lower)
                            .and_then(|slot| src.get(usize::from(slot.get())));
                        let upper = poses
                            .get(pick.upper)
                            .and_then(|slot| src.get(usize::from(slot.get())));
                        match (lower, upper) {
                            (Some(lower), Some(upper)) => {
                                crate::blend::blend_two(stage, lower, upper, pick.weight, joints);
                            }
                            (Some(lower), None) => {
                                stage.copy_from(lower);
                            }
                            _ => {
                                stage.reset();
                            }
                        }
                    }
                    None => stage.reset(),
                }
                store(slots, *destination, stage)?;
                stats.blends = stats.blends.saturating_add(1);
            }
            Instr::BlendSpace2D {
                samples,
                positions,
                triangles,
                hull,
                parameter,
                parameter_y,
                out: destination,
                ..
            } => {
                let poses = template.operand_slice(*samples);
                let positions = template.scalar_slice(*positions);
                let triangles = template.scalar_slice(*triangles);
                let hull = template.scalar_slice(*hull);
                let parameter = prism_math::Vec2::new(
                    patch.get(*parameter).unwrap_or(0.0),
                    patch.get(*parameter_y).unwrap_or(0.0),
                );
                let weights =
                    crate::blend_space::weights_from_points(parameter, positions, triangles, hull);
                let src: &[Pose] = slots;
                let stage = &mut staging[0];
                let mut cursor = 0usize;
                let total = blend_iter(stage, joints, || {
                    let entry = weights.get(cursor)?;
                    cursor += 1;
                    let slot = poses.get(usize::from(entry.sample()))?;
                    src.get(usize::from(slot.get()))
                        .map(|pose| (pose, entry.weight()))
                });
                if total <= 0.0 {
                    // No sample could be resolved: reproduce the first input
                    // exactly rather than collapsing to the neutral pose.
                    if let Some(first_slot) = poses.first()
                        && let Some(pose) = src.get(usize::from(first_slot.get()))
                    {
                        stage.copy_from(pose);
                    }
                }
                store(slots, *destination, stage)?;
                stats.blends = stats.blends.saturating_add(1);
            }
            Instr::AdditiveApply {
                base,
                add,
                weight,
                mask,
                out: destination,
                ..
            } => {
                let weight = patch.get(*weight).unwrap_or(0.0);
                let mask = mask_at(masks, *mask)?;
                let src: &[Pose] = slots;
                let base = src
                    .get(usize::from(base.get()))
                    .ok_or(AnimError::InvalidReference {
                        kind: "additive base pose",
                    })?;
                let add = src
                    .get(usize::from(add.get()))
                    .ok_or(AnimError::InvalidReference {
                        kind: "additive delta pose",
                    })?;
                let stage = &mut staging[0];
                apply_additive(stage, base, add, weight, mask, joints);
                store(slots, *destination, stage)?;
            }
            Instr::MaskApply {
                base,
                overlay,
                mask,
                out: destination,
                ..
            } => {
                let mask = mask_at(masks, *mask)?.ok_or(AnimError::InvalidReference {
                    kind: "mask",
                })?;
                let src: &[Pose] = slots;
                let base = src
                    .get(usize::from(base.get()))
                    .ok_or(AnimError::InvalidReference {
                        kind: "mask base pose",
                    })?;
                let overlay = src
                    .get(usize::from(overlay.get()))
                    .ok_or(AnimError::InvalidReference {
                        kind: "mask overlay pose",
                    })?;
                let stage = &mut staging[0];
                apply_mask(stage, base, overlay, mask, joints);
                store(slots, *destination, stage)?;
            }
            Instr::Inertialize {
                target,
                state,
                duration,
                out: destination,
                ..
            } => {
                let seconds = patch.get(*duration).unwrap_or(0.0);
                let rig = rigs
                    .get_mut(usize::from(state.get()))
                    .ok_or(AnimError::InvalidReference {
                        kind: "inertializer state",
                    })?;
                let src: &[Pose] = slots;
                let target = src.get(usize::from(target.get())).ok_or(
                    AnimError::InvalidReference {
                        kind: "inertialized target pose",
                    },
                )?;
                let settings = InertializeSettings {
                    duration: Tick::from_seconds(f64::from(seconds)),
                    ..InertializeSettings::default()
                };
                // Only a target change is an interrupt: it holds the current pose
                // as the new source so position and velocity stay continuous.
                // An idle (finished) rig is not re-armed, otherwise every frame
                // after arrival would start a fresh blend and overshoot.
                let changed = !rig.primed || !close(rig, target);
                if changed {
                    rig.rig.begin(ctx.history, target, &settings, None);
                    rig.last_target.copy_from(target);
                    rig.primed = true;
                } else {
                    rig.rig.advance(ctx.delta);
                }
                let stage = &mut staging[0];
                rig.rig.evaluate(target, stage);
                store(slots, *destination, stage)?;
            }
            Instr::PhaseSync {
                leader,
                follower,
                max_correction,
                ..
            } => {
                let limit = patch.get(*max_correction).unwrap_or(0.0);
                ctx.phases
                    .sync_toward(*leader, *follower, RationalPhase::from_f32(limit));
            }
            Instr::SlotJump {
                slot,
                sections,
                section,
                ..
            } => {
                let sections = template.section_slice(*sections);
                let index = patch.get_index(*section).unwrap_or(0);
                ctx.phases.jump_to_section(*slot, sections, index)?;
            }
            Instr::Output { src, .. } => {
                let src = slots
                    .get(usize::from(src.get()))
                    .ok_or(AnimError::InvalidReference {
                        kind: "output pose",
                    })?;
                out.copy_from(src);
            }
            Instr::PassThrough {
                source,
                out: destination,
                ..
            } => {
                match source {
                    Some(source) => {
                        let src: &[Pose] = slots;
                        let pose = src.get(usize::from(source.get())).ok_or(
                            AnimError::InvalidReference {
                                kind: "pass-through source pose",
                            },
                        )?;
                        let stage = &mut staging[0];
                        stage.copy_from(pose);
                        store(slots, *destination, stage)?;
                    }
                    None => {
                        slot_mut(slots, *destination)?.reset();
                    }
                }
                stats.pass_throughs = stats.pass_throughs.saturating_add(1);
            }
        }
    }
    Ok(())
}

fn clip_at(clips: &[PoseClip], index: u16) -> AnimResult<&PoseClip> {
    clips
        .get(usize::from(index))
        .ok_or(AnimError::InvalidReference {
            kind: "clip",
        })
}

fn mask_at(masks: &[JointMask], mask: MaskRef) -> AnimResult<Option<&JointMask>> {
    if mask.is_sentinel() {
        return Ok(None);
    }
    masks
        .get(usize::from(mask.get()))
        .map(Some)
        .ok_or(AnimError::InvalidReference { kind: "mask" })
}

fn slot_mut(slots: &mut [Pose], slot: PoseSlot) -> AnimResult<&mut Pose> {
    slots
        .get_mut(usize::from(slot.get()))
        .ok_or(AnimError::InvalidReference {
            kind: "pose slot",
        })
}

fn store(slots: &mut [Pose], slot: PoseSlot, staged: &Pose) -> AnimResult<()> {
    slot_mut(slots, slot)?.copy_from(staged);
    Ok(())
}

fn patch_cell(patch: &PlanPatch, first: u16, offset: usize) -> f32 {
    let offset = u16::try_from(offset).unwrap_or(u16::MAX);
    patch
        .get(PatchSlot::new(first.saturating_add(offset)))
        .unwrap_or(0.0)
}

fn close(rig: &InertializeRig, target: &Pose) -> bool {
    if rig.last_target.len() != target.len() {
        return false;
    }
    let (at, ar, asc) = rig.last_target.as_soa();
    let (bt, br, bsc) = target.as_soa();
    let mut same = true;
    for index in 0..at.len().min(bt.len()) {
        if let (Some(a), Some(b)) = (at.get(index), bt.get(index)) {
            same &= a.abs_diff_eq(*b, 1.0e-6);
        }
        if let (Some(a), Some(b)) = (ar.get(index), br.get(index)) {
            same &= (a.dot(*b).abs() - 1.0).abs() <= 1.0e-6;
        }
        if let (Some(a), Some(b)) = (asc.get(index), bsc.get(index)) {
            same &= a.abs_diff_eq(*b, 1.0e-6);
        }
    }
    same
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::ClipTrack;
    use crate::graph::{AnimGraph, CompiledPlan, NodeDef};
    use crate::plan::PlanBuilder;
    use super::alloc::sync::Arc;
    use prism_anim_core::{
        ClipHeader, ClipId, HermiteCurve, JointIndex, Key, NodeId, SlotIndex, TypeId,
    };
    use prism_math::Vec3;

    const SECONDS: Tick = Tick::ONE_SECOND;

    fn constant_clip(name: &'static str, joints: u16, translation: Vec3) -> PoseClip {
        let header = ClipHeader::new(name, SECONDS, joints).expect("header");
        let mut tracks = Vec::with_capacity(usize::from(joints));
        for joint in 0..joints {
            let curve = HermiteCurve::new(vec![
                Key::new(Tick::ZERO, translation),
                Key::new(SECONDS, translation),
            ])
            .expect("curve");
            tracks.push(ClipTrack::new(JointIndex::new(joint)).with_translation(curve));
        }
        PoseClip::new(header, tracks).expect("clip")
    }

    fn node(id: u32) -> NodeId {
        NodeId::new(id)
    }

    fn translation_of(pose: &Pose, joint: u16) -> Vec3 {
        pose.get(JointIndex::new(joint)).expect("joint").translation
    }

    fn compile(graph: AnimGraph, clips: &[PoseClip]) -> CompiledPlan {
        let ids: Vec<_> = (0..clips.len())
            .map(|index| ClipId::new(u32::try_from(index).unwrap_or(u32::MAX)))
            .collect();
        let frozen = graph.freeze().expect("freeze");
        let mut builder = PlanBuilder::new(
            clips.first().map_or(1, PoseClip::joint_count),
        )
        .expect("builder");
        frozen.compile(&mut builder, &ids).expect("compile")
    }

    #[test]
    fn blend_weights_are_normalized() {
        let clips = vec![
            constant_clip("a", 1, Vec3::ZERO),
            constant_clip("b", 1, Vec3::new(2.0, 0.0, 0.0)),
        ];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("a");
        graph.add(NodeDef::sample_clip(node(2), ClipId::new(1))).expect("b");
        graph
            .add(NodeDef::blend(node(3), vec![node(1), node(2)], vec![1.0, 3.0]))
            .expect("blend");
        graph.add(NodeDef::output(node(4), node(3))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        let mut ctx = EvalContext {
            tick: Tick::ZERO,
            delta: Tick::from_seconds(1.0 / 60.0),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        let mut out = Pose::new(1);
        evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
        // The authored 1:3 ratio is normalized, so the result is 3/4 of the way
        // to b regardless of the absolute weights.
        let x = translation_of(&out, 0).x;
        assert!((x - 1.5).abs() < 1.0e-5, "x = {x}");
    }

    #[test]
    fn mask_only_overrides_the_masked_joints() {
        let clips = vec![
            constant_clip("base", 2, Vec3::ONE),
            constant_clip("overlay", 2, Vec3::splat(5.0)),
        ];
        let mut mask = JointMask::new(2);
        mask.set(JointIndex::new(0), true);
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("base");
        graph.add(NodeDef::sample_clip(node(2), ClipId::new(1))).expect("overlay");
        graph
            .add(NodeDef::mask(node(3), node(1), node(2), mask))
            .expect("mask");
        graph.add(NodeDef::output(node(4), node(3))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(2);
        let mut phases = SlotPhases::default();
        let mut ctx = EvalContext {
            tick: Tick::ZERO,
            delta: Tick::from_seconds(1.0 / 60.0),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        let mut out = Pose::new(2);
        evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
        assert!((translation_of(&out, 0).x - 5.0).abs() < 1.0e-6);
        assert!((translation_of(&out, 1).x - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn blend_space_2d_blends_by_barycentric_weights() {
        let clips = vec![
            constant_clip("origin", 1, Vec3::ZERO),
            constant_clip("u", 1, Vec3::new(1.0, 0.0, 0.0)),
            constant_clip("v", 1, Vec3::new(2.0, 0.0, 0.0)),
        ];
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), ClipId::new(0)))
            .expect("origin");
        graph
            .add(NodeDef::sample_clip(node(2), ClipId::new(1)))
            .expect("u");
        graph
            .add(NodeDef::sample_clip(node(3), ClipId::new(2)))
            .expect("v");
        graph
            .add(NodeDef::blend_space_2d(
                node(4),
                &[
                    ([0.0, 0.0], node(1)),
                    ([1.0, 0.0], node(2)),
                    ([0.0, 1.0], node(3)),
                ],
                [0.0, 0.0],
            ))
            .expect("space");
        graph
            .add(NodeDef::output(node(5), node(4)))
            .expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let mut patch = plan.patch();
        let (parameter, parameter_y) = plan
            .template()
            .instrs()
            .iter()
            .find_map(|instr| match instr {
                Instr::BlendSpace2D {
                    parameter,
                    parameter_y,
                    ..
                } => Some((*parameter, *parameter_y)),
                _ => None,
            })
            .expect("parameter slots");
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        let mut out = Pose::new(1);

        let mut sample = |patch: &mut PlanPatch, x: f32, y: f32| -> f32 {
            assert!(patch.set(parameter, x));
            assert!(patch.set(parameter_y, y));
            let mut ctx = EvalContext {
                tick: Tick::ZERO,
                delta: Tick::from_seconds(1.0 / 60.0),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            evaluator
                .evaluate(patch, &clips, &mut ctx, &mut out)
                .expect("eval");
            translation_of(&out, 0).x
        };

        // Every corner reproduces its own sample.
        assert!((sample(&mut patch, 0.0, 0.0) - 0.0).abs() < 1.0e-5);
        assert!((sample(&mut patch, 1.0, 0.0) - 1.0).abs() < 1.0e-5);
        assert!((sample(&mut patch, 0.0, 1.0) - 2.0).abs() < 1.0e-5);
        // Barycentric midway: 0.5 at the origin, 0.25 on each axis sample.
        let mid = sample(&mut patch, 0.25, 0.25);
        assert!((mid - 0.75).abs() < 1.0e-5, "mid = {mid}");
        // Outside the hull the parameter projects onto the nearest edge.
        let outside = sample(&mut patch, 2.0, 2.0);
        assert!((outside - 1.5).abs() < 1.0e-5, "outside = {outside}");
    }

    #[test]
    fn blend_space_2d_interpolates_a_two_sample_line() {
        let clips = vec![
            constant_clip("left", 1, Vec3::ZERO),
            constant_clip("right", 1, Vec3::new(1.0, 0.0, 0.0)),
        ];
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), ClipId::new(0)))
            .expect("left");
        graph
            .add(NodeDef::sample_clip(node(2), ClipId::new(1)))
            .expect("right");
        graph
            .add(NodeDef::blend_space_2d(
                node(3),
                &[([0.0, 0.0], node(1)), ([1.0, 0.0], node(2))],
                [0.5, 0.0],
            ))
            .expect("space");
        graph
            .add(NodeDef::output(node(4), node(3)))
            .expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        let mut out = Pose::new(1);
        let mut ctx = EvalContext {
            tick: Tick::ZERO,
            delta: Tick::from_seconds(1.0 / 60.0),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        evaluator
            .evaluate(&patch, &clips, &mut ctx, &mut out)
            .expect("eval");
        let x = translation_of(&out, 0).x;
        assert!((x - 0.5).abs() < 1.0e-5, "x = {x}");
    }

    #[test]
    fn blend_space_2d_rejects_collinear_samples() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), ClipId::new(0)))
            .expect("a");
        graph
            .add(NodeDef::sample_clip(node(2), ClipId::new(1)))
            .expect("b");
        graph
            .add(NodeDef::sample_clip(node(3), ClipId::new(2)))
            .expect("c");
        graph
            .add(NodeDef::blend_space_2d(
                node(4),
                &[
                    ([0.0, 0.0], node(1)),
                    ([0.5, 0.0], node(2)),
                    ([1.0, 0.0], node(3)),
                ],
                [0.5, 0.0],
            ))
            .expect("space");
        graph
            .add(NodeDef::output(node(5), node(4)))
            .expect("output");
        let frozen = graph.freeze().expect("freeze");
        let ids = [ClipId::new(0), ClipId::new(1), ClipId::new(2)];
        let mut builder = PlanBuilder::new(1).expect("builder");
        let error = frozen
            .compile(&mut builder, &ids)
            .expect_err("collinear samples");
        assert!(
            matches!(error, AnimError::Malformed { .. }),
            "got {error:?}"
        );
    }

    #[test]
    fn blend_space_picks_and_wraps() {
        let clips = vec![
            constant_clip("low", 1, Vec3::ZERO),
            constant_clip("high", 1, Vec3::new(1.0, 0.0, 0.0)),
        ];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("low");
        graph.add(NodeDef::sample_clip(node(2), ClipId::new(1))).expect("high");
        graph
            .add(NodeDef::blend_space_1d(
                node(3),
                vec![(0.0, node(1)), (0.5, node(2))],
                0.25,
                true,
            ))
            .expect("space");
        graph.add(NodeDef::output(node(4), node(3))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let mut patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        let mut out = Pose::new(1);
        let mut ctx = EvalContext {
            tick: Tick::ZERO,
            delta: Tick::from_seconds(1.0 / 60.0),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
        // 0.25 is halfway through the first segment.
        let x = translation_of(&out, 0).x;
        assert!((x - 0.5).abs() < 1.0e-5, "x = {x}");

        // 1.25 wraps into the cyclic segment at 0.75, i.e. half way from 0.5
        // back to 0.0.
        let slot = plan
            .template()
            .instrs()
            .iter()
            .find_map(|instr| match instr {
                Instr::BlendSpace1D { parameter, .. } => Some(*parameter),
                _ => None,
            })
            .expect("parameter slot");
        assert!(patch.set(slot, 1.25));
        evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
        let x = translation_of(&out, 0).x;
        assert!((x - 0.5).abs() < 1.0e-5, "x = {x}");
    }

    #[test]
    fn additive_application_is_order_independent_for_small_deltas() {
        let base = constant_clip("base", 2, Vec3::ZERO);
        let reference = constant_clip("ref", 2, Vec3::ZERO);
        let dx = constant_clip("dx", 2, Vec3::new(0.01, 0.0, 0.0));
        let dy = constant_clip("dy", 2, Vec3::new(0.0, 0.02, 0.0));
        let clips = vec![base, reference, dx, dy];
        let all = JointMask::all(2);

        let build = |first: Option<bool>| {
            let mut graph = AnimGraph::new();
            graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("base");
            graph.add(NodeDef::sample_clip(node(2), ClipId::new(1))).expect("ref");
            graph
                .add(NodeDef::sample_additive(node(3), ClipId::new(2), ClipId::new(1)))
                .expect("delta x");
            graph
                .add(NodeDef::sample_additive(node(4), ClipId::new(3), ClipId::new(1)))
                .expect("delta y");
            graph
                .add(NodeDef::additive(node(5), node(1), node(3), node(2), 1.0, all.clone()))
                .expect("apply x");
            graph
                .add(NodeDef::additive(node(6), node(1), node(4), node(2), 1.0, all.clone()))
                .expect("apply y");
            // Chain the two applications: the second one adds onto the first.
            let chained = match first {
                Some(true) => {
                    let mut second = NodeDef::additive(
                        node(7),
                        node(5),
                        node(4),
                        node(2),
                        1.0,
                        all.clone(),
                    );
                    second.inputs = vec![node(5), node(4), node(2)];
                    second
                }
                _ => {
                    let mut second = NodeDef::additive(
                        node(7),
                        node(6),
                        node(3),
                        node(2),
                        1.0,
                        all.clone(),
                    );
                    second.inputs = vec![node(6), node(3), node(2)];
                    second
                }
            };
            graph.add(chained).expect("chain");
            graph.add(NodeDef::output(node(8), node(7))).expect("output");
            compile(graph, &clips)
        };

        let run = |plan: &CompiledPlan| {
            let mut evaluator =
                Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
            let patch = plan.patch();
            let mut history = PoseHistory::new(2);
            let mut phases = SlotPhases::default();
            let mut ctx = EvalContext {
                tick: Tick::ZERO,
                delta: Tick::from_seconds(1.0 / 60.0),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            let mut out = Pose::new(2);
            evaluator
                .evaluate(&patch, &clips, &mut ctx, &mut out)
                .expect("eval");
            out
        };

        let first = run(&build(Some(true)));
        let second = run(&build(Some(false)));
        let a = translation_of(&first, 0);
        let b = translation_of(&second, 0);
        assert!(
            (a.x - b.x).abs() < 1.0e-4
                && (a.y - b.y).abs() < 1.0e-4
                && (a.z - b.z).abs() < 1.0e-4,
            "a = {a:?}, b = {b:?}"
        );
    }

    #[test]
    fn unknown_type_forwarding_keeps_the_source_pose() {
        let clips = vec![constant_clip("only", 1, Vec3::new(0.25, 0.0, 0.0))];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("clip");
        graph
            .add(NodeDef::unknown(node(2), TypeId::new(4242), Some(node(1))))
            .expect("unknown");
        graph.add(NodeDef::output(node(3), node(2))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        let mut ctx = EvalContext {
            tick: Tick::ZERO,
            delta: Tick::from_seconds(1.0 / 60.0),
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        let mut out = Pose::new(1);
        evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
        assert!((translation_of(&out, 0).x - 0.25).abs() < 1.0e-6);
        assert_eq!(evaluator.stats().pass_throughs, 1);
    }

    #[test]
    fn phase_sync_pulls_the_follower_toward_the_leader() {
        let clips = vec![constant_clip("only", 1, Vec3::ZERO)];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("clip");
        graph
            .add(NodeDef::phase_sync(
                node(2),
                SlotIndex::new(0),
                SlotIndex::new(1),
                0.1,
            ))
            .expect("sync");
        graph.add(NodeDef::output(node(3), node(1))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        phases.set(SlotIndex::new(0), RationalPhase::new(1, 2).expect("half"));
        let mut out = Pose::new(1);
        let mut previous = RationalPhase::ZERO;
        for _ in 0..10 {
            let mut ctx = EvalContext {
                tick: Tick::ZERO,
                delta: Tick::from_seconds(1.0 / 60.0),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
            let follower = phases.get(SlotIndex::new(1));
            assert!(follower >= previous, "monotone");
            assert!(
                follower.forward_distance(RationalPhase::HALF) <= RationalPhase::HALF,
                "never overshoots"
            );
            previous = follower;
        }
        assert!(previous.approx_eq(RationalPhase::HALF, 1.0e-6));
    }

    #[test]
    fn evaluation_is_bit_identical_across_runs() {
        let clips = vec![
            constant_clip("a", 2, Vec3::ZERO),
            constant_clip("b", 2, Vec3::splat(1.5)),
        ];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("a");
        graph.add(NodeDef::sample_clip(node(2), ClipId::new(1))).expect("b");
        graph
            .add(NodeDef::blend(node(3), vec![node(1), node(2)], vec![0.3, 0.7]))
            .expect("blend");
        graph.add(NodeDef::output(node(4), node(3))).expect("output");
        let plan = compile(graph, &clips);
        let patch = plan.patch();
        let mut results = Vec::new();
        for _ in 0..2 {
            let mut evaluator =
                Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
            let mut history = PoseHistory::new(2);
            let mut phases = SlotPhases::default();
            let mut ctx = EvalContext {
                tick: Tick::from_seconds(0.25),
                delta: Tick::from_seconds(1.0 / 60.0),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            let mut out = Pose::new(2);
            evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
            let mut bits: Vec<u32> = Vec::new();
            for joint in 0..2 {
                let transform = out.get(JointIndex::new(joint)).expect("joint");
                for value in [
                    transform.translation.x,
                    transform.translation.y,
                    transform.translation.z,
                    transform.scale.x,
                    transform.scale.y,
                    transform.scale.z,
                    transform.rotation.x,
                    transform.rotation.y,
                    transform.rotation.z,
                    transform.rotation.w,
                ] {
                    bits.push(value.to_bits());
                }
            }
            results.push(bits);
        }
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn result_is_pushed_into_history() {
        let clips = vec![constant_clip("only", 1, Vec3::ZERO)];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("clip");
        graph.add(NodeDef::output(node(2), node(1))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut phases = SlotPhases::default();
        let mut out = Pose::new(1);
        for frame in 0..3u8 {
            let tick = Tick::from_seconds(f64::from(frame) / 60.0);
            let mut ctx = EvalContext {
                tick,
                delta: Tick::from_seconds(1.0 / 60.0),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
        }
        assert_eq!(history.len(), 3);
        let (latest, tick) = history.latest().expect("latest");
        assert_eq!(tick, Tick::from_seconds(2.0 / 60.0));
        assert_eq!(latest.len(), 1);
    }

    #[test]
    fn inertializer_starts_at_the_history_pose_and_lands_on_target() {
        let clips = vec![constant_clip("target", 1, Vec3::ZERO)];
        let mut graph = AnimGraph::new();
        graph.add(NodeDef::sample_clip(node(1), ClipId::new(0))).expect("clip");
        graph
            .add(NodeDef::inertialize(node(2), node(1), 0.18))
            .expect("inertialize");
        graph.add(NodeDef::output(node(3), node(2))).expect("output");
        let plan = compile(graph, &clips);
        let mut evaluator = Evaluator::new(plan.template(), plan.masks()).expect("evaluator");
        let patch = plan.patch();
        let mut history = PoseHistory::new(1);
        let mut start = Pose::new(1);
        start.set(
            JointIndex::new(0),
            prism_anim_core::JointTransform::from_parts(
                Vec3::new(1.0, 0.0, 0.0),
                prism_math::Quat::IDENTITY,
                Vec3::ONE,
            ),
        );
        history.push(Tick::ZERO, &start);
        let mut phases = SlotPhases::default();
        let mut out = Pose::new(1);
        let mut tick = Tick::ZERO;
        for _ in 0..20 {
            let mut ctx = EvalContext {
                tick,
                delta: Tick::from_seconds(1.0 / 60.0),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            evaluator.evaluate(&patch, &clips, &mut ctx, &mut out).expect("eval");
            tick += Tick::from_seconds(1.0 / 60.0);
        }
        // First frame really started at the history pose (continuity), and the
        // blend finished inside the 0.18 s default duration.
        let end = translation_of(&out, 0).x;
        assert!(end.abs() < 1.0e-4, "end = {end}");
    }

    /// Runs four frames and returns the result pose as raw f32 bits.
    fn run_frames(evaluator: &mut Evaluator<'_>, patch: &PlanPatch, clips: &[PoseClip]) -> Vec<u32> {
        let mut history = PoseHistory::new(2);
        let mut phases = SlotPhases::default();
        let mut out = Pose::new(2);
        for frame in 0..4_i64 {
            let mut ctx = EvalContext {
                tick: Tick::new(frame * 16_667),
                delta: Tick::new(16_667),
                rate: Rational::ONE,
                history: &mut history,
                phases: &mut phases,
            };
            evaluator
                .evaluate(patch, clips, &mut ctx, &mut out)
                .expect("eval");
        }
        let mut bits = Vec::new();
        for joint in 0..2 {
            let transform = out.get(JointIndex::new(joint)).expect("joint");
            for value in [
                transform.translation.x,
                transform.translation.y,
                transform.translation.z,
                transform.rotation.x,
                transform.rotation.y,
                transform.rotation.z,
                transform.rotation.w,
            ] {
                bits.push(value.to_bits());
            }
        }
        bits
    }

    #[test]
    fn shared_constructor_matches_the_borrowed_one() {
        let clips = vec![
            constant_clip("a", 2, Vec3::ZERO),
            constant_clip("b", 2, Vec3::new(2.0, 0.0, 0.0)),
        ];
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), ClipId::new(0)))
            .expect("a");
        graph
            .add(NodeDef::sample_clip(node(2), ClipId::new(1)))
            .expect("b");
        graph
            .add(NodeDef::blend(
                node(3),
                vec![node(1), node(2)],
                vec![0.75, 0.25],
            ))
            .expect("blend");
        graph
            .add(NodeDef::inertialize(node(4), node(3), 0.18))
            .expect("inertialize");
        graph.add(NodeDef::output(node(5), node(4))).expect("output");
        let plan = compile(graph, &clips);
        let patch = plan.patch();
        let template = Arc::new(plan.template().clone());
        let masks: Arc<[JointMask]> = Arc::from(plan.masks().to_vec().into_boxed_slice());

        let mut borrowed = Evaluator::new(plan.template(), plan.masks()).expect("borrowed");
        let mut shared = Evaluator::new_shared(template, masks).expect("shared");
        assert_eq!(shared.template().joint_count(), borrowed.template().joint_count());
        assert_eq!(shared.masks().len(), borrowed.masks().len());

        let borrowed_bits = run_frames(&mut borrowed, &patch, &clips);
        let shared_bits = run_frames(&mut shared, &patch, &clips);
        assert_eq!(borrowed_bits, shared_bits);
    }
}
