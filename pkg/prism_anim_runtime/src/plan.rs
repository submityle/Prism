//! Plan compilation: the linear instruction stream shared by every character.
//!
//! A [`PlanTemplate`] is compiled once per graph *structure* and then shared
//! immutably by all characters that instantiate the graph. Everything that can
//! change per frame — blend weights, blend-space parameters, inertialize
//! durations, phase-sync limits, montage section indices — lives in a
//! [`PlanPatch`] keyed by [`PatchSlot`] / [`IndexSlot`]. A structural change
//! (adding a node, rewiring an edge) recompiles the template; a parameter change
//! only rewrites a few `f32`s (design §6.1, at most 8 recompiles per frame).
//!
//! # Invariants
//!
//! - **Single static assignment.** Each logical pose slot is written by exactly
//!   one instruction. [`PlanBuilder::finish`] verifies this, verifies that every
//!   read refers to a slot produced *earlier*, and verifies that there is
//!   exactly one [`Instr::Output`] and that it is the last instruction.
//! - **Bounded resources.** At most [`MAX_INSTRUCTIONS`] instructions, at most
//!   [`MAX_POSE_SLOTS`] live pose slots per character (design §5.6), and at most
//!   [`MAX_PATCH_VALUES`] / [`MAX_PATCH_INDICES`] patch cells.
//! - **Slot coloring.** The builder numbers slots logically (monotonically) and
//!   [`PlanBuilder::finish`] remaps them to physical slots using reverse-liveness
//!   reuse: the lowest-indexed free physical slot is reused as soon as the
//!   previous tenant has been read for the last time. Physical slot indices are
//!   therefore dense, small and deterministic, which keeps the evaluator's
//!   scratch footprint at the theoretical minimum.
//! - **Stable node identity.** Instructions carry the authoring [`NodeId`]
//!   (stable across recompiles) and [`PlanTemplate::node_index`] is sorted by
//!   that id, so a tool can map a live instruction back to an authored node
//!   without a hash map.
//! - **Unknown types survive.** [`Instr::PassThrough`] forwards its source pose
//!   unchanged and records the unknown [`TypeId`] (design §21.2, `EXT-01`).
//!
//! # Allocation
//!
//! Building a plan allocates (instruction vector, pools, index). Evaluating one
//! does not: the evaluator only reads these slices and indexes its own
//! preallocated scratch.

use prism_anim_core::{AnimError, AnimResult, NodeId, SlotIndex, TypeId};

use crate::phase::RationalPhase;

/// Maximum instructions in one compiled plan (design §5.6).
pub const MAX_INSTRUCTIONS: usize = 65_536;

/// Maximum live pose slots per character (design §5.6).
pub const MAX_POSE_SLOTS: u16 = 64;

/// Maximum `f32` patch cells in one plan.
pub const MAX_PATCH_VALUES: u16 = 4096;

/// Maximum `u32` patch cells (montage section indices) in one plan.
pub const MAX_PATCH_INDICES: u16 = 1024;

/// Maximum entries in the shared pose-operand pool.
pub const MAX_OPERANDS: usize = 65_536;

/// Maximum entries in the shared static-scalar pool (blend-space thresholds).
pub const MAX_STATIC_SCALARS: usize = 65_536;

/// Maximum entries in the shared rational-section pool.
pub const MAX_SECTIONS: usize = 4096;

/// Maximum inertialize states per character (one per joint set in use).
pub const MAX_INERTIALIZE_STATES: u16 = 64;

/// Maximum joints in one pose (design §5.6).
pub const MAX_JOINTS: usize = 1024;

macro_rules! index_type {
    ($(#[$meta:meta])* $name:ident, $doc_sentinel:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        pub struct $name(pub u16);

        impl $name {
            #[doc = $doc_sentinel]
            pub const SENTINEL: Self = Self(u16::MAX);

            /// Wraps a raw index.
            #[must_use]
            pub const fn new(raw: u16) -> Self {
                Self(raw)
            }

            /// Returns the raw index.
            #[must_use]
            pub const fn get(self) -> u16 {
                self.0
            }

            /// Reports whether this is the sentinel (never a valid index).
            #[must_use]
            pub const fn is_sentinel(self) -> bool {
                self.0 == u16::MAX
            }
        }
    };
}

index_type!(
    /// A physical pose slot in the evaluator's scratch (post-coloring).
    PoseSlot,
    "The sentinel slot, used to mark an unassigned physical slot."
);
index_type!(
    /// A cell in the per-frame `f32` patch ([`PlanPatch::values`]).
    PatchSlot,
    "The sentinel patch slot."
);
index_type!(
    /// A cell in the per-frame `u32` patch ([`PlanPatch::indices`]).
    IndexSlot,
    "The sentinel index slot."
);
index_type!(
    /// A reference into the caller's clip table.
    ClipRef,
    "The sentinel clip reference."
);
index_type!(
    /// A reference into the caller's joint-mask table.
    MaskRef,
    "The sentinel mask reference."
);
index_type!(
    /// An inertializer state owned by the evaluator.
    InertializeSlot,
    "The sentinel inertialize state."
);

/// A half-open range into [`PlanTemplate::operands`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperandRange {
    /// First operand index.
    pub start: u16,
    /// Number of operands.
    pub len: u16,
}

impl OperandRange {
    /// An empty range starting at `start`.
    #[must_use]
    pub const fn empty(start: u16) -> Self {
        Self { start, len: 0 }
    }

    /// Number of operands in the range.
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Reports whether the range is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// A half-open range into [`PlanTemplate::scalars`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScalarRange {
    /// First scalar index.
    pub start: u16,
    /// Number of scalars.
    pub len: u16,
}

impl ScalarRange {
    /// An empty range starting at `start`.
    #[must_use]
    pub const fn empty(start: u16) -> Self {
        Self { start, len: 0 }
    }

    /// Number of scalars in the range.
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Reports whether the range is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// A half-open range into [`PlanTemplate::sections`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SectionRange {
    /// First section index.
    pub start: u16,
    /// Number of sections.
    pub len: u16,
}

impl SectionRange {
    /// An empty range starting at `start`.
    #[must_use]
    pub const fn empty(start: u16) -> Self {
        Self { start, len: 0 }
    }

    /// Number of sections in the range.
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Reports whether the range is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// One instruction of a compiled plan.
///
/// Instructions are executed strictly in order; the output of instruction `n` is
/// available to every instruction after `n`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Instr {
    /// Samples one clip into a pose slot (fully overwrites the slot).
    SampleClip {
        /// Authoring node id.
        node: NodeId,
        /// Clip to sample.
        clip: ClipRef,
        /// Destination slot.
        out: PoseSlot,
    },
    /// Samples a clip and stores the per-joint difference to a reference clip.
    ///
    /// The result is `add − reference` in the additive sense of design §6.5
    /// (translations subtract, rotations become `q_ref⁻¹ · q_add`, scales
    /// become `s_add / s_ref`), ready for [`Instr::AdditiveApply`].
    SampleAdditive {
        /// Authoring node id.
        node: NodeId,
        /// Clip to sample.
        clip: ClipRef,
        /// Reference clip.
        reference: ClipRef,
        /// Destination slot.
        out: PoseSlot,
    },
    /// Weighted blend of `n` input poses.
    BlendN {
        /// Authoring node id.
        node: NodeId,
        /// Input poses in the operand pool.
        inputs: OperandRange,
        /// Patch cell holding the first weight; the remaining weights follow in
        /// the patch directly after it.
        weights: PatchSlot,
        /// Destination slot.
        out: PoseSlot,
    },
    /// 1D blend space over sorted thresholds (optionally cyclic).
    BlendSpace1D {
        /// Authoring node id.
        node: NodeId,
        /// Sample poses in the operand pool, ordered by their threshold.
        samples: OperandRange,
        /// Thresholds in the static-scalar pool, ordered ascending.
        thresholds: ScalarRange,
        /// Patch cell holding the parameter.
        parameter: PatchSlot,
        /// Whether the space wraps around at `thresholds[0] + 1`.
        cyclic: bool,
        /// Destination slot.
        out: PoseSlot,
    },
    /// 2D blend space over samples placed on a parameter plane.
    BlendSpace2D {
        /// Authoring node id.
        node: NodeId,
        /// Sample poses in the operand pool, in authoring order.
        samples: OperandRange,
        /// Sample positions in the static-scalar pool, interleaved `x, y`.
        positions: ScalarRange,
        /// Triangle corners in the static-scalar pool, three per triangle.
        triangles: ScalarRange,
        /// Hull ring in the static-scalar pool, one sample index per entry.
        hull: ScalarRange,
        /// Patch cell holding the parameter's first component.
        parameter: PatchSlot,
        /// Patch cell holding the parameter's second component.
        parameter_y: PatchSlot,
        /// Destination slot.
        out: PoseSlot,
    },
    /// Applies an additive delta onto a base pose, optionally restricted by mask.
    AdditiveApply {
        /// Authoring node id.
        node: NodeId,
        /// Base pose.
        base: PoseSlot,
        /// Additive delta (as produced by [`Instr::SampleAdditive`]).
        add: PoseSlot,
        /// Reference pose.
        reference: PoseSlot,
        /// Patch cell holding the weight.
        weight: PatchSlot,
        /// Legal-force mask; [`MaskRef::SENTINEL`] means "all joints".
        mask: MaskRef,
        /// Destination slot.
        out: PoseSlot,
    },
    /// Overrides the masked joints of `base` with those of `overlay`.
    MaskApply {
        /// Authoring node id.
        node: NodeId,
        /// Base pose.
        base: PoseSlot,
        /// Overlay pose.
        overlay: PoseSlot,
        /// Mask selecting the overridden joints.
        mask: MaskRef,
        /// Destination slot.
        out: PoseSlot,
    },
    /// Applies an inertialized transition from the outgoing pose to `target`.
    Inertialize {
        /// Authoring node id.
        node: NodeId,
        /// Target pose (the new clip's pose).
        target: PoseSlot,
        /// Inertializer state owned by the evaluator.
        state: InertializeSlot,
        /// Patch cell holding the duration in seconds; `<= 0` selects the
        /// self-adapting default policy.
        duration: PatchSlot,
        /// Destination slot.
        out: PoseSlot,
    },
    /// Pulls the follower slot phase toward the leader slot phase.
    ///
    /// This instruction produces no pose; it mutates
    /// [`EvalContext::phases`](crate::eval::EvalContext::phases).
    PhaseSync {
        /// Authoring node id.
        node: NodeId,
        /// Leader slot.
        leader: SlotIndex,
        /// Follower slot.
        follower: SlotIndex,
        /// Patch cell holding the maximum fraction of a cycle corrected this
        /// frame.
        max_correction: PatchSlot,
    },
    /// Jumps a montage slot to a section phase.
    ///
    /// This instruction produces no pose; it mutates
    /// [`EvalContext::phases`](crate::eval::EvalContext::phases) with an exact
    /// rational phase so a montage never drifts by float rounding.
    SlotJump {
        /// Authoring node id.
        node: NodeId,
        /// Montage slot being steered.
        slot: SlotIndex,
        /// Section phases in the shared section pool.
        sections: SectionRange,
        /// Patch cell holding the section index.
        section: IndexSlot,
    },
    /// Publishes a pose slot as the frame result. Must be the last instruction.
    Output {
        /// Authoring node id.
        node: NodeId,
        /// Pose to publish.
        src: PoseSlot,
    },
    /// Forwards an unknown node type unchanged (design §21.2, `EXT-01`).
    PassThrough {
        /// Authoring node id.
        node: NodeId,
        /// The type id this build does not understand.
        type_id: TypeId,
        /// Pose to forward; `None` produces the rest pose.
        source: Option<PoseSlot>,
        /// Destination slot.
        out: PoseSlot,
    },
}

impl Instr {
    /// Returns the authoring node id.
    #[must_use]
    pub const fn node(&self) -> NodeId {
        match self {
            Self::SampleClip { node, .. }
            | Self::SampleAdditive { node, .. }
            | Self::BlendN { node, .. }
            | Self::BlendSpace1D { node, .. }
            | Self::BlendSpace2D { node, .. }
            | Self::AdditiveApply { node, .. }
            | Self::MaskApply { node, .. }
            | Self::Inertialize { node, .. }
            | Self::PhaseSync { node, .. }
            | Self::SlotJump { node, .. }
            | Self::Output { node, .. }
            | Self::PassThrough { node, .. } => *node,
        }
    }

    /// Returns the pose slot this instruction writes, if any.
    #[must_use]
    pub const fn writes(&self) -> Option<PoseSlot> {
        match self {
            Self::SampleClip { out, .. }
            | Self::SampleAdditive { out, .. }
            | Self::BlendN { out, .. }
            | Self::BlendSpace1D { out, .. }
            | Self::BlendSpace2D { out, .. }
            | Self::AdditiveApply { out, .. }
            | Self::MaskApply { out, .. }
            | Self::Inertialize { out, .. }
            | Self::PassThrough { out, .. } => Some(*out),
            Self::PhaseSync { .. } | Self::SlotJump { .. } | Self::Output { .. } => None,
        }
    }

    /// Returns the patch slot this instruction reads as its primary parameter.
    #[must_use]
    pub const fn patch_slot(&self) -> Option<PatchSlot> {
        match self {
            Self::BlendN { weights, .. } => Some(*weights),
            Self::BlendSpace1D { parameter, .. } | Self::BlendSpace2D { parameter, .. } => {
                Some(*parameter)
            }
            Self::AdditiveApply { weight, .. } => Some(*weight),
            Self::Inertialize { duration, .. } => Some(*duration),
            Self::PhaseSync { max_correction, .. } => Some(*max_correction),
            _ => None,
        }
    }

    /// Returns the index patch slot this instruction reads, if any.
    #[must_use]
    pub const fn index_slot(&self) -> Option<IndexSlot> {
        match self {
            Self::SlotJump { section, .. } => Some(*section),
            _ => None,
        }
    }

    /// Visits every pose slot read by this instruction.
    ///
    /// `operands` is the plan's operand pool; blend inputs live there instead of
    /// inside the instruction so the instruction stays a small `Copy` value.
    pub fn for_each_read(&self, operands: &[PoseSlot], mut visit: impl FnMut(PoseSlot)) {
        match *self {
            Self::AdditiveApply {
                base,
                add,
                reference,
                ..
            } => {
                visit(base);
                visit(add);
                visit(reference);
            }
            Self::MaskApply { base, overlay, .. } => {
                visit(base);
                visit(overlay);
            }
            Self::Inertialize { target, .. } => visit(target),
            Self::Output { src, .. } => visit(src),
            Self::PassThrough { source, .. } => {
                if let Some(slot) = source {
                    visit(slot);
                }
            }
            Self::SampleClip { .. }
            | Self::SampleAdditive { .. }
            | Self::BlendN { .. }
            | Self::BlendSpace1D { .. }
            | Self::BlendSpace2D { .. }
            | Self::PhaseSync { .. }
            | Self::SlotJump { .. } => {}
        }
        if let Some(range) = self.operand_range() {
            let start = range.start as usize;
            let end = start.saturating_add(range.len as usize);
            if let Some(slice) = operands.get(start..end) {
                for slot in slice {
                    visit(*slot);
                }
            }
        }
    }

    /// Returns the operand pool range this instruction consumes, if any.
    #[must_use]
    pub const fn operand_range(&self) -> Option<OperandRange> {
        match self {
            Self::BlendN { inputs, .. } => Some(*inputs),
            Self::BlendSpace1D { samples, .. } | Self::BlendSpace2D { samples, .. } => {
                Some(*samples)
            }
            _ => None,
        }
    }
}

/// A compiled, immutable instruction stream.
///
/// Clone it, share it across characters and evaluate it with several
/// [`Evaluator`](crate::eval::Evaluator)s. It never changes after
/// [`PlanBuilder::finish`].
#[derive(Clone, Debug, PartialEq)]
pub struct PlanTemplate {
    joint_count: usize,
    instrs: Box<[Instr]>,
    operands: Box<[PoseSlot]>,
    scalars: Box<[f32]>,
    sections: Box<[RationalPhase]>,
    slot_count: u16,
    patch_values: u16,
    patch_defaults: Box<[f32]>,
    index_values: u16,
    index_defaults: Box<[u32]>,
    inertialize_states: u16,
    node_index: Box<[(NodeId, u16)]>,
    unknown_types: Box<[TypeId]>,
}

impl PlanTemplate {
    /// Joint count every pose slot is sized for.
    #[must_use]
    pub const fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// The instruction stream.
    #[must_use]
    pub fn instrs(&self) -> &[Instr] {
        &self.instrs
    }

    /// Instruction count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.instrs.len()
    }

    /// Reports whether the plan has no instructions (never true for a compiled
    /// plan, which always contains an `Output`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instrs.is_empty()
    }

    /// Instruction at `index`.
    #[must_use]
    pub fn instr(&self, index: usize) -> Option<&Instr> {
        self.instrs.get(index)
    }

    /// Shared pose-operand pool.
    #[must_use]
    pub fn operands(&self) -> &[PoseSlot] {
        &self.operands
    }

    /// Shared static-scalar pool.
    #[must_use]
    pub fn scalars(&self) -> &[f32] {
        &self.scalars
    }

    /// Shared rational-section pool.
    #[must_use]
    pub fn sections(&self) -> &[RationalPhase] {
        &self.sections
    }

    /// The pose operands covered by `range`.
    ///
    /// Returns an empty slice when `range` falls outside the pool, so a corrupt
    /// instruction cannot panic the evaluator.
    #[must_use]
    pub fn operand_slice(&self, range: OperandRange) -> &[PoseSlot] {
        let start = usize::from(range.start);
        let end = start.saturating_add(range.len());
        self.operands.get(start..end).unwrap_or(&[])
    }

    /// The static scalars covered by `range`, or an empty slice when it falls
    /// outside the pool.
    #[must_use]
    pub fn scalar_slice(&self, range: ScalarRange) -> &[f32] {
        let start = usize::from(range.start);
        let end = start.saturating_add(range.len());
        self.scalars.get(start..end).unwrap_or(&[])
    }

    /// The montage sections covered by `range`, or an empty slice when it falls
    /// outside the pool.
    #[must_use]
    pub fn section_slice(&self, range: SectionRange) -> &[RationalPhase] {
        let start = usize::from(range.start);
        let end = start.saturating_add(range.len());
        self.sections.get(start..end).unwrap_or(&[])
    }

    /// Number of physical pose slots the evaluator must allocate.
    #[must_use]
    pub const fn slot_count(&self) -> u16 {
        self.slot_count
    }

    /// Number of `f32` patch cells a [`PlanPatch`] must provide.
    #[must_use]
    pub const fn patch_value_count(&self) -> u16 {
        self.patch_values
    }

    /// Authored default value of every patch cell, in slot order.
    ///
    /// [`PlanPatch::new`] starts from these, so a compiled graph evaluates with
    /// the weights it was authored with even if the caller never touches the
    /// patch.
    #[must_use]
    pub fn patch_defaults(&self) -> &[f32] {
        &self.patch_defaults
    }

    /// Number of `u32` patch cells a [`PlanPatch`] must provide.
    #[must_use]
    pub const fn index_value_count(&self) -> u16 {
        self.index_values
    }

    /// Authored default value of every index cell, in slot order.
    ///
    /// [`PlanPatch::new`] starts from these too, so an authored montage section
    /// survives until the state machine patches it.
    #[must_use]
    pub fn index_defaults(&self) -> &[u32] {
        &self.index_defaults
    }

    /// Number of inertializer states the evaluator must own.
    #[must_use]
    pub const fn inertialize_state_count(&self) -> u16 {
        self.inertialize_states
    }

    /// Node id to instruction index, sorted by node id.
    #[must_use]
    pub fn node_index(&self) -> &[(NodeId, u16)] {
        &self.node_index
    }

    /// Type ids this build forwarded without understanding them, sorted and
    /// deduplicated.
    #[must_use]
    pub fn unknown_type_ids(&self) -> &[TypeId] {
        &self.unknown_types
    }

    /// Instruction index that implements `node`.
    #[must_use]
    pub fn instr_index_of(&self, node: NodeId) -> Option<u16> {
        self.node_index
            .binary_search_by_key(&node, |(id, _)| *id)
            .ok()
            .and_then(|position| self.node_index.get(position).map(|(_, index)| *index))
    }

    /// Patch slot that carries `node`'s primary parameter, if it has one.
    #[must_use]
    pub fn patch_slot_of(&self, node: NodeId) -> Option<PatchSlot> {
        let index = self.instr_index_of(node)?;
        self.instr(index as usize)?.patch_slot()
    }

    /// Index patch slot that carries `node`'s section index, if it has one.
    #[must_use]
    pub fn index_slot_of(&self, node: NodeId) -> Option<IndexSlot> {
        let index = self.instr_index_of(node)?;
        self.instr(index as usize)?.index_slot()
    }
}

/// The per-frame parameter patch of a [`PlanTemplate`].
///
/// One allocation happens in [`PlanPatch::new`]; afterwards every write is a
/// bounds-checked store into a preallocated `Box<[f32]>` / `Box<[u32]>`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanPatch {
    values: Box<[f32]>,
    indices: Box<[u32]>,
}

impl PlanPatch {
    /// Allocates a runtime patch seeded from the template's authored defaults.
    #[must_use]
    pub fn new(template: &PlanTemplate) -> Self {
        Self {
            values: template.patch_defaults.to_vec().into_boxed_slice(),
            indices: template.index_defaults.to_vec().into_boxed_slice(),
        }
    }

    /// The `f32` cells.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The `u32` cells.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Number of `f32` cells.
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Number of `u32` cells.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Writes an `f32` cell. Returns `false` when the slot is out of range.
    pub fn set(&mut self, slot: PatchSlot, value: f32) -> bool {
        match self.values.get_mut(slot.get() as usize) {
            Some(cell) => {
                *cell = if value.is_finite() { value } else { 0.0 };
                true
            }
            None => false,
        }
    }

    /// Reads an `f32` cell.
    #[must_use]
    pub fn get(&self, slot: PatchSlot) -> Option<f32> {
        self.values.get(slot.get() as usize).copied()
    }

    /// Writes a `u32` cell. Returns `false` when the slot is out of range.
    pub fn set_index(&mut self, slot: IndexSlot, value: u32) -> bool {
        match self.indices.get_mut(slot.get() as usize) {
            Some(cell) => {
                *cell = value;
                true
            }
            None => false,
        }
    }

    /// Reads a `u32` cell.
    #[must_use]
    pub fn get_index(&self, slot: IndexSlot) -> Option<u32> {
        self.indices.get(slot.get() as usize).copied()
    }

    /// Writes the primary parameter of `node`. Returns `false` when the node has
    /// no parameter slot or the slot is out of range.
    pub fn set_for_node(&mut self, template: &PlanTemplate, node: NodeId, value: f32) -> bool {
        match template.patch_slot_of(node) {
            Some(slot) => self.set(slot, value),
            None => false,
        }
    }

    /// Reads the primary parameter of `node`.
    #[must_use]
    pub fn get_for_node(&self, template: &PlanTemplate, node: NodeId) -> Option<f32> {
        template.patch_slot_of(node).and_then(|slot| self.get(slot))
    }

    /// Writes the section index of `node`.
    pub fn set_section_for_node(
        &mut self,
        template: &PlanTemplate,
        node: NodeId,
        section: u32,
    ) -> bool {
        match template.index_slot_of(node) {
            Some(slot) => self.set_index(slot, section),
            None => false,
        }
    }

    /// Zeroes every cell.
    pub fn reset(&mut self) {
        for value in &mut self.values {
            *value = 0.0;
        }
        for index in &mut self.indices {
            *index = 0;
        }
    }
}

mod builder;

pub use builder::PlanBuilder;

#[cfg(test)]
mod tests;
