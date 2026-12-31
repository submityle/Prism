//! Graph authoring: the immutable description of what to evaluate.
//!
//! An [`AnimGraph`] is built once at load time from a state machine or a
//! montage, frozen into a [`FrozenGraph`], and compiled into a
//! [`PlanTemplate`](crate::plan::PlanTemplate). Nothing in this module is
//! touched per frame.
//!
//! # Determinism
//!
//! Node definitions live in a single `Vec` kept sorted by [`NodeId`] — never a
//! `BTreeMap`, because the engine needs contiguous memory and a stable iteration
//! order without pointer chasing. Every traversal in this module (validation,
//! topological sort, compilation) walks that vector in index order, so the
//! instruction stream is a pure function of the authored graph: the same input
//! bytes produce the same plan on every machine and every run (`REL-04`).
//!
//! # Freeze semantics
//!
//! [`AnimGraph::add`] rejects duplicate ids and arity mistakes, but the costly
//! checks (dangling inputs, cycles, exactly one `Output`) run in
//! [`AnimGraph::freeze`], which consumes the graph. A `FrozenGraph` cannot be
//! mutated: there is no method that takes `&mut FrozenGraph`. That is the
//! invariant that lets the evaluator plan against it with no per-frame
//! revalidation.
//!
//! # Unknown node types
//!
//! A node whose [`TypeId`] this build does not know is kept as
//! [`NodeKind::Unknown`] and compiled to
//! [`Instr::PassThrough`](crate::plan::Instr::PassThrough). Loading a graph
//! authored by a newer build therefore degrades to "that node does nothing"
//! instead of failing the whole character (`REL-05`).

use prism_anim_core::{
    AnimError, AnimResult, ClipId, JointMask, NodeId, SlotIndex, TypeId,
};

use crate::phase::RationalPhase;
use crate::plan::{
    ClipRef, Instr, MaskRef, PatchSlot, PlanBuilder, PlanPatch, PlanTemplate, PoseSlot,
};

/// Discriminators for the node kinds this build understands.
pub mod type_ids {
    use prism_anim_core::TypeId;

    /// Samples one clip.
    pub const SAMPLE_CLIP: TypeId = TypeId::new(1);
    /// Samples a clip and stores the difference from a reference clip.
    pub const SAMPLE_ADDITIVE: TypeId = TypeId::new(2);
    /// Weighted blend of `n` poses.
    pub const BLEND: TypeId = TypeId::new(3);
    /// 1D blend space over sorted thresholds.
    pub const BLEND_SPACE_1D: TypeId = TypeId::new(4);
    /// 2D blend space over samples placed on a parameter plane.
    pub const BLEND_SPACE_2D: TypeId = TypeId::new(11);
    /// Applies an additive delta onto a base pose.
    pub const ADDITIVE: TypeId = TypeId::new(5);
    /// Overrides the masked joints of a base pose with an overlay.
    pub const MASK: TypeId = TypeId::new(6);
    /// Decays the difference between the previous output and a new target.
    pub const INERTIALIZE: TypeId = TypeId::new(7);
    /// Pulls one slot's phase toward a leader's.
    pub const PHASE_SYNC: TypeId = TypeId::new(8);
    /// Jumps a slot to an authored montage section.
    pub const SLOT_JUMP: TypeId = TypeId::new(9);
    /// The graph's single result.
    pub const OUTPUT: TypeId = TypeId::new(10);

    /// First id this build reserves for future node kinds. Ids at or above it
    /// are preserved as pass-through nodes.
    pub const FIRST_UNKNOWN: TypeId = TypeId::new(1000);
}

/// What a node does, together with the parameters that are not pose inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum NodeKind {
    /// Sample `clip` at the evaluation tick.
    SampleClip {
        /// Clip to sample.
        clip: ClipId,
    },
    /// Sample `clip` and store its difference from `reference`.
    SampleAdditive {
        /// Additive clip.
        clip: ClipId,
        /// Clip the difference is taken against.
        reference: ClipId,
    },
    /// Weighted blend of all inputs; one weight per input.
    Blend {
        /// Authored weights, one per input, in input order.
        weights: Vec<f32>,
    },
    /// 1D blend space: inputs are ordered by ascending threshold.
    BlendSpace1D {
        /// Threshold of each input, ascending.
        thresholds: Vec<f32>,
        /// Authored parameter (what the runtime patch starts from).
        parameter: f32,
        /// Whether the space wraps at `thresholds[0] + 1`.
        cyclic: bool,
    },
    /// 2D blend space: inputs are samples placed on a parameter plane.
    BlendSpace2D {
        /// Position of each input on the parameter plane, in input order.
        positions: Vec<[f32; 2]>,
        /// Authored parameter (what the runtime patch starts from).
        parameter: [f32; 2],
    },
    /// Apply an additive delta onto a base pose.
    Additive {
        /// Authored weight in `[0, 1]`.
        weight: f32,
        /// Joints the delta applies to.
        mask: JointMask,
    },
    /// Override the masked joints of a base pose with an overlay.
    Mask {
        /// Joints the overlay wins on.
        mask: JointMask,
    },
    /// Inertialize toward the input pose.
    Inertialize {
        /// Authored duration in seconds.
        duration_seconds: f32,
    },
    /// Pull the follower slot's phase toward the leader's.
    PhaseSync {
        /// Slot whose phase is authoritative.
        leader: SlotIndex,
        /// Slot being corrected.
        follower: SlotIndex,
        /// Largest correction per evaluation, as a phase fraction.
        max_correction: f32,
    },
    /// Jump a slot onto an authored montage section.
    SlotJump {
        /// Slot to move.
        slot: SlotIndex,
        /// Authored section phases, ascending by authoring intent.
        sections: Vec<RationalPhase>,
        /// Authored index of the section to jump to.
        section: u32,
    },
    /// The graph result. Exactly one per graph, and it must be the sink.
    Output,
    /// A node kind this build does not understand.
    Unknown {
        /// The id that was authored.
        type_id: TypeId,
    },
}

impl NodeKind {
    /// The type id this kind is registered under.
    #[must_use]
    pub const fn type_id(&self) -> TypeId {
        match self {
            Self::SampleClip { .. } => type_ids::SAMPLE_CLIP,
            Self::SampleAdditive { .. } => type_ids::SAMPLE_ADDITIVE,
            Self::Blend { .. } => type_ids::BLEND,
            Self::BlendSpace1D { .. } => type_ids::BLEND_SPACE_1D,
            Self::BlendSpace2D { .. } => type_ids::BLEND_SPACE_2D,
            Self::Additive { .. } => type_ids::ADDITIVE,
            Self::Mask { .. } => type_ids::MASK,
            Self::Inertialize { .. } => type_ids::INERTIALIZE,
            Self::PhaseSync { .. } => type_ids::PHASE_SYNC,
            Self::SlotJump { .. } => type_ids::SLOT_JUMP,
            Self::Output => type_ids::OUTPUT,
            Self::Unknown { type_id } => *type_id,
        }
    }

    /// Whether this kind produces a pose.
    #[must_use]
    pub const fn produces_pose(&self) -> bool {
        !matches!(self, Self::PhaseSync { .. } | Self::SlotJump { .. } | Self::Output)
    }

    /// Whether the node runs only for its side effect on the evaluation context
    /// and produces no pose.
    #[must_use]
    pub const fn is_side_effect(&self) -> bool {
        matches!(self, Self::PhaseSync { .. } | Self::SlotJump { .. })
    }

    fn expected_inputs(&self) -> core::ops::RangeInclusive<usize> {
        match self {
            Self::SampleClip { .. }
            | Self::SampleAdditive { .. }
            | Self::PhaseSync { .. }
            | Self::SlotJump { .. } => 0..=0,
            Self::Blend { .. } | Self::BlendSpace1D { .. } | Self::BlendSpace2D { .. } => {
                1..=usize::MAX
            }
            Self::Additive { .. } => 3..=3,
            Self::Mask { .. } => 2..=2,
            Self::Inertialize { .. } | Self::Output => 1..=1,
            Self::Unknown { .. } => 0..=1,
        }
    }
}

/// One authored node.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeDef {
    /// Stable authoring id.
    pub id: NodeId,
    /// What the node does.
    pub kind: NodeKind,
    /// Upstream nodes, in the order the kind expects.
    pub inputs: Vec<NodeId>,
}

impl NodeDef {
    /// Generic constructor; prefer the typed helpers below.
    #[must_use]
    pub fn new(id: NodeId, kind: NodeKind, inputs: Vec<NodeId>) -> Self {
        Self { id, kind, inputs }
    }

    /// A clip sampler.
    #[must_use]
    pub fn sample_clip(id: NodeId, clip: ClipId) -> Self {
        Self::new(id, NodeKind::SampleClip { clip }, Vec::new())
    }

    /// An additive clip sampler.
    #[must_use]
    pub fn sample_additive(id: NodeId, clip: ClipId, reference: ClipId) -> Self {
        Self::new(
            id,
            NodeKind::SampleAdditive { clip, reference },
            Vec::new(),
        )
    }

    /// A blend with one weight per input.
    #[must_use]
    pub fn blend(id: NodeId, inputs: Vec<NodeId>, weights: Vec<f32>) -> Self {
        Self::new(id, NodeKind::Blend { weights }, inputs)
    }

    /// A 1D blend space. `samples` are `(threshold, node)` pairs.
    #[must_use]
    pub fn blend_space_1d(
        id: NodeId,
        samples: Vec<(f32, NodeId)>,
        parameter: f32,
        cyclic: bool,
    ) -> Self {
        let mut thresholds = Vec::with_capacity(samples.len());
        let mut inputs = Vec::with_capacity(samples.len());
        for (threshold, node) in samples {
            thresholds.push(threshold);
            inputs.push(node);
        }
        Self::new(
            id,
            NodeKind::BlendSpace1D {
                thresholds,
                parameter,
                cyclic,
            },
            inputs,
        )
    }

    /// A 2D blend space: `samples` pairs each parameter-plane position with its
    /// input node, in input order.
    #[must_use]
    pub fn blend_space_2d(id: NodeId, samples: &[([f32; 2], NodeId)], parameter: [f32; 2]) -> Self {
        let mut positions = Vec::with_capacity(samples.len());
        let mut inputs = Vec::with_capacity(samples.len());
        for (position, node) in samples {
            positions.push(*position);
            inputs.push(*node);
        }
        Self::new(
            id,
            NodeKind::BlendSpace2D {
                positions,
                parameter,
            },
            inputs,
        )
    }

    /// An additive application: `[base, add, reference]`.
    #[must_use]
    pub fn additive(
        id: NodeId,
        base: NodeId,
        add: NodeId,
        reference: NodeId,
        weight: f32,
        mask: JointMask,
    ) -> Self {
        Self::new(
            id,
            NodeKind::Additive { weight, mask },
            vec![base, add, reference],
        )
    }

    /// A masked override: `[base, overlay]`.
    #[must_use]
    pub fn mask(id: NodeId, base: NodeId, overlay: NodeId, mask: JointMask) -> Self {
        Self::new(id, NodeKind::Mask { mask }, vec![base, overlay])
    }

    /// An inertializer over `target`.
    #[must_use]
    pub fn inertialize(id: NodeId, target: NodeId, duration_seconds: f32) -> Self {
        Self::new(
            id,
            NodeKind::Inertialize { duration_seconds },
            vec![target],
        )
    }

    /// A phase-sync node (no pose inputs).
    #[must_use]
    pub fn phase_sync(
        id: NodeId,
        leader: SlotIndex,
        follower: SlotIndex,
        max_correction: f32,
    ) -> Self {
        Self::new(
            id,
            NodeKind::PhaseSync {
                leader,
                follower,
                max_correction,
            },
            Vec::new(),
        )
    }

    /// A montage section jump (no pose inputs).
    #[must_use]
    pub fn slot_jump(
        id: NodeId,
        slot: SlotIndex,
        sections: Vec<RationalPhase>,
        section: u32,
    ) -> Self {
        Self::new(
            id,
            NodeKind::SlotJump {
                slot,
                sections,
                section,
            },
            Vec::new(),
        )
    }

    /// The graph result.
    #[must_use]
    pub fn output(id: NodeId, src: NodeId) -> Self {
        Self::new(id, NodeKind::Output, vec![src])
    }

    /// A node this build does not understand, optionally forwarding `source`.
    #[must_use]
    pub fn unknown(id: NodeId, type_id: TypeId, source: Option<NodeId>) -> Self {
        let inputs = match source {
            Some(source) => vec![source],
            None => Vec::new(),
        };
        Self::new(id, NodeKind::Unknown { type_id }, inputs)
    }

    /// Checks the input arity against the kind.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when the arity is wrong.
    pub fn validate(&self) -> AnimResult<()> {
        let expected = self.kind.expected_inputs();
        if !expected.contains(&self.inputs.len()) {
            return Err(AnimError::Malformed {
                context: "graph node has the wrong number of inputs",
            });
        }
        if let NodeKind::Blend { weights } = &self.kind
            && !weights.is_empty()
            && weights.len() != self.inputs.len()
        {
            return Err(AnimError::Malformed {
                context: "blend weights do not match the input count",
            });
        }
        if let NodeKind::BlendSpace1D { thresholds, .. } = &self.kind
            && thresholds.len() != self.inputs.len()
        {
            return Err(AnimError::Malformed {
                context: "blend space thresholds do not match the sample count",
            });
        }
        if let NodeKind::BlendSpace2D {
            positions,
            parameter,
        } = &self.kind
            && (positions.len() != self.inputs.len()
                || !parameter[0].is_finite()
                || !parameter[1].is_finite()
                || positions
                    .iter()
                    .any(|point| !point[0].is_finite() || !point[1].is_finite()))
        {
            return Err(AnimError::Malformed {
                context: "blend space positions must be finite and match the sample count",
            });
        }
        Ok(())
    }
}

/// A mutable graph under construction.
#[derive(Clone, Debug, Default)]
pub struct AnimGraph {
    nodes: Vec<NodeDef>,
}

impl AnimGraph {
    /// An empty graph.
    #[must_use]
    pub const fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Number of authored nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether no node has been authored yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The nodes, sorted by [`NodeId`].
    #[must_use]
    pub fn nodes(&self) -> &[NodeDef] {
        &self.nodes
    }

    /// Looks a node up by id.
    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&NodeDef> {
        self.index_of(id).and_then(|index| self.nodes.get(index))
    }

    /// Adds a node, keeping the vector sorted by id.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when the id is already used or the
    /// node's arity does not match its kind.
    pub fn add(&mut self, def: NodeDef) -> AnimResult<&mut Self> {
        def.validate()?;
        let position = self
            .nodes
            .partition_point(|existing| existing.id < def.id);
        if self
            .nodes
            .get(position)
            .is_some_and(|existing| existing.id == def.id)
        {
            return Err(AnimError::Malformed {
                context: "duplicate graph node id",
            });
        }
        self.nodes.insert(position, def);
        Ok(self)
    }

    /// Adds several nodes.
    ///
    /// # Errors
    ///
    /// Propagates the first [`AnimGraph::add`] failure; nodes added before it
    /// stay in the graph.
    pub fn extend<I>(&mut self, defs: I) -> AnimResult<&mut Self>
    where
        I: IntoIterator<Item = NodeDef>,
    {
        for def in defs {
            self.add(def)?;
        }
        Ok(self)
    }

    fn index_of(&self, id: NodeId) -> Option<usize> {
        let position = self.nodes.partition_point(|node| node.id < id);
        self.nodes
            .get(position)
            .filter(|node| node.id == id)
            .map(|_| position)
    }

    /// Validates and freezes the graph.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when the graph is empty, has no single
    /// `Output`, has duplicate ids, contains a cycle, or when a node reads an id
    /// that does not exist. Returns [`AnimError::InvalidReference`] for a
    /// dangling input.
    pub fn freeze(self) -> AnimResult<FrozenGraph> {
        let Self { nodes } = self;
        if nodes.is_empty() {
            return Err(AnimError::Malformed {
                context: "graph has no nodes",
            });
        }
        let mut output = None;
        for (index, node) in nodes.iter().enumerate() {
            node.validate()?;
            if matches!(node.kind, NodeKind::Output) {
                if output.is_some() {
                    return Err(AnimError::Malformed {
                        context: "graph has more than one Output node",
                    });
                }
                output = Some(index);
            }
            if let Some(previous) = index.checked_sub(1).and_then(|i| nodes.get(i))
                && previous.id >= node.id {
                    return Err(AnimError::Malformed {
                        context: "graph nodes are not sorted by id",
                    });
                }
            // Every input must exist before the topological sort can run.
            for input in &node.inputs {
                if nodes
                    .binary_search_by_key(input, |candidate| candidate.id).is_err()
                {
                    return Err(AnimError::InvalidReference {
                        kind: "graph input node",
                    });
                }
            }
        }
        let Some(output) = output else {
            return Err(AnimError::Malformed {
                context: "graph has no Output node",
            });
        };

        let order = topological_order(&nodes)?;
        let mut reachable = vec![false; nodes.len()];
        // Iterative marking: the graph can be arbitrarily deep, and recursion
        // would risk the stack on an untrusted asset.
        let mut stack = vec![output];
        while let Some(index) = stack.pop() {
            if let Some(reachable) = reachable.get_mut(index) {
                if *reachable {
                    continue;
                }
                *reachable = true;
            }
            if let Some(node) = nodes.get(index) {
                for input in &node.inputs {
                    if let Ok(input) = nodes.binary_search_by_key(input, |candidate| candidate.id) {
                        stack.push(input);
                    }
                }
            }
        }
        // Side-effect nodes (phase sync, section jumps) own no pose and are not
        // reachable through pose inputs, but they still have to run.
        for (index, node) in nodes.iter().enumerate() {
            if node.kind.is_side_effect()
                && let Some(flag) = reachable.get_mut(index) {
                    *flag = true;
                }
        }
        let output_node = nodes.get(output).ok_or(AnimError::Malformed {
            context: "Output node vanished",
        })?;
        if output_node.inputs.len() != 1 {
            return Err(AnimError::Malformed {
                context: "Output node needs exactly one input",
            });
        }

        Ok(FrozenGraph {
            nodes: nodes.into_boxed_slice(),
            order: order.into_boxed_slice(),
            output,
            reachable: reachable.into_boxed_slice(),
        })
    }
}

fn topological_order(nodes: &[NodeDef]) -> AnimResult<Vec<usize>> {
    #[derive(Clone, Copy, PartialEq)]
    enum Mark {
        Unvisited,
        InProgress,
        Done,
    }
    let mut marks = vec![Mark::Unvisited; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..nodes.len() {
        if marks.get(start).copied() != Some(Mark::Unvisited) {
            continue;
        }
        if let Some(mark) = marks.get_mut(start) {
            *mark = Mark::InProgress;
        }
        stack.push((start, 0));
        while let Some(&(node, cursor)) = stack.last() {
            let inputs = nodes.get(node).map_or(&[][..], |def| def.inputs.as_slice());
            if let Some(input) = inputs.get(cursor) {
                if let Some(top) = stack.last_mut() {
                    top.1 = cursor + 1;
                }
                let Ok(child) = nodes.binary_search_by_key(input, |candidate| candidate.id) else {
                    return Err(AnimError::InvalidReference {
                        kind: "graph input node",
                    });
                };
                match marks.get(child).copied() {
                    Some(Mark::Unvisited) => {
                        if let Some(mark) = marks.get_mut(child) {
                            *mark = Mark::InProgress;
                        }
                        stack.push((child, 0));
                    }
                    Some(Mark::InProgress) => {
                        return Err(AnimError::Malformed {
                            context: "graph contains a cycle",
                        });
                    }
                    _ => {}
                }
            } else {
                if let Some(mark) = marks.get_mut(node) {
                    *mark = Mark::Done;
                }
                order.push(node);
                stack.pop();
            }
        }
    }
    Ok(order)
}

/// An immutable, validated graph.
#[derive(Clone, Debug)]
pub struct FrozenGraph {
    nodes: Box<[NodeDef]>,
    order: Box<[usize]>,
    output: usize,
    reachable: Box<[bool]>,
}

impl FrozenGraph {
    /// The nodes, sorted by [`NodeId`].
    #[must_use]
    pub fn nodes(&self) -> &[NodeDef] {
        &self.nodes
    }

    /// Node count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Always `false`: a frozen graph has at least the `Output` node.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The `Output` node.
    #[must_use]
    pub fn output(&self) -> &NodeDef {
        &self.nodes[self.output]
    }

    /// Node indices in deterministic topological order (inputs first).
    #[must_use]
    pub fn topological_order(&self) -> &[usize] {
        &self.order
    }

    /// Whether a node contributes to the output.
    #[must_use]
    pub fn is_reachable(&self, index: usize) -> bool {
        self.reachable.get(index).copied().unwrap_or(false)
    }

    /// Compiles the graph into an instruction stream.
    ///
    /// `clips` is the runtime clip table in [`ClipRef`] order; a node's
    /// [`ClipId`] must appear in it. The returned [`CompiledPlan`] owns the mask
    /// table the evaluator needs and the template itself.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::InvalidReference`] when a clip id is not in `clips`
    /// or a clip table is too large to index, and propagates builder budget
    /// errors.
    pub fn compile(
        &self,
        builder: &mut PlanBuilder,
        clips: &[ClipId],
    ) -> AnimResult<CompiledPlan> {
        let mut slots: Vec<Option<PoseSlot>> = vec![None; self.nodes.len()];
        let mut masks: Vec<JointMask> = Vec::new();
        for &index in self.order() {
            let Some(node) = self.nodes.get(index) else {
                continue;
            };
            if !self.is_reachable(index) || index == self.output {
                continue;
            }
            let inputs = self.input_slots(node, &slots)?;
            if let Some(slot) = self.emit(builder, node, &inputs, clips, &mut masks)?
                && let Some(cell) = slots.get_mut(index) {
                    *cell = Some(slot);
                }
        }

        let output = self.output();
        let source = output
            .inputs
            .first()
            .and_then(|id| self.node_index(*id))
            .and_then(|index| slots.get(index).copied().flatten())
            .ok_or(AnimError::InvalidReference {
                kind: "graph output source",
            })?;
        builder.output(output.id, source)?;
        let template = builder.clone().finish()?;
        Ok(CompiledPlan {
            template,
            masks: masks.into_boxed_slice(),
        })
    }

    fn order(&self) -> &[usize] {
        &self.order
    }

    fn node_index(&self, id: NodeId) -> Option<usize> {
        self.nodes
            .binary_search_by_key(&id, |candidate| candidate.id)
            .ok()
    }

    fn input_slots(&self, node: &NodeDef, slots: &[Option<PoseSlot>]) -> AnimResult<Vec<PoseSlot>> {
        let mut out = Vec::with_capacity(node.inputs.len());
        for input in &node.inputs {
            let index = self.node_index(*input).ok_or(AnimError::InvalidReference {
                kind: "graph input node",
            })?;
            let slot = slots
                .get(index)
                .copied()
                .flatten()
                .ok_or(AnimError::InvalidReference {
                    kind: "graph input pose",
                })?;
            out.push(slot);
        }
        Ok(out)
    }

    fn emit(
        &self,
        builder: &mut PlanBuilder,
        node: &NodeDef,
        inputs: &[PoseSlot],
        clips: &[ClipId],
        masks: &mut Vec<JointMask>,
    ) -> AnimResult<Option<PoseSlot>> {
        let slot = match &node.kind {
            NodeKind::SampleClip { clip } => {
                let clip = clip_ref(*clip, clips)?;
                builder.sample_clip(node.id, clip)
            }
            NodeKind::SampleAdditive { clip, reference } => {
                let clip = clip_ref(*clip, clips)?;
                let reference = clip_ref(*reference, clips)?;
                builder.sample_additive(node.id, clip, reference)
            }
            NodeKind::Blend { weights } => {
                let weights = if weights.is_empty() {
                    vec![1.0; inputs.len()]
                } else {
                    weights.clone()
                };
                let count = u16::try_from(weights.len()).map_err(|_| AnimError::BudgetExceeded {
                    limit: u64::from(u16::MAX),
                    actual: weights.len() as u64,
                    unit: "blend weights",
                })?;
                let first = builder.alloc_patch_values(count)?;
                for (offset, weight) in weights.iter().enumerate() {
                    let slot = PatchSlot::new(
                        first
                            .get()
                            .saturating_add(u16::try_from(offset).unwrap_or(0)),
                    );
                    builder.set_patch_default(slot, *weight);
                }
                builder.blend(node.id, inputs, first)
            }
            NodeKind::BlendSpace1D {
                thresholds,
                parameter,
                cyclic,
            } => {
                let parameter_slot = builder.alloc_patch_value()?;
                builder.set_patch_default(parameter_slot, *parameter);
                let mut samples = Vec::with_capacity(inputs.len());
                for (threshold, slot) in thresholds.iter().zip(inputs.iter()) {
                    samples.push((*threshold, *slot));
                }
                builder.blend_space_1d(node.id, &samples, parameter_slot, *cyclic)
            }
            NodeKind::BlendSpace2D {
                positions,
                parameter,
            } => {
                if positions.len() != inputs.len() {
                    return Err(AnimError::malformed(
                        "blend space positions do not match the sample count",
                    ));
                }
                let mut samples = Vec::with_capacity(inputs.len());
                for (index, position) in positions.iter().enumerate() {
                    let sample = u16::try_from(index).map_err(|_| AnimError::BudgetExceeded {
                        limit: u64::from(crate::blend_space::MAX_SAMPLES as u16),
                        actual: inputs.len() as u64,
                        unit: "blend space samples",
                    })?;
                    let point = prism_math::Vec2::new(position[0], position[1]);
                    samples.push(crate::blend_space::BlendSpace2DSample::new(
                        point, sample, 1.0,
                    ));
                }
                let mesh = crate::blend_space::BlendSpace2D::new(&samples)?;
                let parameter_x = builder.alloc_patch_value()?;
                builder.set_patch_default(parameter_x, parameter[0]);
                let parameter_y = builder.alloc_patch_value()?;
                builder.set_patch_default(parameter_y, parameter[1]);
                let placed: Vec<(prism_math::Vec2, PoseSlot)> = samples
                    .iter()
                    .zip(inputs.iter())
                    .map(|(sample, slot)| (sample.position(), *slot))
                    .collect();
                builder.blend_space_2d(node.id, &placed, parameter_x, parameter_y, &mesh)
            }
            NodeKind::Additive { weight, mask } => {
                let weight_slot = builder.alloc_patch_value()?;
                builder.set_patch_default(weight_slot, *weight);
                let mask_ref = MaskRef::new(u16::try_from(masks.len()).map_err(|_| {
                    AnimError::BudgetExceeded {
                        limit: u64::from(u16::MAX),
                        actual: masks.len() as u64,
                        unit: "masks",
                    }
                })?);
                masks.push(mask.clone());
                let [base, add, reference] = three(inputs)?;
                builder.additive_apply(node.id, base, add, reference, weight_slot, mask_ref)
            }
            NodeKind::Mask { mask } => {
                let mask_ref = MaskRef::new(u16::try_from(masks.len()).map_err(|_| {
                    AnimError::BudgetExceeded {
                        limit: u64::from(u16::MAX),
                        actual: masks.len() as u64,
                        unit: "masks",
                    }
                })?);
                masks.push(mask.clone());
                let [base, overlay] = two(inputs)?;
                builder.mask_apply(node.id, base, overlay, mask_ref)
            }
            NodeKind::Inertialize { duration_seconds } => {
                let duration = builder.alloc_patch_value()?;
                builder.set_patch_default(duration, *duration_seconds);
                let state = builder.alloc_inertialize()?;
                let [target] = one(inputs)?;
                builder.inertialize(node.id, target, state, duration)
            }
            NodeKind::PhaseSync {
                leader,
                follower,
                max_correction,
            } => {
                let cell = builder.alloc_patch_value()?;
                builder.set_patch_default(cell, *max_correction);
                // Side-effect only: phase ownership lives in the context, so the
                // node has no pose result and needs no second instruction.
                builder.phase_sync(node.id, *leader, *follower, cell)?;
                return Ok(None);
            }
            NodeKind::SlotJump {
                slot,
                sections,
                section,
            } => {
                let index = builder.alloc_index_value()?;
                builder.set_index_default(index, *section);
                builder.slot_jump(node.id, *slot, sections, index)?;
                return Ok(None);
            }
            NodeKind::Output => Err(AnimError::Malformed {
                context: "Output is emitted separately",
            }),
            NodeKind::Unknown { type_id } => {
                let source = inputs.first().copied();
                builder.pass_through(node.id, *type_id, source)
            }
        };
        slot.map(Some)
    }
}

fn one(inputs: &[PoseSlot]) -> AnimResult<[PoseSlot; 1]> {
    match inputs {
        [a] => Ok([*a]),
        _ => Err(AnimError::Malformed {
            context: "node expects one input",
        }),
    }
}

fn two(inputs: &[PoseSlot]) -> AnimResult<[PoseSlot; 2]> {
    match inputs {
        [a, b] => Ok([*a, *b]),
        _ => Err(AnimError::Malformed {
            context: "node expects two inputs",
        }),
    }
}

fn three(inputs: &[PoseSlot]) -> AnimResult<[PoseSlot; 3]> {
    match inputs {
        [a, b, c] => Ok([*a, *b, *c]),
        _ => Err(AnimError::Malformed {
            context: "node expects three inputs",
        }),
    }
}

fn clip_ref(clip: ClipId, clips: &[ClipId]) -> AnimResult<ClipRef> {
    let index = clips
        .iter()
        .position(|candidate| *candidate == clip)
        .ok_or(AnimError::InvalidReference { kind: "clip" })?;
    let raw = u16::try_from(index).map_err(|_| AnimError::BudgetExceeded {
        limit: u64::from(u16::MAX),
        actual: index as u64,
        unit: "clips",
    })?;
    Ok(ClipRef::new(raw))
}

/// A compiled graph: the plan plus the mask table the evaluator indexes.
#[derive(Clone, Debug)]
pub struct CompiledPlan {
    template: PlanTemplate,
    masks: Box<[JointMask]>,
}

impl CompiledPlan {
    /// The frozen instruction stream.
    #[must_use]
    pub fn template(&self) -> &PlanTemplate {
        &self.template
    }

    /// The mask table that [`Instr::AdditiveApply`] / [`Instr::MaskApply`] index.
    #[must_use]
    pub fn masks(&self) -> &[JointMask] {
        &self.masks
    }

    /// A runtime patch seeded with the authored defaults.
    #[must_use]
    pub fn patch(&self) -> PlanPatch {
        PlanPatch::new(&self.template)
    }

    /// Consumes the plan and returns its parts.
    #[must_use]
    pub fn into_parts(self) -> (PlanTemplate, Box<[JointMask]>) {
        (self.template, self.masks)
    }

    /// The `Output` instruction, which is always last.
    #[must_use]
    pub fn output_instr(&self) -> Option<&Instr> {
        self.template.instrs().last()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::JointIndex;

    fn clip(id: u32) -> ClipId {
        ClipId::new(id)
    }

    fn node(id: u32) -> NodeId {
        NodeId::new(id)
    }

    fn simple_graph() -> AnimGraph {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip a");
        graph
            .add(NodeDef::sample_clip(node(2), clip(1)))
            .expect("clip b");
        graph
            .add(NodeDef::blend(node(3), vec![node(2), node(1)], vec![0.25, 0.75]))
            .expect("blend");
        graph
            .add(NodeDef::output(node(4), node(3)))
            .expect("output");
        graph
    }

    #[test]
    fn nodes_stay_sorted_by_id() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::output(node(7), node(3)))
            .expect("output");
        graph
            .add(NodeDef::sample_clip(node(3), clip(0)))
            .expect("clip");
        let ids: Vec<u32> = graph.nodes().iter().map(|def| def.id.get()).collect();
        assert_eq!(ids, vec![3, 7]);
    }

    #[test]
    fn duplicate_ids_are_rejected() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip");
        let error = graph
            .add(NodeDef::sample_clip(node(1), clip(1)))
            .expect_err("duplicate");
        assert!(matches!(error, AnimError::Malformed { .. }));
    }

    #[test]
    fn wrong_arity_is_rejected_at_add() {
        let mut graph = AnimGraph::new();
        let error = graph
            .add(NodeDef::new(
                node(1),
                NodeKind::Mask {
                    mask: JointMask::all(2),
                },
                vec![node(2)],
            ))
            .expect_err("arity");
        assert!(matches!(error, AnimError::Malformed { .. }));
    }

    #[test]
    fn dangling_input_is_rejected_at_freeze() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::output(node(2), node(9)))
            .expect("output");
        let error = graph.freeze().expect_err("dangling");
        assert!(matches!(error, AnimError::InvalidReference { .. }));
    }

    #[test]
    fn cycle_is_rejected() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::blend(node(1), vec![node(2)], vec![1.0]))
            .expect("blend 1");
        graph
            .add(NodeDef::blend(node(2), vec![node(1)], vec![1.0]))
            .expect("blend 2");
        graph
            .add(NodeDef::output(node(3), node(1)))
            .expect("output");
        let error = graph.freeze().expect_err("cycle");
        assert!(matches!(error, AnimError::Malformed { .. }));
    }

    #[test]
    fn missing_output_is_rejected() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip");
        assert!(graph.freeze().is_err());
    }

    #[test]
    fn two_outputs_are_rejected() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip");
        graph
            .add(NodeDef::output(node(2), node(1)))
            .expect("output a");
        graph
            .add(NodeDef::output(node(3), node(1)))
            .expect("output b");
        assert!(graph.freeze().is_err());
    }

    #[test]
    fn topo_order_puts_inputs_first() {
        let frozen = simple_graph().freeze().expect("freeze");
        let order = frozen.topological_order();
        let ids: Vec<u32> = order
            .iter()
            .filter_map(|index| frozen.nodes().get(*index))
            .map(|def| def.id.get())
            .collect();
        assert_eq!(ids, vec![1, 2, 3, 4]);
    }

    #[test]
    fn compile_produces_an_output_last_plan() {
        let frozen = simple_graph().freeze().expect("freeze");
        let clips = [clip(0), clip(1)];
        let mut builder = PlanBuilder::new(2).expect("builder");
        let plan = frozen.compile(&mut builder, &clips).expect("compile");
        assert!(matches!(
            plan.output_instr(),
            Some(Instr::Output { .. })
        ));
        assert_eq!(plan.template().joint_count(), 2);
        let patch = plan.patch();
        // Authored weights survive as defaults.
        let blend = plan.template().instrs().iter().find_map(|instr| match instr {
            Instr::BlendN { weights, .. } => Some(*weights),
            _ => None,
        });
        let weights = blend.expect("blend");
        let first = patch.get(weights).expect("w0");
        assert!((first - 0.25).abs() < 1.0e-6, "{first}");
    }

    #[test]
    fn unknown_types_pass_through_the_plan() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip");
        graph
            .add(NodeDef::unknown(node(2), TypeId::new(4242), Some(node(1))))
            .expect("unknown");
        graph
            .add(NodeDef::output(node(3), node(2)))
            .expect("output");
        let frozen = graph.freeze().expect("freeze");
        let mut builder = PlanBuilder::new(1).expect("builder");
        let plan = frozen.compile(&mut builder, &[clip(0)]).expect("compile");
        assert_eq!(
            plan.template().unknown_type_ids(),
            &[TypeId::new(4242)]
        );
        assert!(plan
            .template()
            .instrs()
            .iter()
            .any(|instr| matches!(instr, Instr::PassThrough { .. })));
    }

    #[test]
    fn unreachable_nodes_are_not_compiled() {
        let mut graph = simple_graph();
        graph
            .add(NodeDef::sample_clip(node(0), clip(0)))
            .expect("orphan");
        let frozen = graph.freeze().expect("freeze");
        let mut builder = PlanBuilder::new(2).expect("builder");
        let plan = frozen
            .compile(&mut builder, &[clip(0), clip(1)])
            .expect("compile");
        let samples = plan
            .template()
            .instrs()
            .iter()
            .filter(|instr| matches!(instr, Instr::SampleClip { .. }))
            .count();
        assert_eq!(samples, 2, "the orphan must not be sampled");
    }

    #[test]
    fn mask_nodes_get_a_table_entry() {
        let mut mask = JointMask::new(2);
        mask.set(JointIndex::new(0), true);
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("base");
        graph
            .add(NodeDef::sample_clip(node(2), clip(1)))
            .expect("overlay");
        graph
            .add(NodeDef::mask(node(3), node(1), node(2), mask))
            .expect("mask");
        graph
            .add(NodeDef::output(node(4), node(3)))
            .expect("output");
        let frozen = graph.freeze().expect("freeze");
        let mut builder = PlanBuilder::new(2).expect("builder");
        let plan = frozen
            .compile(&mut builder, &[clip(0), clip(1)])
            .expect("compile");
        assert_eq!(plan.masks().len(), 1);
        assert_eq!(plan.masks()[0].count_ones(), 1);
    }

    #[test]
    fn missing_clip_is_a_reference_error() {
        let frozen = simple_graph().freeze().expect("freeze");
        let mut builder = PlanBuilder::new(2).expect("builder");
        let error = frozen
            .compile(&mut builder, &[clip(0)])
            .expect_err("missing clip");
        assert!(matches!(error, AnimError::InvalidReference { .. }));
    }

    #[test]
    fn compile_is_deterministic() {
        let first = {
            let frozen = simple_graph().freeze().expect("freeze");
            let mut builder = PlanBuilder::new(2).expect("builder");
            frozen
                .compile(&mut builder, &[clip(0), clip(1)])
                .expect("compile")
        };
        let second = {
            let frozen = simple_graph().freeze().expect("freeze");
            let mut builder = PlanBuilder::new(2).expect("builder");
            frozen
                .compile(&mut builder, &[clip(0), clip(1)])
                .expect("compile")
        };
        assert_eq!(first.template().instrs(), second.template().instrs());
        assert_eq!(first.template().operands(), second.template().operands());
    }

    #[test]
    fn blend_space_2d_rejects_mismatched_positions() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip a");
        graph
            .add(NodeDef::sample_clip(node(2), clip(1)))
            .expect("clip b");
        let error = graph
            .add(NodeDef::new(
                node(3),
                NodeKind::BlendSpace2D {
                    positions: vec![[0.0, 0.0]],
                    parameter: [0.0, 0.0],
                },
                vec![node(1), node(2)],
            ))
            .expect_err("position count");
        assert!(matches!(error, AnimError::Malformed { .. }));
    }

    #[test]
    fn blend_space_2d_rejects_non_finite_positions() {
        let mut graph = AnimGraph::new();
        graph
            .add(NodeDef::sample_clip(node(1), clip(0)))
            .expect("clip");
        let error = graph
            .add(NodeDef::blend_space_2d(
                node(2),
                &[([f32::NAN, 0.0], node(1))],
                [0.0, 0.0],
            ))
            .expect_err("not finite");
        assert!(matches!(error, AnimError::Malformed { .. }));
    }

    #[test]
    fn blend_space_2d_is_registered_under_its_own_type_id() {
        let def = NodeDef::blend_space_2d(node(1), &[], [0.0, 0.0]);
        assert_eq!(def.kind.type_id(), type_ids::BLEND_SPACE_2D);
        assert_ne!(type_ids::BLEND_SPACE_2D, type_ids::BLEND_SPACE_1D);
        assert!(type_ids::BLEND_SPACE_2D < type_ids::FIRST_UNKNOWN);
        assert!(def.kind.produces_pose());
    }
}
