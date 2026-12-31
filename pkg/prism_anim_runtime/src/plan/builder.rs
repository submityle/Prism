//! Builder for [`PlanTemplate`](super::PlanTemplate): the only place where a
//! plan may allocate.
//!
//! The invariants of the finished stream (SSA form, one `Output`, dense slot
//! ids) are checked in [`PlanBuilder::finish`]; everything here is bookkeeping
//! so that the evaluation path never allocates.

use super::*;
/// Builder for [`PlanTemplate`].
///
/// The builder assumes the caller already laid out nodes in evaluation order;
/// graph traversal lives in [`crate::graph`]. Every emitter returns the logical
/// pose slot it produced so later emitters can consume it.
#[derive(Clone, Debug)]
pub struct PlanBuilder {
    joint_count: usize,
    instrs: Vec<Instr>,
    operands: Vec<PoseSlot>,
    scalars: Vec<f32>,
    sections: Vec<RationalPhase>,
    next_slot: u16,
    patch_values: u16,
    patch_defaults: Vec<f32>,
    index_values: u16,
    index_defaults: Vec<u32>,
    inertialize_states: u16,
    node_ids: Vec<NodeId>,
}

impl PlanBuilder {
    /// Creates a builder for poses of `joint_count` joints.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when `joint_count` is zero or above
    /// [`MAX_JOINTS`].
    pub fn new(joint_count: usize) -> AnimResult<Self> {
        if joint_count == 0 || joint_count > MAX_JOINTS {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_JOINTS as u64,
                actual: joint_count as u64,
                unit: "joints",
            });
        }
        Ok(Self {
            joint_count,
            instrs: Vec::new(),
            operands: Vec::new(),
            scalars: Vec::new(),
            sections: Vec::new(),
            next_slot: 0,
            patch_values: 0,
            patch_defaults: Vec::new(),
            index_values: 0,
            index_defaults: Vec::new(),
            inertialize_states: 0,
            node_ids: Vec::new(),
        })
    }

    /// Joint count this plan is sized for.
    #[must_use]
    pub const fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Number of logical pose slots allocated so far.
    #[must_use]
    pub const fn slot_count(&self) -> u16 {
        self.next_slot
    }

    /// Number of instructions emitted so far.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.instrs.len()
    }

    /// Allocates a fresh logical pose slot.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] past [`MAX_POSE_SLOTS`].
    pub fn alloc_slot(&mut self) -> AnimResult<PoseSlot> {
        if self.next_slot >= MAX_POSE_SLOTS {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_POSE_SLOTS as u64,
                actual: u64::from(self.next_slot) + 1,
                unit: "pose slots",
            });
        }
        let slot = PoseSlot(self.next_slot);
        self.next_slot += 1;
        Ok(slot)
    }

    /// Allocates a fresh `f32` patch cell.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] past [`MAX_PATCH_VALUES`].
    pub fn alloc_patch_value(&mut self) -> AnimResult<PatchSlot> {
        if self.patch_values >= MAX_PATCH_VALUES {
            return Err(AnimError::BudgetExceeded {
                limit: u64::from(MAX_PATCH_VALUES),
                actual: u64::from(self.patch_values) + 1,
                unit: "patch values",
            });
        }
        let slot = PatchSlot(self.patch_values);
        self.patch_values += 1;
        self.patch_defaults.push(0.0);
        Ok(slot)
    }

    /// Allocates `count` consecutive `f32` patch cells.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when the range would overflow the
    /// patch budget.
    pub fn alloc_patch_values(&mut self, count: u16) -> AnimResult<PatchSlot> {
        let first = self.alloc_patch_value()?;
        for _ in 1..count {
            self.alloc_patch_value()?;
        }
        Ok(first)
    }

    /// Writes the authored default of a patch cell.
    ///
    /// The value is what [`PlanPatch::new`] starts from; it is independent of
    /// whatever the runtime patch holds later. Returns `false` when the slot was
    /// never allocated.
    pub fn set_patch_default(&mut self, slot: PatchSlot, value: f32) -> bool {
        match self.patch_defaults.get_mut(slot.get() as usize) {
            Some(cell) => {
                *cell = if value.is_finite() { value } else { 0.0 };
                true
            }
            None => false,
        }
    }

    /// Allocates a fresh `u32` patch cell.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] past [`MAX_PATCH_INDICES`].
    pub fn alloc_index_value(&mut self) -> AnimResult<IndexSlot> {
        if self.index_values >= MAX_PATCH_INDICES {
            return Err(AnimError::BudgetExceeded {
                limit: u64::from(MAX_PATCH_INDICES),
                actual: u64::from(self.index_values) + 1,
                unit: "patch indices",
            });
        }
        let slot = IndexSlot(self.index_values);
        self.index_values += 1;
        self.index_defaults.push(0);
        Ok(slot)
    }

    /// Overrides the authored default of an index cell.
    ///
    /// Returns `false` when the slot does not belong to this builder.
    pub fn set_index_default(&mut self, slot: IndexSlot, value: u32) -> bool {
        match self.index_defaults.get_mut(slot.get() as usize) {
            Some(cell) => {
                *cell = value;
                true
            }
            None => false,
        }
    }

    /// Allocates a fresh inertializer state.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] past [`MAX_INERTIALIZE_STATES`].
    pub fn alloc_inertialize(&mut self) -> AnimResult<InertializeSlot> {
        if self.inertialize_states >= MAX_INERTIALIZE_STATES {
            return Err(AnimError::BudgetExceeded {
                limit: u64::from(MAX_INERTIALIZE_STATES),
                actual: u64::from(self.inertialize_states) + 1,
                unit: "inertialize states",
            });
        }
        let slot = InertializeSlot(self.inertialize_states);
        self.inertialize_states += 1;
        Ok(slot)
    }

    /// Appends pose operands and returns their range.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when the operand pool or the `u16`
    /// range encoding would overflow.
    pub fn push_operands(&mut self, slots: &[PoseSlot]) -> AnimResult<OperandRange> {
        if self.operands.len().saturating_add(slots.len()) > MAX_OPERANDS
            || self.operands.len().saturating_add(slots.len()) > usize::from(u16::MAX)
        {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_OPERANDS as u64,
                actual: (self.operands.len() + slots.len()) as u64,
                unit: "operands",
            });
        }
        let start = u16::try_from(self.operands.len()).map_err(|_| AnimError::BudgetExceeded {
            limit: u64::from(u16::MAX),
            actual: self.operands.len() as u64,
            unit: "operands",
        })?;
        let len = u16::try_from(slots.len()).map_err(|_| AnimError::BudgetExceeded {
            limit: u64::from(u16::MAX),
            actual: slots.len() as u64,
            unit: "operands",
        })?;
        self.operands.extend_from_slice(slots);
        Ok(OperandRange { start, len })
    }

    /// Appends static scalars and returns their range.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when the scalar pool overflows.
    pub fn push_scalars(&mut self, values: &[f32]) -> AnimResult<ScalarRange> {
        if self.scalars.len().saturating_add(values.len()) > MAX_STATIC_SCALARS
            || self.scalars.len().saturating_add(values.len()) > usize::from(u16::MAX)
        {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_STATIC_SCALARS as u64,
                actual: (self.scalars.len() + values.len()) as u64,
                unit: "static scalars",
            });
        }
        let start = u16::try_from(self.scalars.len()).map_err(|_| AnimError::BudgetExceeded {
            limit: u64::from(u16::MAX),
            actual: self.scalars.len() as u64,
            unit: "static scalars",
        })?;
        let len = u16::try_from(values.len()).map_err(|_| AnimError::BudgetExceeded {
            limit: u64::from(u16::MAX),
            actual: values.len() as u64,
            unit: "static scalars",
        })?;
        self.scalars.extend_from_slice(values);
        Ok(ScalarRange { start, len })
    }

    /// Appends rational section phases and returns their range.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::BudgetExceeded`] when the section pool overflows.
    pub fn push_sections(&mut self, phases: &[RationalPhase]) -> AnimResult<SectionRange> {
        if self.sections.len().saturating_add(phases.len()) > MAX_SECTIONS
            || self.sections.len().saturating_add(phases.len()) > usize::from(u16::MAX)
        {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_SECTIONS as u64,
                actual: (self.sections.len() + phases.len()) as u64,
                unit: "sections",
            });
        }
        let start = u16::try_from(self.sections.len()).map_err(|_| AnimError::BudgetExceeded {
            limit: u64::from(u16::MAX),
            actual: self.sections.len() as u64,
            unit: "sections",
        })?;
        let len = u16::try_from(phases.len()).map_err(|_| AnimError::BudgetExceeded {
            limit: u64::from(u16::MAX),
            actual: phases.len() as u64,
            unit: "sections",
        })?;
        self.sections.extend_from_slice(phases);
        Ok(SectionRange { start, len })
    }

    fn emit(&mut self, instr: Instr) -> AnimResult<()> {
        if self.instrs.len() >= MAX_INSTRUCTIONS {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_INSTRUCTIONS as u64,
                actual: (self.instrs.len() + 1) as u64,
                unit: "instructions",
            });
        }
        let node = instr.node();
        if self.node_ids.contains(&node) {
            return Err(AnimError::malformed("duplicate node id in plan"));
        }
        self.node_ids.push(node);
        self.instrs.push(instr);
        Ok(())
    }

    /// Emits [`Instr::SampleClip`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn sample_clip(&mut self, node: NodeId, clip: ClipRef) -> AnimResult<PoseSlot> {
        let out = self.alloc_slot()?;
        self.emit(Instr::SampleClip { node, clip, out })?;
        Ok(out)
    }

    /// Emits [`Instr::SampleAdditive`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn sample_additive(
        &mut self,
        node: NodeId,
        clip: ClipRef,
        reference: ClipRef,
    ) -> AnimResult<PoseSlot> {
        let out = self.alloc_slot()?;
        self.emit(Instr::SampleAdditive {
            node,
            clip,
            reference,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::BlendN`]. The caller owns the weight cells and must write
    /// `inputs.len()` consecutive values starting at `weights`.
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the operand pool overflows.
    pub fn blend(
        &mut self,
        node: NodeId,
        inputs: &[PoseSlot],
        weights: PatchSlot,
    ) -> AnimResult<PoseSlot> {
        if inputs.is_empty() {
            return Err(AnimError::malformed("blend needs at least one input"));
        }
        let range = self.push_operands(inputs)?;
        let out = self.alloc_slot()?;
        self.emit(Instr::BlendN {
            node,
            inputs: range,
            weights,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::BlendSpace1D`]. `samples` must be ordered by ascending
    /// threshold.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] for an empty sample list, unordered
    /// thresholds, or a cyclic span of one full cycle or more.
    pub fn blend_space_1d(
        &mut self,
        node: NodeId,
        samples: &[(f32, PoseSlot)],
        parameter: PatchSlot,
        cyclic: bool,
    ) -> AnimResult<PoseSlot> {
        if samples.is_empty() {
            return Err(AnimError::malformed("blend space needs at least one sample"));
        }
        let mut thresholds = Vec::with_capacity(samples.len());
        let mut slots = Vec::with_capacity(samples.len());
        for (threshold, slot) in samples {
            if !threshold.is_finite() {
                return Err(AnimError::malformed("blend space threshold is not finite"));
            }
            thresholds.push(*threshold);
            slots.push(*slot);
        }
        for window in thresholds.windows(2) {
            match window {
                [lower, upper] if *upper > *lower => {}
                _ => {
                    return Err(AnimError::malformed(
                        "blend space thresholds must increase strictly",
                    ));
                }
            }
        }
        if cyclic {
            let first = thresholds.first().copied().unwrap_or_default();
            let last = thresholds.last().copied().unwrap_or_default();
            if last - first >= 1.0 {
                return Err(AnimError::malformed(
                    "cyclic blend space span must be shorter than one cycle",
                ));
            }
        }
        let samples = self.push_operands(&slots)?;
        let thresholds = self.push_scalars(&thresholds)?;
        let out = self.alloc_slot()?;
        self.emit(Instr::BlendSpace1D {
            node,
            samples,
            thresholds,
            parameter,
            cyclic,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::BlendSpace2D`].
    ///
    /// `samples` pairs each sample's parameter-plane position with the pose
    /// slot that produces it, and `mesh` is the triangulation of those
    /// positions (built by the graph compiler). The mesh is serialised into the
    /// static-scalar pool here so evaluation never walks the sample list.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] for an empty sample list, a non-finite
    /// position, a mesh whose samples or positions do not match, or an index
    /// that points outside the sample list.
    pub fn blend_space_2d(
        &mut self,
        node: NodeId,
        samples: &[(prism_math::Vec2, PoseSlot)],
        parameter: PatchSlot,
        parameter_y: PatchSlot,
        mesh: &crate::blend_space::BlendSpace2D,
    ) -> AnimResult<PoseSlot> {
        if samples.is_empty() {
            return Err(AnimError::malformed(
                "blend space needs at least one sample",
            ));
        }
        if mesh.samples().len() != samples.len() {
            return Err(AnimError::malformed(
                "blend space mesh does not match its sample count",
            ));
        }
        let mut positions = Vec::with_capacity(samples.len() * 2);
        let mut slots = Vec::with_capacity(samples.len());
        for (index, (position, slot)) in samples.iter().enumerate() {
            if !position.is_finite() {
                return Err(AnimError::malformed("blend space sample is not finite"));
            }
            let expected = mesh
                .samples()
                .get(index)
                .ok_or_else(|| AnimError::malformed("blend space mesh lost a sample"))?;
            if expected.position() != *position {
                return Err(AnimError::malformed(
                    "blend space mesh does not match its sample positions",
                ));
            }
            positions.push(position.x);
            positions.push(position.y);
            slots.push(*slot);
        }
        let sample_count = u16::try_from(samples.len())
            .map_err(|_| AnimError::malformed("blend space has too many samples"))?;
        let mut triangles = Vec::with_capacity(mesh.triangles().len() * 3);
        for triangle in mesh.triangles() {
            let [a, b, c] = triangle.indices();
            if a >= sample_count || b >= sample_count || c >= sample_count {
                return Err(AnimError::malformed(
                    "blend space triangle points outside the sample list",
                ));
            }
            triangles.extend_from_slice(&[f32::from(a), f32::from(b), f32::from(c)]);
        }
        let mut hull = Vec::with_capacity(mesh.hull().len());
        for index in mesh.hull() {
            if *index >= sample_count {
                return Err(AnimError::malformed(
                    "blend space hull points outside the sample list",
                ));
            }
            hull.push(f32::from(*index));
        }
        let samples = self.push_operands(&slots)?;
        let positions = self.push_scalars(&positions)?;
        let triangles = self.push_scalars(&triangles)?;
        let hull = self.push_scalars(&hull)?;
        let out = self.alloc_slot()?;
        self.emit(Instr::BlendSpace2D {
            node,
            samples,
            positions,
            triangles,
            hull,
            parameter,
            parameter_y,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::AdditiveApply`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn additive_apply(
        &mut self,
        node: NodeId,
        base: PoseSlot,
        add: PoseSlot,
        reference: PoseSlot,
        weight: PatchSlot,
        mask: MaskRef,
    ) -> AnimResult<PoseSlot> {
        let out = self.alloc_slot()?;
        self.emit(Instr::AdditiveApply {
            node,
            base,
            add,
            reference,
            weight,
            mask,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::MaskApply`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn mask_apply(
        &mut self,
        node: NodeId,
        base: PoseSlot,
        overlay: PoseSlot,
        mask: MaskRef,
    ) -> AnimResult<PoseSlot> {
        let out = self.alloc_slot()?;
        self.emit(Instr::MaskApply {
            node,
            base,
            overlay,
            mask,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::Inertialize`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn inertialize(
        &mut self,
        node: NodeId,
        target: PoseSlot,
        state: InertializeSlot,
        duration: PatchSlot,
    ) -> AnimResult<PoseSlot> {
        let out = self.alloc_slot()?;
        self.emit(Instr::Inertialize {
            node,
            target,
            state,
            duration,
            out,
        })?;
        Ok(out)
    }

    /// Emits [`Instr::PhaseSync`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn phase_sync(
        &mut self,
        node: NodeId,
        leader: SlotIndex,
        follower: SlotIndex,
        max_correction: PatchSlot,
    ) -> AnimResult<()> {
        self.emit(Instr::PhaseSync {
            node,
            leader,
            follower,
            max_correction,
        })
    }

    /// Emits [`Instr::SlotJump`].
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when `sections` is empty.
    pub fn slot_jump(
        &mut self,
        node: NodeId,
        slot: SlotIndex,
        sections: &[RationalPhase],
        section: IndexSlot,
    ) -> AnimResult<()> {
        if sections.is_empty() {
            return Err(AnimError::malformed("slot jump needs at least one section"));
        }
        let range = self.push_sections(sections)?;
        self.emit(Instr::SlotJump {
            node,
            slot,
            sections: range,
            section,
        })
    }

    /// Emits [`Instr::Output`].
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated.
    pub fn output(&mut self, node: NodeId, src: PoseSlot) -> AnimResult<()> {
        self.emit(Instr::Output { node, src })
    }

    /// Emits [`Instr::PassThrough`] and returns its slot.
    ///
    /// # Errors
    ///
    /// Returns an [`AnimError`] when the node id is duplicated or a slot cannot
    /// be allocated.
    pub fn pass_through(
        &mut self,
        node: NodeId,
        type_id: TypeId,
        source: Option<PoseSlot>,
    ) -> AnimResult<PoseSlot> {
        let out = self.alloc_slot()?;
        self.emit(Instr::PassThrough {
            node,
            type_id,
            source,
            out,
        })?;
        Ok(out)
    }

    /// Validates, colors and freezes the plan.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::malformed`] when the instruction stream breaks an
    /// SSA invariant, lacks an `Output`, has more than one `Output`, or when the
    /// `Output` is not the last instruction. Returns
    /// [`AnimError::BudgetExceeded`] when coloring needs more than
    /// [`MAX_POSE_SLOTS`] physical slots.
    pub fn finish(self) -> AnimResult<PlanTemplate> {
        let Self {
            joint_count,
            instrs,
            operands,
            scalars,
            sections,
            next_slot,
            patch_values,
            patch_defaults,
            index_values,
            index_defaults,
            inertialize_states,
            node_ids,
        } = self;

        if instrs.is_empty() {
            return Err(AnimError::malformed("plan has no instructions"));
        }
        if instrs.len() > MAX_INSTRUCTIONS {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_INSTRUCTIONS as u64,
                actual: instrs.len() as u64,
                unit: "instructions",
            });
        }

        let mut output_count = 0usize;
        for instr in &instrs {
            if matches!(instr, Instr::Output { .. }) {
                output_count += 1;
            }
        }
        if output_count != 1 {
            return Err(AnimError::malformed(
                "plan needs exactly one Output instruction",
            ));
        }
        if !matches!(instrs.last(), Some(Instr::Output { .. })) {
            return Err(AnimError::malformed("Output must be the last instruction"));
        }
        if patch_defaults.len() != usize::from(patch_values) {
            return Err(AnimError::malformed(
                "patch defaults do not match the patch cell count",
            ));
        }
        if index_defaults.len() != usize::from(index_values) {
            return Err(AnimError::malformed(
                "index defaults do not match the index cell count",
            ));
        }

        let logical_slots = next_slot as usize;
        let mut produced_at = vec![u32::MAX; logical_slots];
        let mut last_use = vec![0u32; logical_slots];

        for (index, instr) in instrs.iter().enumerate() {
            if let Some(out) = instr.writes() {
                match produced_at.get_mut(out.get() as usize) {
                    Some(slot) if *slot == u32::MAX => *slot = index as u32,
                    Some(_) => return Err(AnimError::malformed("pose slot produced twice")),
                    None => {
                        return Err(AnimError::malformed(
                            "instruction writes an unallocated pose slot",
                        ));
                    }
                }
            }
            instr.for_each_read(&operands, |read| {
                if let Some(entry) = last_use.get_mut(read.get() as usize) {
                    *entry = index as u32;
                }
            });
        }

        // A slot nobody reads becomes reusable immediately after its producer.
        for slot in 0..logical_slots {
            if last_use[slot] < produced_at[slot] {
                last_use[slot] = produced_at[slot];
            }
        }

        let mut map = vec![PoseSlot::SENTINEL; logical_slots];
        let mut free_at: Vec<u32> = Vec::with_capacity(logical_slots);
        let mut free: Vec<u16> = Vec::new();
        let mut remapped: Vec<Instr> = Vec::with_capacity(instrs.len());

        for (index, instr) in instrs.iter().enumerate() {
            let now = index as u32;
            for (physical, ready) in free_at.iter().enumerate() {
                if *ready < now && !free.contains(&(physical as u16)) {
                    free.push(physical as u16);
                }
            }
            free.sort_unstable();

            let mut reads_ok = true;
            instr.for_each_read(&operands, |read| {
                if map
                    .get(read.get() as usize)
                    .is_none_or(|slot| slot.is_sentinel())
                {
                    reads_ok = false;
                }
            });
            if !reads_ok {
                return Err(AnimError::malformed(
                    "instruction reads a pose slot before it is written",
                ));
            }

            let mut next = *instr;
            if let Some(out) = next.writes() {
                let logical = out.get() as usize;
                let physical = match free.first().copied() {
                    Some(reused) => {
                        free.remove(0);
                        free_at[reused as usize] = last_use[logical];
                        reused
                    }
                    None => {
                        let fresh = u16::try_from(free_at.len()).map_err(|_| {
                            AnimError::BudgetExceeded {
                                limit: u64::from(MAX_POSE_SLOTS),
                                actual: u64::from(u16::MAX),
                                unit: "pose slots",
                            }
                        })?;
                        if fresh >= MAX_POSE_SLOTS {
                            return Err(AnimError::BudgetExceeded {
                                limit: u64::from(MAX_POSE_SLOTS),
                                actual: u64::from(fresh) + 1,
                                unit: "pose slots",
                            });
                        }
                        free_at.push(last_use[logical]);
                        fresh
                    }
                };
                if let Some(entry) = map.get_mut(logical) {
                    *entry = PoseSlot(physical);
                }
                rewrite_slots(&mut next, |slot| {
                    if slot.get() as usize == logical {
                        PoseSlot(physical)
                    } else {
                        slot
                    }
                });
            }

            // Reads are rewritten through the logical-to-physical map.
            rewrite_reads(&mut next, |slot| {
                map.get(slot.get() as usize).copied().unwrap_or(slot)
            });
            remapped.push(next);
        }

        let slot_count = free_at.len() as u16;
        let mut remapped_operands = operands;
        for slot in &mut remapped_operands {
            *slot = map
                .get(slot.get() as usize)
                .copied()
                .unwrap_or(PoseSlot::SENTINEL);
        }

        let mut node_index: Vec<(NodeId, u16)> = node_ids
            .into_iter()
            .enumerate()
            .map(|(index, node)| (node, index as u16))
            .collect();
        node_index.sort_unstable_by_key(|(node, _)| *node);

        let mut unknown_types: Vec<TypeId> = Vec::new();
        for instr in &remapped {
            if let Instr::PassThrough { type_id, .. } = instr {
                unknown_types.push(*type_id);
            }
        }
        unknown_types.sort_unstable();
        unknown_types.dedup();

        Ok(PlanTemplate {
            joint_count,
            instrs: remapped.into_boxed_slice(),
            operands: remapped_operands.into_boxed_slice(),
            scalars: scalars.into_boxed_slice(),
            sections: sections.into_boxed_slice(),
            slot_count,
            patch_values,
            patch_defaults: patch_defaults.into_boxed_slice(),
            index_values,
            index_defaults: index_defaults.into_boxed_slice(),
            inertialize_states,
            node_index: node_index.into_boxed_slice(),
            unknown_types: unknown_types.into_boxed_slice(),
        })
    }
}

fn rewrite_slots(instr: &mut Instr, mut f: impl FnMut(PoseSlot) -> PoseSlot) {
    match instr {
        Instr::SampleClip { out, .. }
        | Instr::SampleAdditive { out, .. }
        | Instr::BlendN { out, .. }
        | Instr::BlendSpace1D { out, .. }
        | Instr::BlendSpace2D { out, .. }
        | Instr::AdditiveApply { out, .. }
        | Instr::MaskApply { out, .. }
        | Instr::Inertialize { out, .. }
        | Instr::PassThrough { out, .. } => *out = f(*out),
        Instr::PhaseSync { .. } | Instr::SlotJump { .. } | Instr::Output { .. } => {}
    }
}

fn rewrite_reads(instr: &mut Instr, mut f: impl FnMut(PoseSlot) -> PoseSlot) {
    match instr {
        Instr::AdditiveApply {
            base,
            add,
            reference,
            ..
        } => {
            *base = f(*base);
            *add = f(*add);
            *reference = f(*reference);
        }
        Instr::MaskApply { base, overlay, .. } => {
            *base = f(*base);
            *overlay = f(*overlay);
        }
        Instr::Inertialize { target, .. } => *target = f(*target),
        Instr::Output { src, .. } => *src = f(*src),
        Instr::PassThrough {
            source: Some(slot), ..
        } => *slot = f(*slot),
        _ => {}
    }
}
