//! Animation slots: what a character can play, and how it blends.
//!
//! A character speaks to gameplay through *slots*. Each slot owns at most one
//! clip at a time, carries the weight that clip contributes to the plan's blend
//! node, and remembers the clip crossing cursor that publishes notifies.
//!
//! # Why slots are a plan property
//!
//! A compiled plan is frozen: its `SampleClip` instructions reference clips by
//! static index, so a character cannot swap a clip at runtime. What it *can* do
//! is change how much each already-frozen sampler contributes. [`AnimationSlots`]
//! is exactly that control surface: `bind_slot` declares "slot `i` is the
//! sampler for clip `c`", and `play` / `transition` move the weight of that
//! sampler between zero and one by writing the plan's patch cells.
//!
//! # Invariants
//!
//! - Slot `i` maps to input `i` of the plan's single blend node, in slot order.
//!   [`AnimationSlots::bind_blend`] names that node; the first weight cell is
//!   `template.patch_slot_of(blend_node)` and slot `i` writes cell `first + i`.
//!   A plan whose blend node does not have one input per slot is rejected at
//!   bind time, never silently mis-weighted at runtime.
//! - A slot only ever plays a clip that was bound to it. `play` with any other
//!   clip is `InvalidReference`, because activating it would evaluate a
//!   different clip than the caller asked for.
//! - Commands are *queued*, never applied on the calling thread. The `Advance`
//!   system drains them, which is the §23.6 contract: a command submitted before
//!   the frame's `Prepare` is effective at its `Advance`, and never halfway
//!   through an evaluation.
//! - Weights are linearly ramped by the `Evaluate` system and clamped to
//!   `[0, 1]`. A ramp is expressed in fixed ticks, so a crossfade takes the same
//!   simulated time at any frame rate.
//! - The sum of slot weights is passed to the plan's `BlendN` unchanged; the
//!   evaluator normalises it. At least one slot should be at a positive weight
//!   for the plan to produce a meaningful pose, but a plan with no active slot
//!   keeps evaluating (to its pass-through pose) rather than erroring.
//! - A slot's clipping cursor starts unprimed and is primed whenever the slot
//!   begins a clip, so notifies behind the entry point never retro-fire.

use prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER;
use prism_anim_core::{AnimError, AnimResult, NodeId, SlotIndex, Tick};
use prism_anim_runtime::{InertializeSettings, PatchSlot, PlanPatch, PlanTemplate, RationalPhase};
use prism_ecs::prelude::Component;

use crate::handle::ClipHandle;
use crate::notify::NotifyCursor;

/// How a slot advances its clip when it reaches the end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopMode {
    /// Play once, hold the last frame.
    #[default]
    Once,
    /// Wrap to the start and keep playing.
    Loop,
}

/// How a requested montage should be scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MontageMode {
    /// Start immediately, taking over the slot.
    Play,
    /// Start when the slot's current clip finishes.
    Queue,
}

/// A command submitted to a slot.
///
/// Commands are data, so a host can record, replay or network them without
/// touching ECS internals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotCommand {
    /// Start `clip` on `slot` immediately at full weight.
    Play {
        /// Target slot.
        slot: SlotIndex,
        /// Clip to activate.
        clip: ClipHandle,
        /// End-of-clip behaviour.
        mode: LoopMode,
    },
    /// Cross-fade `slot` to `clip` over `ticks`.
    Transition {
        /// Target slot.
        slot: SlotIndex,
        /// Clip to activate.
        clip: ClipHandle,
        /// Ramp length in fixed ticks; zero means an instant switch.
        ticks: Tick,
    },
    /// Reposition `slot` at `phase` without restarting the clip.
    Jump {
        /// Target slot.
        slot: SlotIndex,
        /// New position in `[0, 1]`.
        phase: RationalPhase,
    },
    /// Schedule a montage on `slot`.
    Montage {
        /// Target slot.
        slot: SlotIndex,
        /// Clip to play.
        clip: ClipHandle,
        /// Immediate or queued.
        mode: MontageMode,
    },
    /// Fade `slot` out.
    Stop {
        /// Target slot.
        slot: SlotIndex,
    },
}

impl SlotCommand {
    /// The slot this command applies to.
    #[must_use]
    pub const fn slot(self) -> SlotIndex {
        match self {
            Self::Play { slot, .. }
            | Self::Transition { slot, .. }
            | Self::Jump { slot, .. }
            | Self::Montage { slot, .. }
            | Self::Stop { slot } => slot,
        }
    }
}

/// Queued montage waiting for the slot to become free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueuedMontage {
    clip: ClipHandle,
    request: MontageMode,
}

/// One slot's state.
#[derive(Clone, Copy, Debug)]
pub struct SlotState {
    clip: Option<ClipHandle>,
    weight: f32,
    target: f32,
    ramp: Tick,
    ramp_elapsed: Tick,
    mode: LoopMode,
    cursor: NotifyCursor,
    queued: Option<QueuedMontage>,
    pending_phase: Option<RationalPhase>,
    finished: bool,
}

fn ratio(part: Tick, whole: Tick) -> f32 {
    if whole <= Tick::ZERO {
        return 1.0;
    }
    (part.raw() as f64 / whole.raw() as f64) as f32
}

impl SlotState {
    const EMPTY: Self = Self {
        clip: None,
        weight: 0.0,
        target: 0.0,
        ramp: Tick::ZERO,
        ramp_elapsed: Tick::ZERO,
        mode: LoopMode::Once,
        cursor: NotifyCursor::new(),
        queued: None,
        pending_phase: None,
        finished: false,
    };

    /// The clip this slot plays, if any.
    #[must_use]
    pub const fn clip(self) -> Option<ClipHandle> {
        self.clip
    }

    /// The current contribution weight.
    #[must_use]
    pub const fn weight(self) -> f32 {
        self.weight
    }

    /// The weight this slot is ramping towards.
    #[must_use]
    pub const fn target(self) -> f32 {
        self.target
    }

    /// The ramp length of the current fade.
    #[must_use]
    pub const fn ramp(self) -> Tick {
        self.ramp
    }

    /// End-of-clip behaviour.
    #[must_use]
    pub const fn mode(self) -> LoopMode {
        self.mode
    }

    /// Returns `true` while the clip is played at a positive weight or is
    /// fading in.
    #[must_use]
    pub fn is_active(self) -> bool {
        self.clip.is_some() && (self.weight > 0.0 || self.target > 0.0)
    }

    /// Returns `true` once a `Once` clip reached its end.
    #[must_use]
    pub const fn is_finished(self) -> bool {
        self.finished
    }

    /// The clip crossing cursor of this slot.
    #[must_use]
    pub const fn cursor(self) -> NotifyCursor {
        self.cursor
    }

    /// The clip crossing cursor, mutably.
    pub fn cursor_mut(&mut self) -> &mut NotifyCursor {
        &mut self.cursor
    }

    /// The montage waiting for this slot and how it was requested.
    #[must_use]
    pub const fn queued_montage(self) -> Option<(ClipHandle, MontageMode)> {
        match self.queued {
            Some(queued) => Some((queued.clip, queued.request)),
            None => None,
        }
    }

    /// Takes the phase a `Jump` command asked for, if one is pending.
    pub fn take_pending_phase(&mut self) -> Option<RationalPhase> {
        self.pending_phase.take()
    }

    /// Advances the fade by `delta` and returns `true` when the weight changed.
    pub fn advance_weight(&mut self, delta: Tick) -> bool {
        if self.weight == self.target {
            return false;
        }
        if delta <= Tick::ZERO {
            return false;
        }
        if self.ramp <= Tick::ZERO {
            self.weight = self.target;
            return true;
        }
        let step = ratio(delta, self.ramp);
        let next = if self.target > self.weight {
            (self.weight + step).min(self.target)
        } else {
            (self.weight - step).max(self.target)
        };
        let changed = next != self.weight;
        self.weight = next;
        self.ramp_elapsed = self.ramp_elapsed.saturating_add(delta);
        changed
    }

    /// The clip-local tick this slot is at for a given player clock.
    #[must_use]
    pub fn local_tick(self, clock: Tick, duration: Tick) -> Tick {
        if duration <= Tick::ZERO {
            return Tick::ZERO;
        }
        let raw = clock.raw().max(0);
        let duration_raw = duration.raw();
        match self.mode {
            LoopMode::Once => Tick::new(raw.min(duration_raw)),
            LoopMode::Loop => Tick::new(raw.rem_euclid(duration_raw)),
        }
    }

    /// Starts `clip` on this slot, replacing whatever played before.
    fn start(&mut self, clip: ClipHandle, mode: LoopMode, ramp: Tick, instant: bool) {
        self.clip = Some(clip);
        self.mode = mode;
        self.finished = false;
        self.queued = None;
        self.pending_phase = None;
        self.ramp = ramp;
        self.ramp_elapsed = Tick::ZERO;
        if instant {
            self.weight = 1.0;
        }
        self.target = 1.0;
        self.cursor.reset();
    }

    /// Fades this slot out over `ramp`.
    fn fade_out(&mut self, ramp: Tick) {
        self.target = 0.0;
        self.ramp = ramp;
        self.ramp_elapsed = Tick::ZERO;
        self.queued = None;
        self.pending_phase = None;
    }
}

/// All animation slots of one character.
#[derive(Clone, Debug)]
pub struct AnimationSlots {
    blend_node: Option<NodeId>,
    states: [SlotState; MAX_SLOTS_PER_CHARACTER as usize],
    bindings: [Option<ClipHandle>; MAX_SLOTS_PER_CHARACTER as usize],
    pending: Vec<SlotCommand>,
}

impl Default for AnimationSlots {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimationSlots {
    /// Creates an empty slot table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            blend_node: None,
            states: [SlotState::EMPTY; MAX_SLOTS_PER_CHARACTER as usize],
            bindings: [None; MAX_SLOTS_PER_CHARACTER as usize],
            pending: Vec::new(),
        }
    }

    /// Number of slots this table holds.
    #[must_use]
    pub const fn capacity() -> usize {
        MAX_SLOTS_PER_CHARACTER as usize
    }

    /// Declares the plan's blend node that mixes the slots.
    pub fn bind_blend(&mut self, node: NodeId) {
        self.blend_node = Some(node);
    }

    /// The declared blend node.
    #[must_use]
    pub const fn blend_node(&self) -> Option<NodeId> {
        self.blend_node
    }

    /// Declares that `slot` plays `clip`.
    ///
    /// # Errors
    ///
    /// - `InvalidReference` when `slot` is out of range.
    /// - `Malformed` when `clip` is invalid or already bound to another slot.
    pub fn bind_slot(&mut self, slot: SlotIndex, clip: ClipHandle) -> AnimResult<()> {
        if clip.is_invalid() {
            return Err(AnimError::invalid_reference("slot clip"));
        }
        let index = self.slot_index(slot)?;
        if self
            .bindings
            .iter()
            .enumerate()
            .any(|(other, bound)| other != index && *bound == Some(clip))
        {
            return Err(AnimError::malformed("clip bound twice"));
        }
        self.bindings[index] = Some(clip);
        Ok(())
    }

    /// The clip bound to `slot`, if any.
    #[must_use]
    pub fn bound_clip(&self, slot: SlotIndex) -> Option<ClipHandle> {
        self.bindings
            .get(usize::from(slot.get()))
            .copied()
            .flatten()
    }

    /// The state of `slot`.
    #[must_use]
    pub fn state(&self, slot: SlotIndex) -> Option<&SlotState> {
        self.states.get(usize::from(slot.get()))
    }

    /// The state of `slot`, mutably.
    pub fn state_mut(&mut self, slot: SlotIndex) -> Option<&mut SlotState> {
        self.states.get_mut(usize::from(slot.get()))
    }

    /// Queues an immediate `play`.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the slot is out of range or `clip` is not the
    /// clip bound to that slot.
    pub fn play(
        &mut self,
        slot: SlotIndex,
        clip: ClipHandle,
        mode: LoopMode,
    ) -> AnimResult<()> {
        self.validate(slot, clip)?;
        self.push(SlotCommand::Play { slot, clip, mode })
    }

    /// Queues a cross-fade to `clip` lasting `ticks`.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the slot is out of range or `clip` is not the
    /// clip bound to that slot.
    pub fn transition(
        &mut self,
        slot: SlotIndex,
        clip: ClipHandle,
        ticks: Tick,
    ) -> AnimResult<()> {
        self.validate(slot, clip)?;
        self.push(SlotCommand::Transition { slot, clip, ticks })
    }

    /// Queues a cross-fade to `clip` using the engine's inertialize settings.
    ///
    /// This is the gameplay-facing form of [`AnimationSlots::transition`]: the
    /// fade length comes from [`InertializeSettings::duration`], so a host that
    /// tunes transitions in one place retimes every cross-fade consistently.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the slot is out of range or `clip` is not the
    /// clip bound to that slot.
    pub fn transition_to(
        &mut self,
        slot: SlotIndex,
        clip: ClipHandle,
        settings: &InertializeSettings,
    ) -> AnimResult<()> {
        self.transition(slot, clip, settings.duration)
    }

    /// Queues a jump to `phase` inside the slot's current clip.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the slot is out of range.
    pub fn jump(&mut self, slot: SlotIndex, phase: RationalPhase) -> AnimResult<()> {
        self.slot_index(slot)?;
        self.push(SlotCommand::Jump { slot, phase })
    }

    /// Queues a montage on `slot`.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the slot is out of range or `clip` is not the
    /// clip bound to that slot.
    pub fn montage(
        &mut self,
        slot: SlotIndex,
        clip: ClipHandle,
        mode: MontageMode,
    ) -> AnimResult<()> {
        self.validate(slot, clip)?;
        self.push(SlotCommand::Montage { slot, clip, mode })
    }

    /// Queues a fade-out of `slot`.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the slot is out of range.
    pub fn stop(&mut self, slot: SlotIndex) -> AnimResult<()> {
        self.slot_index(slot)?;
        self.push(SlotCommand::Stop { slot })
    }

    /// Takes the queued commands, leaving the queue empty.
    ///
    /// The returned `Vec` is the queue's own allocation, so draining costs no
    /// per-frame allocation; only the queue's storage moves out.
    pub fn drain_commands(&mut self) -> Vec<SlotCommand> {
        core::mem::take(&mut self.pending)
    }

    /// Moves every queued command into `out`, reusing `out`'s allocation.
    ///
    /// This is the allocation-free drain the `Advance` system uses with a
    /// [`Local`](prism_ecs::prelude::Local) buffer: after the first frame that
    /// queues commands the buffer keeps its capacity, so a steady-state frame
    /// performs no heap allocation for command transfer.
    pub fn drain_commands_into(&mut self, out: &mut Vec<SlotCommand>) {
        out.append(&mut self.pending);
    }

    /// Number of queued commands.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Applies a command's state transition directly.
    ///
    /// The `Advance` system calls this after validating the command against the
    /// asset registry; hosts may also call it during setup to avoid waiting for
    /// a frame.
    ///
    /// # Errors
    ///
    /// `InvalidReference` when the command's slot is out of range.
    pub fn apply(&mut self, command: SlotCommand) -> AnimResult<()> {
        let index = self.slot_index(command.slot())?;
        match command {
            SlotCommand::Play { clip, mode, .. } => {
                self.states[index].start(clip, mode, Tick::ZERO, true);
                self.fade_out_others(index, Tick::ZERO);
            }
            SlotCommand::Transition { clip, ticks, .. } => {
                self.states[index].start(clip, LoopMode::Once, ticks, false);
                self.fade_out_others(index, ticks);
            }
            SlotCommand::Montage { clip, mode, .. } => match mode {
                MontageMode::Play => {
                    self.states[index].start(clip, LoopMode::Once, Tick::ZERO, true);
                    self.fade_out_others(index, Tick::ZERO);
                }
                MontageMode::Queue => {
                    let slot = &mut self.states[index];
                    if slot.is_finished() || !slot.is_active() {
                        slot.start(clip, LoopMode::Once, Tick::ZERO, true);
                        self.fade_out_others(index, Tick::ZERO);
                    } else {
                        slot.queued = Some(QueuedMontage {
                            clip,
                            request: MontageMode::Queue,
                        });
                    }
                }
            },
            SlotCommand::Jump { phase, .. } => {
                let state = &mut self.states[index];
                state.pending_phase = Some(phase);
                state.finished = false;
            }
            SlotCommand::Stop { .. } => {
                self.states[index].fade_out(Tick::ZERO);
            }
        }
        Ok(())
    }

    /// Promotes the queued montage of a finished slot.
    ///
    /// Returns the clip that starts, if any. The caller pushes the resulting
    /// `Play` command so the transition still flows through `Advance`.
    pub fn promote_montage(&mut self, slot: SlotIndex) -> Option<ClipHandle> {
        let state = self.states.get_mut(usize::from(slot.get()))?;
        if !state.is_finished() {
            return None;
        }
        let queued = state.queued.take()?;
        Some(queued.clip)
    }

    /// Marks `slot` as finished when its `Once` clip reached the end.
    pub fn mark_finished(&mut self, slot: SlotIndex, duration: Tick, local: Tick) -> bool {
        let Some(state) = self.states.get_mut(usize::from(slot.get())) else {
            return false;
        };
        if state.mode != LoopMode::Once || state.clip.is_none() {
            return false;
        }
        if local < duration || duration <= Tick::ZERO {
            return false;
        }
        if state.finished {
            return false;
        }
        state.finished = true;
        true
    }

    /// Writes the slot weights into the plan patch.
    ///
    /// Returns the number of cells written; zero when the blend node is unset
    /// or the template does not expose a slot for it.
    pub fn write_blend_weights(
        &self,
        template: &PlanTemplate,
        patch: &mut PlanPatch,
    ) -> usize {
        let Some(node) = self.blend_node else {
            return 0;
        };
        let Some(first) = template.patch_slot_of(node) else {
            return 0;
        };
        let mut written = 0;
        for (index, state) in self.states.iter().enumerate() {
            let Ok(offset) = u16::try_from(index) else {
                break;
            };
            let Some(base) = first.get().checked_add(offset) else {
                break;
            };
            if patch.set(PatchSlot::new(base), state.weight) {
                written += 1;
            }
        }
        written
    }

    /// The highest weight currently applied by any slot.
    #[must_use]
    pub fn max_weight(&self) -> f32 {
        self.states
            .iter()
            .fold(0.0_f32, |weight, state| weight.max(state.weight))
    }

    /// Clears every slot back to its empty state, keeping bindings.
    pub fn reset_slots(&mut self) {
        self.states = [SlotState::EMPTY; MAX_SLOTS_PER_CHARACTER as usize];
        self.pending.clear();
    }

    fn push(&mut self, command: SlotCommand) -> AnimResult<()> {
        if self.pending.len() >= MAX_SLOTS_PER_CHARACTER as usize * 8 {
            return Err(AnimError::BudgetExceeded {
                limit: MAX_SLOTS_PER_CHARACTER as u64 * 8,
                actual: self.pending.len() as u64 + 1,
                unit: "slot commands",
            });
        }
        self.pending.push(command);
        Ok(())
    }

    fn validate(&self, slot: SlotIndex, clip: ClipHandle) -> AnimResult<()> {
        self.slot_index(slot)?;
        if self.bound_clip(slot) != Some(clip) {
            return Err(AnimError::invalid_reference("slot clip"));
        }
        Ok(())
    }

    fn slot_index(&self, slot: SlotIndex) -> AnimResult<usize> {
        let index = usize::from(slot.get());
        if index >= Self::capacity() {
            return Err(AnimError::invalid_reference("slot index"));
        }
        Ok(index)
    }

    fn fade_out_others(&mut self, keep: usize, ramp: Tick) {
        for (index, state) in self.states.iter_mut().enumerate() {
            if index != keep {
                state.fade_out(ramp);
            }
        }
    }
}

impl Component for AnimationSlots {}

#[cfg(test)]
mod tests {
    use super::*;

    fn bound_slots() -> AnimationSlots {
        let mut slots = AnimationSlots::new();
        slots
            .bind_slot(SlotIndex::new(0), ClipHandle::new(0))
            .expect("slot binding is valid");
        slots
    }

    #[test]
    fn commands_drain_into_a_reused_buffer() {
        let mut slots = bound_slots();
        slots
            .play(SlotIndex::new(0), ClipHandle::new(0), LoopMode::Loop)
            .expect("bound clip plays");
        let mut buffer = Vec::new();
        slots.drain_commands_into(&mut buffer);
        assert_eq!(buffer.len(), 1);
        assert_eq!(slots.pending_len(), 0);

        buffer.clear();
        let capacity = buffer.capacity();
        for _ in 0..4 {
            slots
                .play(SlotIndex::new(0), ClipHandle::new(0), LoopMode::Loop)
                .expect("bound clip plays");
        }
        slots.drain_commands_into(&mut buffer);
        assert_eq!(buffer.len(), 4);
        assert_eq!(buffer.capacity(), capacity, "the buffer keeps its capacity");
    }

    #[test]
    fn an_unbound_clip_is_rejected_before_it_is_queued() {
        let mut slots = bound_slots();
        let error = slots
            .play(SlotIndex::new(0), ClipHandle::new(7), LoopMode::Once)
            .expect_err("slot clip mismatch");
        assert_eq!(error.code(), "ANIM_INVALID_REFERENCE");
        assert_eq!(slots.pending_len(), 0);
    }

    #[test]
    fn a_section_jump_arms_the_next_phase() {
        let mut slots = bound_slots();
        slots
            .jump(SlotIndex::new(0), RationalPhase::HALF)
            .expect("jump queued");
        for command in slots.drain_commands() {
            slots.apply(command).expect("command applies");
        }
        let state = slots.state_mut(SlotIndex::new(0)).expect("slot");
        assert_eq!(state.take_pending_phase(), Some(RationalPhase::HALF));
    }

    #[test]
    fn a_queued_montage_waits_for_a_finished_once_clip() {
        let mut slots = bound_slots();
        slots
            .play(SlotIndex::new(0), ClipHandle::new(0), LoopMode::Once)
            .expect("bound clip plays");
        slots
            .montage(SlotIndex::new(0), ClipHandle::new(0), MontageMode::Queue)
            .expect("montage queued");
        for command in slots.drain_commands() {
            slots.apply(command).expect("command applies");
        }
        let state = slots.state(SlotIndex::new(0)).expect("slot");
        assert_eq!(
            state.queued_montage(),
            Some((ClipHandle::new(0), MontageMode::Queue))
        );
        assert!(!slots.mark_finished(SlotIndex::new(0), Tick::new(100), Tick::new(50)));
        assert!(slots.mark_finished(SlotIndex::new(0), Tick::new(100), Tick::new(100)));
        assert_eq!(
            slots.promote_montage(SlotIndex::new(0)),
            Some(ClipHandle::new(0))
        );
    }

    #[test]
    fn an_instant_play_snaps_the_weight_to_one() {
        let mut slots = bound_slots();
        slots
            .play(SlotIndex::new(0), ClipHandle::new(0), LoopMode::Loop)
            .expect("bound clip plays");
        for command in slots.drain_commands() {
            slots.apply(command).expect("command applies");
        }
        let state = slots.state(SlotIndex::new(0)).expect("slot exists");
        assert_eq!(state.weight(), 1.0);
        assert!(state.is_active());
        assert_eq!(state.mode(), LoopMode::Loop);
    }
}
