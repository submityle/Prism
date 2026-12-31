//! The five systems that drive animation, in their fixed order.
//!
//! ```text
//! Prepare  -> clear the frame's events, reset frame counters
//! Advance  -> drain queued slot commands into slot state
//! Evaluate -> ramp weights, evaluate the plan, publish notify crossings
//! Resolve  -> write joint transforms (the only Transform writer)
//! Finalize -> sort events, apply the frame budget
//! ```
//!
//! # Invariants
//!
//! - Only [`write_transforms`] writes a joint `Transform`. The one other
//!   `Transform` writer in the crate is
//!   [`apply_root_motion`](crate::apply_root_motion), which writes the character
//!   entity's own transform and lives in the same `Resolve` set, so the
//!   design's single-writer rule (design §23) holds by construction.
//! - `Resolve` writes through `Mut<Transform>` and compares before writing, so a
//!   joint whose pose did not change does not bump its change tick. Nothing
//!   needs `bypass_change_detection`: the honest write is also the cheap one.
//! - `Resolve` skips a joint whose entity carries [`DrivenBySim`], leaving the
//!   transform to the simulator that owns it.
//! - `Evaluate` never allocates per frame. The one allocation it can perform is
//!   the first-frame evaluator it materialises through `Commands`; afterwards a
//!   player reuses its evaluator and only rebuilds when the plan handle changes.
//! - Systems never read a wall clock. The only time input is the
//!   [`AnimationTime`] resource, advanced explicitly by the host.
//! - A missing plan, clip or joint entity never panics: it is counted in
//!   [`AnimationDiagnostics`] and the player is skipped for that frame.
//! - Clip time comes from the player's own clock (one per player), never from
//!   the world clock, because the plan samples every clip at `ctx.tick`.

use alloc::sync::Arc;

use prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER;
use prism_anim_core::{JointIndex, SlotIndex, Tick};
use prism_anim_runtime::{EvalContext, Evaluator, PlanTemplate, PoseClip};
use prism_ecs::prelude::{Commands, Entity, Local, Query, Res, ResMut, World};
use prism_transform::Transform;

use crate::assets::AnimationAssets;
use crate::components::{AnimationEvaluator, AnimationPlayer, DrivenBySim};
use crate::config::AnimationConfig;
use crate::diagnostics::AnimationDiagnostics;
use crate::events::AnimationEvents;
use crate::handle::{ClipHandle, PlanHandle};
use crate::slots::{AnimationSlots, LoopMode, SlotCommand};
use crate::time::{scaled_delta, AnimationTime};

/// Maximum number of slots one player can have; mirrors the runtime limit.
const SLOT_CAPACITY: usize = MAX_SLOTS_PER_CHARACTER as usize;

/// One slot that is producing a pose this frame.
#[derive(Clone, Copy, Debug)]
struct ActiveSlot {
    slot: SlotIndex,
    clip: ClipHandle,
    duration: Tick,
    local: Tick,
    looped: bool,
}

const fn slot_at(index: usize) -> SlotIndex {
    SlotIndex::new(index as u8)
}

/// Clears the frame's outputs and diagnostics.
pub fn begin_frame(
    mut events: ResMut<AnimationEvents>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
) {
    events.clear();
    diagnostics.begin_frame();
}

/// Drains queued slot commands into slot state.
///
/// Commands referencing a clip that is not registered, or that belongs to a
/// different skeleton, are dropped and counted; the player keeps evaluating
/// with its previous state.
pub fn apply_slot_commands(
    mut players: Query<(&mut AnimationPlayer, &mut AnimationSlots)>,
    assets: Res<AnimationAssets>,
    mut scratch: Local<Vec<SlotCommand>>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
) {
    for (player, mut slots) in players.iter_mut() {
        scratch.clear();
        slots.drain_commands_into(&mut scratch);
        for command in scratch.iter().copied() {
            if let Some(clip) = command_clip(command) {
                let stale = assets.clip(clip).is_none()
                    || assets.clip_skeleton(clip) != Some(player.skeleton);
                if stale {
                    diagnostics.record_missing_asset(1);
                    continue;
                }
            }
            if slots.apply(command).is_err() {
                diagnostics.record_missing_asset(1);
            }
        }
    }
}

const fn command_clip(command: SlotCommand) -> Option<ClipHandle> {
    match command {
        SlotCommand::Play { clip, .. }
        | SlotCommand::Transition { clip, .. }
        | SlotCommand::Montage { clip, .. } => Some(clip),
        SlotCommand::Jump { .. } | SlotCommand::Stop { .. } => None,
    }
}

/// Evaluates every active player and publishes notify crossings.
pub fn evaluate_players(
    mut players: Query<(
        Entity,
        &mut AnimationPlayer,
        &mut AnimationSlots,
        Option<&mut AnimationEvaluator>,
    )>,
    assets: Res<AnimationAssets>,
    time: Res<AnimationTime>,
    config: Res<AnimationConfig>,
    mut events: ResMut<AnimationEvents>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
    mut commands: Commands,
) {
    let limit = config.max_players as usize;
    let clips = assets.clip_table();
    for (entity, mut player, mut slots, evaluator) in players.iter_mut() {
        if diagnostics.players_evaluated as usize >= limit {
            diagnostics.record_budget_exceedance();
            break;
        }
        if !player.active {
            diagnostics.players_skipped = diagnostics.players_skipped.saturating_add(1);
            continue;
        }
        player.sanitize_weight();
        let Some(compiled) = assets.plan(player.plan) else {
            diagnostics.record_missing_asset(1);
            diagnostics.players_skipped = diagnostics.players_skipped.saturating_add(1);
            continue;
        };
        let masks = assets.masks_shared(player.plan).unwrap_or_else(empty_masks);
        let scaled = scaled_delta(time.delta, player.speed);
        let mut fresh = None;
        let active = match evaluator {
            Some(mut evaluator) => {
                if !evaluator.is_bound_to(player.plan) {
                    if let Err(error) = evaluator.rebuild(player.plan, compiled, masks) {
                        let _ = error;
                        diagnostics.record_missing_asset(1);
                        continue;
                    }
                    diagnostics.record_rebuild();
                }
                evaluator.advance_tick(scaled);
                let clock = evaluator.tick();
                let template = evaluator.evaluator().template();
                ramp_slots(&mut slots, scaled, template, &mut player);
                let active = collect_active(&assets, &mut slots, clock);
                advance_phases(&mut player, &active, scaled);
                if evaluate_pose(evaluator.evaluator_mut(), &mut player, clips, clock, scaled)
                    .is_err()
                {
                    diagnostics.record_missing_asset(1);
                }
                active
            }
            None => {
                let Ok(mut evaluator) = AnimationEvaluator::new(player.plan, compiled, masks)
                else {
                    diagnostics.record_missing_asset(1);
                    continue;
                };
                evaluator.advance_tick(scaled);
                let clock = evaluator.tick();
                let template = evaluator.evaluator().template();
                ramp_slots(&mut slots, scaled, template, &mut player);
                let active = collect_active(&assets, &mut slots, clock);
                advance_phases(&mut player, &active, scaled);
                if evaluate_pose(evaluator.evaluator_mut(), &mut player, clips, clock, scaled)
                    .is_err()
                {
                    diagnostics.record_missing_asset(1);
                }
                fresh = Some((entity, evaluator));
                active
            }
        };
        player.apply_weight();
        publish_notifies(
            &assets,
            &mut slots,
            &active,
            entity,
            &mut events,
            &mut diagnostics,
        );
        for slot in active.iter().flatten().copied() {
            if !slots.mark_finished(slot.slot, slot.duration, slot.local) {
                continue;
            }
            let Some(next) = slots.promote_montage(slot.slot) else {
                continue;
            };
            if slots.bound_clip(slot.slot) == Some(next) {
                let _ = slots.play(slot.slot, next, LoopMode::Once);
            }
        }
        diagnostics.players_evaluated = diagnostics.players_evaluated.saturating_add(1);
        if let Some((entity, evaluator)) = fresh {
            commands.entity(entity).insert(evaluator);
        }
    }
}

fn empty_masks() -> Arc<[prism_anim_core::JointMask]> {
    Arc::from(Vec::new().into_boxed_slice())
}

/// Writes the pose of every joint the player owns.
///
/// This is the only writer of animated joint transforms in the layer.
pub fn write_transforms(
    players: Query<&AnimationPlayer>,
    mut transforms: Query<(&mut Transform, Option<&DrivenBySim>)>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
) {
    for player in players.iter() {
        let count = player.writable_joints();
        for index in 0..count {
            let Some(entity) = player.joints.get(index).copied() else {
                break;
            };
            let Ok(joint) = u16::try_from(index) else {
                break;
            };
            let Some(target) = player.pose.get(JointIndex::new(joint)) else {
                break;
            };
            let Ok((mut transform, sim)) = transforms.get_mut(entity) else {
                diagnostics.record_missing_asset(1);
                continue;
            };
            if sim.is_some() {
                diagnostics.sim_driven_skips = diagnostics.sim_driven_skips.saturating_add(1);
                continue;
            }
            if transform.translation == target.translation
                && transform.rotation == target.rotation
                && transform.scale == target.scale
            {
                continue;
            }
            transform.translation = target.translation;
            transform.rotation = target.rotation;
            transform.scale = target.scale;
            diagnostics.joint_writes = diagnostics.joint_writes.saturating_add(1);
        }
    }
}

/// Sorts the frame's events and applies the frame budget.
pub fn finalize_frame(
    mut events: ResMut<AnimationEvents>,
    config: Res<AnimationConfig>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
) {
    events.sort_deterministic();
    let dropped = events.truncate_to(config.max_frame_events as usize);
    if dropped > 0 {
        diagnostics.record_notify_drops(dropped);
        diagnostics.record_budget_exceedance();
    }
    if diagnostics.instructions > config.max_instructions_per_frame {
        diagnostics.record_budget_exceedance();
    }
    diagnostics.frame_events = u32::try_from(events.len()).unwrap_or(u32::MAX);
}

/// Materialises the evaluator of every player that lacks one.
///
/// Exposed for hosts that spawn players at runtime: [`evaluate_players`] also
/// does this lazily through `Commands`, but calling this once after spawning
/// keeps the first frame free of a temporary evaluator.
pub fn ensure_evaluators(world: &mut World) {
    let candidates: Vec<(Entity, PlanHandle)> = {
        let state = world.query::<(Entity, &AnimationPlayer)>();
        state
            .iter(world)
            .map(|(entity, player)| (entity, player.plan))
            .collect()
    };
    let mut built = Vec::new();
    for (entity, plan) in candidates {
        if world.get::<AnimationEvaluator>(entity).is_some() {
            continue;
        }
        let Some(compiled) = world.resource::<AnimationAssets>().plan(plan) else {
            continue;
        };
        let Some(masks) = world.resource::<AnimationAssets>().masks_shared(plan) else {
            continue;
        };
        if let Ok(evaluator) = AnimationEvaluator::new(plan, compiled, masks) {
            built.push((entity, evaluator));
        }
    }
    for (entity, evaluator) in built {
        world.insert(entity, evaluator);
    }
}

fn ramp_slots(
    slots: &mut AnimationSlots,
    delta: Tick,
    template: &PlanTemplate,
    player: &mut AnimationPlayer,
) {
    for index in 0..SLOT_CAPACITY {
        if let Some(state) = slots.state_mut(slot_at(index)) {
            state.advance_weight(delta);
        }
    }
    slots.write_blend_weights(template, &mut player.patch);
}

fn collect_active(
    assets: &AnimationAssets,
    slots: &mut AnimationSlots,
    clock: Tick,
) -> [Option<ActiveSlot>; SLOT_CAPACITY] {
    let mut active: [Option<ActiveSlot>; SLOT_CAPACITY] = [None; SLOT_CAPACITY];
    for (index, entry) in active.iter_mut().enumerate() {
        let slot = slot_at(index);
        let Some(state) = slots.state_mut(slot) else {
            continue;
        };
        let Some(clip) = state.clip() else {
            continue;
        };
        let Some(clip_asset) = assets.clip(clip) else {
            continue;
        };
        let duration = clip_asset.duration();
        let local = state.local_tick(clock, duration);
        if let Some(phase) = state.take_pending_phase() {
            // A section jump repositions the slot's phase and pre-arms the
            // notify cursor there, so the jump itself never re-fires a notify
            // the slot already passed.
            state.cursor_mut().prime(phase.to_tick(duration));
        }
        if !state.is_active() {
            continue;
        }
        *entry = Some(ActiveSlot {
            slot,
            clip,
            duration,
            local,
            looped: matches!(state.mode(), LoopMode::Loop),
        });
    }
    active
}

fn advance_phases(
    player: &mut AnimationPlayer,
    active: &[Option<ActiveSlot>; SLOT_CAPACITY],
    delta: Tick,
) {
    for slot in active.iter().flatten().copied() {
        player.phases.advance(slot.slot, delta, slot.duration);
    }
}

fn evaluate_pose(
    evaluator: &mut Evaluator<'static>,
    player: &mut AnimationPlayer,
    clips: &[PoseClip],
    clock: Tick,
    delta: Tick,
) -> prism_anim_core::AnimResult<()> {
    let mut context = EvalContext {
        tick: clock,
        delta,
        rate: player.speed,
        history: &mut player.history,
        phases: &mut player.phases,
    };
    evaluator.evaluate(&player.patch, clips, &mut context, &mut player.pose)
}

fn publish_notifies(
    assets: &AnimationAssets,
    slots: &mut AnimationSlots,
    active: &[Option<ActiveSlot>; SLOT_CAPACITY],
    entity: Entity,
    events: &mut AnimationEvents,
    diagnostics: &mut AnimationDiagnostics,
) {
    let mut frame_total = 0_u32;
    for slot in active.iter().flatten().copied() {
        let notifies = assets.notifies(slot.clip);
        if notifies.is_empty() {
            continue;
        }
        let Some(state) = slots.state_mut(slot.slot) else {
            continue;
        };
        let cursor = state.cursor_mut();
        let emitted = cursor.crossed(slot.duration, slot.local, slot.looped, notifies, |notify| {
            events.push(entity, notify.clone());
        });
        frame_total = frame_total.saturating_add(emitted);
    }
    diagnostics.frame_events = diagnostics.frame_events.saturating_add(frame_total);
}
