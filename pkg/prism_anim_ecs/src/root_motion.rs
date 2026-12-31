//! Root motion: [`RootMotionPlayer`], [`RootMotionReport`] and their systems.
//!
//! A root-motion clip authors the character's displacement on one joint. The
//! runtime knows how to *extract* that displacement for a tick range
//! ([`extract_into`]) but deliberately knows nothing about entities, so this
//! module is the bridge: `Advance` extracts, `Resolve` applies.
//!
//! # The root-joint double-apply contract
//!
//! Extracting the root track and also letting the same track reach the joint
//! [`Transform`] would move the character twice. The layer resolves this by
//! **ownership instead of content**: a player with `apply_to_character == true`
//! owns the character's own `Transform`, and in the same frame
//! [`suppress_root_joints`] resets the root joint of the paired
//! [`AnimationPlayer`] to the player's rest pose (its `bind_pose`). Clip content
//! may therefore author the root track freely — it is sampled for extraction and
//! suppressed at output, so no clip authoring rule is required.
//!
//! Setting `apply_to_character == false` turns the player into a pure reporter:
//! nothing is written to the character `Transform` *and* the root joint is left
//! animated, so a host that consumes [`RootMotionReport`] itself keeps the
//! classic behaviour of an animated root bone.
//!
//! # Steady state
//!
//! Every player owns its extraction scratch pose ([`Pose`]), sized for the clip
//! when the player is built. A frame therefore performs no allocation; the only
//! allocations are the scratch itself, the one-time grow if a host swaps `clip`
//! for a longer clip, and the report materialised on the first frame.
//!
//! # Frame steps
//!
//! A frame step longer than the clip is clamped to one clip length and counted
//! in [`AnimationDiagnostics::root_motion_clamps`]; the loop is not unrolled,
//! because a huge frame delta must not turn into a burst of extraction calls.

use prism_anim_core::{AnimError, AnimResult, JointIndex, Pose, Rational, Tick};
use prism_anim_runtime::{extract_into, PoseClip, RootMotionDelta};
use prism_ecs::prelude::{Commands, Component, Entity, Local, Query, Res, ResMut, World};
use prism_transform::Transform;

use crate::assets::AnimationAssets;
use crate::components::AnimationPlayer;
use crate::diagnostics::AnimationDiagnostics;
use crate::handle::ClipHandle;
use crate::time::{scaled_delta, AnimationTime};

/// Extracts one clip's root motion and applies it to the character entity.
///
/// The component lives on the entity that is moved (the character root), not on
/// the joint entity: [`apply_root_motion`] writes *that* entity's
/// [`Transform`](prism_transform::Transform), and [`suppress_root_joints`]
/// resets the root joint of the [`AnimationPlayer`] found on the same entity.
///
/// # Fields
///
/// - `clip` — handle into [`AnimationAssets`]. Assigning it directly keeps the
///   cursor, which is what a retarget between two clips of the same length
///   wants; [`RootMotionPlayer::set_clip`] restarts at zero.
/// - `root` — the joint the clip authors its displacement on.
/// - `apply_to_character` — see the module contract. Pure reporter when `false`.
/// - `speed` — per-player time scale, applied exactly like the body's
///   [`AnimationPlayer::speed`] so body and root motion cannot drift.
/// - `active` — a player that is not active extracts nothing and writes nothing.
#[derive(Clone, Debug)]
pub struct RootMotionPlayer {
    /// Clip that authors the displacement.
    pub clip: ClipHandle,
    /// Joint carrying the authored root track.
    pub root: JointIndex,
    /// Whether this player also moves the character entity.
    pub apply_to_character: bool,
    /// Whether the player runs at all this frame.
    pub active: bool,
    /// Per-player time scale.
    pub speed: Rational,
    /// Cursor inside the clip, always kept in `[0, duration)`.
    cursor: Tick,
    /// Extraction scratch, one pose entry per clip joint.
    scratch: Pose,
}

impl RootMotionPlayer {
    /// Builds a player for `clip` whose root track lives on `root`.
    ///
    /// # Errors
    ///
    /// - `InvalidReference` when `clip` does not resolve.
    /// - `InvalidReference` when `root` is outside the clip's joint range.
    pub fn new(assets: &AnimationAssets, clip: ClipHandle, root: JointIndex) -> AnimResult<Self> {
        let mut player = Self {
            clip: ClipHandle::INVALID,
            root,
            apply_to_character: true,
            active: true,
            speed: Rational::ONE,
            cursor: Tick::ZERO,
            scratch: Pose::new(0),
        };
        player.set_clip(assets, clip)?;
        Ok(player)
    }

    /// Rebinds the player to `clip`, restarting the cursor and resizing scratch.
    ///
    /// # Errors
    ///
    /// - `InvalidReference` when `clip` does not resolve.
    /// - `InvalidReference` when the player's `root` is outside the new clip.
    pub fn set_clip(&mut self, assets: &AnimationAssets, clip: ClipHandle) -> AnimResult<()> {
        let asset = assets
            .clip(clip)
            .ok_or_else(|| AnimError::invalid_reference("root motion clip"))?;
        let joints = asset.joint_count();
        if usize::from(self.root.get()) >= joints {
            return Err(AnimError::invalid_reference("root motion joint"));
        }
        self.clip = clip;
        self.cursor = Tick::ZERO;
        if self.scratch.len() != joints {
            self.scratch = Pose::new(joints);
        }
        Ok(())
    }

    /// Cursor inside the clip.
    #[must_use]
    pub const fn cursor(&self) -> Tick {
        self.cursor
    }

    /// Joints the extraction scratch can hold.
    #[must_use]
    pub fn scratch_len(&self) -> usize {
        self.scratch.len()
    }
}

impl Component for RootMotionPlayer {}

/// Per-frame root-motion result for one entity.
///
/// It is written by [`extract_root_motion`] and consumed by
/// [`apply_root_motion`], so a host can also read it after the frame to drive a
/// capsule, a camera or gameplay logic.
///
/// # Fields
///
/// - `delta` — displacement extracted this frame. [`RootMotionDelta::ZERO`]
///   when the player is inactive, the clip is exhausted or extraction failed.
/// - `applied` — whether [`apply_root_motion`] wrote the character `Transform`
///   this frame.
/// - `error` — the runtime error that rejected this frame's extraction, if one
///   did. It is cleared on the next successful extraction.
#[derive(Clone, Debug, Default)]
pub struct RootMotionReport {
    /// Displacement extracted for this frame.
    pub delta: RootMotionDelta,
    /// Whether the delta was applied to the character transform.
    pub applied: bool,
    /// Last extraction error, if the runtime rejected the clip.
    pub error: Option<AnimError>,
}

impl Component for RootMotionReport {}

/// Extracts every player's delta for the elapsed ticks (`Advance`).
///
/// The player's cursor is advanced by `scaled_delta(time.delta, speed)`, which
/// is the same computation the body's `Evaluate` performs, so a character and
/// its root motion always consume the same number of ticks.
///
/// A clip the runtime rejects (no root track, `RootMotionMode` other than
/// `Extract`, root outside the clip) leaves `delta` at zero, records the error
/// in the report and counts the rejection in
/// [`AnimationDiagnostics::root_motion_rejections`].
pub fn extract_root_motion(
    mut players: Query<(Entity, &mut RootMotionPlayer, Option<&mut RootMotionReport>)>,
    assets: Res<AnimationAssets>,
    time: Res<AnimationTime>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
    mut fresh: Local<Vec<(Entity, RootMotionReport)>>,
    mut commands: Commands,
) {
    fresh.clear();
    for (entity, mut player, report) in players.iter_mut() {
        let report = match report {
            Some(mut report) => {
                *report = advance(&mut player, &assets, time.delta, &mut diagnostics);
                continue;
            }
            None => advance(&mut player, &assets, time.delta, &mut diagnostics),
        };
        fresh.push((entity, report));
    }
    for (entity, report) in fresh.drain(..) {
        commands.entity(entity).insert(report);
    }
}

/// Applies the extracted delta to the character `Transform` (`Resolve`).
///
/// The delta is applied through [`RootMotionDelta::apply_to`]: translation is
/// rotated by the *current* rotation and added, then the yaw is post-multiplied
/// onto the rotation. A zero delta is skipped rather than applied, because
/// `apply_to` normalises the rotation and would otherwise perturb the character
/// by a rounding error every frozen frame.
pub fn apply_root_motion(
    mut players: Query<(Entity, &RootMotionPlayer, &mut RootMotionReport)>,
    mut transforms: Query<&mut Transform>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
) {
    for (entity, player, mut report) in players.iter_mut() {
        report.applied = false;
        if !player.active || !player.apply_to_character || report.delta.is_zero() {
            continue;
        }
        if !report.delta.is_finite() {
            report.delta = RootMotionDelta::ZERO;
            diagnostics.record_root_motion_rejection();
            continue;
        }
        let Ok(mut transform) = transforms.get_mut(entity) else {
            diagnostics.record_missing_asset(1);
            continue;
        };
        // `Mut` derefs through a guard, so the two fields cannot be borrowed
        // mutably at once; the delta is applied to locals and written back.
        let mut translation = transform.translation;
        let mut rotation = transform.rotation;
        report.delta.apply_to(&mut translation, &mut rotation);
        transform.translation = translation;
        transform.rotation = rotation;
        report.applied = true;
        diagnostics.root_motion_writes = diagnostics.root_motion_writes.saturating_add(1);
    }
}

/// Resets the root joint of every applied player to its rest transform
/// (`Resolve`, before [`write_transforms`](crate::write_transforms)).
///
/// This is the other half of the module's double-apply contract: the extracted
/// delta is applied to the character, so the root joint must not also carry it.
/// The rest transform comes from the player's `bind_pose`, so a skeleton with a
/// non-identity root rest pose keeps it.
pub fn suppress_root_joints(
    mut players: Query<(&RootMotionPlayer, &mut AnimationPlayer)>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
) {
    for (root, mut player) in players.iter_mut() {
        if !root.active || !root.apply_to_character {
            continue;
        }
        let Some(rest) = player.bind_pose().get(root.root) else {
            continue;
        };
        if player.pose.set(root.root, rest) {
            diagnostics.root_joint_suppressions =
                diagnostics.root_joint_suppressions.saturating_add(1);
        }
    }
}

/// Materialises a [`RootMotionReport`] for every [`RootMotionPlayer`] that
/// lacks one.
///
/// [`extract_root_motion`] also does this through `Commands` on the first frame
/// it sees a player, but a host that wants a report on frame zero — a test, or
/// a gameplay system running earlier in the frame — calls this after spawning,
/// exactly like [`ensure_evaluators`](crate::ensure_evaluators).
pub fn ensure_root_motion_reports(world: &mut World) {
    let candidates: Vec<Entity> = {
        let state = world.query::<(Entity, &RootMotionPlayer)>();
        state.iter(world).map(|(entity, _)| entity).collect()
    };
    for entity in candidates {
        if world.get::<RootMotionReport>(entity).is_none() {
            world.insert(entity, RootMotionReport::default());
        }
    }
}

/// Produces one frame's report for `player` and advances its cursor.
fn advance(
    player: &mut RootMotionPlayer,
    assets: &AnimationAssets,
    delta: Tick,
    diagnostics: &mut AnimationDiagnostics,
) -> RootMotionReport {
    let mut report = RootMotionReport::default();
    if !player.active {
        return report;
    }
    let Some(clip) = assets.clip(player.clip) else {
        diagnostics.record_missing_asset(1);
        report.error = Some(AnimError::invalid_reference("root motion clip"));
        return report;
    };
    if clip.joint_count() > player.scratch.len() {
        // A host swapped `clip` for a longer clip without calling `set_clip`;
        // grow once instead of failing every frame.
        player.scratch = Pose::new(clip.joint_count());
    }
    let step = scaled_delta(delta, player.speed);
    match extract_step(player, clip, step, diagnostics) {
        Ok(extracted) => {
            report.delta = extracted;
            diagnostics.root_motion_extractions =
                diagnostics.root_motion_extractions.saturating_add(1);
        }
        Err(error) => {
            diagnostics.record_root_motion_rejection();
            report.error = Some(error);
        }
    }
    report
}

/// Extracts the delta for one frame step and advances the cursor.
fn extract_step(
    player: &mut RootMotionPlayer,
    clip: &PoseClip,
    step: Tick,
    diagnostics: &mut AnimationDiagnostics,
) -> AnimResult<RootMotionDelta> {
    let duration = clip.duration();
    if step <= Tick::ZERO || duration <= Tick::ZERO {
        return Ok(RootMotionDelta::ZERO);
    }
    let cursor = player.cursor.wrap(duration);
    if !clip.is_looped() && cursor >= duration {
        // A one-shot clip that already reached its end contributes nothing;
        // the cursor stays at the end instead of restarting.
        return Ok(RootMotionDelta::ZERO);
    }
    let step = if step > duration {
        diagnostics.record_root_motion_clamp();
        duration
    } else {
        step
    };
    let end = cursor.raw().saturating_add(step.raw());
    if end < duration.raw() {
        let extracted = extract_into(
            clip,
            player.root,
            cursor,
            Tick::new(end),
            &mut player.scratch,
        )?;
        player.cursor = Tick::new(end);
        return Ok(extracted);
    }
    if !clip.is_looped() {
        let extracted = extract_into(clip, player.root, cursor, duration, &mut player.scratch)?;
        player.cursor = duration;
        return Ok(extracted);
    }
    // Looping: compose the tail of this cycle with the head of the next one,
    // which telescopes exactly to the authored displacement across the wrap.
    let over = end - duration.raw();
    let tail = extract_into(clip, player.root, cursor, duration, &mut player.scratch)?;
    let head = if over > 0 {
        extract_into(
            clip,
            player.root,
            Tick::ZERO,
            Tick::new(over),
            &mut player.scratch,
        )?
    } else {
        RootMotionDelta::ZERO
    };
    player.cursor = Tick::new(over);
    Ok(tail.compose(head))
}
