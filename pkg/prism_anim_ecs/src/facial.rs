//! Facial animation: [`FacialAssets`], [`FacialPlayer`] and [`FacialOutput`].
//!
//! The facial crate ([`prism_anim_facial`]) is a pure solver library: a rig, a
//! blendshape solver, a viseme track, a blink driver, a gaze solver and a jaw
//! solver, all deterministic from a tick and all unaware of entities. This
//! module makes them a component: one [`FacialPlayer`] per face, advanced inside
//! the *same* `AnimationSet` chain as the body.
//!
//! # Why the same chain
//!
//! The face is advanced in `Evaluate`, immediately after the body's
//! [`evaluate_players`](crate::evaluate_players), and both consume
//! [`AnimationTime`] and their own `speed`. Two consequences follow, and both
//! are tested:
//!
//! - a face and a body advanced in one frame see exactly the same tick, so a
//!   lip-sync track cannot be one frame behind the jaw it drives;
//! - a frozen clock (`delta == zero`) leaves the face at its previous tick, so
//!   the output is bit-identical and the layer writes nothing.
//!
//! # What is authored and what is procedural
//!
//! [`FacialPlayer::base`] is the authored morph weight set: one weight per rig
//! target, applied every frame. Everything else is procedural and scaled by
//! [`FacialPlayer::weight`]:
//!
//! - the optional [`VisemeTrack`] is sampled into [`FacialOutput::visemes`] and,
//!   through [`FacialPlayer::viseme_targets`], added as one additive blendshape
//!   layer on top of the base set;
//! - the optional [`BlinkDriver`] produces a lid weight;
//! - the optional [`FacialGaze`] aims both eyes;
//! - the optional [`JawSolver`] opens the jaw from the open-vowel visemes.
//!
//! A `weight` of zero therefore leaves exactly the base set and rest eyes, jaw
//! and lids — the face's equivalent of the body's rest pose.
//!
//! # Steady state
//!
//! The solver, the additive layer buffer, the base set and the target map are
//! allocated when the player is built (or rebuilt when the rig changes). A frame
//! copies the solver's weights into the existing [`FacialOutput`] buffer, so it
//! allocates nothing.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use prism_anim_core::{AnimError, AnimResult, Tick};
use prism_anim_facial::{
    AdditiveLayer, BlendInput, BlendshapeSolver, BlinkDriver, EyeAngles, FaceError, FaceRig,
    GazeSolver, HeadFrame, JawPose, JawSolver, MorphId, Viseme, VisemeTrack, VisemeWeights,
    VISEME_COUNT,
};
use prism_ecs::prelude::{Commands, Component, Entity, Local, Query, Res, ResMut, Resource, World};
use prism_math::Vec3;

use crate::diagnostics::AnimationDiagnostics;
use crate::handle::RigHandle;
use crate::time::{scaled_delta, AnimationTime};

/// Visemes that drop the jaw, and how much of the opening each contributes.
///
/// The values are the phoneme table's open-vowel family in decreasing openness;
/// everything else (stops, fricatives, nasals, silence) keeps the jaw shut.
const JAW_OPENING: [(Viseme, f32); 5] = [
    (Viseme::Aa, 1.0),
    (Viseme::Oh, 0.8),
    (Viseme::Uh, 0.6),
    (Viseme::Ae, 0.5),
    (Viseme::Eh, 0.3),
];

/// Facial rig storage with typed handles.
///
/// Registration mirrors [`AnimationAssets`](crate::AnimationAssets): names are
/// validated, duplicates are rejected, and a failed registration leaves the
/// store unchanged.
#[derive(Default)]
pub struct FacialAssets {
    rigs: Vec<Arc<FaceRig>>,
    names: Vec<Box<str>>,
}

impl FacialAssets {
    /// Creates an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `rig` under `name`.
    ///
    /// # Errors
    ///
    /// - `Malformed` when `name` is blank or already registered.
    pub fn add_rig(&mut self, name: impl Into<Box<str>>, rig: FaceRig) -> AnimResult<RigHandle> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(AnimError::malformed("facial rig name"));
        }
        if self.names.iter().any(|existing| existing == &name) {
            return Err(AnimError::malformed("duplicate facial rig name"));
        }
        let index =
            u32::try_from(self.rigs.len()).map_err(|_| AnimError::malformed("facial rig table"))?;
        let handle = RigHandle::new(index);
        self.rigs.push(Arc::new(rig));
        self.names.push(name);
        Ok(handle)
    }

    /// Resolves `handle` to its rig.
    #[must_use]
    pub fn rig(&self, handle: RigHandle) -> Option<&FaceRig> {
        self.rigs.get(handle.index()).map(Arc::as_ref)
    }

    /// Clones the handle's rig handle-count-independently, for `Local` caches.
    #[must_use]
    pub fn rig_shared(&self, handle: RigHandle) -> Option<Arc<FaceRig>> {
        self.rigs.get(handle.index()).cloned()
    }

    /// Name the rig was registered under.
    #[must_use]
    pub fn rig_name(&self, handle: RigHandle) -> Option<&str> {
        self.names.get(handle.index()).map(Box::as_ref)
    }

    /// Number of registered rigs.
    #[must_use]
    pub fn rig_count(&self) -> usize {
        self.rigs.len()
    }
}

impl Resource for FacialAssets {}

impl fmt::Debug for FacialAssets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FacialAssets")
            .field("rig_count", &self.rigs.len())
            .finish_non_exhaustive()
    }
}

/// Where a face looks, and in which head frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacialGaze {
    /// Point the eyes converge on, in the entity's local space.
    pub target: Vec3,
    /// Head basis the eyes rotate inside.
    pub head: HeadFrame,
}

impl FacialGaze {
    /// Builds a gaze target.
    #[must_use]
    pub const fn new(target: Vec3, head: HeadFrame) -> Self {
        Self { target, head }
    }
}

/// One face: a rig, its authored weights and its procedural drivers.
#[derive(Clone, Debug)]
pub struct FacialPlayer {
    /// Rig handle into [`FacialAssets`].
    pub rig: RigHandle,
    /// Authored morph weights, one per rig target.
    pub base: Vec<f32>,
    /// Optional lip-sync track, sampled at the player's own tick.
    pub viseme: Option<VisemeTrack>,
    /// One morph target per [`Viseme`], `None` when the viseme is unmapped.
    pub viseme_targets: Vec<Option<MorphId>>,
    /// Optional deterministic blink driver.
    pub blink: Option<BlinkDriver>,
    /// Optional gaze target.
    pub gaze: Option<FacialGaze>,
    /// Optional jaw solver. The solver is stateless, so its presence is what
    /// enables jaw output; the rig must also declare a jaw bone.
    pub jaw: Option<JawSolver>,
    /// Weight of every procedural channel, in `[0, 1]`.
    pub weight: f32,
    /// Per-face time scale.
    pub speed: prism_anim_core::Rational,
    /// Whether the face advances at all.
    pub active: bool,
    tick: Tick,
    advances: u64,
    solver: BlendshapeSolver,
    layer: Vec<f32>,
}

impl FacialPlayer {
    /// Builds a face for `rig`.
    ///
    /// The base set starts at zero (rest) and the target map starts empty, so a
    /// face with no authored data solves to the neutral rig.
    #[must_use]
    pub fn new(rig: RigHandle, rig_asset: &FaceRig) -> Self {
        let targets = rig_asset.target_count();
        Self {
            rig,
            base: vec![0.0; targets],
            viseme: None,
            viseme_targets: vec![None; VISEME_COUNT],
            blink: None,
            gaze: None,
            jaw: None,
            weight: 1.0,
            speed: prism_anim_core::Rational::ONE,
            active: true,
            tick: Tick::ZERO,
            advances: 0,
            solver: BlendshapeSolver::new(rig_asset),
            layer: vec![0.0; targets],
        }
    }

    /// Player-local face clock, in animation ticks.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Number of frames the face has been advanced, for determinism checks.
    #[must_use]
    pub const fn advances(&self) -> u64 {
        self.advances
    }

    /// The solver holding this frame's raw (unscaled) solution.
    #[must_use]
    pub fn solver(&self) -> &BlendshapeSolver {
        &self.solver
    }

    /// Whether `rig` and its target count still match this player.
    #[must_use]
    pub fn is_bound_to(&self, rig: RigHandle, rig_asset: &FaceRig) -> bool {
        self.rig == rig
            && self.solver.target_count() == rig_asset.target_count()
            && self.base.len() == rig_asset.target_count()
    }

    /// Rebinds the face to `rig`, discarding solver scratch and base weights.
    pub fn rebind(&mut self, rig: RigHandle, rig_asset: &FaceRig) {
        let targets = rig_asset.target_count();
        self.rig = rig;
        self.base = vec![0.0; targets];
        self.layer = vec![0.0; targets];
        self.solver = BlendshapeSolver::new(rig_asset);
        self.tick = Tick::ZERO;
        self.advances = 0;
    }

    /// Copies `weights` into the base set, zero-filling the remainder.
    ///
    /// A slice with more entries than the rig has targets is truncated.
    pub fn set_base(&mut self, weights: &[f32]) {
        let count = weights.len().min(self.base.len());
        self.base[..count].copy_from_slice(&weights[..count]);
        for slot in &mut self.base[count..] {
            *slot = 0.0;
        }
    }

    /// Maps `viseme` onto `target` (or clears the mapping with `None`).
    pub fn map_viseme(&mut self, viseme: Viseme, target: Option<MorphId>) {
        if let Some(slot) = self.viseme_targets.get_mut(viseme.index()) {
            *slot = target;
        }
    }

    /// Clamps `weight` into `[0, 1]`, mapping a non-finite value to one.
    pub fn sanitize_weight(&mut self) {
        self.weight = if self.weight.is_finite() {
            self.weight.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }
}

impl Component for FacialPlayer {}

/// The solved state of one face, published as a component on the face entity.
///
/// `weights` are the final morph weights after the base set and the scaled
/// viseme layer, one entry per rig target — ready to feed a morph target
/// buffer. `left_eye`/`right_eye` are in the head frame, `jaw` is the jaw joint
/// rotation, and `blink` is the lid closure in `[0, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct FacialOutput {
    /// Face clock the output was produced at.
    pub tick: Tick,
    /// Number of advances behind this output.
    pub advances: u64,
    /// Final morph weights, one per rig target.
    pub weights: Vec<f32>,
    /// Sampled lip-sync weights.
    pub visemes: VisemeWeights,
    /// Left eye rotation.
    pub left_eye: EyeAngles,
    /// Right eye rotation.
    pub right_eye: EyeAngles,
    /// Jaw rotation.
    pub jaw: JawPose,
    /// Lid closure in `[0, 1]`.
    pub blink: f32,
}

impl FacialOutput {
    /// Creates a rest output sized for `targets` morph targets.
    #[must_use]
    pub fn new(targets: usize) -> Self {
        Self {
            tick: Tick::ZERO,
            advances: 0,
            weights: vec![0.0; targets],
            visemes: VisemeWeights::zero(),
            left_eye: EyeAngles::ZERO,
            right_eye: EyeAngles::ZERO,
            jaw: JawPose::CLOSED,
            blink: 0.0,
        }
    }

    /// Weight of one morph target.
    #[must_use]
    pub fn weight(&self, target: MorphId) -> Option<f32> {
        self.weights.get(target.index()).copied()
    }

    /// Whether the face is at rest: no morph weight, no eye motion, closed jaw
    /// and open lids.
    #[must_use]
    pub fn is_rest(&self) -> bool {
        self.weights.iter().all(|weight| *weight == 0.0)
            && self.visemes.sum() == 0.0
            && self.left_eye == EyeAngles::ZERO
            && self.right_eye == EyeAngles::ZERO
            && self.jaw == JawPose::CLOSED
            && self.blink == 0.0
    }

    /// Overwrites the output in place, keeping the weight buffer's capacity.
    fn publish(
        &mut self,
        tick: Tick,
        advances: u64,
        weights: &[f32],
        visemes: VisemeWeights,
        eyes: (EyeAngles, EyeAngles),
        jaw: JawPose,
        blink: f32,
    ) {
        self.tick = tick;
        self.advances = advances;
        self.visemes = visemes;
        self.left_eye = eyes.0;
        self.right_eye = eyes.1;
        self.jaw = jaw;
        self.blink = blink;
        if self.weights.len() != weights.len() {
            self.weights.resize(weights.len(), 0.0);
        }
        self.weights.copy_from_slice(weights);
    }
}

impl Component for FacialOutput {}

/// Advances every face by one fixed-clock step (`Evaluate`, after the body).
///
/// The systems in `Evaluate` are ordered body first, then face, so both observe
/// the same [`AnimationTime`] delta and a share of a frame cannot shift either
/// one relative to the other.
///
/// A face advances once per frame even when its clock is frozen: `advances`
/// counts system executions, `tick` counts animation time. The output therefore
/// distinguishes "ran and produced the same pose" from "did not run".
pub fn advance_facial_players(
    mut players: Query<(Entity, &mut FacialPlayer, Option<&mut FacialOutput>)>,
    rigs: Res<FacialAssets>,
    time: Res<AnimationTime>,
    mut diagnostics: ResMut<AnimationDiagnostics>,
    mut fresh: Local<Vec<(Entity, FacialOutput)>>,
    mut commands: Commands,
) {
    fresh.clear();
    for (entity, mut player, output) in players.iter_mut() {
        if !player.active {
            diagnostics.facial_players_skipped =
                diagnostics.facial_players_skipped.saturating_add(1);
            continue;
        }
        let Some(rig) = rigs.rig(player.rig) else {
            diagnostics.record_missing_asset(1);
            continue;
        };
        if !player.is_bound_to(player.rig, rig) {
            let handle = player.rig;
            player.rebind(handle, rig);
            diagnostics.record_facial_rebuild();
        }
        player.sanitize_weight();
        let delta = scaled_delta(time.delta, player.speed);
        player.tick = player.tick.saturating_add(delta);
        player.advances = player.advances.saturating_add(1);
        let tick = player.tick;
        let visemes = player
            .viseme
            .as_ref()
            .map_or_else(VisemeWeights::zero, |track| track.sample(tick));
        if solve_face(rig, &mut player, &visemes).is_err() {
            diagnostics.record_missing_asset(1);
            continue;
        }
        let blink = player.weight
            * player
                .blink
                .as_ref()
                .map_or(0.0, |driver| driver.sample(tick));
        let eyes = solve_gaze(&player, rig);
        let jaw = solve_jaw(&player, rig, &visemes, tick);
        let advances = player.advances;
        let weights = player.solver.weights();
        match output {
            Some(mut output) => output.publish(tick, advances, weights, visemes, eyes, jaw, blink),
            None => {
                let mut output = FacialOutput::new(player.solver.target_count());
                output.publish(tick, advances, weights, visemes, eyes, jaw, blink);
                fresh.push((entity, output));
            }
        }
        diagnostics.facial_players_advanced = diagnostics.facial_players_advanced.saturating_add(1);
    }
    for (entity, output) in fresh.drain(..) {
        commands.entity(entity).insert(output);
    }
}

/// Materialises a [`FacialOutput`] for every [`FacialPlayer`] that lacks one.
///
/// The system inserts the output through `Commands` on the first frame it sees a
/// face; a host that wants the component on frame zero calls this after
/// spawning, exactly like [`ensure_evaluators`](crate::ensure_evaluators).
pub fn ensure_facial_outputs(world: &mut World) {
    let candidates: Vec<(Entity, usize)> = {
        let state = world.query::<(Entity, &FacialPlayer)>();
        state
            .iter(world)
            .map(|(entity, player)| (entity, player.solver.target_count()))
            .collect()
    };
    for (entity, targets) in candidates {
        if world.get::<FacialOutput>(entity).is_none() {
            world.insert(entity, FacialOutput::new(targets));
        }
    }
}

/// Solves the blendshape layer for this frame into the player's solver.
fn solve_face(
    rig: &FaceRig,
    player: &mut FacialPlayer,
    visemes: &VisemeWeights,
) -> Result<(), FaceError> {
    let layered = player.viseme.is_some() && player.weight > 0.0;
    if layered {
        player.layer.fill(0.0);
        for (index, target) in player.viseme_targets.iter().enumerate() {
            let (Some(target), Some(viseme)) = (*target, Viseme::from_index(index)) else {
                continue;
            };
            let amount = visemes.get(viseme) * player.weight;
            if amount <= 0.0 {
                continue;
            }
            if let Some(slot) = player.layer.get_mut(target.index()) {
                *slot += amount;
            }
        }
    }
    let FacialPlayer {
        base,
        layer,
        solver,
        ..
    } = player;
    if layered {
        let layer = [AdditiveLayer::global(layer.as_slice(), 1.0)];
        let input = BlendInput::new(base.as_slice()).with_layers(&layer);
        return solver.solve(rig, &input);
    }
    solver.solve(rig, &BlendInput::new(base.as_slice()))
}

/// Aims both eyes at the player's gaze target, scaled by `weight`.
fn solve_gaze(player: &FacialPlayer, rig: &FaceRig) -> (EyeAngles, EyeAngles) {
    let (Some(gaze), Some(eyes)) = (player.gaze, rig.eyes()) else {
        return (EyeAngles::ZERO, EyeAngles::ZERO);
    };
    let Ok(solution) = GazeSolver::solve(&eyes, &gaze.head, gaze.target) else {
        return (EyeAngles::ZERO, EyeAngles::ZERO);
    };
    let weight = player.weight;
    if weight >= 1.0 {
        return (solution.left, solution.right);
    }
    let scale = |angles: EyeAngles| EyeAngles::new(angles.yaw * weight, angles.pitch * weight);
    (scale(solution.left), scale(solution.right))
}

/// Opens the jaw from the viseme weights, scaled by `weight`.
fn solve_jaw(player: &FacialPlayer, rig: &FaceRig, visemes: &VisemeWeights, tick: Tick) -> JawPose {
    if player.jaw.is_none() {
        return JawPose::CLOSED;
    }
    let Some(bone) = rig.jaw() else {
        return JawPose::CLOSED;
    };
    let mut open = 0.0;
    for (viseme, coefficient) in JAW_OPENING {
        open += visemes.get(viseme) * coefficient;
    }
    JawSolver::solve(&bone, (open * player.weight).clamp(0.0, 1.0), None, tick)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> FaceRig {
        FaceRig::new(vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ])
        .expect("rig")
    }

    #[test]
    fn assets_reject_blank_and_duplicate_names() {
        let mut assets = FacialAssets::new();
        assert!(assets.add_rig("  ", rig()).is_err());
        let handle = assets.add_rig("face", rig()).expect("rig");
        assert!(assets.add_rig("face", rig()).is_err());
        assert_eq!(assets.rig_count(), 1);
        assert_eq!(assets.rig_name(handle), Some("face"));
        assert!(assets.rig(RigHandle::INVALID).is_none());
    }

    #[test]
    fn player_starts_at_rest_and_weight_is_sanitized() {
        let mut assets = FacialAssets::new();
        let handle = assets.add_rig("face", rig()).expect("rig");
        let mut player = FacialPlayer::new(handle, assets.rig(handle).expect("rig"));
        assert!(player.is_bound_to(handle, assets.rig(handle).expect("rig")));
        assert_eq!(player.base.len(), 0);
        player.weight = f32::NAN;
        player.sanitize_weight();
        assert_eq!(player.weight, 1.0);
        player.weight = 4.0;
        player.sanitize_weight();
        assert_eq!(player.weight, 1.0);
    }

    #[test]
    fn base_copy_zero_fills_and_truncates() {
        let mut assets = FacialAssets::new();
        let handle = assets.add_rig("face", rig()).expect("rig");
        let rig = assets.rig(handle).expect("rig");
        let mut player = FacialPlayer::new(handle, rig);
        player.base = vec![1.0, 1.0, 1.0];
        player.set_base(&[0.5]);
        assert_eq!(player.base, vec![0.5, 0.0, 0.0]);
        player.set_base(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(player.base, vec![1.0, 2.0, 3.0]);
    }
}
