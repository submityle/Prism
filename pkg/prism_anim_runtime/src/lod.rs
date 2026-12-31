//! Level of detail, joint subsets and update-rate optimisation (design §12.4).
//!
//! Three cooperating pieces:
//!
//! - [`JointLod`]: a monotone joint subset plus the "nearest retained ancestor"
//!   table that drives the joints the subset omits.
//! - [`LodPolicy`]: the ordered level ladder and the screen-fraction hysteresis
//!   that selects one level, with no state of its own.
//! - [`UroScheduler`]: the update-rate optimiser that decides whether an entity
//!   evaluates this tick, and if not, which retained pose-history samples the
//!   renderer should interpolate between.
//!
//! # Hysteresis
//!
//! A bare threshold ladder oscillates: an entity whose screen fraction hovers on
//! a boundary flips level every frame, and every flip costs a pose
//! interpolation window. §12.4 therefore requires the enter and exit thresholds
//! to differ by at least 15%. This module splits that band around each authored
//! boundary: entering level `i + 1` needs a fraction above
//! `boundary · (1 + h/2)`, and leaving it back to level `i` needs a fraction
//! below `boundary · (1 - h/2)`. The two thresholds therefore differ by exactly
//! `h` of the boundary — 15% with [`DESIGN_HYSTERESIS`] — and a fraction that
//! merely touches the boundary can never oscillate.
//!
//! # Update-rate optimisation
//!
//! [`UroScheduler`] runs the plan only on ticks that are a multiple of the
//! selected level's `update_divisor`. On the ticks in between it reports the two
//! retained [`PoseHistory`] samples that bracket the render time and the weight
//! to interpolate them with. The renderer therefore lags by exactly `divisor`
//! ticks: at tick `t` with `t_k` the last evaluated tick and `p = t - t_k`, the
//! weight is `p / divisor`, which is the pose the animation would have had at
//! `t - divisor` had it evaluated every tick. That lag is the price of the
//! optimiser and is documented rather than hidden, because a caller comparing
//! URO output against full-rate output must offset by it; see
//! [`UroBlend::render_tick`].
//!
//! Rotation is interpolated by the pose kernel ([`crate::blend::blend_two`],
//! which slerps), not by lerping the raw quaternion components, so a
//! 180°-apart pair cannot fold through zero.

use prism_anim_core::history::PoseHistory;
use prism_anim_core::time::TICKS_PER_SECOND;
use prism_anim_core::{AnimError, AnimResult, JointIndex, JointMask, Pose, Tick};

use crate::blend::blend_two;

/// Index of a level in a [`LodPolicy`] ladder.
pub type LodLevelIndex = u8;

/// Largest hysteresis band accepted, as a fraction of a boundary.
const MAX_HYSTERESIS: f32 = 0.5;

/// The design's minimum enter/exit separation (§12.4).
pub const DESIGN_HYSTERESIS: f32 = 0.15;

/// Shortest pose interpolation window a level may declare, in ticks.
///
/// §12.4 asks for a 2–4 frame window so a level switch blends instead of
/// popping. Ticks are microseconds ([`TICKS_PER_SECOND`]), so the floor is 1 ms:
/// shorter than that is a hard cut at any sane frame rate.
pub const MIN_INTERPOLATION_WINDOW_TICKS: u64 = TICKS_PER_SECOND as u64 / 1_000;

/// Longest pose interpolation window a level may declare, in ticks.
///
/// Half a second (30 frames at 60 Hz): a longer window would still be blending
/// when the next level switch arrives, and the two blend layers would stack.
pub const MAX_INTERPOLATION_WINDOW_TICKS: u64 = TICKS_PER_SECOND as u64 / 2;

/// The design's switch window: three frames at 60 Hz (§12.4).
pub const DESIGN_INTERPOLATION_WINDOW_TICKS: u64 = 50_000;

/// Largest `update_divisor` a level may declare.
///
/// §12.4 names 2 and 4; 8 is the cap because beyond that the interpolation lag
/// dominates the motion.
pub const MAX_UPDATE_DIVISOR: u32 = 8;

/// A monotone joint subset plus the ancestors that drive the omitted joints.
///
/// A level's subset must be a subset of every finer level's subset, so a joint
/// only ever appears as detail increases; the engine relies on that to keep the
/// skinning buffer stable across a switch (§12.4).
///
/// Joints omitted from the subset are driven by their nearest retained
/// ancestor, precomputed at construction into [`JointLod::ancestors`] so a
/// switch costs no hierarchy walk.
#[derive(Clone, Debug, PartialEq)]
pub struct JointLod {
    joints: JointMask,
    ancestors: Box<[(JointIndex, JointIndex)]>,
}

impl JointLod {
    /// The subset that keeps every joint.
    #[must_use]
    pub fn full(joint_count: usize) -> Self {
        Self {
            joints: JointMask::all(joint_count),
            ancestors: Box::new([]),
        }
    }

    /// Builds a subset from `joints`, deriving the ancestors of every joint in
    /// `finer` that `joints` omits.
    ///
    /// `parents` is the skeleton's parent table indexed by joint; a joint's
    /// nearest retained ancestor is found by walking it upwards. `finer` is the
    /// level this one refines — validation requires `joints` to be a subset of
    /// it, which is what makes the ladder monotone.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::Malformed`] when the two subsets cover a different
    /// number of joints, when `joints` is not a subset of `finer`, or when an
    /// omitted joint has no retained ancestor at all (which would leave it
    /// undriven; level 0 must retain the root).
    pub fn new(
        joints: JointMask,
        parents: &[Option<JointIndex>],
        finer: &Self,
    ) -> AnimResult<Self> {
        if joints.len() != finer.joints.len() {
            return Err(AnimError::malformed(
                "joint LOD subsets cover a different joint count",
            ));
        }
        if !Self::nested_in(&joints, finer) {
            return Err(AnimError::malformed(
                "joint LOD subset is not nested in the finer level",
            ));
        }

        let mut ancestors: Vec<(JointIndex, JointIndex)> = Vec::new();
        for joint in finer.joints.iter() {
            if joints.get(joint) {
                continue;
            }
            let ancestor = nearest_retained(&joints, parents, joint).ok_or(
                AnimError::malformed("joint LOD omits a joint that has no retained ancestor"),
            )?;
            ancestors.push((joint, ancestor));
        }

        Ok(Self {
            joints,
            ancestors: ancestors.into_boxed_slice(),
        })
    }

    /// Builds a subset without deriving ancestors.
    ///
    /// This is the authoring form for a level whose skeleton hierarchy is not
    /// available yet: it only enforces the nesting rule against `finer`. Call
    /// [`JointLod::new`] once the parent table exists to get the ancestor
    /// mapping as well.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::Malformed`] when the joint counts differ or `joints`
    /// is not a subset of `finer`.
    pub fn with_parents_unknown(joints: JointMask, finer: &Self) -> AnimResult<Self> {
        if joints.len() != finer.joints.len() {
            return Err(AnimError::malformed(
                "joint LOD subsets cover a different joint count",
            ));
        }
        if !Self::nested_in(&joints, finer) {
            return Err(AnimError::malformed(
                "joint LOD subset is not nested in the finer level",
            ));
        }
        Ok(Self {
            joints,
            ancestors: Box::new([]),
        })
    }

    /// The retained joints.
    #[must_use]
    pub fn joints(&self) -> &JointMask {
        &self.joints
    }

    /// Number of joints the subset covers, i.e. its mask length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Reports whether the subset covers no joints.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Number of retained joints.
    #[must_use]
    pub fn retained(&self) -> u32 {
        self.joints.count_ones()
    }

    /// Whether `joint` is retained by this level.
    #[must_use]
    pub fn contains(&self, joint: JointIndex) -> bool {
        self.joints.get(joint)
    }

    /// The omitted joint → retained ancestor table.
    ///
    /// Sorted by joint index, so it doubles as a deterministic switch list.
    #[must_use]
    pub fn ancestors(&self) -> &[(JointIndex, JointIndex)] {
        &self.ancestors
    }

    /// The ancestor that drives `joint`, or `None` when `joint` is retained (or
    /// had no ancestor when the subset was built).
    #[must_use]
    pub fn ancestor_of(&self, joint: JointIndex) -> Option<JointIndex> {
        self.ancestors
            .iter()
            .find(|(omitted, _)| *omitted == joint)
            .map(|(_, ancestor)| *ancestor)
    }

    /// Whether every joint of `self` is retained by `other` (same joint count
    /// assumed).
    #[must_use]
    pub fn is_subset_of(&self, other: &Self) -> bool {
        Self::nested_in(&self.joints, other)
    }

    /// Whether `joints` retains nothing outside `finer`'s subset.
    ///
    /// Masks of different lengths are compared bit-wise; callers check the joint
    /// counts before relying on the answer.
    fn nested_in(joints: &JointMask, finer: &Self) -> bool {
        let mut outside = finer.joints.clone();
        outside.invert_assign();
        outside.and_assign(joints);
        outside.is_none()
    }
}

/// Walks `parents` upwards from `joint` until a retained joint is found.
fn nearest_retained(
    joints: &JointMask,
    parents: &[Option<JointIndex>],
    joint: JointIndex,
) -> Option<JointIndex> {
    // The hierarchy guarantees `parent < child`, so the walk is strictly
    // decreasing and terminates without a visited set; the counter is a guard
    // against a corrupt table that violates the ordering.
    let mut current = *parents.get(usize::from(joint.get()))?;
    let mut guard = 0usize;
    while let Some(index) = current {
        if joints.get(index) {
            return Some(index);
        }
        guard = guard.saturating_add(1);
        if guard > parents.len() {
            return None;
        }
        current = *parents.get(usize::from(index.get()))?;
    }
    None
}

/// One rung of the detail ladder.
#[derive(Clone, Debug, PartialEq)]
pub struct LodLevel {
    max_screen_fraction: f32,
    joints: JointLod,
    update_divisor: u32,
    interpolation_window_ticks: u64,
}

impl LodLevel {
    /// Builds a level that applies up to `max_screen_fraction`.
    ///
    /// `update_divisor` is how many ticks pass between two evaluations of this
    /// level (`1` evaluates every tick), and `interpolation_window_ticks` is how
    /// long a switch into this level blends for.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::Malformed`] when the screen fraction is negative or
    /// NaN, when the divisor is zero or above [`MAX_UPDATE_DIVISOR`], or when the
    /// interpolation window is outside
    /// [`MIN_INTERPOLATION_WINDOW_TICKS`]..=[`MAX_INTERPOLATION_WINDOW_TICKS`].
    pub fn new(
        max_screen_fraction: f32,
        joints: JointLod,
        update_divisor: u32,
        interpolation_window_ticks: u64,
    ) -> AnimResult<Self> {
        if max_screen_fraction.is_nan() || max_screen_fraction < 0.0 {
            return Err(AnimError::malformed("LOD screen fraction is negative"));
        }
        if update_divisor == 0 || update_divisor > MAX_UPDATE_DIVISOR {
            return Err(AnimError::malformed("LOD update divisor is out of range"));
        }
        if !(MIN_INTERPOLATION_WINDOW_TICKS..=MAX_INTERPOLATION_WINDOW_TICKS)
            .contains(&interpolation_window_ticks)
        {
            return Err(AnimError::malformed(
                "LOD interpolation window is out of range",
            ));
        }
        Ok(Self {
            max_screen_fraction,
            joints,
            update_divisor,
            interpolation_window_ticks,
        })
    }

    /// The largest screen fraction this level still covers.
    ///
    /// The last level of a policy must be [`f32::INFINITY`].
    #[must_use]
    pub const fn max_screen_fraction(&self) -> f32 {
        self.max_screen_fraction
    }

    /// The joint subset this level evaluates.
    #[must_use]
    pub const fn joints(&self) -> &JointLod {
        &self.joints
    }

    /// Ticks between two evaluations of this level (`1` = every tick).
    #[must_use]
    pub const fn update_divisor(&self) -> u32 {
        self.update_divisor
    }

    /// How long a switch into this level interpolates, in ticks.
    #[must_use]
    pub const fn interpolation_window_ticks(&self) -> u64 {
        self.interpolation_window_ticks
    }
}

/// Screen fraction at which level `index + 1` starts to take over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodBoundary {
    index: LodLevelIndex,
    boundary: f32,
    enter: f32,
    exit: f32,
}

impl LodBoundary {
    /// The finer level this boundary separates from `index + 1`.
    #[must_use]
    pub const fn index(&self) -> LodLevelIndex {
        self.index
    }

    /// The authored boundary.
    #[must_use]
    pub const fn boundary(&self) -> f32 {
        self.boundary
    }

    /// Fraction above which the coarser level takes over.
    #[must_use]
    pub const fn enter(&self) -> f32 {
        self.enter
    }

    /// Fraction below which the finer level takes over again.
    #[must_use]
    pub const fn exit(&self) -> f32 {
        self.exit
    }
}

/// The ordered detail ladder and its hysteresis.
///
/// The policy is stateless: it borrows the authored levels and answers
/// [`LodPolicy::select`] from a screen fraction plus the previous index. Holding
/// the previous index is the caller's job (see [`LodState`]), which keeps the
/// policy usable from more than one entity at a time without cloning.
#[derive(Clone, Debug, PartialEq)]
pub struct LodPolicy<'a> {
    levels: &'a [LodLevel],
    hysteresis: f32,
}

impl<'a> LodPolicy<'a> {
    /// Validates a ladder.
    ///
    /// `hysteresis` is the enter/exit separation as a fraction of each boundary;
    /// [`DESIGN_HYSTERESIS`] is the design value. The levels must be ordered from
    /// the most detailed to the least, their `max_screen_fraction` values must
    /// strictly increase, the last one must be unbounded, and each level's joint
    /// subset must be nested in the previous level's.
    ///
    /// # Errors
    ///
    /// Returns [`AnimError::Malformed`] when the ladder is empty, when the
    /// hysteresis is negative or at least 0.5, when the thresholds do not
    /// strictly increase, when the last level is bounded, or when the joint
    /// subsets are not nested.
    pub fn new(levels: &'a [LodLevel], hysteresis: f32) -> AnimResult<Self> {
        if levels.is_empty() {
            return Err(AnimError::malformed("LOD policy has no levels"));
        }
        if !(0.0..MAX_HYSTERESIS).contains(&hysteresis) {
            return Err(AnimError::malformed("LOD hysteresis is out of range"));
        }
        for (index, level) in levels.iter().enumerate() {
            if let Some(next) = levels.get(index + 1) {
                let ordered = level.max_screen_fraction.is_finite()
                    && level.max_screen_fraction < next.max_screen_fraction;
                if !ordered {
                    return Err(AnimError::malformed(
                        "LOD level thresholds are not strictly increasing",
                    ));
                }
            } else if !level.max_screen_fraction.is_infinite() {
                return Err(AnimError::malformed("the last LOD level must be unbounded"));
            }
            if let Some(finer) = index.checked_sub(1).and_then(|i| levels.get(i))
                && !level.joints.is_subset_of(&finer.joints)
            {
                return Err(AnimError::malformed("LOD joint subsets are not monotone"));
            }
        }
        Ok(Self { levels, hysteresis })
    }

    /// The authored ladder.
    #[must_use]
    pub fn levels(&self) -> &'a [LodLevel] {
        self.levels
    }

    /// The enter/exit separation as a fraction of each boundary.
    #[must_use]
    pub const fn hysteresis(&self) -> f32 {
        self.hysteresis
    }

    /// Number of levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Reports whether the ladder has no levels (never true for a valid policy).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Index of the least detailed level.
    #[must_use]
    pub fn coarsest(&self) -> LodLevelIndex {
        u8::try_from(self.levels.len().saturating_sub(1)).unwrap_or(u8::MAX)
    }

    /// The level at `index`.
    #[must_use]
    pub fn level(&self, index: LodLevelIndex) -> Option<&'a LodLevel> {
        self.levels.get(usize::from(index))
    }

    /// The hysteresis band around each boundary.
    #[must_use]
    pub fn boundary(&self, index: LodLevelIndex) -> Option<LodBoundary> {
        let level = self.levels.get(usize::from(index))?;
        let boundary = level.max_screen_fraction;
        let half = self.hysteresis * 0.5;
        Some(LodBoundary {
            index,
            boundary,
            enter: boundary * (1.0 + half),
            exit: boundary * (1.0 - half),
        })
    }

    /// Selects the level for `screen_fraction`, given the previous selection.
    ///
    /// The selection only moves coarser when the fraction rises past a
    /// boundary's enter threshold and only moves finer when it falls below the
    /// boundary's exit threshold, so a fraction sitting on a boundary is stable.
    /// A large jump (a teleport across the map, or a cut to a wide shot) settles
    /// in one call: every boundary it crosses is tested in turn.
    ///
    /// Returns `previous` unchanged for a NaN fraction, which is the only input
    /// with no meaningful level.
    #[must_use]
    pub fn select(&self, screen_fraction: f32, previous: LodLevelIndex) -> LodLevelIndex {
        let last = self.coarsest();
        let mut current = previous.min(last);
        if screen_fraction.is_nan() {
            return current;
        }
        let fraction = screen_fraction.max(0.0);
        let half = self.hysteresis * 0.5;

        while current < last {
            let Some(boundary) = self.level(current).map(|level| level.max_screen_fraction) else {
                break;
            };
            if fraction > boundary * (1.0 + half) {
                current = current.saturating_add(1);
            } else {
                break;
            }
        }
        while current > 0 {
            let Some(boundary) = self
                .level(current.saturating_sub(1))
                .map(|level| level.max_screen_fraction)
            else {
                break;
            };
            if fraction < boundary * (1.0 - half) {
                current = current.saturating_sub(1);
            } else {
                break;
            }
        }
        current
    }
}

/// A level switch reported by [`LodState::update`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodTransition {
    from: LodLevelIndex,
    to: LodLevelIndex,
    weight: f32,
}

impl LodTransition {
    /// The level that was active before the update.
    #[must_use]
    pub const fn from(self) -> LodLevelIndex {
        self.from
    }

    /// The level that is active after the update.
    #[must_use]
    pub const fn to(self) -> LodLevelIndex {
        self.to
    }

    /// Whether the level changed on this update.
    #[must_use]
    pub const fn changed(self) -> bool {
        self.from != self.to
    }

    /// Progress of the switch in `[0, 1]`: `0` shows the old level, `1` the new.
    ///
    /// The caller blends its cached pose towards the new level's pose with this
    /// weight over the level's interpolation window; it is `1` when settled.
    #[must_use]
    pub const fn weight(self) -> f32 {
        self.weight
    }

    /// Whether the switch is still blending.
    #[must_use]
    pub fn is_blending(self) -> bool {
        self.weight < 1.0
    }
}

/// The per-character LOD selection and its interpolation window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodState {
    index: LodLevelIndex,
    entered: Tick,
}

impl LodState {
    /// Starts at `index` with the switch already settled.
    #[must_use]
    pub const fn new(index: LodLevelIndex) -> Self {
        Self {
            index,
            entered: Tick::new(i64::MIN),
        }
    }

    /// Starts at `index`, with the interpolation window opening at `tick`.
    #[must_use]
    pub const fn entering(index: LodLevelIndex, tick: Tick) -> Self {
        Self {
            index,
            entered: tick,
        }
    }

    /// The current level.
    #[must_use]
    pub const fn index(self) -> LodLevelIndex {
        self.index
    }

    /// The tick the current level was entered at.
    #[must_use]
    pub const fn entered(self) -> Tick {
        self.entered
    }

    /// The level this state selects.
    #[must_use]
    pub fn level<'p>(self, policy: &'p LodPolicy<'_>) -> Option<&'p LodLevel> {
        policy.level(self.index)
    }

    /// Re-selects the level for `screen_fraction` at `tick`.
    ///
    /// A changed level restarts the interpolation window at `tick`; an unchanged
    /// one leaves it running, so a caller can poll this every frame.
    pub fn update(
        &mut self,
        policy: &LodPolicy<'_>,
        screen_fraction: f32,
        tick: Tick,
    ) -> LodTransition {
        let from = self.index;
        let to = policy.select(screen_fraction, self.index);
        if to != from {
            self.index = to;
            self.entered = tick;
        }
        LodTransition {
            from,
            to: self.index,
            weight: self.transition_weight(policy, tick),
        }
    }

    /// Progress of the switch into the current level, in `[0, 1]`.
    ///
    /// Linear in ticks over the level's interpolation window, so it is exact,
    /// allocation free and monotone; a settled state reports `1`.
    #[must_use]
    pub fn transition_weight(self, policy: &LodPolicy<'_>, tick: Tick) -> f32 {
        let Some(level) = policy.level(self.index) else {
            return 1.0;
        };
        let window = level.interpolation_window_ticks();
        if window == 0 {
            return 1.0;
        }
        let elapsed = tick.raw().saturating_sub(self.entered.raw());
        if elapsed <= 0 {
            return 0.0;
        }
        let window = i64::try_from(window).unwrap_or(i64::MAX);
        let weight = (elapsed as f64) / (window as f64);
        if weight >= 1.0 {
            1.0
        } else {
            weight as f32
        }
    }

    /// Whether the level switch is still interpolating.
    ///
    /// Inertialization must stay disabled while this is true (§12.4): the two
    /// would fight over the same joints.
    #[must_use]
    pub fn is_transitioning(self, policy: &LodPolicy<'_>, tick: Tick) -> bool {
        self.transition_weight(policy, tick) < 1.0
    }
}

impl LodLevel {
    /// Distance between two evaluations of this level, given the engine's frame
    /// duration.
    ///
    /// The URO grid is expressed in ticks, but a level's rate reduction is a
    /// multiple of *frames*, not of ticks: `1/2` means "evaluate every other
    /// frame". Multiplying here keeps that conversion in one place, and a
    /// zero-length frame (a paused engine) yields a zero stride, which
    /// [`UroScheduler`] reads as "evaluate every tick".
    #[must_use]
    pub fn uro_stride(&self, frame_duration: Tick) -> Tick {
        let frame = frame_duration.raw().max(0);
        Tick::new(frame.saturating_mul(i64::from(self.update_divisor)))
    }
}

/// The retained samples a reduced-rate frame interpolates between.
///
/// `weight` is the blend of the newer sample; `older_tick` and `newer_tick` are
/// the ticks the two retained poses were evaluated at. At tick `t` with `t_k` the
/// last evaluation tick and `p = t - t_k`, the pair is `(t_k - stride, t_k)` and
/// the weight is `p / stride`, so the interpolated pose is the animation at
/// `t - stride` — see [`UroBlend::render_tick`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UroBlend {
    weight: f32,
    older_tick: Tick,
    newer_tick: Tick,
}

impl UroBlend {
    /// Builds a blend between two retained samples.
    ///
    /// `weight` is clamped into `[0, 1]`.
    #[must_use]
    pub fn new(weight: f32, older_tick: Tick, newer_tick: Tick) -> Self {
        let weight = if weight.is_nan() {
            0.0
        } else {
            weight.clamp(0.0, 1.0)
        };
        Self {
            weight,
            older_tick,
            newer_tick,
        }
    }

    /// Weight of the newer sample, in `[0, 1]`.
    #[must_use]
    pub const fn weight(self) -> f32 {
        self.weight
    }

    /// Tick of the older retained sample (pose history age `1`).
    #[must_use]
    pub const fn older_tick(self) -> Tick {
        self.older_tick
    }

    /// Tick of the newer retained sample (pose history age `0`).
    #[must_use]
    pub const fn newer_tick(self) -> Tick {
        self.newer_tick
    }

    /// Distance between the two retained samples, i.e. the evaluation stride.
    #[must_use]
    pub fn span(self) -> Tick {
        Tick::new(self.newer_tick.raw().saturating_sub(self.older_tick.raw()))
    }

    /// The animation time the interpolated pose represents.
    ///
    /// This is the tick a full-rate evaluator would have to be sampled at to
    /// produce the same pose, so it is what a URO-vs-full-rate comparison must
    /// offset by: it is exactly `span` behind the tick that asked for it.
    #[must_use]
    pub fn render_tick(self) -> Tick {
        let span = self.span().raw();
        let offset = (f64::from(self.weight) * (span as f64)).round();
        let offset = i64::try_from(offset as i128).unwrap_or(span);
        Tick::new(self.older_tick.raw().saturating_add(offset))
    }

    /// Interpolates the two retained samples into `out`.
    ///
    /// Rotation is slerped by [`crate::blend::blend_two`] rather than lerped
    /// component wise, so a pair of nearly opposite rotations cannot fold
    /// through zero.
    ///
    /// Returns `false` when `history` holds fewer than two samples or when its
    /// newest ticks do not match this blend, in which case `out` receives the
    /// single available pose (or is reset) and the frame is a held pose.
    pub fn blend_into(self, history: &PoseHistory, out: &mut Pose) -> bool {
        let joint_count = out.len();
        let Some((newer, newer_tick)) = history.get(0) else {
            out.reset();
            return false;
        };
        let Some((older, older_tick)) = history.get(1) else {
            out.copy_from(newer);
            return false;
        };
        if newer_tick != self.newer_tick || older_tick != self.older_tick {
            out.copy_from(newer);
            return false;
        }
        blend_two(out, older, newer, self.weight, joint_count);
        true
    }
}

/// What the URO scheduler decided for one tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UroDecision {
    evaluate: bool,
    blend: Option<UroBlend>,
}

impl UroDecision {
    /// Whether the plan must run on this tick.
    #[must_use]
    pub const fn evaluate(self) -> bool {
        self.evaluate
    }

    /// The retained samples to render from when the plan does not run.
    #[must_use]
    pub const fn blend(self) -> Option<UroBlend> {
        self.blend
    }
}

/// Decides which ticks a level evaluates on, and how the ticks in between are
/// rendered.
///
/// The schedule is a fixed grid anchored at [`UroScheduler::anchor`], so two
/// entities with the same anchor evaluate on the same ticks regardless of when
/// they were created — that is what keeps a URO crowd in lockstep instead of
/// drifting into a strided pattern, and it is also what makes a reduced-rate
/// evaluation deterministic for replay (§19.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UroScheduler {
    anchor: Tick,
}

impl UroScheduler {
    /// A schedule whose grid starts at `anchor`.
    #[must_use]
    pub const fn new(anchor: Tick) -> Self {
        Self { anchor }
    }

    /// A schedule whose grid starts at tick zero.
    #[must_use]
    pub const fn from_zero() -> Self {
        Self { anchor: Tick::ZERO }
    }

    /// The grid origin.
    #[must_use]
    pub const fn anchor(self) -> Tick {
        self.anchor
    }

    /// Whether this tick is an evaluation tick for `stride`.
    ///
    /// A stride of zero or less means every tick evaluates.
    #[must_use]
    pub fn due(self, tick: Tick, stride: Tick) -> bool {
        self.phase(tick, stride).is_none_or(|phase| phase == 0)
    }

    /// The next tick at or after `tick` that evaluates.
    #[must_use]
    pub fn next_evaluation(self, tick: Tick, stride: Tick) -> Tick {
        match self.phase(tick, stride) {
            Some(0) | None => tick,
            Some(phase) => Tick::new(
                tick.raw()
                    .saturating_add(stride.raw().saturating_sub(phase)),
            ),
        }
    }

    /// Decides what this tick does.
    ///
    /// `stride` is the selected level's [`LodLevel::uro_stride`]. A stride of
    /// zero or less, a tick before [`UroScheduler::anchor`], or a non-positive
    /// anchor distance all evaluate, so a schedule created mid-animation starts
    /// clean instead of extrapolating into a grid that has not started.
    #[must_use]
    pub fn decide(self, tick: Tick, stride: Tick) -> UroDecision {
        let step = stride.raw();
        match self.phase(tick, stride) {
            Some(0) | None => UroDecision {
                evaluate: true,
                blend: None,
            },
            Some(phase) => {
                let newer = Tick::new(tick.raw().saturating_sub(phase));
                let older = Tick::new(newer.raw().saturating_sub(step));
                UroDecision {
                    evaluate: false,
                    blend: Some(UroBlend::new(phase as f32 / step as f32, older, newer)),
                }
            }
        }
    }

    /// Offset of `tick` from the previous evaluation, or `None` when this tick
    /// must evaluate for a reason other than the grid.
    fn phase(self, tick: Tick, stride: Tick) -> Option<i64> {
        let step = stride.raw();
        if step <= 0 {
            return None;
        }
        let elapsed = tick.raw().saturating_sub(self.anchor.raw());
        if elapsed < 0 {
            return None;
        }
        Some(elapsed % step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::history::PoseHistory;
    use prism_anim_core::JointTransform;
    use prism_math::Vec3;

    /// A four-joint chain: 0 is the root, 2 is a leaf under 1, 3 hangs off 0.
    fn parents() -> [Option<JointIndex>; 4] {
        [
            None,
            Some(JointIndex::new(0)),
            Some(JointIndex::new(1)),
            Some(JointIndex::new(0)),
        ]
    }

    fn mask(indices: &[u16]) -> JointMask {
        let joints: Vec<JointIndex> = indices.iter().copied().map(JointIndex::new).collect();
        JointMask::from_indices(4, &joints)
    }

    fn level(bound: f32, joints: JointLod, divisor: u32, window: u64) -> LodLevel {
        LodLevel::new(bound, joints, divisor, window).expect("level")
    }

    #[test]
    fn joint_lod_retains_nearest_ancestor() {
        let full = JointLod::full(4);
        let parents = parents();
        let mid = JointLod::new(mask(&[0, 1, 3]), &parents, &full).expect("subset");

        assert_eq!(mid.retained(), 3);
        assert!(mid.contains(JointIndex::new(1)));
        assert!(!mid.contains(JointIndex::new(2)));
        assert_eq!(
            mid.ancestor_of(JointIndex::new(2)),
            Some(JointIndex::new(1))
        );
        assert_eq!(mid.ancestors().len(), 1);
        assert!(mid.is_subset_of(&full));
        assert!(!full.is_subset_of(&mid));
    }

    #[test]
    fn joint_lod_rejects_non_nested_sets() {
        let full = JointLod::full(4);
        let parents = parents();
        let leaves = JointLod::new(mask(&[0, 2]), &parents, &full).expect("subset");
        assert!(JointLod::new(mask(&[0, 1]), &parents, &leaves).is_err());
    }

    #[test]
    fn joint_lod_rejects_an_undriveable_joint() {
        let full = JointLod::full(4);
        let parents = parents();
        // Omitting the root leaves every other joint without a retained
        // ancestor, so the subset is rejected instead of silently dropping
        // motion.
        assert!(JointLod::new(mask(&[1]), &parents, &full).is_err());
    }

    #[test]
    fn lod_policy_rejects_bad_ladders() {
        let full = JointLod::full(4);
        let coarser = JointLod::with_parents_unknown(mask(&[0, 1]), &full).expect("subset");
        let fine = level(0.2, full.clone(), 1, 50_000);
        let coarse = level(f32::INFINITY, coarser, 4, 50_000);

        assert!(LodPolicy::new(&[], DESIGN_HYSTERESIS).is_err());
        assert!(LodPolicy::new(&[coarse.clone(), fine.clone()], DESIGN_HYSTERESIS).is_err());
        assert!(LodPolicy::new(core::slice::from_ref(&fine), DESIGN_HYSTERESIS).is_err());
        assert!(LodPolicy::new(&[fine.clone(), coarse.clone()], 0.6).is_err());
        assert!(LodPolicy::new(&[fine, coarse], DESIGN_HYSTERESIS).is_ok());
        assert!(LodLevel::new(0.1, JointLod::full(4), 0, 50_000).is_err());
        assert!(LodLevel::new(0.1, JointLod::full(4), 1, 1).is_err());
        assert!(LodLevel::new(0.1, JointLod::full(4), 1, u64::from(u32::MAX)).is_err());
        assert!(LodLevel::new(-0.1, JointLod::full(4), 1, 50_000).is_err());
    }

    #[test]
    fn hysteresis_prevents_oscillation_on_the_boundary() {
        let full = JointLod::full(4);
        let coarse_joints = JointLod::with_parents_unknown(mask(&[0, 1]), &full).expect("subset");
        let levels = [
            level(0.1, full, 1, 50_000),
            level(f32::INFINITY, coarse_joints, 2, 50_000),
        ];
        let policy = LodPolicy::new(&levels, DESIGN_HYSTERESIS).expect("policy");

        let boundary = policy.boundary(0).expect("boundary");
        let band = boundary.boundary() * DESIGN_HYSTERESIS;
        assert!((boundary.enter() - boundary.exit() - band).abs() < 1e-6);

        // Approaching from below: level 0 holds until the enter threshold.
        assert_eq!(policy.select(0.1, 0), 0);
        assert_eq!(policy.select(boundary.enter() - 1e-3, 0), 0);
        assert_eq!(policy.select(boundary.enter() + 1e-3, 0), 1);

        // Approaching from above: level 1 holds until the exit threshold, so a
        // fraction that sits exactly on the boundary cannot flip every frame.
        assert_eq!(policy.select(0.1, 1), 1);
        assert_eq!(policy.select(boundary.exit() + 1e-3, 1), 1);
        assert_eq!(policy.select(boundary.exit() - 1e-3, 1), 0);

        // A jump settles in one call, and a NaN keeps the previous level.
        assert_eq!(policy.select(10.0, 0), 1);
        assert_eq!(policy.select(f32::NAN, 1), 1);
        assert_eq!(policy.select(f32::INFINITY, 0), 1);
    }

    #[test]
    fn level_switch_interpolates_over_the_window() {
        let full = JointLod::full(4);
        let coarse_joints = JointLod::with_parents_unknown(mask(&[0, 1]), &full).expect("subset");
        let levels = [
            level(0.1, full, 1, 50_000),
            level(f32::INFINITY, coarse_joints, 2, 50_000),
        ];
        let policy = LodPolicy::new(&levels, DESIGN_HYSTERESIS).expect("policy");
        let mut state = LodState::new(0);

        // No switch, no blend: the state starts settled.
        let settled = state.update(&policy, 0.05, Tick::ZERO);
        assert!(!settled.changed());
        assert_eq!(settled.weight(), 1.0);

        // A switch into level 1 restarts the window: the pose starts at the old
        // level and interpolates linearly to the new one.
        let entry = state.update(&policy, 0.9, Tick::new(1_000));
        assert!(entry.changed());
        assert_eq!(entry.from(), 0);
        assert_eq!(entry.to(), 1);
        assert_eq!(entry.weight(), 0.0);
        assert!(entry.is_blending());
        assert!(state.is_transitioning(&policy, Tick::new(1_000)));

        let half = state.transition_weight(&policy, Tick::new(1_000 + 25_000));
        assert!((half - 0.5).abs() < 1e-6);
        let done = state.transition_weight(&policy, Tick::new(1_000 + 50_000));
        assert_eq!(done, 1.0);
        assert!(!state.is_transitioning(&policy, Tick::new(1_000 + 50_000)));
    }

    #[test]
    fn uro_evaluates_one_tick_in_n() {
        let frame = Tick::new(16_667);
        let levels = [
            level(0.1, JointLod::full(4), 1, 50_000),
            level(f32::INFINITY, JointLod::full(4), 2, 50_000),
        ];
        let stride = levels[1].uro_stride(frame);
        assert_eq!(stride, Tick::new(33_334));

        let scheduler = UroScheduler::from_zero();
        let frame_ticks = frame.raw();
        let mut evaluated = 0_u32;
        for index in 0..8_i64 {
            if scheduler
                .decide(Tick::new(index * frame_ticks), stride)
                .evaluate()
            {
                evaluated += 1;
            }
        }
        assert_eq!(evaluated, 4);

        assert!(scheduler.due(Tick::ZERO, stride));
        assert!(!scheduler.due(Tick::new(frame_ticks), stride));
        assert_eq!(
            scheduler.next_evaluation(Tick::new(frame_ticks), stride),
            Tick::new(2 * frame_ticks)
        );
    }

    #[test]
    fn uro_interpolates_between_retained_samples() {
        let frame = Tick::new(16_667);
        let stride = Tick::new(2 * frame.raw());
        let scheduler = UroScheduler::from_zero();

        // A linear signal: joint translation x equals the tick in seconds.
        let mut history = PoseHistory::new(2);
        for step in 0..3_i64 {
            let tick = Tick::new(step * stride.raw());
            let mut pose = Pose::new(2);
            let mut joint = JointTransform::IDENTITY;
            joint.translation = Vec3::new(tick.to_seconds_f32(), 0.0, 0.0);
            let _ = pose.set(JointIndex::new(0), joint);
            let _ = pose.set(JointIndex::new(1), JointTransform::IDENTITY);
            history.push(tick, &pose);
        }

        // Two and a half strides in: phase 0.5 of the second stride, so the
        // renderer interpolates halfway between stride 1 and stride 2.
        let tick = Tick::new(2 * stride.raw() + stride.raw() / 2);
        let decision = scheduler.decide(tick, stride);
        assert!(!decision.evaluate());
        let blend = decision.blend().expect("blend");
        assert!((blend.weight() - 0.5).abs() < 1e-4);
        assert_eq!(blend.newer_tick(), Tick::new(2 * stride.raw()));
        assert_eq!(blend.older_tick(), stride);
        assert_eq!(blend.span(), stride);
        // The interpolated pose is the animation at (tick - stride), which is
        // the documented lag of the optimiser.
        assert_eq!(blend.render_tick(), Tick::new(tick.raw() - stride.raw()));

        let mut out = Pose::new(2);
        assert!(blend.blend_into(&history, &mut out));
        let rendered = out.get(JointIndex::new(0)).expect("joint").translation.x;
        let expected = blend.render_tick().to_seconds_f32();
        assert!((rendered - expected).abs() < 1e-6);
    }

    #[test]
    fn uro_holds_the_last_pose_when_history_is_short() {
        let mut history = PoseHistory::new(2);
        let mut pose = Pose::new(2);
        let _ = pose.set(JointIndex::new(0), JointTransform::IDENTITY);
        let _ = pose.set(JointIndex::new(1), JointTransform::IDENTITY);
        history.push(Tick::ZERO, &pose);

        let blend = UroBlend::new(0.5, Tick::new(0), Tick::new(10));
        let mut out = Pose::new(2);
        assert!(!blend.blend_into(&history, &mut out));
        assert_eq!(out.get(JointIndex::new(0)), Some(JointTransform::IDENTITY));

        let empty = PoseHistory::new(2);
        assert!(!blend.blend_into(&empty, &mut out));
    }
}
