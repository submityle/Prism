//! Pose-space corrective shapes.
//!
//! Two flavours live here, both operating on the *weight vector* rather than
//! on vertices, so a corrective costs one scalar add per solve and never
//! touches the per-vertex loop:
//!
//! - [`CorrectiveTable`] — authored rules. A rule fires when one or two driver
//!   channels sit above their thresholds, and adds `gain · w(activation)` to a
//!   corrective target, where `w` is a smoothstep over a configurable band.
//!   Rules are evaluated in ascending id order and each rule fires at most
//!   once per solve (a fired bitset owned by the solver enforces this), so a
//!   rule that feeds another rule is deterministic instead of order-of-insert.
//! - [`RbfCorrective`] — data-driven. Given artist probes (a weight vector plus
//!   the mesh the artist sculpted at those weights) the fit projects each probe
//!   delta onto the corrective shapes and stores one coefficient per probe and
//!   corrective. At solve time a normalised Gaussian kernel over weight space
//!   blends those coefficients: `c_j(w) = Σ_p κ_p(w)·a_pj / Σ_p κ_p(w)` with
//!   `κ_p(w) = exp(-(ε·‖w − w_p‖)²)`.
//!
//! Both are bounded and allocation free at solve time: the kernel scratch is a
//! fixed `[f32; MAX_RBF_PROBES]` array on the stack.

use alloc::vec;
use alloc::vec::Vec;

use prism_math::{ops, Vec3};

use crate::error::FaceError;
use crate::rig::{FaceRig, MorphId, MAX_CORRECTIVES};
use crate::util::smoothstep_edge;

/// Upper bound on author probes accepted by [`RbfCorrective::fit`].
pub const MAX_RBF_PROBES: usize = 64;

/// Upper bound on corrective shapes a single [`RbfCorrective`] drives.
pub const MAX_RBF_TARGETS: usize = 32;

/// Default width of a rule's activation band, in weight units.
pub const DEFAULT_ACTIVATION_BAND: f32 = 0.1;

/// One authored corrective rule.
///
/// ```text
/// if weight(driver_a) >= threshold_a
///    && weight(driver_b) >= threshold_b           (driver_b optional)
/// then weight(target) += gain · smoothstep(activation)
/// ```
///
/// The activation is the product of the per-driver smoothsteps; each ramp
/// spans `threshold ..= threshold + band`, so a rule fades in over the band
/// instead of snapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorrectiveRule {
    id: u32,
    driver_a: MorphId,
    threshold_a: f32,
    driver_b: Option<MorphId>,
    threshold_b: f32,
    target: MorphId,
    gain: f32,
    band: f32,
}

impl CorrectiveRule {
    /// Builds a single-driver rule. `gain` may be negative (a subtractive
    /// corrective) and is applied after the activation.
    pub fn new(id: u32, driver_a: MorphId, threshold_a: f32, target: MorphId, gain: f32) -> Self {
        Self {
            id,
            driver_a,
            threshold_a,
            driver_b: None,
            threshold_b: 0.0,
            target,
            gain,
            band: DEFAULT_ACTIVATION_BAND,
        }
    }

    /// Adds the optional second driver and its threshold.
    pub fn with_second_driver(mut self, driver: MorphId, threshold: f32) -> Self {
        self.driver_b = Some(driver);
        self.threshold_b = threshold;
        self
    }

    /// Overrides the activation band width (must be positive; validated by
    /// [`CorrectiveTable::new`]).
    pub fn with_band(mut self, band: f32) -> Self {
        self.band = band;
        self
    }

    /// Stable rule id; rules are evaluated in ascending id order.
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Corrective target the rule adds weight to.
    pub const fn target(&self) -> MorphId {
        self.target
    }

    /// Signed weight added when the rule is fully active.
    pub const fn gain(&self) -> f32 {
        self.gain
    }

    /// Activation in `[0, 1]` for the given weight vector.
    ///
    /// A driver whose id is outside `weights` contributes a weight of `0`,
    /// which deactivates the rule instead of panicking (design §11.4: a
    /// missing channel is a zero, plus a diagnostic at the call site).
    pub fn activation(&self, weights: &[f32]) -> f32 {
        let a = smoothstep_edge(
            self.threshold_a,
            self.threshold_a + self.band,
            weight_at(weights, self.driver_a),
        );
        if a <= 0.0 {
            return 0.0;
        }
        match self.driver_b {
            Some(driver) => {
                a * smoothstep_edge(
                    self.threshold_b,
                    self.threshold_b + self.band,
                    weight_at(weights, driver),
                )
            }
            None => a,
        }
    }
}

fn weight_at(weights: &[f32], id: MorphId) -> f32 {
    weights.get(id.index()).copied().unwrap_or(0.0)
}

/// A validated, id-sorted table of [`CorrectiveRule`]s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CorrectiveTable {
    rules: Vec<CorrectiveRule>,
}

impl CorrectiveTable {
    /// Validates and sorts the rule list.
    ///
    /// Rejects a table larger than [`MAX_CORRECTIVES`], duplicate ids,
    /// non-finite thresholds/gains and a non-positive band.
    pub fn new(mut rules: Vec<CorrectiveRule>) -> Result<Self, FaceError> {
        if rules.len() > MAX_CORRECTIVES {
            return Err(FaceError::CorrectiveLimit {
                limit: MAX_CORRECTIVES,
                actual: rules.len(),
            });
        }
        for rule in &rules {
            let finite = rule.threshold_a.is_finite()
                && rule.threshold_b.is_finite()
                && rule.gain.is_finite()
                && rule.band.is_finite()
                && rule.band > 0.0;
            if !finite {
                return Err(FaceError::InvalidRuleParameter { rule: rule.id });
            }
        }
        rules.sort_by_key(|rule| rule.id);
        for pair in rules.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(FaceError::DuplicateRule { rule: pair[0].id });
            }
        }
        Ok(Self { rules })
    }

    /// Rules in evaluation order (ascending id).
    pub fn rules(&self) -> &[CorrectiveRule] {
        &self.rules
    }

    /// Number of rules.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` when the table has no rules.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Number of `u64` words [`CorrectiveTable::apply`] needs in its fired
    /// bitset.
    pub fn fired_words(&self) -> usize {
        self.rules.len().div_ceil(64)
    }

    /// Checks every driver and target against the rig.
    pub fn validate(&self, rig: &FaceRig) -> Result<(), FaceError> {
        let count = rig.target_count();
        for rule in &self.rules {
            let ok = rule.driver_a.index() < count
                && rule.target.index() < count
                && rule.driver_b.is_none_or(|driver| driver.index() < count);
            if !ok {
                return Err(FaceError::InvalidRuleReference { rule: rule.id });
            }
        }
        Ok(())
    }

    /// Applies every rule that has not fired yet, in id order.
    ///
    /// `fired` is the per-solve bitset; it must hold at least
    /// [`fired_words`](Self::fired_words) words (a shorter slice simply means
    /// the trailing rules cannot be marked and are skipped). Rules see the
    /// weight updates of lower-id rules in the same call, which is what makes
    /// a chained corrective cascade deterministic.
    ///
    /// Returns the number of rules that fired.
    pub fn apply(&self, weights: &mut [f32], fired: &mut [u64]) -> usize {
        let mut count = 0;
        for (index, rule) in self.rules.iter().enumerate() {
            let (word, bit) = (index / 64, 1u64 << (index % 64));
            let Some(slot) = fired.get_mut(word) else {
                continue;
            };
            if *slot & bit != 0 {
                continue;
            }
            let target = rule.target.index();
            if target >= weights.len() {
                continue;
            }
            let activation = rule.activation(weights);
            if activation <= 0.0 {
                continue;
            }
            let updated = weights[target] + rule.gain * activation;
            weights[target] = if updated.is_nan() {
                0.0
            } else {
                updated.clamp(0.0, 1.0)
            };
            *slot |= bit;
            count += 1;
        }
        count
    }
}

/// One artist sample for [`RbfCorrective::fit`]: the weights that were dialled
/// in and the mesh the artist authored at those weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RbfProbe<'a> {
    weights: &'a [f32],
    positions: &'a [Vec3],
}

impl<'a> RbfProbe<'a> {
    /// Builds a probe from a weight vector and an authored mesh.
    pub fn new(weights: &'a [f32], positions: &'a [Vec3]) -> Self {
        Self { weights, positions }
    }

    /// The probe's driving weights (one per rig target).
    pub const fn weights(&self) -> &'a [f32] {
        self.weights
    }

    /// The probe's authored mesh.
    pub const fn positions(&self) -> &'a [Vec3] {
        self.positions
    }
}

/// A fitted data-driven corrective.
///
/// Built once offline by [`RbfCorrective::fit`]; [`RbfCorrective::apply`] runs
/// in `O(probes · (targets + correctives))` with a stack scratch buffer and no
/// allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct RbfCorrective {
    dim: usize,
    epsilon: f32,
    probe_count: usize,
    /// `probe_count × dim` probe weights, row-major.
    probe_weights: Vec<f32>,
    /// `probe_count × targets.len()` projected coefficients, row-major.
    coefficients: Vec<f32>,
    targets: Vec<MorphId>,
}

impl RbfCorrective {
    /// Fits probe coefficients from artist samples.
    ///
    /// For every probe `p` the authored delta is projected onto each
    /// corrective shape `d_j` (`a_pj = <Δ_p, d_j> / <d_j, d_j>`), which is the
    /// least-squares coefficient of that shape at that probe. At solve time the
    /// Gaussian kernel blends those coefficients across probes.
    ///
    /// `epsilon` is the kernel width in weight-space units: larger values make
    /// the influence of a probe fall off faster. Fitting is deterministic —
    /// projections are evaluated in probe order and target order with no
    /// iteration to a tolerance.
    pub fn fit(
        rig: &FaceRig,
        targets: &[MorphId],
        probes: &[RbfProbe<'_>],
        epsilon: f32,
    ) -> Result<Self, FaceError> {
        if targets.len() > MAX_RBF_TARGETS {
            return Err(FaceError::CorrectiveLimit {
                limit: MAX_RBF_TARGETS,
                actual: targets.len(),
            });
        }
        if probes.len() > MAX_RBF_PROBES {
            return Err(FaceError::ProbeLimit {
                limit: MAX_RBF_PROBES,
                actual: probes.len(),
            });
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(FaceError::InvalidEpsilon);
        }
        let dim = rig.target_count();
        let vertex_count = rig.vertex_count();

        // Validate the corrective shapes and keep their deltas around.
        let mut shapes: Vec<Vec<Vec3>> = Vec::with_capacity(targets.len());
        for target in targets {
            let view = rig
                .delta_view(*target)
                .ok_or(FaceError::EmptyTargetDelta { target: *target })?;
            let mut energy = 0.0f32;
            let mut shape = vec![Vec3::ZERO; vertex_count];
            for (vertex, slot) in shape.iter_mut().enumerate() {
                let delta = view.vertex(vertex).unwrap_or(Vec3::ZERO);
                energy += delta.length_squared();
                *slot = delta;
            }
            if !energy.is_finite() || energy <= 0.0 {
                return Err(FaceError::EmptyTargetDelta { target: *target });
            }
            shapes.push(shape);
        }

        for (probe_index, probe) in probes.iter().enumerate() {
            if probe.weights.len() != dim {
                return Err(FaceError::ProbeLayout {
                    expected: dim,
                    actual: probe.weights.len(),
                });
            }
            if probe.positions.len() != vertex_count {
                return Err(FaceError::VertexCountMismatch {
                    expected: vertex_count,
                    actual: probe.positions.len(),
                });
            }
            for (target, weight) in probe.weights.iter().enumerate() {
                if !weight.is_finite() {
                    return Err(FaceError::NonFiniteProbeWeight {
                        probe: probe_index,
                        target,
                    });
                }
            }
            for (vertex, position) in probe.positions.iter().enumerate() {
                if !position.is_finite() {
                    return Err(FaceError::NonFiniteProbe {
                        probe: probe_index,
                        vertex,
                    });
                }
            }
        }

        let mut probe_weights = Vec::with_capacity(probes.len() * dim);
        let mut coefficients = Vec::with_capacity(probes.len() * targets.len());
        for probe in probes {
            probe_weights.extend_from_slice(probe.weights);
            let neutral = rig.neutral_positions();
            for shape in &shapes {
                let mut dot = 0.0f32;
                let mut norm = 0.0f32;
                for vertex in 0..vertex_count {
                    let delta = probe.positions[vertex] - neutral[vertex];
                    dot += delta.dot(shape[vertex]);
                    norm += shape[vertex].length_squared();
                }
                let raw = if norm > 0.0 { dot / norm } else { 0.0 };
                coefficients.push(if raw.is_finite() { raw } else { 0.0 });
            }
        }

        Ok(Self {
            dim,
            epsilon,
            probe_count: probes.len(),
            probe_weights,
            coefficients,
            targets: targets.to_vec(),
        })
    }

    /// Corrective shapes this fit drives, in fit order.
    pub fn targets(&self) -> &[MorphId] {
        &self.targets
    }

    /// Number of probes the fit retained.
    pub const fn probe_count(&self) -> usize {
        self.probe_count
    }

    /// Kernel width the fit was created with.
    pub const fn epsilon(&self) -> f32 {
        self.epsilon
    }

    /// Number of corrective increments [`RbfCorrective::apply`] writes.
    pub fn len(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` when the fit has no correctives to drive.
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// Computes the per-corrective increments for `weights`.
    ///
    /// Writes `out.len()` values (at most [`MAX_RBF_TARGETS`]) and returns
    /// `false` when the input is unusable (wrong dimension, non-finite weight),
    /// in which case `out` is left untouched. Normalised Gaussian kernel
    /// regression; a degenerate kernel sum falls back to zero.
    pub fn coefficients_at(&self, weights: &[f32], out: &mut [f32]) -> bool {
        if self.probe_count == 0 || self.targets.is_empty() {
            return false;
        }
        if weights.len() != self.dim || out.len() < self.targets.len() {
            return false;
        }
        if weights.iter().any(|weight| !weight.is_finite()) {
            return false;
        }
        let mut kernel = [0.0f32; MAX_RBF_PROBES];
        let mut sum = 0.0f32;
        for (probe, slot) in kernel.iter_mut().enumerate().take(self.probe_count) {
            let base = probe * self.dim;
            let mut distance_squared = 0.0f32;
            for (dim, weight) in weights.iter().enumerate().take(self.dim) {
                let diff = weight - self.probe_weights[base + dim];
                distance_squared += diff * diff;
            }
            let scaled = self.epsilon * ops::sqrt(distance_squared);
            let value = ops::exp(-(scaled * scaled));
            *slot = value;
            sum += value;
        }
        if !sum.is_finite() || sum <= 1.0e-12 {
            return true;
        }
        let inverse = 1.0 / sum;
        for (shape, slot) in out.iter_mut().take(self.targets.len()).enumerate() {
            let mut acc = 0.0f32;
            for (probe, value) in kernel.iter().enumerate().take(self.probe_count) {
                acc += value * self.coefficients[probe * self.targets.len() + shape];
            }
            *slot = acc * inverse;
        }
        true
    }

    /// Adds the fitted corrective weights into `weights` (clamped to `[0, 1]`).
    ///
    /// A no-op when the fit is empty or `weights` has the wrong length.
    pub fn apply(&self, weights: &mut [f32]) {
        if self.targets.is_empty() {
            return;
        }
        let mut out = [0.0f32; MAX_RBF_TARGETS];
        if !self.coefficients_at(weights, &mut out) {
            return;
        }
        for (index, target) in self.targets.iter().enumerate() {
            let slot = target.index();
            if slot >= weights.len() {
                continue;
            }
            let updated = weights[slot] + out[index];
            weights[slot] = if updated.is_nan() {
                0.0
            } else {
                updated.clamp(0.0, 1.0)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig_with_targets(count: usize, vertices: usize) -> (FaceRig, Vec<MorphId>) {
        let neutral = vec![Vec3::ZERO; vertices];
        let mut rig = FaceRig::new(neutral).unwrap();
        let mut ids = Vec::new();
        for index in 0..count {
            let delta = Vec3::new(index as f32 + 1.0, 0.0, 0.0);
            ids.push(rig.add_target(&alloc::format!("t{index}"), &vec![delta; vertices]).unwrap());
        }
        (rig, ids)
    }

    #[test]
    fn activation_ramps_over_the_band() {
        let (_, ids) = rig_with_targets(2, 1);
        let rule = CorrectiveRule::new(1, ids[0], 0.5, ids[1], 0.4);
        let mut weights = vec![0.0, 0.0];
        assert_eq!(rule.activation(&weights), 0.0);
        weights[0] = 0.5;
        assert_eq!(rule.activation(&weights), 0.0);
        weights[0] = 0.55;
        let mid = rule.activation(&weights);
        assert!(mid > 0.0 && mid < 1.0);
        weights[0] = 0.6;
        assert!((rule.activation(&weights) - 1.0).abs() < 1.0e-6);
        weights[0] = 1.0;
        assert!((rule.activation(&weights) - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn missing_driver_does_not_panic() {
        let rule = CorrectiveRule::new(1, MorphId::new(9), 0.0, MorphId::new(8), 1.0);
        assert_eq!(rule.activation(&[1.0]), 0.0);
    }

    #[test]
    fn rules_fire_once_and_in_id_order() {
        let (_, ids) = rig_with_targets(3, 1);
        // Rule 1 drives t1 from t0; rule 2 drives t2 from t1. Sorted by id the
        // cascade resolves inside one apply pass.
        let cascade = CorrectiveTable::new(vec![
            CorrectiveRule::new(1, ids[0], 0.5, ids[1], 1.0).with_band(0.01),
            CorrectiveRule::new(2, ids[1], 0.5, ids[2], 1.0).with_band(0.01),
        ])
        .unwrap();
        let mut fired = vec![0u64; cascade.fired_words()];
        let mut weights = vec![1.0, 0.0, 0.0];
        assert_eq!(cascade.apply(&mut weights, &mut fired), 2);
        assert!((weights[1] - 1.0).abs() < 1.0e-6);
        assert!((weights[2] - 1.0).abs() < 1.0e-6);

        // Second call in the same solve: nothing fires again.
        let before = weights.clone();
        assert_eq!(cascade.apply(&mut weights, &mut fired), 0);
        assert_eq!(weights, before);

        // A fresh bitset fires again.
        fired.fill(0);
        assert_eq!(cascade.apply(&mut weights, &mut fired), 2);
    }

    #[test]
    fn reversed_ids_do_not_cascade_in_one_pass() {
        let (_, ids) = rig_with_targets(3, 1);
        let cascade = CorrectiveTable::new(vec![
            CorrectiveRule::new(9, ids[0], 0.5, ids[1], 1.0).with_band(0.01),
            CorrectiveRule::new(2, ids[1], 0.5, ids[2], 1.0).with_band(0.01),
        ])
        .unwrap();
        let mut fired = vec![0u64; cascade.fired_words()];
        let mut weights = vec![1.0, 0.0, 0.0];
        // Rule 2 runs first and sees t1 == 0, so only rule 9 fires.
        assert_eq!(cascade.apply(&mut weights, &mut fired), 1);
        assert!((weights[1] - 1.0).abs() < 1.0e-6);
        assert_eq!(weights[2], 0.0);
    }

    #[test]
    fn table_validation() {
        let (rig, ids) = rig_with_targets(2, 1);
        let good = CorrectiveRule::new(1, ids[0], 0.5, ids[1], 1.0);
        assert!(CorrectiveTable::new(vec![good]).unwrap().validate(&rig).is_ok());
        let mut rules = vec![good; 1];
        rules.push(good);
        assert_eq!(
            CorrectiveTable::new(rules).unwrap_err(),
            FaceError::DuplicateRule { rule: 1 }
        );
        let bad_ref = CorrectiveRule::new(2, MorphId::new(7), 0.5, ids[1], 1.0);
        let table = CorrectiveTable::new(vec![bad_ref]).unwrap();
        assert_eq!(
            table.validate(&rig).unwrap_err(),
            FaceError::InvalidRuleReference { rule: 2 }
        );
        let too_many: Vec<CorrectiveRule> = (0..=MAX_CORRECTIVES as u32)
            .map(|id| CorrectiveRule::new(id, ids[0], 0.5, ids[1], 1.0))
            .collect();
        assert!(matches!(
            CorrectiveTable::new(too_many).unwrap_err(),
            FaceError::CorrectiveLimit { .. }
        ));
    }

    #[test]
    fn rbf_fit_recovers_authored_coefficient() {
        let (rig, ids) = rig_with_targets(2, 3);
        let neutral = rig.neutral_positions();
        let target_delta = rig.delta_view(ids[0]).unwrap();
        let authored: Vec<Vec3> = (0..3)
            .map(|vertex| neutral[vertex] + target_delta.vertex(vertex).unwrap() * 0.8)
            .collect();
        let weights = [1.0f32, 0.0];
        let probe = RbfProbe::new(&weights, &authored);
        let fitted = RbfCorrective::fit(&rig, &[ids[0]], &[probe], 4.0).unwrap();
        assert_eq!(fitted.probe_count(), 1);
        let mut out = [0.0f32; MAX_RBF_TARGETS];
        let live = [1.0f32, 0.0];
        assert!(fitted.coefficients_at(&live, &mut out));
        assert!((out[0] - 0.8).abs() < 1.0e-4, "coefficient was {}", out[0]);
        let mut applied = [0.0f32, 0.0];
        fitted.apply(&mut applied);
        assert!((applied[0] - 0.8).abs() < 1.0e-4, "applied was {}", applied[0]);
        assert_eq!(applied[1], 0.0);
    }

    #[test]
    fn rbf_fit_is_deterministic_and_validates() {
        let (rig, ids) = rig_with_targets(2, 2);
        let neutral = rig.neutral_positions();
        let zero = [0.0f32, 0.0];
        let one = [1.0f32, 0.0];
        let a: Vec<Vec3> = neutral.to_vec();
        let b: Vec<Vec3> = (0..2)
            .map(|vertex| neutral[vertex] + Vec3::new(1.0, 0.0, 0.0))
            .collect();
        let probes = [RbfProbe::new(&zero, &a), RbfProbe::new(&one, &b)];
        let first = RbfCorrective::fit(&rig, &[ids[0]], &probes, 2.0).unwrap();
        let second = RbfCorrective::fit(&rig, &[ids[0]], &probes, 2.0).unwrap();
        assert_eq!(first, second);

        let wrong: [f32; 3] = [0.0; 3];
        let bad_layout = RbfProbe::new(&wrong, &a);
        assert!(matches!(
            RbfCorrective::fit(&rig, &[ids[0]], &[bad_layout], 2.0).unwrap_err(),
            FaceError::ProbeLayout {
                expected: 2,
                actual: 3
            }
        ));
        assert_eq!(
            RbfCorrective::fit(&rig, &[ids[0]], &probes, 0.0).unwrap_err(),
            FaceError::InvalidEpsilon
        );
        let mut nan_mesh = a.clone();
        nan_mesh[1] = Vec3::new(f32::NAN, 0.0, 0.0);
        let bad_probe = RbfProbe::new(&zero, &nan_mesh);
        assert_eq!(
            RbfCorrective::fit(&rig, &[ids[0]], &[bad_probe], 2.0).unwrap_err(),
            FaceError::NonFiniteProbe {
                probe: 0,
                vertex: 1
            }
        );
        assert_eq!(
            RbfCorrective::fit(&rig, &[], &probes, 2.0).unwrap().len(),
            0
        );
    }
}
