//! The layered blendshape solver.
//!
//! Weights are evaluated in four ordered stages (design §11.1):
//!
//! 1. **base** — the caller's neutral weight set,
//! 2. **additive layers** — each layer adds `l · g` for the targets its
//!    [`TargetMask`] enables, where `g` is the layer's global weight. Later
//!    layers therefore attenuate or reinforce earlier ones rather than
//!    replacing them,
//! 3. **override** — replaces the weight of every target its mask enables,
//! 4. **correctives** — [`CorrectiveTable`] rules and an optional fitted
//!    [`RbfCorrective`], applied once each.
//!
//! The combined set is clamped to `[0, 1]`, then either normalised to `Σ = 1`
//! (`normalize = true`, within `1e-5`) or rescaled down so `Σ ≤ 1`.
//!
//! The per-vertex pass skips every target whose final weight is exactly
//! `0.0`, so a zero weight is a bit-exact no-op and a fully zero weight set
//! reproduces the neutral mesh byte for byte. The solver owns all of its
//! scratch buffers: after [`BlendshapeSolver::new`] a steady-state solve
//! performs no allocation.

use alloc::vec;
use alloc::vec::Vec;

use prism_math::Vec3;

use crate::corrective::{CorrectiveTable, RbfCorrective};
use crate::error::FaceError;
use crate::mask::TargetMask;
use crate::rig::{FaceRig, MorphId};

/// One additive layer: weights for a subset of targets plus a layer gain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdditiveLayer<'a> {
    weights: &'a [f32],
    mask: Option<&'a TargetMask>,
    global_weight: f32,
}

impl<'a> AdditiveLayer<'a> {
    /// Builds a layer. `mask = None` means "every target".
    pub const fn new(weights: &'a [f32], mask: Option<&'a TargetMask>, global_weight: f32) -> Self {
        Self {
            weights,
            mask,
            global_weight,
        }
    }

    /// Builds an unmasked layer.
    pub const fn global(weights: &'a [f32], global_weight: f32) -> Self {
        Self::new(weights, None, global_weight)
    }

    /// Per-target weights this layer contributes.
    pub const fn weights(&self) -> &'a [f32] {
        self.weights
    }

    /// Targets the layer is allowed to touch.
    pub const fn mask(&self) -> Option<&'a TargetMask> {
        self.mask
    }

    /// Layer gain in `[0, 1]`; out-of-range values are clamped by the solve.
    pub const fn global_weight(&self) -> f32 {
        self.global_weight
    }
}

/// An override set: weights that replace whatever the earlier stages produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverrideSet<'a> {
    weights: &'a [f32],
    mask: Option<&'a TargetMask>,
}

impl<'a> OverrideSet<'a> {
    /// Builds an override set. `mask = None` means "every target".
    pub const fn new(weights: &'a [f32], mask: Option<&'a TargetMask>) -> Self {
        Self { weights, mask }
    }

    /// Replacement weights.
    pub const fn weights(&self) -> &'a [f32] {
        self.weights
    }

    /// Targets the override is allowed to touch.
    pub const fn mask(&self) -> Option<&'a TargetMask> {
        self.mask
    }
}

/// Everything one solve reads.
///
/// The input borrows all weight slices, so building it per frame allocates
/// nothing; the owned data belongs to the caller's animation graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendInput<'a> {
    base: &'a [f32],
    layers: &'a [AdditiveLayer<'a>],
    overrides: Option<OverrideSet<'a>>,
    normalize: bool,
}

impl<'a> BlendInput<'a> {
    /// Builds an input from a base weight set (one weight per target).
    pub const fn new(base: &'a [f32]) -> Self {
        Self {
            base,
            layers: &[],
            overrides: None,
            normalize: false,
        }
    }

    /// Attaches the additive layers, evaluated in slice order.
    pub const fn with_layers(mut self, layers: &'a [AdditiveLayer<'a>]) -> Self {
        self.layers = layers;
        self
    }

    /// Attaches an override set.
    pub const fn with_overrides(mut self, overrides: OverrideSet<'a>) -> Self {
        self.overrides = Some(overrides);
        self
    }

    /// Enables `Σ = 1` normalisation.
    pub const fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// Base weights.
    pub const fn base(&self) -> &'a [f32] {
        self.base
    }

    /// Additive layers in evaluation order.
    pub const fn layers(&self) -> &'a [AdditiveLayer<'a>] {
        self.layers
    }

    /// Override set, if any.
    pub const fn overrides(&self) -> Option<OverrideSet<'a>> {
        self.overrides
    }

    /// Whether the result is normalised to `Σ = 1`.
    pub const fn normalize(&self) -> bool {
        self.normalize
    }
}

/// The blended result of one solve, borrowed from the solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendedMesh<'a> {
    positions: &'a [Vec3],
    deltas: &'a [Vec3],
}

impl<'a> BlendedMesh<'a> {
    /// Blended vertex positions (`neutral + delta`).
    pub const fn positions(&self) -> &'a [Vec3] {
        self.positions
    }

    /// Per-vertex accumulated delta.
    pub const fn deltas(&self) -> &'a [Vec3] {
        self.deltas
    }

    /// Number of vertices.
    pub const fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Blended position of `vertex`.
    pub fn position(&self, vertex: usize) -> Option<Vec3> {
        self.positions.get(vertex).copied()
    }

    /// Accumulated delta of `vertex`.
    pub fn delta(&self, vertex: usize) -> Option<Vec3> {
        self.deltas.get(vertex).copied()
    }
}

/// Layered blendshape evaluator with all scratch storage preallocated.
#[derive(Clone, Debug)]
pub struct BlendshapeSolver {
    weights: Vec<f32>,
    deltas: Vec<Vec3>,
    positions: Vec<Vec3>,
    /// Per-solve bitset for [`CorrectiveTable`]: one bit per fired rule.
    fired: Vec<u64>,
    target_count: usize,
    vertex_count: usize,
    fired_rules: usize,
}

impl BlendshapeSolver {
    /// Sizes the scratch buffers for `rig`.
    ///
    /// Must be recalled (with [`BlendshapeSolver::rebuild`]) when the rig's
    /// topology changes; [`BlendshapeSolver::solve`] rejects a mismatched rig
    /// instead of allocating mid-frame.
    pub fn new(rig: &FaceRig) -> Self {
        Self {
            weights: vec![0.0; rig.target_count()],
            deltas: vec![Vec3::ZERO; rig.vertex_count()],
            positions: rig.neutral_positions().to_vec(),
            fired: vec![0u64; crate::rig::MAX_CORRECTIVES.div_ceil(64)],
            target_count: rig.target_count(),
            vertex_count: rig.vertex_count(),
            fired_rules: 0,
        }
    }

    /// Resizes the scratch buffers after the rig changed.
    pub fn rebuild(&mut self, rig: &FaceRig) {
        self.target_count = rig.target_count();
        self.vertex_count = rig.vertex_count();
        self.weights.clear();
        self.weights.resize(self.target_count, 0.0);
        self.deltas.clear();
        self.deltas.resize(self.vertex_count, Vec3::ZERO);
        self.positions.clear();
        self.positions.extend_from_slice(rig.neutral_positions());
        self.fired.fill(0);
        self.fired_rules = 0;
    }

    /// Number of targets the solver was sized for.
    pub const fn target_count(&self) -> usize {
        self.target_count
    }

    /// Number of vertices the solver was sized for.
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Effective weights from the last solve (one per target, `Σ ≤ 1`).
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Per-vertex deltas from the last solve.
    pub fn deltas(&self) -> &[Vec3] {
        &self.deltas
    }

    /// Blended positions from the last solve.
    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    /// Blended mesh from the last solve.
    pub fn mesh(&self) -> BlendedMesh<'_> {
        BlendedMesh {
            positions: &self.positions,
            deltas: &self.deltas,
        }
    }

    /// How many corrective rules fired during the last solve.
    pub const fn fired_rules(&self) -> usize {
        self.fired_rules
    }

    /// Solves the weight set and the mesh for `input`.
    ///
    /// Equivalent to [`BlendshapeSolver::solve_with_correctives`] with no
    /// correctives.
    pub fn solve(&mut self, rig: &FaceRig, input: &BlendInput<'_>) -> Result<(), FaceError> {
        self.solve_with_correctives(rig, input, None, None)
    }

    /// Solves with pose-space correctives.
    ///
    /// Rules run first, in id order, then the fitted RBF corrective; both
    /// operate on the clamped weight vector and run at most once per call.
    /// The per-vertex accumulation happens afterwards, so a corrective that
    /// adds weight to a target still costs a single accumulation of that
    /// target.
    pub fn solve_with_correctives(
        &mut self,
        rig: &FaceRig,
        input: &BlendInput<'_>,
        table: Option<&CorrectiveTable>,
        rbf: Option<&RbfCorrective>,
    ) -> Result<(), FaceError> {
        if rig.target_count() != self.target_count {
            return Err(FaceError::TargetCountMismatch {
                expected: self.target_count,
                actual: rig.target_count(),
            });
        }
        if rig.vertex_count() != self.vertex_count {
            return Err(FaceError::VertexCountMismatch {
                expected: self.vertex_count,
                actual: rig.vertex_count(),
            });
        }

        self.combine_weights(input)?;
        self.apply_correctives(table, rbf);
        self.accumulate(rig);
        Ok(())
    }

    /// Stages 1-3: base, additive layers, override, clamp and normalisation.
    fn combine_weights(&mut self, input: &BlendInput<'_>) -> Result<(), FaceError> {
        let expected = self.target_count;
        if input.base.len() != expected {
            return Err(FaceError::TargetCountMismatch {
                expected,
                actual: input.base.len(),
            });
        }
        self.weights.copy_from_slice(input.base);
        for (index, layer) in input.layers.iter().enumerate() {
            if layer.weights.len() != expected {
                return Err(FaceError::TargetCountMismatch {
                    expected,
                    actual: layer.weights.len(),
                });
            }
            if let Some(mask) = layer.mask
                && mask.len() != expected
            {
                return Err(FaceError::TargetCountMismatch {
                    expected,
                    actual: mask.len(),
                });
            }
            if !layer.global_weight.is_finite() {
                return Err(FaceError::NonFiniteWeight { layer: index + 1 });
            }
            let gain = layer.global_weight.clamp(0.0, 1.0);
            for (target, weight) in self.weights.iter_mut().enumerate() {
                let value = layer.weights[target];
                if !value.is_finite() {
                    return Err(FaceError::NonFiniteWeight { layer: index + 1 });
                }
                if layer.mask.is_some_and(|mask| !mask.get_index(target)) {
                    continue;
                }
                *weight = (*weight + value * gain).clamp(0.0, 1.0);
            }
        }
        for weight in &mut self.weights {
            if !weight.is_finite() {
                return Err(FaceError::NonFiniteWeight { layer: 0 });
            }
            *weight = weight.clamp(0.0, 1.0);
        }

        if let Some(set) = input.overrides {
            if set.weights.len() != expected {
                return Err(FaceError::TargetCountMismatch {
                    expected,
                    actual: set.weights.len(),
                });
            }
            if let Some(mask) = set.mask
                && mask.len() != expected
            {
                return Err(FaceError::TargetCountMismatch {
                    expected,
                    actual: mask.len(),
                });
            }
            let layer = input.layers.len() + 1;
            for (target, weight) in self.weights.iter_mut().enumerate() {
                if set.mask.is_some_and(|mask| !mask.get_index(target)) {
                    continue;
                }
                let value = set.weights[target];
                if !value.is_finite() {
                    return Err(FaceError::NonFiniteWeight { layer });
                }
                *weight = value.clamp(0.0, 1.0);
            }
        }

        let sum: f32 = self.weights.iter().sum();
        if input.normalize {
            if sum > 0.0 && (sum - 1.0).abs() > 1.0e-5 {
                let inverse = 1.0 / sum;
                for weight in &mut self.weights {
                    *weight *= inverse;
                }
            }
        } else if sum > 1.0 {
            let inverse = 1.0 / sum;
            for weight in &mut self.weights {
                *weight *= inverse;
            }
        }
        Ok(())
    }

    /// Stage 4: pose-space correctives, each at most once per solve.
    fn apply_correctives(&mut self, table: Option<&CorrectiveTable>, rbf: Option<&RbfCorrective>) {
        self.fired.fill(0);
        self.fired_rules = 0;
        if let Some(table) = table {
            self.fired_rules = table.apply(&mut self.weights, &mut self.fired);
        }
        if let Some(rbf) = rbf {
            rbf.apply(&mut self.weights);
        }
    }

    /// Per-vertex accumulation. Zero-weight targets are skipped entirely.
    fn accumulate(&mut self, rig: &FaceRig) {
        self.deltas.fill(Vec3::ZERO);
        let mut active = false;
        for (index, weight) in self.weights.iter().copied().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let Some(view) = rig.delta_view(MorphId::new(index as u16)) else {
                continue;
            };
            active = true;
            for (vertex, delta) in self.deltas.iter_mut().enumerate() {
                let (Some(x), Some(y), Some(z)) = (
                    view.xs.get(vertex),
                    view.ys.get(vertex),
                    view.zs.get(vertex),
                ) else {
                    break;
                };
                *delta += Vec3::new(x * weight, y * weight, z * weight);
            }
        }
        let neutral = rig.neutral_positions();
        if !active {
            // Bit-exact neutral mesh: no accumulation, no rounding.
            self.positions.copy_from_slice(neutral);
            return;
        }
        for (vertex, position) in self.positions.iter_mut().enumerate() {
            *position = neutral[vertex] + self.deltas[vertex];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> (FaceRig, Vec<MorphId>) {
        let mut rig = FaceRig::new(vec![Vec3::new(0.0, 0.0, 0.0); 3]).unwrap();
        let ids = vec![
            rig.add_target("a", &[Vec3::new(1.0, 0.0, 0.0); 3]).unwrap(),
            rig.add_target("b", &[Vec3::new(0.0, 2.0, 0.0); 3]).unwrap(),
            rig.add_target("c", &[Vec3::new(0.0, 0.0, 3.0); 3]).unwrap(),
        ];
        (rig, ids)
    }

    fn solve(rig: &FaceRig, input: &BlendInput<'_>) -> BlendshapeSolver {
        let mut solver = BlendshapeSolver::new(rig);
        solver.solve(rig, input).unwrap();
        solver
    }

    #[test]
    fn weights_are_clamped() {
        let (rig, _) = rig();
        let input = BlendInput::new(&[2.0, -1.0, 0.5]);
        let solver = solve(&rig, &input);
        // Each weight is clamped into [0, 1]; the clamped sum (1.5) is then
        // rescaled into the unit budget, because without `normalize` the solver
        // guarantees `Σ ≤ 1` rather than `Σ = 1`.
        assert_eq!(solver.weights()[1], 0.0);
        assert!(solver.weights()[0] > 0.0 && solver.weights()[0] <= 1.0);
        assert!((solver.weights()[0] / solver.weights()[2] - 2.0).abs() < 1.0e-5);
        let sum: f32 = solver.weights().iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-6, "sum was {sum}");
    }

    #[test]
    fn normalization_sums_to_one() {
        let (rig, _) = rig();
        let input = BlendInput::new(&[1.0, 1.0, 0.0]).with_normalize(true);
        let solver = solve(&rig, &input);
        let sum: f32 = solver.weights().iter().sum();
        assert!((sum - 1.0).abs() <= 1.0e-5, "sum was {sum}");
        assert!((solver.weights()[0] - 0.5).abs() <= 1.0e-6);

        let zero = BlendInput::new(&[0.0, 0.0, 0.0]).with_normalize(true);
        let solver = solve(&rig, &zero);
        assert_eq!(solver.weights(), &[0.0, 0.0, 0.0]);

        // Already normalised: untouched (within the 1e-5 tolerance).
        let already = BlendInput::new(&[0.25, 0.25, 0.5]).with_normalize(true);
        let solver = solve(&rig, &already);
        assert_eq!(solver.weights(), &[0.25, 0.25, 0.5]);

        // Without normalisation an over-unity sum is rescaled to 1.
        let over = BlendInput::new(&[1.0, 1.0, 0.0]);
        let solver = solve(&rig, &over);
        let sum: f32 = solver.weights().iter().sum();
        assert!((sum - 1.0).abs() <= 1.0e-6, "sum was {sum}");
    }

    #[test]
    fn additive_layers_honour_masks_and_gain() {
        let (rig, ids) = rig();
        let mut mask = TargetMask::new(3);
        mask.set(ids[0], true);
        let layer_weights = [1.0f32, 1.0, 1.0];
        let layer = AdditiveLayer::new(&layer_weights, Some(&mask), 0.5);
        let layers = [layer];
        let base = [0.1f32, 0.1, 0.1];
        let input = BlendInput::new(&base).with_layers(&layers);
        let solver = solve(&rig, &input);
        assert!((solver.weights()[0] - 0.6).abs() < 1.0e-6);
        assert!((solver.weights()[1] - 0.1).abs() < 1.0e-6);

        // An unmasked layer adds to every target and clamps at 1.
        let full = AdditiveLayer::global(&[0.8f32, 0.0, 0.0], 1.0);
        let layers = [full];
        let input = BlendInput::new(&[0.3f32, 0.0, 0.0]).with_layers(&layers);
        let solver = solve(&rig, &input);
        assert_eq!(solver.weights(), &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn override_replaces_and_keeps_masked_targets() {
        let (rig, ids) = rig();
        let mut mask = TargetMask::new(3);
        mask.set(ids[2], true);
        let replacement = [0.0f32, 0.0, 0.7];
        let set = OverrideSet::new(&replacement, Some(&mask));
        let input = BlendInput::new(&[0.1f32, 0.2, 0.3]).with_overrides(set);
        let solver = solve(&rig, &input);
        assert_eq!(solver.weights(), &[0.1, 0.2, 0.7]);
    }

    #[test]
    fn zero_weights_are_bit_exact_no_ops() {
        let (rig, _) = rig();
        let solver = solve(&rig, &BlendInput::new(&[0.0, 0.0, 0.0]));
        for (vertex, neutral) in rig.neutral_positions().iter().enumerate() {
            assert_eq!(
                solver.positions()[vertex].x.to_bits(),
                neutral.x.to_bits(),
                "vertex {vertex} drifted"
            );
            assert_eq!(solver.deltas()[vertex], Vec3::ZERO);
        }
        assert!(solver.positions() == rig.neutral_positions());
    }

    #[test]
    fn blends_vertices_and_reports_weights() {
        let (rig, _) = rig();
        let solver = solve(&rig, &BlendInput::new(&[0.5, 0.25, 0.0]));
        assert_eq!(solver.weights(), &[0.5, 0.25, 0.0]);
        for vertex in 0..3 {
            assert_eq!(
                solver.deltas()[vertex],
                Vec3::new(0.5, 0.5, 0.0),
                "vertex {vertex}"
            );
            assert_eq!(solver.mesh().position(vertex).unwrap(), Vec3::new(0.5, 0.5, 0.0));
            assert_eq!(solver.mesh().delta(vertex).unwrap(), Vec3::new(0.5, 0.5, 0.0));
        }
        assert_eq!(solver.mesh().vertex_count(), 3);
    }

    #[test]
    fn rejects_bad_inputs() {
        let (rig, _) = rig();
        let mut solver = BlendshapeSolver::new(&rig);
        assert!(matches!(
            solver.solve(&rig, &BlendInput::new(&[1.0, 0.0])).unwrap_err(),
            FaceError::TargetCountMismatch {
                expected: 3,
                actual: 2
            }
        ));
        assert_eq!(
            solver.solve(&rig, &BlendInput::new(&[f32::NAN, 0.0, 0.0])).unwrap_err(),
            FaceError::NonFiniteWeight { layer: 0 }
        );
        let layer = AdditiveLayer::global(&[0.0, f32::INFINITY, 0.0], 1.0);
        let layers = [layer];
        assert_eq!(
            solver
                .solve(&rig, &BlendInput::new(&[0.0, 0.0, 0.0]).with_layers(&layers))
                .unwrap_err(),
            FaceError::NonFiniteWeight { layer: 1 }
        );
        let bad_override = OverrideSet::new(&[0.0, 0.0, f32::NAN], None);
        assert_eq!(
            solver
                .solve(&rig, &BlendInput::new(&[0.0; 3]).with_overrides(bad_override))
                .unwrap_err(),
            FaceError::NonFiniteWeight { layer: 1 }
        );
    }

    #[test]
    fn correctives_feed_the_final_weights() {
        use crate::corrective::CorrectiveRule;
        let (rig, ids) = rig();
        let table = CorrectiveTable::new(vec![
            CorrectiveRule::new(1, ids[0], 0.4, ids[1], 0.5).with_band(0.01),
        ])
        .unwrap();
        table.validate(&rig).unwrap();
        let mut solver = BlendshapeSolver::new(&rig);
        solver
            .solve_with_correctives(&rig, &BlendInput::new(&[1.0, 0.0, 0.0]), Some(&table), None)
            .unwrap();
        assert_eq!(solver.weights()[1], 0.5);
        assert_eq!(solver.fired_rules(), 1);
        assert_eq!(solver.deltas()[0], Vec3::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn stale_solver_rejects_a_resized_rig() {
        let (rig, _) = rig();
        let mut solver = BlendshapeSolver::new(&rig);
        let mut grown = FaceRig::new(vec![Vec3::ZERO; 3]).unwrap();
        grown.add_target("a", &[Vec3::ZERO; 3]).unwrap();
        assert!(matches!(
            solver
                .solve(&grown, &BlendInput::new(&[0.0]))
                .unwrap_err(),
            FaceError::TargetCountMismatch { .. }
        ));
        solver.rebuild(&grown);
        assert_eq!(solver.target_count(), 1);
        solver.solve(&grown, &BlendInput::new(&[0.0])).unwrap();
    }
}
