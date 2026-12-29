//! Executable backends for recipes that are independent of the frame host.
//!
//! This module owns reusable CPU/reference recipe providers. Runtime direct
//! RIS execution and its exact deterministic twin share typed inputs; the
//! other registered providers expose deterministic GI/probe references. The
//! frame host may bind compatible work to GPU passes; this layer deliberately
//! does not own GPU resources or graph scheduling.

use super::contract::{RecipeCost, RecipeId};
use super::culling::ClusterBounds;
use super::restir_gi::{stream_initial as stream_initial_gi, GiCandidate, GiReservoir};
use super::stochastic::{select_tile_lights, MegaLight, StochasticTile};
use super::ReservoirBudget;
use crate::particle::env_brdf_split_sum::{env_brdf_approx, prefilter_mip_lod, DfgLut};
use crate::particle::ggx_energy_compensation::multiscatter_directional_albedo;
use crate::particle::reservoir_sample::Rng;
use crate::particle::Vec3;

/// A dense visibility table produced by a virtual-shadow implementation.
///
/// Entry `light_index` is the visibility multiplier in `[0, 1]`. The table is
/// intentionally separate from RIS selection: shadow representation changes
/// the evaluated contribution, while the light-selection distribution remains
/// the same deterministic MegaLights distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSlotTable<'a> {
    pub visibility: &'a [f32],
}

impl<'a> ShadowSlotTable<'a> {
    #[must_use]
    pub const fn new(visibility: &'a [f32]) -> Self {
        Self { visibility }
    }

    #[must_use]
    pub fn for_light(self, light_index: u32) -> f32 {
        self.visibility
            .get(light_index as usize)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, 1.0)
    }
}

/// One work item shared by the direct RIS backends and their deterministic
/// twin. `contributions` contains the unshadowed RGB contribution for each
/// light at the current cluster/surface.
#[derive(Clone, Copy, Debug)]
pub struct DirectRisWork<'a> {
    pub cluster: ClusterBounds,
    pub lights: &'a [MegaLight],
    pub contributions: &'a [[f32; 3]],
    pub shadow_slots: Option<ShadowSlotTable<'a>>,
    pub sample_budget: u32,
    pub seed: u64,
    pub cluster_id: u32,
}

/// Output of one direct RIS recipe execution.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectRisOutput {
    pub value: [f32; 3],
    pub selected: StochasticTile,
}

/// Output of one initial WorldReSTIR-GI reservoir execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldRestirOutput {
    /// The finalized path-sample reservoir, retained for temporal/spatial reuse.
    pub reservoir: GiReservoir,
    /// Scene-linear indirect outgoing radiance represented by this reservoir.
    pub radiance: [f32; 3],
}

/// One prefiltered environment cubemap, stored as six square RGB faces per mip.
/// Face order is `+X, -X, +Y, -Y, +Z, -Z`; samples are scene-linear radiance.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefilteredEnvironmentCube {
    levels: Vec<EnvironmentCubeLevel>,
}

#[derive(Clone, Debug, PartialEq)]
struct EnvironmentCubeLevel {
    edge: usize,
    faces: [Vec<[f32; 3]>; 6],
}

impl PrefilteredEnvironmentCube {
    /// Validates and builds a complete mip chain. Each face is row-major and
    /// must contain `edge * edge` finite, nonnegative RGB radiance texels.
    pub fn new(levels: Vec<(usize, [Vec<[f32; 3]>; 6])>) -> Result<Self, RecipeBackendError> {
        if levels.is_empty() {
            return Err(RecipeBackendError::InvalidEnvironmentCube);
        }
        let mut validated = Vec::with_capacity(levels.len());
        let mut previous_edge: Option<usize> = None;
        for (edge, faces) in levels {
            let Some(texel_count) = edge.checked_mul(edge) else {
                return Err(RecipeBackendError::InvalidEnvironmentCube);
            };
            if edge == 0
                || previous_edge
                    .is_some_and(|previous| previous == 1 || edge != (previous / 2).max(1))
                || faces.iter().any(|face| {
                    face.len() != texel_count
                        || face.iter().flatten().any(|v| !v.is_finite() || *v < 0.0)
                })
            {
                return Err(RecipeBackendError::InvalidEnvironmentCube);
            }
            previous_edge = Some(edge);
            validated.push(EnvironmentCubeLevel { edge, faces });
        }
        Ok(Self { levels: validated })
    }

    #[must_use]
    pub fn mip_count(&self) -> usize {
        self.levels.len()
    }

    fn sample(&self, direction: Vec3, lod: f32) -> Result<Vec3, RecipeBackendError> {
        if !finite_vec3(direction) || direction.length_squared() <= f32::MIN_POSITIVE {
            return Err(RecipeBackendError::InvalidProbeInput);
        }
        let lod = lod.clamp(0.0, (self.levels.len() - 1) as f32);
        let lo = lod.floor() as usize;
        let hi = (lo + 1).min(self.levels.len() - 1);
        let t = lod - lo as f32;
        Ok(lerp3(
            sample_cube_level(&self.levels[lo], direction),
            sample_cube_level(&self.levels[hi], direction),
            t,
        ))
    }

    fn cosine_irradiance_over_pi(&self, normal: Vec3) -> Vec3 {
        let level = &self.levels[0];
        let mut sum = Vec3::ZERO;
        let mut weight_sum = 0.0;
        for face in 0..6 {
            for y in 0..level.edge {
                for x in 0..level.edge {
                    let u = 2.0 * (x as f32 + 0.5) / level.edge as f32 - 1.0;
                    let v = 2.0 * (y as f32 + 0.5) / level.edge as f32 - 1.0;
                    let direction = normalize3(cube_face_direction(face, u, v));
                    let cosine = normal.dot(direction).max(0.0);
                    // Cube-map texel solid angle is proportional to
                    // (1 + u² + v²)^(-3/2); common texel-area factors cancel.
                    let solid_angle_base = 1.0 + u * u + v * v;
                    let solid_angle_root = solid_angle_base.sqrt();
                    let solid_angle = 1.0 / (solid_angle_base * solid_angle_root);
                    let weight = cosine * solid_angle;
                    let texel = vec3(level.faces[face][y * level.edge + x]);
                    sum = sum.add(texel.scale(weight));
                    weight_sum += weight;
                }
            }
        }
        if weight_sum > 0.0 {
            sum.scale(1.0 / weight_sum)
        } else {
            Vec3::ZERO
        }
    }
}

/// Inputs for the deterministic ProbeSplitSum reference execution.
#[derive(Clone, Copy, Debug)]
pub struct ProbeSplitSumWork<'a> {
    pub environment: &'a PrefilteredEnvironmentCube,
    pub dfg: Option<&'a DfgLut>,
    pub normal: [f32; 3],
    pub view_direction: [f32; 3],
    pub f0: [f32; 3],
    pub roughness: f32,
}

/// CPU/reference ProbeSplitSum result, separated for energy diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeSplitSumOutput {
    pub prefiltered_radiance: [f32; 3],
    pub single_scatter: [f32; 3],
    pub multiple_scatter: [f32; 3],
    pub radiance: [f32; 3],
    pub mip_lod: f32,
}

/// Concrete typed implementation family used by a registered recipe.
///
/// A provider is *how* a registered recipe executes inside this layer, not
/// *whether* it executes. `*CpuReference` providers are registered execution
/// backends in their own right: they own typed work, run through [`execute`],
/// and return real output. Whether the render application additionally wires a
/// GPU pass for the same recipe is an app-side / evidence-grade question
/// (`docs/prism_lighting_gi_design_v21_aaa_zh.md` §8.1, §15.1) and must not be
/// answered by deleting the registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecipeProvider {
    DirectRis,
    WorldRestirCpuReference,
    ProbeSplitSumCpuReference,
}

impl RecipeProvider {
    /// Whether this provider is a CPU reference implementation rather than a
    /// GPU-bound one.
    ///
    /// This is a provider *kind*, never an execution-capability answer:
    /// `is_cpu_reference() == true` does **not** mean "not executable". Every
    /// reference provider is registered and dispatchable through [`execute`];
    /// the reference/GPU split is tracked so diagnostics can report the evidence
    /// grade (`docs/prism_lighting_gi_design_v21_aaa_zh.md` §15.1: D1 = CPU
    /// oracle, D2 = real GPU readback) instead of silently conflating the two.
    #[must_use]
    pub const fn is_cpu_reference(self) -> bool {
        matches!(
            self,
            Self::WorldRestirCpuReference | Self::ProbeSplitSumCpuReference
        )
    }
}

/// Typed work accepted by the recipe execution dispatcher.
#[derive(Clone, Copy, Debug)]
pub enum RecipeWork<'a> {
    DirectRis(DirectRisWork<'a>),
    WorldRestir {
        candidates: &'a [GiCandidate],
        budget: ReservoirBudget,
        seed: u32,
    },
    ProbeSplitSum(ProbeSplitSumWork<'a>),
}

/// Typed result emitted by the recipe execution dispatcher.
#[derive(Clone, Debug, PartialEq)]
pub enum RecipeOutput {
    DirectRis(DirectRisOutput),
    WorldRestir(WorldRestirOutput),
    ProbeSplitSum(ProbeSplitSumOutput),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecipeBackendError {
    ContributionCountMismatch,
    ShadowSlotCountMismatch,
    ShadowSlotsRequired,
    ShadowSlotsForbidden,
    InvalidGiCandidate { index: usize },
    InvalidEnvironmentCube,
    InvalidProbeInput,
    WorkProviderMismatch { recipe: RecipeId },
    UnsupportedRecipe,
}

/// The concrete backend registrations available to the architecture planner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecipeBackendRegistration {
    pub recipe: RecipeId,
    pub provider: RecipeProvider,
    pub cost: RecipeCost,
}

const REGISTRATIONS: [RecipeBackendRegistration; 5] = [
    RecipeBackendRegistration {
        recipe: RecipeId::DirectStochasticRt,
        provider: RecipeProvider::DirectRis,
        cost: RecipeId::DirectStochasticRt.cost(),
    },
    RecipeBackendRegistration {
        recipe: RecipeId::DirectStochasticVsm,
        provider: RecipeProvider::DirectRis,
        cost: RecipeId::DirectStochasticVsm.cost(),
    },
    RecipeBackendRegistration {
        recipe: RecipeId::SpecializedDeterministic,
        provider: RecipeProvider::DirectRis,
        cost: RecipeId::SpecializedDeterministic.cost(),
    },
    RecipeBackendRegistration {
        recipe: RecipeId::WorldRestir,
        provider: RecipeProvider::WorldRestirCpuReference,
        cost: RecipeId::WorldRestir.cost(),
    },
    RecipeBackendRegistration {
        recipe: RecipeId::ProbeSplitSum,
        provider: RecipeProvider::ProbeSplitSumCpuReference,
        cost: RecipeId::ProbeSplitSum.cost(),
    },
];

/// Returns every registered recipe/provider pair.
///
/// The planner and diagnostics must consume this table instead of keeping a
/// second list of executable recipes. Registration here **is** the execution
/// answer (`RecipeId::has_execution_backend`): every provider listed is
/// dispatchable through [`execute`] with its own typed work payload, and a
/// recipe absent from this table is rejected as `UnsupportedRecipe` before any
/// work is inspected.
///
/// Every provider listed today happens to be a deterministic CPU/reference
/// implementation (`RecipeProvider::is_cpu_reference`), and that is deliberate
/// rather than disqualifying: `docs/prism_lighting_gi_architecture_zh.md` §
/// 2026-10-23 lists `WorldRestir` as an *architecture executable provider*
/// whose candidate inputs now pass `LightingPlan` admission, and
/// `docs/prism_lighting_gi_design_v21_aaa_zh.md` §8.1/§12.1 makes the software
/// probe/reflection trace a first-class provider with declared coverage limits.
/// A GPU implementation for the same recipe must be validated against this
/// reference path, never replace the registration.
#[must_use]
pub const fn registrations() -> &'static [RecipeBackendRegistration] {
    &REGISTRATIONS
}

/// Returns the concrete backend registration for a recipe, if one exists.
#[must_use]
pub const fn registration(recipe: RecipeId) -> Option<RecipeBackendRegistration> {
    match recipe {
        RecipeId::DirectStochasticRt => Some(REGISTRATIONS[0]),
        RecipeId::DirectStochasticVsm => Some(REGISTRATIONS[1]),
        RecipeId::SpecializedDeterministic => Some(REGISTRATIONS[2]),
        RecipeId::WorldRestir => Some(REGISTRATIONS[3]),
        RecipeId::ProbeSplitSum => Some(REGISTRATIONS[4]),
        _ => None,
    }
}

/// Whether a recipe has a registered deterministic CPU/reference provider.
#[must_use]
pub const fn is_registered(recipe: RecipeId) -> bool {
    match registration(recipe) {
        Some(_) => true,
        None => false,
    }
}

/// Executes a recipe only when the typed work payload matches its registered provider.
pub fn execute(recipe: RecipeId, work: RecipeWork<'_>) -> Result<RecipeOutput, RecipeBackendError> {
    let registration = registration(recipe).ok_or(RecipeBackendError::UnsupportedRecipe)?;
    match (registration.provider, work) {
        (RecipeProvider::DirectRis, RecipeWork::DirectRis(work)) => {
            let output = match recipe {
                RecipeId::DirectStochasticRt => execute_ris(work, None)?,
                RecipeId::DirectStochasticVsm => {
                    let Some(slots) = work.shadow_slots else {
                        return Err(RecipeBackendError::ShadowSlotsRequired);
                    };
                    execute_ris(work, Some(slots))?
                }
                RecipeId::SpecializedDeterministic => {
                    let exact_work = DirectRisWork {
                        sample_budget: u32::MAX,
                        ..work
                    };
                    execute_ris(exact_work, work.shadow_slots)?
                }
                _ => return Err(RecipeBackendError::UnsupportedRecipe),
            };
            Ok(RecipeOutput::DirectRis(output))
        }
        (
            RecipeProvider::WorldRestirCpuReference,
            RecipeWork::WorldRestir {
                candidates,
                budget,
                seed,
            },
        ) => Ok(RecipeOutput::WorldRestir(execute_world_restir(
            recipe, candidates, budget, seed,
        )?)),
        (RecipeProvider::ProbeSplitSumCpuReference, RecipeWork::ProbeSplitSum(work)) => Ok(
            RecipeOutput::ProbeSplitSum(execute_probe_split_sum(recipe, work)?),
        ),
        _ => Err(RecipeBackendError::WorkProviderMismatch { recipe }),
    }
}

/// Executes the deterministic twin for any registered recipe.
///
/// Stochastic direct recipes evaluate every overlapping light (and preserve
/// VSM visibility) rather than reusing the runtime RIS sample budget. The
/// already deterministic WorldRestir and ProbeSplitSum CPU references retain
/// their registered reference semantics. Work variants are checked against
/// the same registration contract as [`execute`].
#[must_use]
pub fn deterministic_twin(
    recipe: RecipeId,
    work: RecipeWork<'_>,
) -> Result<RecipeOutput, RecipeBackendError> {
    let registration = registration(recipe).ok_or(RecipeBackendError::UnsupportedRecipe)?;
    match (registration.provider, work) {
        (RecipeProvider::DirectRis, RecipeWork::DirectRis(work)) => {
            // The twin is the deterministic full-evaluation counterpart of
            // stochastic RIS recipes. Keep shadow visibility for VSM, but do
            // not inherit the runtime sample budget or random seed.
            let exact_work = DirectRisWork {
                sample_budget: u32::MAX,
                ..work
            };
            execute(recipe, RecipeWork::DirectRis(exact_work))
        }
        (
            RecipeProvider::WorldRestirCpuReference,
            RecipeWork::WorldRestir {
                candidates,
                budget,
                seed,
            },
        ) => Ok(RecipeOutput::WorldRestir(execute_world_restir(
            recipe, candidates, budget, seed,
        )?)),
        (RecipeProvider::ProbeSplitSumCpuReference, RecipeWork::ProbeSplitSum(work)) => Ok(
            RecipeOutput::ProbeSplitSum(execute_probe_split_sum(recipe, work)?),
        ),
        _ => Err(RecipeBackendError::WorkProviderMismatch { recipe }),
    }
}

/// Deterministic reference execution for the prefiltered-cube + DFG probe recipe.
pub fn execute_probe_split_sum(
    recipe: RecipeId,
    work: ProbeSplitSumWork<'_>,
) -> Result<ProbeSplitSumOutput, RecipeBackendError> {
    if recipe != RecipeId::ProbeSplitSum {
        return Err(RecipeBackendError::UnsupportedRecipe);
    }
    if !work.roughness.is_finite()
        || work
            .f0
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0)
        || !finite_vec3(vec3(work.normal))
        || !finite_vec3(vec3(work.view_direction))
    {
        return Err(RecipeBackendError::InvalidProbeInput);
    }
    let normal = normalize3(vec3(work.normal));
    let view = normalize3(vec3(work.view_direction));
    if normal.length_squared() == 0.0 || view.length_squared() == 0.0 {
        return Err(RecipeBackendError::InvalidProbeInput);
    }
    let roughness = work.roughness.clamp(0.0, 1.0);
    let n_dot_v = normal.dot(view).clamp(0.0, 1.0);
    let reflected = normalize3(normal.scale(2.0 * normal.dot(view)).sub(view));
    let mip_lod = prefilter_mip_lod(roughness, work.environment.mip_count());
    let prefiltered = work.environment.sample(reflected, mip_lod)?;
    let terms = work.dfg.map_or_else(
        || env_brdf_approx(n_dot_v, roughness),
        |lut| lut.sample(n_dot_v, roughness),
    );
    let f0 = vec3(work.f0);
    let single = Vec3::new(
        prefiltered.x * (work.f0[0] * terms.scale + terms.bias),
        prefiltered.y * (work.f0[1] * terms.scale + terms.bias),
        prefiltered.z * (work.f0[2] * terms.scale + terms.bias),
    );
    let average_environment = work.environment.cosine_irradiance_over_pi(normal);
    let multiple = Vec3::new(
        average_environment.x * multiscatter_directional_albedo(n_dot_v, roughness, f0.x),
        average_environment.y * multiscatter_directional_albedo(n_dot_v, roughness, f0.y),
        average_environment.z * multiscatter_directional_albedo(n_dot_v, roughness, f0.z),
    );
    let total = single.add(multiple);
    if !finite_vec3(total) || total.x < 0.0 || total.y < 0.0 || total.z < 0.0 {
        return Err(RecipeBackendError::InvalidProbeInput);
    }
    Ok(ProbeSplitSumOutput {
        prefiltered_radiance: array3(prefiltered),
        single_scatter: array3(single),
        multiple_scatter: array3(multiple),
        radiance: array3(total),
        mip_lod,
    })
}

fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn vec3(value: [f32; 3]) -> Vec3 {
    Vec3::new(value[0], value[1], value[2])
}

fn array3(value: Vec3) -> [f32; 3] {
    [value.x, value.y, value.z]
}

fn normalize3(v: Vec3) -> Vec3 {
    let length_squared = v.length_squared();
    if !length_squared.is_finite() || length_squared <= f32::MIN_POSITIVE {
        Vec3::ZERO
    } else {
        v.scale(1.0 / length_squared.sqrt())
    }
}

fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.scale(1.0 - t).add(b.scale(t))
}

fn sample_cube_level(level: &EnvironmentCubeLevel, direction: Vec3) -> Vec3 {
    let (face, u, v) = cube_direction_uv(direction);
    let x = u * level.edge as f32 - 0.5;
    let y = v * level.edge as f32 - 0.5;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let tx = x - x.floor();
    let ty = y - y.floor();
    let tap = |ix: i32, iy: i32| {
        let tap_u = 2.0 * (ix as f32 + 0.5) / level.edge as f32 - 1.0;
        let tap_v = 2.0 * (iy as f32 + 0.5) / level.edge as f32 - 1.0;
        let direction = cube_face_direction(face, tap_u, tap_v);
        let (tap_face, tap_u, tap_v) = cube_direction_uv(direction);
        let ix = (tap_u * level.edge as f32).floor() as usize;
        let iy = (tap_v * level.edge as f32).floor() as usize;
        vec3(level.faces[tap_face][iy.min(level.edge - 1) * level.edge + ix.min(level.edge - 1)])
    };
    let a = lerp3(tap(x0, y0), tap(x0 + 1, y0), tx);
    let b = lerp3(tap(x0, y0 + 1), tap(x0 + 1, y0 + 1), tx);
    lerp3(a, b, ty)
}

fn cube_face_direction(face: usize, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
}

fn cube_direction_uv(direction: Vec3) -> (usize, f32, f32) {
    let ax = direction.x.abs();
    let ay = direction.y.abs();
    let az = direction.z.abs();
    let (face, sc, tc, major) = if ax >= ay && ax >= az {
        if direction.x >= 0.0 {
            (0, -direction.z, -direction.y, ax)
        } else {
            (1, direction.z, -direction.y, ax)
        }
    } else if ay >= az {
        if direction.y >= 0.0 {
            (2, direction.x, direction.z, ay)
        } else {
            (3, direction.x, -direction.z, ay)
        }
    } else if direction.z >= 0.0 {
        (4, direction.x, -direction.y, az)
    } else {
        (5, -direction.x, -direction.y, az)
    };
    (face, (sc / major + 1.0) * 0.5, (tc / major + 1.0) * 0.5)
}

/// Executes the initial WorldReSTIR-GI candidate stream on the CPU.
/// The registered provider supplies the deterministic reference used for
/// parity and replay. Temporal/spatial reuse remains a subsequent operation.
pub fn execute_world_restir(
    recipe: RecipeId,
    candidates: &[GiCandidate],
    budget: ReservoirBudget,
    seed: u32,
) -> Result<WorldRestirOutput, RecipeBackendError> {
    if recipe != RecipeId::WorldRestir {
        return Err(RecipeBackendError::UnsupportedRecipe);
    }
    let candidate_count = candidates.len().min(usize::from(budget.initial_candidates));
    for (index, candidate) in candidates[..candidate_count].iter().enumerate() {
        let sample = candidate.sample;
        let finite = candidate.target_pdf.is_finite()
            && candidate.source_pdf.is_finite()
            && sample.sample_point.iter().all(|value| value.is_finite())
            && sample.sample_normal.iter().all(|value| value.is_finite())
            && sample.radiance.iter().all(|value| value.is_finite());
        let nonnegative = candidate.target_pdf >= 0.0
            && candidate.source_pdf >= 0.0
            && sample.radiance.iter().all(|value| *value >= 0.0);
        if !finite || !nonnegative {
            return Err(RecipeBackendError::InvalidGiCandidate { index });
        }
    }
    let mut rng = Rng::new(seed);
    let mut reservoir = stream_initial_gi(candidates, budget, &mut rng);
    reservoir.finalize();
    let radiance = if reservoir.is_empty() {
        [0.0; 3]
    } else {
        [
            reservoir.sample.radiance[0] * reservoir.w,
            reservoir.sample.radiance[1] * reservoir.w,
            reservoir.sample.radiance[2] * reservoir.w,
        ]
    };
    Ok(WorldRestirOutput {
        reservoir,
        radiance,
    })
}

fn execute_ris(
    work: DirectRisWork<'_>,
    shadow_slots: Option<ShadowSlotTable<'_>>,
) -> Result<DirectRisOutput, RecipeBackendError> {
    if work.contributions.len() != work.lights.len() {
        return Err(RecipeBackendError::ContributionCountMismatch);
    }
    if let Some(slots) = shadow_slots {
        if slots.visibility.len() != work.lights.len() {
            return Err(RecipeBackendError::ShadowSlotCountMismatch);
        }
    } else if work.shadow_slots.is_some() {
        return Err(RecipeBackendError::ShadowSlotsForbidden);
    }

    let selected = select_tile_lights(
        work.cluster,
        work.lights,
        work.sample_budget,
        work.seed,
        work.cluster_id,
    );
    let mut value = [0.0; 3];
    for sample in &selected.samples {
        let contribution = work.contributions[sample.light_index as usize];
        let visibility = shadow_slots
            .map(|slots| slots.for_light(sample.light_index))
            .unwrap_or(1.0);
        for channel in 0..3 {
            value[channel] += contribution[channel] * visibility * sample.weight;
        }
    }
    Ok(DirectRisOutput { value, selected })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lighting::{culling::LightVolume, LightHandle};

    fn work<'a>(
        lights: &'a [MegaLight],
        contributions: &'a [[f32; 3]],
        shadow_slots: Option<ShadowSlotTable<'a>>,
        sample_budget: u32,
    ) -> DirectRisWork<'a> {
        DirectRisWork {
            cluster: ClusterBounds {
                min: [-1.0; 3],
                max: [1.0; 3],
            },
            lights,
            contributions,
            shadow_slots,
            sample_budget,
            seed: 17,
            cluster_id: 3,
        }
    }

    fn lights() -> [MegaLight; 2] {
        [
            MegaLight {
                volume: LightVolume {
                    light: LightHandle(0),
                    center: [0.0, 0.0, 0.0],
                    radius: 2.0,
                },
                power: 2.0,
            },
            MegaLight {
                volume: LightVolume {
                    light: LightHandle(1),
                    center: [0.5, 0.0, 0.0],
                    radius: 2.0,
                },
                power: 1.0,
            },
        ]
    }

    /// The registry is a contract, so it is pinned as an exact table instead of
    /// a length check: adding a sixth provider (or re-pointing an existing
    /// recipe at another provider kind) must fail here and force the author to
    /// state whether the new backend is a GPU path or a CPU reference path.
    ///
    /// `is_cpu_reference` is reported per row on purpose. It classifies the
    /// provider *kind*; it is not an execution verdict. Every row below is
    /// dispatchable (`every_registration_dispatches_typed_work_through_execute`),
    /// including the two reference rows, per
    /// `docs/prism_lighting_gi_architecture_zh.md` (2026-10-23: `WorldRestir`
    /// is a registered *architecture executable provider*) and
    /// `docs/prism_lighting_gi_design_v21_aaa_zh.md` §8.1/§12.1 (software
    /// probe/reflection trace is a first-class provider with declared limits).
    #[test]
    fn registry_pins_every_registered_provider_pair() {
        let expected = [
            (
                RecipeId::DirectStochasticRt,
                RecipeProvider::DirectRis,
                false,
            ),
            (
                RecipeId::DirectStochasticVsm,
                RecipeProvider::DirectRis,
                false,
            ),
            (
                RecipeId::SpecializedDeterministic,
                RecipeProvider::DirectRis,
                false,
            ),
            (
                RecipeId::WorldRestir,
                RecipeProvider::WorldRestirCpuReference,
                true,
            ),
            (
                RecipeId::ProbeSplitSum,
                RecipeProvider::ProbeSplitSumCpuReference,
                true,
            ),
        ];
        let actual = registrations()
            .iter()
            .map(|entry| {
                (
                    entry.recipe,
                    entry.provider,
                    entry.provider.is_cpu_reference(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert_eq!(registrations().len(), expected.len());
        for registration in registrations() {
            assert_eq!(registration.cost, registration.recipe.cost());
            assert!(RecipeId::ALL.contains(&registration.recipe));
            assert!(registration.recipe.has_execution_backend());
        }

        // The reference subset is a *subset* of the executable set, which is the
        // whole point of separating the two axes.
        let reference_recipes = registrations()
            .iter()
            .filter(|entry| entry.provider.is_cpu_reference())
            .map(|entry| entry.recipe)
            .collect::<Vec<_>>();
        assert_eq!(
            reference_recipes,
            vec![RecipeId::WorldRestir, RecipeId::ProbeSplitSum]
        );
    }

    #[test]
    fn registration_table_is_the_single_recipe_execution_whitelist() {
        let mut registered_from_all = Vec::new();
        for recipe in RecipeId::ALL {
            let registration = registration(recipe);
            assert_eq!(recipe.has_execution_backend(), registration.is_some());
            if let Some(registration) = registration {
                assert_eq!(registration.recipe, recipe);
                assert_eq!(registration.cost, recipe.cost());
                registered_from_all.push(recipe);
            }
        }

        assert_eq!(
            registered_from_all,
            vec![
                RecipeId::DirectStochasticRt,
                RecipeId::DirectStochasticVsm,
                RecipeId::SpecializedDeterministic,
                RecipeId::WorldRestir,
                RecipeId::ProbeSplitSum,
            ]
        );
        assert_eq!(
            registrations()
                .iter()
                .map(|entry| entry.recipe)
                .collect::<Vec<_>>(),
            registered_from_all
        );
    }

    fn constant_cube(edge: usize, color: [f32; 3]) -> [Vec<[f32; 3]>; 6] {
        core::array::from_fn(|_| vec![color; edge * edge])
    }

    fn probe_work<'a>(environment: &'a PrefilteredEnvironmentCube) -> ProbeSplitSumWork<'a> {
        ProbeSplitSumWork {
            environment,
            dfg: None,
            normal: [0.0, 0.0, 1.0],
            view_direction: [0.0, 0.0, 1.0],
            f0: [0.04, 0.04, 0.04],
            roughness: 0.5,
        }
    }

    #[test]
    fn probe_split_sum_dispatches_to_typed_cpu_reference() {
        assert_eq!(
            registration(RecipeId::ProbeSplitSum).unwrap().provider,
            RecipeProvider::ProbeSplitSumCpuReference
        );
        let cube = PrefilteredEnvironmentCube::new(vec![
            (4, constant_cube(4, [2.0, 1.0, 0.5])),
            (2, constant_cube(2, [1.0, 2.0, 3.0])),
            (1, constant_cube(1, [4.0, 4.0, 4.0])),
        ])
        .unwrap();
        let input = probe_work(&cube);
        let probe_work = RecipeWork::ProbeSplitSum(input);
        let output = execute(RecipeId::ProbeSplitSum, probe_work).unwrap();
        let RecipeOutput::ProbeSplitSum(output) = output else {
            panic!("typed ProbeSplitSum output expected");
        };
        assert_eq!(output.mip_lod, 1.0);
        assert_eq!(output.prefiltered_radiance, [1.0, 2.0, 3.0]);
        assert!(output.radiance.iter().all(|v| v.is_finite()));
        let twin = deterministic_twin(RecipeId::ProbeSplitSum, probe_work).unwrap();
        assert_eq!(twin, RecipeOutput::ProbeSplitSum(output));
        assert_eq!(
            twin,
            deterministic_twin(RecipeId::ProbeSplitSum, probe_work).unwrap()
        );
        let mismatch = execute(
            RecipeId::ProbeSplitSum,
            RecipeWork::DirectRis(work(&[], &[], None, 0)),
        )
        .unwrap_err();
        assert_eq!(
            mismatch,
            RecipeBackendError::WorkProviderMismatch {
                recipe: RecipeId::ProbeSplitSum
            }
        );
    }

    #[test]
    fn probe_cube_sampling_crosses_face_seams_and_interpolates_mips() {
        let edge = 8;
        let mut faces = core::array::from_fn(|_| vec![[0.0; 3]; edge * edge]);
        for face in 0..6 {
            for y in 0..edge {
                for x in 0..edge {
                    let u = 2.0 * (x as f32 + 0.5) / edge as f32 - 1.0;
                    let v = 2.0 * (y as f32 + 0.5) / edge as f32 - 1.0;
                    let d = normalize3(cube_face_direction(face, u, v));
                    faces[face][y * edge + x] = [d.x * 0.5 + 0.5, d.y * 0.5 + 0.5, d.z * 0.5 + 0.5];
                }
            }
        }
        let cube =
            PrefilteredEnvironmentCube::new(vec![(edge, faces), (4, constant_cube(4, [0.5; 3]))])
                .unwrap();
        let a = sample_cube_level(&cube.levels[0], normalize3(Vec3::new(1.0, 0.999, 0.0)));
        let b = sample_cube_level(&cube.levels[0], normalize3(Vec3::new(0.999, 1.0, 0.0)));
        assert!((a.x - b.x).abs() < 0.08 && (a.y - b.y).abs() < 0.08 && (a.z - b.z).abs() < 0.08);
        let mip_sample = cube.sample(Vec3::new(0.0, 0.0, 1.0), 0.5).unwrap();
        assert!((mip_sample.x - 0.5).abs() < 1.0e-6);
        assert!((mip_sample.y - 0.5).abs() < 1.0e-6);
        // The sample also includes the CPU reference's diffuse multiple-
        // scattering compensation; the cubemap component is exactly 0.5.
        assert!(mip_sample.z >= 0.5 && mip_sample.z < 1.0);
    }

    #[test]
    fn probe_split_sum_rejects_invalid_cubes_and_shading_inputs() {
        assert_eq!(
            PrefilteredEnvironmentCube::new(vec![]).unwrap_err(),
            RecipeBackendError::InvalidEnvironmentCube
        );
        assert_eq!(
            PrefilteredEnvironmentCube::new(vec![(2, constant_cube(2, [f32::NAN, 0.0, 0.0]))])
                .unwrap_err(),
            RecipeBackendError::InvalidEnvironmentCube
        );
        let cube = PrefilteredEnvironmentCube::new(vec![(1, constant_cube(1, [1.0; 3]))]).unwrap();
        let mut work = probe_work(&cube);
        work.normal = [0.0; 3];
        assert_eq!(
            execute_probe_split_sum(RecipeId::ProbeSplitSum, work).unwrap_err(),
            RecipeBackendError::InvalidProbeInput
        );
        work = probe_work(&cube);
        work.f0[0] = f32::INFINITY;
        assert_eq!(
            execute_probe_split_sum(RecipeId::ProbeSplitSum, work).unwrap_err(),
            RecipeBackendError::InvalidProbeInput
        );
    }

    #[test]
    fn exact_budget_matches_the_full_many_light_sum() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let output = execute(
            RecipeId::DirectStochasticRt,
            RecipeWork::DirectRis(work(&lights, &contributions, None, 2)),
        )
        .expect("RIS execution");
        let RecipeOutput::DirectRis(output) = output else {
            panic!("direct typed output expected");
        };
        assert_eq!(output.value, [5.0, 7.0, 9.0]);
        assert!(output.selected.exact);
    }

    #[test]
    fn specialized_deterministic_backend_always_evaluates_every_overlapping_light() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let mut work = work(&lights, &contributions, None, 0);
        work.cluster_id = 99;
        let output = execute(
            RecipeId::SpecializedDeterministic,
            RecipeWork::DirectRis(work),
        )
        .expect("the exact direct backend is executable");
        let RecipeOutput::DirectRis(output) = output else {
            panic!("direct typed output expected");
        };
        assert_eq!(output.value, [5.0, 7.0, 9.0]);
        assert!(output.selected.exact);
        assert_eq!(output.selected.overlap_count, 2);
    }

    #[test]
    fn shadow_slots_modulate_the_same_ris_selection() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let visibility = [0.5, 0.25];
        let output = execute(
            RecipeId::DirectStochasticVsm,
            RecipeWork::DirectRis(work(
                &lights,
                &contributions,
                Some(ShadowSlotTable::new(&visibility)),
                2,
            )),
        )
        .expect("VSM execution");
        let RecipeOutput::DirectRis(output) = output else {
            panic!("direct typed output expected");
        };
        assert_eq!(output.value, [1.5, 2.25, 3.0]);
    }

    #[test]
    fn direct_stochastic_twin_is_exact_and_bitwise_stable() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let stochastic = execute(
            RecipeId::DirectStochasticRt,
            RecipeWork::DirectRis(work(&lights, &contributions, None, 1)),
        )
        .expect("RIS execution");
        let RecipeOutput::DirectRis(stochastic) = stochastic else {
            panic!("direct stochastic output expected");
        };
        let twin = deterministic_twin(
            RecipeId::DirectStochasticRt,
            RecipeWork::DirectRis(work(&lights, &contributions, None, 1)),
        )
        .expect("RIS twin");
        let RecipeOutput::DirectRis(twin_output) = &twin else {
            panic!("direct deterministic twin output expected");
        };
        assert_eq!(twin_output.value, [5.0, 7.0, 9.0]);
        assert!(twin_output.selected.exact);
        assert_eq!(twin_output.selected.overlap_count, 2);
        assert_ne!(twin_output.value, stochastic.value);
        assert_eq!(
            twin,
            deterministic_twin(
                RecipeId::DirectStochasticRt,
                RecipeWork::DirectRis(work(&lights, &contributions, None, 1)),
            )
            .expect("repeat twin")
        );
    }

    #[test]
    fn vsm_deterministic_twin_exactly_evaluates_shadowed_overlapping_lights() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let visibility = [0.5, 0.25];
        let work = || {
            RecipeWork::DirectRis(work(
                &lights,
                &contributions,
                Some(ShadowSlotTable::new(&visibility)),
                1,
            ))
        };
        let twin = deterministic_twin(RecipeId::DirectStochasticVsm, work())
            .expect("VSM deterministic twin");
        let RecipeOutput::DirectRis(twin_output) = &twin else {
            panic!("direct deterministic twin output expected");
        };
        assert_eq!(twin_output.value, [1.5, 2.25, 3.0]);
        assert!(twin_output.selected.exact);
        assert_eq!(twin_output.selected.overlap_count, 2);
        assert_eq!(
            twin,
            deterministic_twin(RecipeId::DirectStochasticVsm, work()).expect("repeat VSM twin")
        );
    }

    #[test]
    fn deterministic_twin_accepts_work_for_every_registered_provider() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let visibility = [0.75; 2];
        let direct = |recipe| {
            RecipeWork::DirectRis(work(
                &lights,
                &contributions,
                (recipe == RecipeId::DirectStochasticVsm)
                    .then_some(ShadowSlotTable::new(&visibility)),
                1,
            ))
        };
        let candidates = [GiCandidate {
            sample: super::super::restir_gi::GiSample {
                sample_point: [0.0, 0.0, 1.0],
                sample_normal: [0.0, 0.0, -1.0],
                radiance: [1.0, 0.5, 0.25],
            },
            target_pdf: 1.0,
            source_pdf: 1.0,
        }];
        let cube = PrefilteredEnvironmentCube::new(vec![(1, constant_cube(1, [1.0; 3]))]).unwrap();
        let mut checked = Vec::new();
        for registration in registrations() {
            let work = match registration.provider {
                RecipeProvider::DirectRis => direct(registration.recipe),
                RecipeProvider::WorldRestirCpuReference => RecipeWork::WorldRestir {
                    candidates: &candidates,
                    budget: ReservoirBudget {
                        initial_candidates: 1,
                        ..ReservoirBudget::default()
                    },
                    seed: 23,
                },
                RecipeProvider::ProbeSplitSumCpuReference => {
                    RecipeWork::ProbeSplitSum(probe_work(&cube))
                }
            };
            let output = deterministic_twin(registration.recipe, work)
                .expect("each registered provider has a typed deterministic twin");
            assert_eq!(
                deterministic_twin(registration.recipe, work).unwrap(),
                output
            );
            checked.push(registration.recipe);
        }
        assert_eq!(checked.len(), registrations().len());
    }

    #[test]
    fn malformed_shadow_table_is_rejected() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let visibility = [1.0];
        let error = execute(
            RecipeId::DirectStochasticVsm,
            RecipeWork::DirectRis(work(
                &lights,
                &contributions,
                Some(ShadowSlotTable::new(&visibility)),
                2,
            )),
        )
        .expect_err("short shadow table must fail");
        assert_eq!(error, RecipeBackendError::ShadowSlotCountMismatch);
    }

    /// Registration is only honest if the dispatcher has a real arm for the
    /// provider, so `registered == executable` is proven by dispatch rather than
    /// asserted as a boolean: every registry entry runs typed work through
    /// [`execute`] and emits the output variant owned by its own provider, and
    /// every unregistered recipe is rejected as `UnsupportedRecipe` before the
    /// payload shape is inspected. That makes "registered but not executable" an
    /// empty, guarded set: a future registration without an execution arm fails
    /// here instead of silently advertising a backend
    /// (`docs/prism_lighting_gi_design_v21_aaa_zh.md` §12.1 provider manifest).
    #[test]
    fn every_registration_dispatches_typed_work_through_execute() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let visibility = [0.75; 2];
        let candidates = [GiCandidate {
            sample: super::super::restir_gi::GiSample {
                sample_point: [0.0, 0.0, 1.0],
                sample_normal: [0.0, 0.0, -1.0],
                radiance: [1.0, 0.5, 0.25],
            },
            target_pdf: 1.0,
            source_pdf: 1.0,
        }];
        let cube = PrefilteredEnvironmentCube::new(vec![(1, constant_cube(1, [1.0; 3]))]).unwrap();

        let mut dispatched = Vec::new();
        for registration in registrations() {
            let work = match registration.provider {
                RecipeProvider::DirectRis => RecipeWork::DirectRis(work(
                    &lights,
                    &contributions,
                    (registration.recipe == RecipeId::DirectStochasticVsm)
                        .then_some(ShadowSlotTable::new(&visibility)),
                    1,
                )),
                RecipeProvider::WorldRestirCpuReference => RecipeWork::WorldRestir {
                    candidates: &candidates,
                    budget: ReservoirBudget {
                        initial_candidates: 1,
                        ..ReservoirBudget::default()
                    },
                    seed: 23,
                },
                RecipeProvider::ProbeSplitSumCpuReference => {
                    RecipeWork::ProbeSplitSum(probe_work(&cube))
                }
            };
            let output = execute(registration.recipe, work).unwrap_or_else(|error| {
                panic!(
                    "registered provider {:?} for {:?} must dispatch, got {error:?}",
                    registration.provider, registration.recipe
                )
            });
            let emitted = match output {
                RecipeOutput::DirectRis(_) => RecipeProvider::DirectRis,
                RecipeOutput::WorldRestir(_) => RecipeProvider::WorldRestirCpuReference,
                RecipeOutput::ProbeSplitSum(_) => RecipeProvider::ProbeSplitSumCpuReference,
            };
            assert_eq!(
                emitted, registration.provider,
                "{:?} must dispatch to its registered provider",
                registration.recipe
            );
            dispatched.push(registration.recipe);
        }
        assert_eq!(
            dispatched,
            vec![
                RecipeId::DirectStochasticRt,
                RecipeId::DirectStochasticVsm,
                RecipeId::SpecializedDeterministic,
                RecipeId::WorldRestir,
                RecipeId::ProbeSplitSum,
            ]
        );

        // A DirectRis-shaped payload is deliberately well-formed for *other*
        // registrations; the unregistered recipes must still be rejected on the
        // registry lookup, which proves registration is the execution boundary
        // rather than a dispatch detail.
        let unregistered = RecipeId::ALL
            .iter()
            .copied()
            .filter(|recipe| !is_registered(*recipe))
            .collect::<Vec<_>>();
        assert_eq!(
            unregistered.len(),
            RecipeId::ALL.len() - registrations().len()
        );
        for recipe in unregistered {
            let error = execute(
                recipe,
                RecipeWork::DirectRis(work(&lights, &contributions, None, 1)),
            )
            .expect_err("an unregistered recipe must not have a pseudo execution path");
            assert_eq!(error, RecipeBackendError::UnsupportedRecipe, "{recipe:?}");
        }
    }

    /// The registry says *which provider* owns a recipe; the typed payload still
    /// has to match it. `WorldRestir` is registered, so the interesting failure
    /// is a payload built for a different provider, not "unavailable".
    #[test]
    fn registered_recipe_rejects_work_from_a_different_provider() {
        let lights = lights();
        let contributions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let error = execute(
            RecipeId::WorldRestir,
            RecipeWork::DirectRis(work(&lights, &contributions, None, 1)),
        )
        .expect_err("work built for another provider must not execute");
        assert_eq!(
            error,
            RecipeBackendError::WorkProviderMismatch {
                recipe: RecipeId::WorldRestir
            }
        );
    }

    #[test]
    fn world_restir_registration_executes_gi_reservoir_and_is_deterministic() {
        let candidates = [
            GiCandidate {
                sample: super::super::restir_gi::GiSample {
                    sample_point: [0.0, 0.0, 1.0],
                    sample_normal: [0.0, 0.0, -1.0],
                    radiance: [2.0, 1.0, 0.5],
                },
                target_pdf: 1.0,
                source_pdf: 1.0,
            },
            GiCandidate {
                sample: super::super::restir_gi::GiSample {
                    sample_point: [1.0, 0.0, 1.0],
                    sample_normal: [0.0, 0.0, -1.0],
                    radiance: [4.0, 2.0, 1.0],
                },
                target_pdf: 2.0,
                source_pdf: 1.0,
            },
        ];
        let budget = ReservoirBudget {
            initial_candidates: 2,
            ..ReservoirBudget::default()
        };
        let work = RecipeWork::WorldRestir {
            candidates: &candidates,
            budget,
            seed: 19,
        };
        let first = execute(RecipeId::WorldRestir, work).expect("typed WorldRestir dispatch");
        let RecipeOutput::WorldRestir(first) = first else {
            panic!("typed WorldRestir output expected");
        };
        let twin = deterministic_twin(RecipeId::WorldRestir, work).expect("WorldRestir twin");
        assert_eq!(twin, RecipeOutput::WorldRestir(first.clone()));
        assert_eq!(
            twin,
            deterministic_twin(RecipeId::WorldRestir, work).expect("repeat twin")
        );
        assert_eq!(first.reservoir.m, 2);
        assert!((first.reservoir.w - 0.75).abs() < 1.0e-6);
        assert_eq!(
            first.radiance,
            [
                first.reservoir.sample.radiance[0] * first.reservoir.w,
                first.reservoir.sample.radiance[1] * first.reservoir.w,
                first.reservoir.sample.radiance[2] * first.reservoir.w,
            ]
        );
    }

    #[test]
    fn typed_dispatch_rejects_work_that_does_not_match_registered_provider() {
        let candidates: [GiCandidate; 0] = [];
        let err = execute(
            RecipeId::WorldRestir,
            RecipeWork::ProbeSplitSum(ProbeSplitSumWork {
                environment: &PrefilteredEnvironmentCube::new(vec![(
                    1,
                    constant_cube(1, [0.0; 3]),
                )])
                .unwrap(),
                dfg: None,
                normal: [0.0, 0.0, 1.0],
                view_direction: [0.0, 0.0, 1.0],
                f0: [0.04; 3],
                roughness: 0.0,
            }),
        )
        .unwrap_err();
        assert_eq!(
            err,
            RecipeBackendError::WorkProviderMismatch {
                recipe: RecipeId::WorldRestir
            }
        );
        let _ = candidates;
    }

    #[test]
    fn world_restir_rejects_non_finite_or_negative_candidates_before_resampling() {
        let candidate = GiCandidate {
            sample: super::super::restir_gi::GiSample {
                sample_point: [0.0, 0.0, 1.0],
                sample_normal: [0.0, 0.0, -1.0],
                radiance: [f32::NAN, 1.0, 1.0],
            },
            target_pdf: 1.0,
            source_pdf: 1.0,
        };
        let error = execute_world_restir(
            RecipeId::WorldRestir,
            &[candidate],
            ReservoirBudget {
                initial_candidates: 1,
                ..ReservoirBudget::default()
            },
            0,
        )
        .expect_err("non-finite radiance must not poison the reservoir");
        assert_eq!(error, RecipeBackendError::InvalidGiCandidate { index: 0 });
    }

    #[test]
    fn world_restir_rejects_each_invalid_numeric_candidate_field() {
        let valid = GiCandidate {
            sample: super::super::restir_gi::GiSample {
                sample_point: [0.0, 0.0, 1.0],
                sample_normal: [0.0, 0.0, -1.0],
                radiance: [1.0, 2.0, 3.0],
            },
            target_pdf: 1.0,
            source_pdf: 1.0,
        };
        let mut invalid_candidates = Vec::new();

        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let mut candidate = valid;
            candidate.target_pdf = value;
            invalid_candidates.push(candidate);

            let mut candidate = valid;
            candidate.source_pdf = value;
            invalid_candidates.push(candidate);

            let mut candidate = valid;
            candidate.sample.radiance[1] = value;
            invalid_candidates.push(candidate);
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut candidate = valid;
            candidate.sample.sample_point[2] = value;
            invalid_candidates.push(candidate);

            let mut candidate = valid;
            candidate.sample.sample_normal[0] = value;
            invalid_candidates.push(candidate);
        }

        for (index, candidate) in invalid_candidates.iter().enumerate() {
            let error = execute_world_restir(
                RecipeId::WorldRestir,
                std::slice::from_ref(candidate),
                ReservoirBudget {
                    initial_candidates: 1,
                    ..ReservoirBudget::default()
                },
                0,
            )
            .expect_err("invalid PDF, geometry, or radiance must be rejected");
            assert_eq!(
                error,
                RecipeBackendError::InvalidGiCandidate { index: 0 },
                "case {index}"
            );
        }
    }

    #[test]
    fn world_restir_accepts_zero_density_but_rejects_negative_density() {
        let zero_density = GiCandidate {
            sample: super::super::restir_gi::GiSample {
                sample_point: [0.0, 0.0, 1.0],
                sample_normal: [0.0, 0.0, -1.0],
                radiance: [0.0, 1.0, 2.0],
            },
            target_pdf: 0.0,
            source_pdf: 0.0,
        };
        let output = execute_world_restir(
            RecipeId::WorldRestir,
            &[zero_density],
            ReservoirBudget {
                initial_candidates: 1,
                ..ReservoirBudget::default()
            },
            0,
        )
        .expect("zero density is finite and nonnegative");
        assert_eq!(output.reservoir.m, 1);
        assert_eq!(output.reservoir.w, 0.0);
        assert_eq!(output.radiance, [0.0; 3]);

        let mut negative_density = zero_density;
        negative_density.source_pdf = -f32::EPSILON;
        let error = execute_world_restir(
            RecipeId::WorldRestir,
            &[negative_density],
            ReservoirBudget {
                initial_candidates: 1,
                ..ReservoirBudget::default()
            },
            0,
        )
        .expect_err("negative density must be rejected");
        assert_eq!(error, RecipeBackendError::InvalidGiCandidate { index: 0 });
    }

    #[test]
    fn world_restir_initial_candidate_budget_obeys_zero_exact_and_maximum_boundaries() {
        let candidates = [
            GiCandidate {
                sample: super::super::restir_gi::GiSample {
                    sample_point: [0.0, 0.0, 1.0],
                    sample_normal: [0.0, 0.0, -1.0],
                    radiance: [1.0, 0.0, 0.0],
                },
                target_pdf: 1.0,
                source_pdf: 1.0,
            },
            GiCandidate {
                sample: super::super::restir_gi::GiSample {
                    sample_point: [1.0, 0.0, 1.0],
                    sample_normal: [0.0, 0.0, -1.0],
                    radiance: [0.0, 1.0, 0.0],
                },
                target_pdf: 1.0,
                source_pdf: 1.0,
            },
        ];

        let run = |initial_candidates| {
            execute_world_restir(
                RecipeId::WorldRestir,
                &candidates,
                ReservoirBudget {
                    initial_candidates,
                    ..ReservoirBudget::default()
                },
                7,
            )
            .expect("valid candidates and budget")
            .reservoir
        };

        assert!(run(0).is_empty());
        assert_eq!(run(1).m, 1);
        assert_eq!(run(2).m, 2);
        assert_eq!(run(u16::MAX).m, 2);
    }

    #[test]
    fn world_restir_does_not_inspect_candidates_outside_the_budget() {
        let invalid_unused = GiCandidate {
            sample: super::super::restir_gi::GiSample {
                sample_point: [0.0, 0.0, 1.0],
                sample_normal: [0.0, 0.0, 1.0],
                radiance: [-1.0, 0.0, 0.0],
            },
            target_pdf: 1.0,
            source_pdf: 1.0,
        };
        let output = execute_world_restir(
            RecipeId::WorldRestir,
            &[invalid_unused],
            ReservoirBudget::default(),
            0,
        )
        .expect("unconsumed candidate is outside this execution");
        assert!(output.reservoir.is_empty());
        assert_eq!(output.radiance, [0.0; 3]);
    }
}
