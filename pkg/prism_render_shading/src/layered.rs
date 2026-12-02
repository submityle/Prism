//! Directional evaluation of the admitted optical DAG.
//!
//! Terminals keep independent OpenPBR samples and frames. Composition happens
//! per incident direction, before integration over lights. The single-pass
//! layer approximation maps both directions at smooth boundaries, accounts for
//! projected measure/radiance conversion and refracted absorption path lengths.
//! It is not a rough-interface convolution or multiple-scattering integrator.
//! The independent path-traced oracle must remain independent of this module.

use alloc::{collections::BTreeMap, sync::Arc, vec, vec::Vec};
use core::cell::RefCell;
use prism_render_material::{
    directional_parameters::{DirectionalInputValue, DirectionalParameterBlock},
    directional_transport::{DirectionalTransportPlan, TransportOp},
    ClosureSchemaId, OpticalNodeId, OpticalOp, OpticalProgram,
};

use crate::{
    lighting::evaluate_principled_direct_channels_with_budget,
    principled_pre,
    response_output::ResponseOutput,
    vecmath::{add, cross, dot, mix3, mul, mul_scalar, normalize_or, sub},
    DirectLightSample, LobeSampleBudget, PrincipledPre, ShadingFrame, SurfaceSample,
};

#[cfg(test)]
#[path = "../text/unit/layered_interface.rs"]
mod interface_tests;

#[cfg(test)]
#[path = "../text/unit/layered_parameter_blend.rs"]
mod parameter_blend_tests;

#[cfg(test)]
#[path = "../text/unit/layered_coverage.rs"]
mod coverage_tests;

/// A resolved terminal, after its own texture and normal-map sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayeredTerminal {
    pub surface: SurfaceSample,
    /// World-space shading normal of this terminal, independent of other layers.
    pub normal: [f32; 3],
    /// World-space tangent; orthogonalized during preparation.
    pub tangent: [f32; 3],
    /// Remaining one-way beam transport through this terminal, excluding the
    /// explicit Layer interface and medium. This is not a BRDF or coverage.
    pub beam_transmittance: [f32; 3],
}

impl LayeredTerminal {
    /// Convert already-sampled parameters and a world-space terminal frame.
    /// Optical coverage is folded once, after parameter blending; radiance and
    /// beam transport stay unweighted. Full BSDF/frame validation occurs in
    /// `CompiledLayeredResponse::prepare` as for other providers.
    pub fn from_sampled_parameters(
        parameters: &prism_render_material::GpuSurfaceParameters,
        normal: [f32; 3],
        tangent: [f32; 3],
        beam_transmittance: [f32; 3],
    ) -> Result<Self, prism_render_material::OpticalCodegenError> {
        let coverage = prism_render_material::directional_codegen::terminal_geometry_coverage(
            parameters.geometry_opacity,
            parameters.base_color[3],
        )?;
        let mut surface = crate::surface_sample_from_parameters(parameters);
        surface.geometry_opacity = coverage;
        Ok(Self {
            surface,
            normal,
            tangent,
            beam_transmittance,
        })
    }
}

/// One common geometry context; providers resolve each layer's own resources.
#[derive(Clone, Copy, Debug)]
pub struct LayeredShadingContext {
    pub frame: ShadingFrame,
    pub geometry_normal: [f32; 3],
    pub position: [f32; 3],
    pub uv: [f32; 2],
    /// UV derivatives (raster) or explicitly reconstructed ray footprint.
    pub uv_footprint: Option<[[f32; 2]; 2]>,
    /// Area may be supplied independently when directional derivatives are
    /// unavailable. `None` is unknown, never a manufactured zero footprint.
    pub uv_footprint_area: Option<f32>,
}

/// Snapshot-owned terminal sampling. A parameter blend must resolve authored
/// fields first, never interpolate two evaluated lighting responses.
pub trait LayeredSurfaceProvider {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        content_hash: u64,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal>;

    /// `inputs` is the current runtime source/leaf snapshot for a bound
    /// preparation. Resolve its fields before lighting, including nested blends.
    fn parameter_blend(
        &self,
        program: &OpticalProgram,
        node: OpticalNodeId,
        inputs: Option<&DirectionalParameterBlock>,
        context: &LayeredShadingContext,
    ) -> Option<LayeredTerminal>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayeredEvaluationError {
    MissingDependency(OpticalNodeId),
    MissingTerminal(OpticalNodeId),
    InvalidTerminal(OpticalNodeId),
    InvalidContext,
    InvalidLight,
    InvalidResult,
    SampleBudgetExceeded,
    TransportBudgetExceeded,
    WorkspaceMismatch,
    InputLayoutMismatch,
    NotPrepared,
}

impl core::fmt::Display for LayeredEvaluationError {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(out, "layered response evaluation failed: {self:?}")
    }
}
impl core::error::Error for LayeredEvaluationError {}

#[derive(Clone, Copy, Debug)]
enum Op {
    Terminal {
        node: OpticalNodeId,
        schema: ClosureSchemaId,
        hash: u64,
    },
    Parameters(OpticalNodeId),
    Mix {
        a: usize,
        b: usize,
        weight: f32,
        weight_slot: usize,
    },
    Coverage {
        input: usize,
        mask: f32,
        mask_slot: usize,
    },
    Layer {
        top: usize,
        eta: f32,
        absorption: [f32; 3],
        thickness: f32,
        interface_slot: usize,
        medium_slot: usize,
    },
}

/// Dense, dependency-first work compiled once per admitted topology. Node ids
/// are resolved here and do not incur maps, searches or recursion per light.
#[derive(Clone, Debug)]
pub struct CompiledLayeredResponse {
    program: OpticalProgram,
    ops: Arc<[Op]>,
    input_nodes: Arc<[OpticalNodeId]>,
    root: usize,
    transport: Arc<DirectionalTransportPlan>,
    transport_ops: Arc<[usize]>,
    scope_ops: Arc<[Option<usize>]>,
}

#[derive(Clone, Copy, Debug)]
struct SampledTerminal {
    terminal: LayeredTerminal,
    frame: ShadingFrame,
}

#[derive(Clone, Copy, Debug)]
struct PreparedTerminal {
    terminal: LayeredTerminal,
    frame: ShadingFrame,
    pre: PrincipledPre,
}

#[derive(Clone, Copy, Debug, Default)]
struct Value {
    direct: [f32; 3],
    transmission: [f32; 3],
    emission: [f32; 3],
    beam_in: [f32; 3],
    beam_out: [f32; 3],
    coverage: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct ScopeState {
    view: [f32; 3],
    light: [f32; 3],
    exit: [f32; 3],
    entry: [f32; 3],
    view_open: bool,
    light_open: bool,
}

/// Reusable per-worker storage. Preparing a different shading point updates
/// values in place. Neither preparation nor direct evaluation allocates after
/// construction. Workers own distinct workspaces; there is no shared mutex.
pub struct LayeredWorkspace {
    layout: Arc<[Op]>,
    // Per-point coefficients, resolved once during prepare rather than per light.
    ops: Vec<Op>,
    terminals: Vec<Option<SampledTerminal>>,
    values: Vec<Value>,
    normals: Vec<[f32; 3]>,
    contexts: Vec<Option<PreparedTerminal>>,
    scopes: Vec<ScopeState>,
    view: [f32; 3],
    geometry_normal: [f32; 3],
    prepared: bool,
}

impl CompiledLayeredResponse {
    pub fn compile(program: OpticalProgram) -> Result<Self, LayeredEvaluationError> {
        Self::compile_with_transport_budget(program, 64 * 1024)
    }

    /// Finite context-expansion budget. Shared nodes in different optical paths
    /// require distinct evaluations; offline callers may select a larger budget.
    pub fn compile_with_transport_budget(
        program: OpticalProgram,
        max_evaluations: usize,
    ) -> Result<Self, LayeredEvaluationError> {
        let mut indices = BTreeMap::new();
        let mut ops = Vec::new();
        let nodes: BTreeMap<_, _> = program.nodes().iter().map(|n| (n.id, &n.op)).collect();
        // A parameter blend resolves its own authored payload. Its source
        // leaves are not separate BSDFs unless another response edge uses them.
        let mut active = alloc::collections::BTreeSet::new();
        let mut pending = vec![program.root()];
        while let Some(id) = pending.pop() {
            if !active.insert(id) {
                continue;
            }
            match nodes.get(&id).copied() {
                Some(OpticalOp::Mix { a, b, .. }) => pending.extend([*a, *b]),
                Some(OpticalOp::Layer { top, bottom, .. }) => pending.extend([*top, *bottom]),
                Some(OpticalOp::Coverage { surface, .. }) => pending.push(*surface),
                _ => {}
            }
        }
        // Match the parameter layout's source order, including shared sources.
        // Only compilation resolves node ids; preparation uses these dense slots.
        let mut input_nodes = Vec::new();
        let mut input_indices = BTreeMap::new();
        for node in program.nodes() {
            if matches!(
                node.op,
                OpticalOp::ScalarConstant { .. }
                    | OpticalOp::CoverageConstant { .. }
                    | OpticalOp::Interface { .. }
                    | OpticalOp::Medium { .. }
            ) {
                input_indices.insert(node.id, input_nodes.len());
                input_nodes.push(node.id);
            }
        }
        let input_slot = |id| {
            input_indices
                .get(&id)
                .copied()
                .ok_or(LayeredEvaluationError::MissingDependency(id))
        };
        for node in program.nodes() {
            let index = |id| {
                indices
                    .get(&id)
                    .copied()
                    .ok_or(LayeredEvaluationError::MissingDependency(id))
            };
            if !active.contains(&node.id) {
                continue;
            }
            let scalar = |id| match nodes.get(&id).copied() {
                Some(
                    OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value },
                ) => Ok(*value),
                _ => Err(LayeredEvaluationError::MissingDependency(id)),
            };
            let op = match node.op {
                OpticalOp::SurfaceClosure {
                    schema,
                    content_hash,
                } => Op::Terminal {
                    node: node.id,
                    schema,
                    hash: content_hash,
                },
                OpticalOp::ParameterBlend { .. } => Op::Parameters(node.id),
                OpticalOp::Mix { a, b, weight } => Op::Mix {
                    a: index(a)?,
                    b: index(b)?,
                    weight: scalar(weight)?,
                    weight_slot: input_slot(weight)?,
                },
                OpticalOp::Coverage { surface, mask } => Op::Coverage {
                    input: index(surface)?,
                    mask: scalar(mask)?,
                    mask_slot: input_slot(mask)?,
                },
                OpticalOp::Layer {
                    top,
                    bottom,
                    interface,
                    medium,
                } => {
                    let Some(OpticalOp::Interface { eta_a, eta_b }) =
                        nodes.get(&interface).copied()
                    else {
                        return Err(LayeredEvaluationError::MissingDependency(interface));
                    };
                    let Some(OpticalOp::Medium {
                        absorption,
                        thickness,
                    }) = nodes.get(&medium).copied()
                    else {
                        return Err(LayeredEvaluationError::MissingDependency(medium));
                    };
                    let eta = eta_b / eta_a;
                    if !eta.is_finite() || eta <= 0.0 {
                        return Err(LayeredEvaluationError::InvalidContext);
                    }
                    let _ = index(bottom)?;
                    Op::Layer {
                        top: index(top)?,
                        eta,
                        absorption: *absorption,
                        thickness: *thickness,
                        interface_slot: input_slot(interface)?,
                        medium_slot: input_slot(medium)?,
                    }
                }
                _ => continue,
            };
            indices.insert(node.id, ops.len());
            ops.push(op);
        }
        let transport =
            DirectionalTransportPlan::compile(&program, max_evaluations).map_err(|error| {
                match error {
                    prism_render_material::OpticalCodegenError::SourceTooLarge => {
                        LayeredEvaluationError::TransportBudgetExceeded
                    }
                    _ => LayeredEvaluationError::InvalidContext,
                }
            })?;
        let transport_ops = transport
            .nodes
            .iter()
            .map(|n| indices[&program.nodes()[n.source].id])
            .collect::<Vec<_>>();
        let scope_ops = transport
            .scopes
            .iter()
            .map(|scope| {
                scope
                    .layer
                    .map(|source| indices[&program.nodes()[source].id])
            })
            .collect::<Vec<_>>();
        let root = transport.root;
        Ok(Self {
            program,
            ops: ops.into(),
            input_nodes: input_nodes.into(),
            root,
            transport: Arc::new(transport),
            transport_ops: transport_ops.into(),
            scope_ops: scope_ops.into(),
        })
    }

    pub fn program(&self) -> &OpticalProgram {
        &self.program
    }

    pub fn workspace(&self) -> LayeredWorkspace {
        LayeredWorkspace {
            layout: self.ops.clone(),
            ops: self.ops.to_vec(),
            terminals: vec![None; self.ops.len()],
            values: vec![Value::default(); self.transport.nodes.len()],
            normals: vec![[0.0; 3]; self.ops.len()],
            contexts: vec![None; self.transport.nodes.len()],
            scopes: vec![ScopeState::default(); self.transport.scopes.len()],
            view: [0.0; 3],
            geometry_normal: [0.0; 3],
            prepared: false,
        }
    }

    /// All sampling must succeed before the workspace becomes executable.
    /// A failed update invalidates the previous point rather than reusing it.
    /// This static path restores authored optical defaults after runtime use.
    pub fn prepare<P: LayeredSurfaceProvider + ?Sized>(
        &self,
        workspace: &mut LayeredWorkspace,
        provider: &P,
        context: &LayeredShadingContext,
    ) -> Result<(), LayeredEvaluationError> {
        self.prepare_inner(workspace, provider, context, None)
    }

    /// Snapshot runtime scalar, coverage, interface and medium inputs into an
    /// existing workspace. Terminals still come from the sampling provider.
    /// The block must belong to this exact authored program, even if another
    /// program has the same executable layout hash. Failure clears preparation.
    /// No block is retained: edits take effect on the next preparation only.
    pub fn prepare_with_inputs<P: LayeredSurfaceProvider + ?Sized>(
        &self,
        workspace: &mut LayeredWorkspace,
        provider: &P,
        context: &LayeredShadingContext,
        inputs: &DirectionalParameterBlock,
    ) -> Result<(), LayeredEvaluationError> {
        self.prepare_inner(workspace, provider, context, Some(inputs))
    }

    fn prepare_inner<P: LayeredSurfaceProvider + ?Sized>(
        &self,
        workspace: &mut LayeredWorkspace,
        provider: &P,
        context: &LayeredShadingContext,
        inputs: Option<&DirectionalParameterBlock>,
    ) -> Result<(), LayeredEvaluationError> {
        workspace.prepared = false;
        if !Arc::ptr_eq(&workspace.layout, &self.ops) {
            return Err(LayeredEvaluationError::WorkspaceMismatch);
        }
        if let Some(inputs) = inputs {
            if !inputs.layout().matches(&self.program)
                || inputs.inputs().len() != self.input_nodes.len()
                || inputs.layout().inputs().len() != self.input_nodes.len()
                || inputs
                    .layout()
                    .inputs()
                    .iter()
                    .zip(self.input_nodes.iter())
                    .any(|(slot, node)| slot.node != *node)
            {
                return Err(LayeredEvaluationError::InputLayoutMismatch);
            }
        }
        if !finite3(context.position)
            || !finite3(context.frame.view)
            || !finite3(context.geometry_normal)
            || dot(context.geometry_normal, context.geometry_normal) < 1.0e-12
            || dot(context.frame.view, context.frame.view) < 1.0e-12
            || !context.uv.iter().all(|v| v.is_finite())
            || context
                .uv_footprint
                .is_some_and(|d| !d.iter().flatten().all(|v| v.is_finite()))
            || context
                .uv_footprint_area
                .is_some_and(|a| !a.is_finite() || a < 0.0)
        {
            return Err(LayeredEvaluationError::InvalidContext);
        }
        workspace.ops.copy_from_slice(&self.ops);
        if let Some(inputs) = inputs {
            // The block's setters already admit the physical ranges. Check the
            // expected source types here before making the workspace executable.
            let inputs = inputs.inputs();
            for op in &mut workspace.ops {
                match op {
                    Op::Mix {
                        weight,
                        weight_slot,
                        ..
                    } => {
                        let DirectionalInputValue::Scalar(value) = inputs[*weight_slot] else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        *weight = value;
                    }
                    Op::Coverage {
                        mask, mask_slot, ..
                    } => {
                        let DirectionalInputValue::Coverage(value) = inputs[*mask_slot] else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        *mask = value;
                    }
                    Op::Layer {
                        eta,
                        absorption,
                        thickness,
                        interface_slot,
                        medium_slot,
                        ..
                    } => {
                        let DirectionalInputValue::Interface { eta_a, eta_b } =
                            inputs[*interface_slot]
                        else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        let DirectionalInputValue::Medium {
                            absorption: value,
                            thickness: depth,
                        } = inputs[*medium_slot]
                        else {
                            return Err(LayeredEvaluationError::InputLayoutMismatch);
                        };
                        *eta = eta_b / eta_a;
                        *absorption = value;
                        *thickness = depth;
                    }
                    _ => {}
                }
            }
        }
        workspace.view = normalize_or(context.frame.view, [0.0; 3]);
        workspace.geometry_normal = normalize_or(context.geometry_normal, [0.0; 3]);
        for (index, op) in self.ops.iter().enumerate() {
            let resolved = match op {
                Op::Terminal { node, schema, hash } => {
                    Some((*node, provider.terminal(*schema, *hash, context)))
                }
                Op::Parameters(node) => Some((
                    *node,
                    provider.parameter_blend(&self.program, *node, inputs, context),
                )),
                _ => None,
            };
            if let Some((node, terminal)) = resolved {
                let terminal = terminal.ok_or(LayeredEvaluationError::MissingTerminal(node))?;
                validate_terminal(terminal)
                    .map_err(|()| LayeredEvaluationError::InvalidTerminal(node))?;
                let n = normalize_or(terminal.normal, [0.0; 3]);
                let t = normalize_or(
                    sub(terminal.tangent, mul_scalar(n, dot(terminal.tangent, n))),
                    [0.0; 3],
                );
                if dot(t, t) < 0.5 {
                    return Err(LayeredEvaluationError::InvalidTerminal(node));
                }
                let frame = ShadingFrame {
                    normal: n,
                    view: workspace.view,
                    tangent: t,
                    bitangent: cross(n, t),
                };
                workspace.terminals[index] = Some(SampledTerminal { terminal, frame });
            }
        }
        // Boundary frames are geometry/parameter values, independent of view.
        for (index, op) in workspace.ops.iter().enumerate() {
            workspace.normals[index] = match *op {
                Op::Terminal { .. } | Op::Parameters(_) => {
                    workspace.terminals[index].unwrap().frame.normal
                }
                Op::Mix { a, b, weight, .. } => {
                    if weight == 0.0 {
                        workspace.normals[a]
                    } else if weight == 1.0 {
                        workspace.normals[b]
                    } else {
                        workspace.geometry_normal
                    }
                }
                Op::Coverage { input, .. } => workspace.normals[input],
                Op::Layer { top, .. } => workspace.normals[top],
            };
        }
        workspace.scopes[0] = ScopeState {
            view: workspace.view,
            view_open: true,
            exit: [1.0; 3],
            ..Default::default()
        };
        for (scope_index, scope) in self.transport.scopes.iter().enumerate().skip(1) {
            let parent = workspace.scopes[scope.parent];
            let Op::Layer {
                top,
                eta,
                absorption,
                thickness,
                ..
            } = workspace.ops[self.scope_ops[scope_index].unwrap()]
            else {
                unreachable!()
            };
            let mapped = map_interface(
                parent.view,
                workspace.normals[top],
                eta,
                absorption,
                thickness,
            )?;
            workspace.scopes[scope_index] = ScopeState {
                view: mapped.direction,
                exit: mul_scalar(mapped.beam, mapped.inverse_eta_sq),
                view_open: parent.view_open && mapped.open,
                ..Default::default()
            };
        }
        for (index, node) in self.transport.nodes.iter().enumerate() {
            if matches!(node.op, TransportOp::Terminal) {
                let sampled = workspace.terminals[self.transport_ops[index]].unwrap();
                let frame = ShadingFrame {
                    view: workspace.scopes[node.scope].view,
                    ..sampled.frame
                };
                workspace.contexts[index] = Some(PreparedTerminal {
                    terminal: sampled.terminal,
                    frame,
                    pre: principled_pre(&sampled.terminal.surface, &frame),
                });
            }
        }
        workspace.prepared = true;
        Ok(())
    }

    /// Evaluates one analytic or sampled incident direction. Radiance remains
    /// linear and unpremultiplied; geometric coverage is returned separately.
    /// Emission is not repeated for each light and is obtained via `emission`.
    pub fn evaluate_direct(
        &self,
        workspace: &mut LayeredWorkspace,
        light: DirectLightSample,
        budget: &LobeSampleBudget,
    ) -> Result<ResponseOutput, LayeredEvaluationError> {
        self.check_workspace(workspace)?;
        if !finite3(light.direction)
            || dot(light.direction, light.direction) < 1.0e-12
            || !nonnegative3(light.illuminance)
            || !light.visibility.is_finite()
            || !(0.0..=1.0).contains(&light.visibility)
        {
            return Err(LayeredEvaluationError::InvalidLight);
        }
        let direction = normalize_or(light.direction, workspace.geometry_normal);
        self.evaluate_values(
            workspace,
            Some(DirectLightSample { direction, ..light }),
            budget,
        )?;
        let result = workspace.values[self.root];
        Ok(ResponseOutput {
            direct: result.direct,
            transmission: result.transmission,
            alpha: result.coverage,
            ..Default::default()
        })
    }

    /// Sources cross overlying media once on their way to the view. Calling
    /// this separately avoids adding emission once per incident light.
    pub fn emission(
        &self,
        workspace: &mut LayeredWorkspace,
        budget: &LobeSampleBudget,
    ) -> Result<ResponseOutput, LayeredEvaluationError> {
        self.check_workspace(workspace)?;
        self.evaluate_values(workspace, None, budget)?;
        let value = workspace.values[self.root];
        Ok(ResponseOutput {
            emission: value.emission,
            alpha: value.coverage,
            ..Default::default()
        })
    }

    /// Integrates a bounded set of directional/point/area/environment samples
    /// supplied by the lighting integrator. Samples must already contain their
    /// estimator weights. Emission is evaluated once even for an empty set.
    pub fn integrate_direct_samples(
        &self,
        workspace: &mut LayeredWorkspace,
        samples: impl IntoIterator<Item = DirectLightSample>,
        max_samples: usize,
        budget: &LobeSampleBudget,
    ) -> Result<ResponseOutput, LayeredEvaluationError> {
        let mut output = self.emission(workspace, budget)?;
        for (index, sample) in samples.into_iter().enumerate() {
            if index >= max_samples {
                return Err(LayeredEvaluationError::SampleBudgetExceeded);
            }
            let value = self.evaluate_direct(workspace, sample, budget)?;
            output.direct = add(output.direct, value.direct);
            output.transmission = add(output.transmission, value.transmission);
        }
        if !nonnegative3(output.direct) || !nonnegative3(output.transmission) {
            return Err(LayeredEvaluationError::InvalidResult);
        }
        Ok(output)
    }

    fn check_workspace(&self, workspace: &LayeredWorkspace) -> Result<(), LayeredEvaluationError> {
        if !Arc::ptr_eq(&workspace.layout, &self.ops) {
            return Err(LayeredEvaluationError::WorkspaceMismatch);
        }
        if !workspace.prepared {
            return Err(LayeredEvaluationError::NotPrepared);
        }
        Ok(())
    }

    fn evaluate_values(
        &self,
        workspace: &mut LayeredWorkspace,
        light: Option<DirectLightSample>,
        budget: &LobeSampleBudget,
    ) -> Result<(), LayeredEvaluationError> {
        if let Some(light) = light {
            workspace.scopes[0].light = light.direction;
            workspace.scopes[0].light_open = true;
            workspace.scopes[0].entry = [1.0; 3];
            for (index, scope) in self.transport.scopes.iter().enumerate().skip(1) {
                let parent = workspace.scopes[scope.parent];
                let Op::Layer {
                    top,
                    eta,
                    absorption,
                    thickness,
                    ..
                } = workspace.ops[self.scope_ops[index].unwrap()]
                else {
                    unreachable!()
                };
                let mapped = map_interface(
                    parent.light,
                    workspace.normals[top],
                    eta,
                    absorption,
                    thickness,
                )?;
                workspace.scopes[index].light = mapped.direction;
                workspace.scopes[index].light_open = parent.light_open && mapped.open;
                workspace.scopes[index].entry = mul_scalar(mapped.beam, mapped.angular_ratio);
            }
        }
        for (index, node) in self.transport.nodes.iter().enumerate() {
            let source = self.transport_ops[index];
            let scope = workspace.scopes[node.scope];
            let value = match node.op {
                TransportOp::Terminal => {
                    let prepared =
                        workspace.contexts[index].ok_or(LayeredEvaluationError::NotPrepared)?;
                    let terminal = prepared.terminal;
                    let mut value = Value {
                        beam_in: terminal.beam_transmittance,
                        beam_out: terminal.beam_transmittance,
                        coverage: terminal.surface.geometry_opacity,
                        emission: if scope.view_open {
                            terminal.surface.emissive
                        } else {
                            [0.0; 3]
                        },
                        ..Default::default()
                    };
                    if let Some(light) = light.filter(|_| scope.view_open && scope.light_open) {
                        let light = DirectLightSample {
                            direction: scope.light,
                            ..light
                        };
                        // Prevent a perturbed layer normal from leaking reflected light
                        // through the back of the actual geometry.
                        let mut channels = evaluate_principled_direct_channels_with_budget(
                            terminal.surface,
                            prepared.frame,
                            light,
                            &prepared.pre,
                            budget,
                        );
                        if dot(light.direction, workspace.geometry_normal) <= 0.0
                            || dot(scope.view, workspace.geometry_normal) <= 0.0
                        {
                            channels.direct = [0.0; 3];
                        }
                        value.direct = channels.direct;
                        value.transmission = channels.transmission;
                    }
                    value
                }
                TransportOp::Mix { a, b } => {
                    let Op::Mix { weight, .. } = workspace.ops[source] else {
                        unreachable!()
                    };
                    let a = workspace.values[a];
                    let b = workspace.values[b];
                    Value {
                        direct: mix3(a.direct, b.direct, weight),
                        transmission: mix3(a.transmission, b.transmission, weight),
                        emission: mix3(a.emission, b.emission, weight),
                        beam_in: mix3(a.beam_in, b.beam_in, weight),
                        beam_out: mix3(a.beam_out, b.beam_out, weight),
                        coverage: a.coverage * (1.0 - weight) + b.coverage * weight,
                    }
                }
                TransportOp::Coverage { input } => {
                    let Op::Coverage { mask, .. } = workspace.ops[source] else {
                        unreachable!()
                    };
                    Value {
                        coverage: workspace.values[input].coverage * mask,
                        ..workspace.values[input]
                    }
                }
                TransportOp::Layer {
                    top,
                    bottom,
                    bottom_scope,
                } => {
                    let top = workspace.values[top];
                    let bottom = workspace.values[bottom];
                    let outgoing = workspace.scopes[bottom_scope].exit;
                    let incoming = light.map_or([1.0; 3], |_| workspace.scopes[bottom_scope].entry);
                    let entry = mul(top.beam_in, incoming);
                    let exit = mul(top.beam_out, outgoing);
                    let round_trip = mul(entry, exit);
                    Value {
                        direct: add(top.direct, mul(round_trip, bottom.direct)),
                        transmission: add(top.transmission, mul(round_trip, bottom.transmission)),
                        emission: add(top.emission, mul(exit, bottom.emission)),
                        beam_in: mul(entry, bottom.beam_in),
                        beam_out: mul(exit, bottom.beam_out),
                        coverage: top.coverage * bottom.coverage,
                    }
                }
            };
            if !nonnegative3(value.direct)
                || !nonnegative3(value.transmission)
                || !nonnegative3(value.emission)
                || !value.coverage.is_finite()
                || !(0.0..=1.0).contains(&value.coverage)
            {
                return Err(LayeredEvaluationError::InvalidResult);
            }
            workspace.values[index] = value;
        }
        Ok(())
    }
}

/// CPU resolve adapter for analytic directional and punctual illumination.
/// Other incident fields require the lighting owner's sampling/integration
/// policy, so this adapter rejects them instead of silently omitting energy.
/// It can be installed in `CpuResponseRegistry` for an admitted program; this
/// does not establish equivalence with that program's GPU executable.
pub struct AnalyticLayeredCpuResponse<P> {
    program: CompiledLayeredResponse,
    provider: P,
    workspace: RefCell<LayeredWorkspace>,
    budget: LobeSampleBudget,
    max_lights: usize,
}

fn geometry_uv_footprint(
    geometry: &crate::SurfaceSampleGeometry,
) -> Result<Option<[[f32; 2]; 2]>, LayeredEvaluationError> {
    if !geometry.uv_gradients.iter().all(|value| value.is_finite()) {
        return Err(LayeredEvaluationError::InvalidContext);
    }
    match geometry.gradients_valid {
        0 => Ok(None),
        1 => {
            let [dxu, dxv, dyu, dyv] = geometry.uv_gradients;
            Ok(Some([[dxu, dxv], [dyu, dyv]]))
        }
        _ => Err(LayeredEvaluationError::InvalidContext),
    }
}

impl<P: LayeredSurfaceProvider> AnalyticLayeredCpuResponse<P> {
    pub fn new(
        program: CompiledLayeredResponse,
        provider: P,
        budget: LobeSampleBudget,
        max_lights: usize,
    ) -> Self {
        let workspace = RefCell::new(program.workspace());
        Self {
            program,
            provider,
            workspace,
            budget,
            max_lights,
        }
    }
}

impl<P: LayeredSurfaceProvider> crate::CpuResponseEvaluator for AnalyticLayeredCpuResponse<P> {
    fn evaluate(
        &self,
        context: crate::CpuResponseContext<'_>,
    ) -> Result<ResponseOutput, crate::CpuResponseError> {
        let lighting = context.lighting;
        if !lighting.area.is_empty()
            || lighting.image_based.is_some()
            || lighting.ambient != [0.0; 3]
            || !context.uv_footprint_area.is_finite()
            || context.uv_footprint_area < 0.0
            || lighting
                .directional
                .len()
                .checked_add(lighting.punctual.len())
                .is_none_or(|n| n > self.max_lights)
        {
            return Err(crate::CpuResponseError::EvaluationFailed);
        }
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| crate::CpuResponseError::EvaluationFailed)?;
        let geometry = LayeredShadingContext {
            frame: context.frame,
            geometry_normal: context.geometry.normal,
            position: context.position,
            uv: context.geometry.uv,
            uv_footprint: geometry_uv_footprint(&context.geometry)
                .map_err(|_| crate::CpuResponseError::EvaluationFailed)?,
            uv_footprint_area: (context.uv_footprint_area > 0.0)
                .then_some(context.uv_footprint_area),
        };
        self.program
            .prepare(&mut workspace, &self.provider, &geometry)
            .map_err(|_| crate::CpuResponseError::EvaluationFailed)?;
        let samples = lighting
            .directional
            .iter()
            .map(|l| DirectLightSample {
                direction: l.direction,
                illuminance: l.illuminance,
                visibility: l.visibility,
            })
            .chain(
                lighting
                    .punctual
                    .iter()
                    .filter_map(|l| l.sample(context.position)),
            );
        self.program
            .integrate_direct_samples(&mut workspace, samples, self.max_lights, &self.budget)
            .map_err(|_| crate::CpuResponseError::EvaluationFailed)
    }
}

#[derive(Clone, Copy)]
struct InterfaceMapping {
    direction: [f32; 3],
    beam: [f32; 3],
    inverse_eta_sq: f32,
    angular_ratio: f32,
    open: bool,
}

// Directions point away from the scattering point, on either side of the
// virtual boundary. Incoming irradiance changes by cos_i/cos_t; outgoing
// radiance changes by 1/eta². Keeping these factors separate avoids applying
// a power transmittance as a BRDF or losing the solid-angle Jacobian.
fn map_interface(
    direction: [f32; 3],
    normal: [f32; 3],
    eta: f32,
    absorption: [f32; 3],
    thickness: f32,
) -> Result<InterfaceMapping, LayeredEvaluationError> {
    let cosine = dot(direction, normal).min(1.0);
    let mut mapping = InterfaceMapping {
        direction: normal,
        beam: [0.0; 3],
        inverse_eta_sq: 1.0,
        angular_ratio: 0.0,
        open: false,
    };
    if cosine <= 0.0 {
        return Ok(mapping);
    }
    let inverse_eta = 1.0 / eta;
    let inverse_eta_sq = inverse_eta * inverse_eta;
    if !inverse_eta_sq.is_finite() || inverse_eta_sq == 0.0 {
        return Err(LayeredEvaluationError::InvalidContext);
    }
    let sin2_t = (1.0 - cosine * cosine) * inverse_eta_sq;
    if sin2_t >= 1.0 {
        return Ok(mapping);
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let angular_ratio = cosine / cos_t;
    let refracted = add(
        mul_scalar(sub(direction, mul_scalar(normal, cosine)), inverse_eta),
        mul_scalar(normal, cos_t),
    );
    if !angular_ratio.is_finite() || !finite3(refracted) || dot(refracted, refracted) < 1e-12 {
        return Err(LayeredEvaluationError::InvalidResult);
    }
    mapping.direction = normalize_or(refracted, normal);
    mapping.beam = interface_beam(cosine, eta, absorption, thickness);
    mapping.inverse_eta_sq = inverse_eta_sq;
    mapping.angular_ratio = angular_ratio;
    mapping.open = true;
    Ok(mapping)
}

/// One-way power transmission. The explicit eta ratio belongs to this Layer
/// boundary; callers must not encode the same interface again in the beam
/// coefficient. Total internal reflection closes the path before division.
fn interface_beam(cosine: f32, eta: f32, absorption: [f32; 3], thickness: f32) -> [f32; 3] {
    if cosine <= 0.0 {
        return [0.0; 3];
    }
    let cosine = cosine.min(1.0);
    let sin2_t = (1.0 - cosine * cosine) / (eta * eta);
    if sin2_t >= 1.0 {
        return [0.0; 3];
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    // This is an arbitrary two-sided IOR ratio. The OpenPBR surface helper
    // clamps its material IOR above one and is invalid for an exiting medium.
    let rs = (cosine - eta * cos_t) / (cosine + eta * cos_t).max(1.0e-6);
    let rp = (eta * cosine - cos_t) / (eta * cosine + cos_t).max(1.0e-6);
    let transmission = 1.0 - 0.5 * (rs * rs + rp * rp);
    core::array::from_fn(|c| {
        transmission * prism_math::ops::exp(-absorption[c] * thickness / cos_t.max(1.0e-6))
    })
}

fn finite3(value: [f32; 3]) -> bool {
    value.into_iter().all(f32::is_finite)
}
fn nonnegative3(value: [f32; 3]) -> bool {
    value.into_iter().all(|v| v.is_finite() && v >= 0.0)
}

fn validate_terminal(terminal: LayeredTerminal) -> Result<(), ()> {
    let s = terminal.surface;
    let colors = [
        s.base_color,
        s.specular_color,
        s.transmission_color,
        s.transmission_scatter,
        s.emissive,
        s.coat_color,
        s.fuzz_color,
        s.subsurface_color,
        s.subsurface_radius_scale,
    ];
    let scalars = [
        s.base_weight,
        s.diffuse_roughness,
        s.metallic,
        s.perceptual_roughness,
        s.specular_weight,
        s.specular_ior,
        s.transmission,
        s.index_of_refraction,
        s.dispersion,
        s.thin_walled,
        s.geometry_opacity,
        s.transmission_scatter_anisotropy,
        s.transmission_dispersion_abbe_number,
        s.coat_darkening,
        s.scatter_anisotropy,
        s.ambient_occlusion,
        s.clearcoat,
        s.clearcoat_roughness,
        s.coat_ior,
        s.coat_roughness_anisotropy,
        s.sheen,
        s.fuzz_roughness,
        s.subsurface,
        s.subsurface_radius,
        s.thickness,
        s.anisotropy,
        s.anisotropy_rotation,
        s.normal_variance,
        s.iridescence,
        s.iridescence_thickness_nm,
        s.iridescence_ior,
        s.glint_weight,
        s.glint_roughness,
        s.glint_density,
        s.glint_bin_half_width,
        s.glint_state,
        s.glint_cell[0],
        s.glint_cell[1],
        s.glint_footprint_area,
    ];
    if colors.into_iter().all(nonnegative3)
        && scalars.into_iter().all(f32::is_finite)
        && [
            s.coat_normal,
            s.coat_tangent,
            terminal.normal,
            terminal.tangent,
        ]
        .into_iter()
        .all(finite3)
        && dot(terminal.normal, terminal.normal) > 1.0e-12
        && dot(terminal.tangent, terminal.tangent) > 1.0e-12
        && terminal
            .beam_transmittance
            .into_iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(&v))
        && (0.0..=1.0).contains(&s.geometry_opacity)
        && s.specular_ior > 0.0
        && s.index_of_refraction > 0.0
    {
        Ok(())
    } else {
        Err(())
    }
}

#[cfg(test)]
mod tests;
