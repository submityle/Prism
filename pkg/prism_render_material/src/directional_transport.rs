//! Context-specialized evaluation of an optical DAG.
//!
//! Texture/parameter nodes stay shared. A closure is evaluated once per optical
//! path because crossing an interface changes its directions. Compilation uses
//! an explicit stack and a caller-owned finite work budget, never recursion.
//! Linear layer stacks receive the full eight GGX lobes per rough interface
//! because codegen emits them as runtime loops; general DAGs retain a bounded
//! static branch allocation.

use crate::{OpticalCodegenError, OpticalNodeId, OpticalOp, OpticalProgram};
use crate::rough_transport::ROUGH_LOBE_COUNT;
use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};

/// A static response operation; indices address preceding evaluation nodes.
#[derive(Clone, Copy, Debug)]
pub enum TransportOp {
    /// Evaluate a sampled terminal in this node's direction context.
    Terminal,
    /// Area mixture of two responses in the same direction context.
    Mix { a: usize, b: usize },
    /// Geometric coverage, which does not alter radiance or directions.
    Coverage { input: usize },
    /// Bottom response uses a distinct refracted context.
    ///
    /// `previous` links the branches of one rough Layer: the first branch
    /// contributes the top response, and each later branch adds one more GGX
    /// lobe contribution from the same top response.
    Layer {
        top: usize,
        bottom: usize,
        bottom_scope: usize,
        previous: Option<usize>,
    },
}

/// One evaluation of a source response under a particular interface path.
#[derive(Clone, Copy, Debug)]
pub struct TransportNode {
    /// Canonical source-node index, used for shared sampled parameters.
    pub source: usize,
    /// Direction context used by this evaluation.
    pub scope: usize,
    /// Static dependency-first operation.
    pub op: TransportOp,
}

/// A direction context produced by entering a Layer's bottom branch.
#[derive(Clone, Copy, Debug)]
pub struct TransportScope {
    /// Parent direction context; the exterior context is index zero.
    pub parent: usize,
    /// Canonical source index of the Layer crossed, or None for the exterior.
    pub layer: Option<usize>,
    /// Probability weight of this GGX lobe (one for smooth interfaces).
    pub lobe_weight: f32,
    /// Branch index in `0..branch_count`.
    pub branch: usize,
    /// Total number of GGX branches of the crossed interface.
    ///
    /// Rough-capable interfaces in a linear layer stack receive the full
    /// `ROUGH_LOBE_COUNT` (eight) branches; general DAGs receive a
    /// deterministic budgeted branch count in the CPU plan (see
    /// `DirectionalTransportPlan::interface_lobes`, one of `1`, `2`, `4`, `8`).
    /// Codegen follows the same allocation: the emitted `layer_b*`/`layer_lb*`
    /// loops iterate exactly `branch_count` times and a budgeted interface
    /// recomputes the CPU strided sample coordinates `(index + 0.5) / count`
    /// instead of reading the baked eight-lobe table. The lobe normals are
    /// evaluated at runtime from the interface roughness input.
    pub branch_count: usize,
}

// Budgets below bound the **CPU transport plan**, not the generated WGSL.
//
// Codegen emits one runtime branch loop per rough-capable interface, so the
// generated text is linear in the number of (node, scope) pairs and never in the
// product of branch counts. The plan is still expanded (one scope per branch)
// because it doubles as the CPU reference and as the input of the compile-cost
// report, so these limits keep that expansion bounded.
//
// Cost-report mapping (`prism_render_shading::layered::LayeredTransportCost` is
// compiled by the CPU evaluator, which this crate cannot change):
//
// | CPU cost field         | CPU meaning                                   | DAG loop counterpart |
// |------------------------|-----------------------------------------------|----------------------|
// | `operations`           | active evaluation ops                         | one emitted statement group per distinct (node, scope) |
// | `transport_nodes`      | expanded nodes, every rough branch enumerated | `plan.nodes.len()`: one node per (node, scope), the branch dimension is a runtime loop |
// | `transport_scopes`     | expanded scopes, one per rough branch         | `plan.scopes.len()`: one scope per interface crossing |
// | `terminal_evaluations` | terminal evaluations in the expansion         | number of `prism_layer_prepare(` calls, i.e. one per terminal |
// | `leaf_branches`        | max product of branch counts along one path   | `interface_lobes` product for the CPU reference; the GPU pays 8 loop iterations, not 8 copies of text |
//
// One divergence remains and is deliberate: the CPU plan still enumerates one
// scope per branch combination (measured on a rough two/three/four/five layer
// stack: 73 / 585 / 4 681 / 37 449 scopes), so its cost report grows like
// `8^N`. The generated WGSL grows linearly (about 7 KiB of transport text per
// layer) because the branch index is a loop variable there. Making the plan
// itself lazy would change the CPU evaluator in `prism_render_shading`, which is
// outside this crate's contract; until then, read `transport_scopes` and
// `transport_nodes` as reference-expansion cost, not as GPU cost.
//
/// Hard bound on the number of scopes in a budgeted general-DAG plan.
pub const MAX_EXPANDED_SCOPES: usize = 20;
/// Maximum product of rough interface branch counts along one optical path for
/// the budgeted general-DAG CPU plan.
pub const MAX_LEAF_BRANCHES: u64 = 8;
/// Maximum number of expanded transport nodes for a general-DAG CPU plan.
///
/// This used to bound generated WGSL because a general DAG was lowered to one
/// branch per node. The runtime loop emitter removed that coupling: a general
/// DAG emits one loop body per (node, scope) pair, so the cap only keeps the
/// reference expansion (and the cost report derived from it) finite.
pub const MAX_STATIC_EXPANDED_NODES: usize = 18;

/// One layer of a linear layer stack, outermost first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearLayer {
    /// The `Layer` node.
    pub layer: OpticalNodeId,
    /// The terminal surface closure directly above the interface.
    pub top: OpticalNodeId,
    /// The dielectric interface crossed by this layer.
    pub interface: OpticalNodeId,
    /// The absorbing medium between the interface and the next layer.
    pub medium: OpticalNodeId,
}

/// A linear chain of layers that the loop code generator can emit without
/// expanding one scope per micro-facet path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearLayerStack {
    /// Layers ordered from the exterior (root side) to the substrate.
    pub layers: Vec<LinearLayer>,
    /// The terminal closure below the innermost layer.
    pub substrate: OpticalNodeId,
}

/// Detect the linear stack shape produced by layer-stack authoring: a chain of
/// `Layer` nodes whose top is a terminal and whose bottom is the next `Layer`
/// (or the substrate terminal). Shared interfaces/mediums/terminals are
/// allowed; any Mix, Coverage, or non-terminal top/bottom makes the stack
/// non-linear and returns `None` so the bounded static expansion fallback is
/// used.
pub fn linear_layer_stack(program: &OpticalProgram) -> Option<LinearLayerStack> {
    let nodes = program.nodes();
    let find = |id| nodes.iter().position(|node| node.id == id);
    let is_terminal = |id| {
        find(id).is_some_and(|index| {
            matches!(
                nodes[index].op,
                OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. }
            )
        })
    };
    let mut layers = Vec::new();
    let mut current = program.root();
    loop {
        let index = find(current)?;
        let OpticalOp::Layer {
            top,
            bottom,
            interface,
            medium,
        } = nodes[index].op
        else {
            return None;
        };
        if !is_terminal(top) {
            return None;
        }
        if !matches!(
            nodes[find(interface)?].op,
            OpticalOp::Interface { .. }
        ) || !matches!(nodes[find(medium)?].op, OpticalOp::Medium { .. })
        {
            return None;
        }
        layers.push(LinearLayer {
            layer: current,
            top,
            interface,
            medium,
        });
        if is_terminal(bottom) {
            return Some(LinearLayerStack {
                layers,
                substrate: bottom,
            });
        }
        current = bottom;
    }
}

/// Finite compile-time plan. Source IDs never influence emitted ordering.
#[derive(Clone, Debug)]
pub struct DirectionalTransportPlan {
    /// Dependencies precede their consumers.
    pub nodes: Vec<TransportNode>,
    /// Parents precede child contexts.
    pub scopes: Vec<TransportScope>,
    /// Deterministically allocated GGX branch count for each rough-capable
    /// interface node (one of `1`, `2`, `4`, `8`).
    ///
    /// This allocation is shared by both sides of the CPU/GPU comparison: it
    /// decides how many scopes the reference expansion walks (and therefore how
    /// much the compile-cost report charges) and it is also the trip count of
    /// the emitted `layer_b*`/`layer_lb*` loops. An interface budgeted below
    /// eight lobes emits loops that recompute the same strided quadrature
    /// coordinates `(index + 0.5) / count` the reference walks, so both sides
    /// evaluate the identical lobe set. Linear layer stacks keep all eight
    /// lobes on every rough interface; general DAGs reduce every interface by
    /// the same rule (see `DirectionalTransportPlan::compile`).
    pub interface_lobes: BTreeMap<OpticalNodeId, usize>,
    /// Index of the final evaluation.
    pub root: usize,
}

impl DirectionalTransportPlan {
    /// Expand response edges only. ParameterBlend leaves stay parameter inputs.
    /// `max_evaluations` bounds discoveries before stack/map growth and is not a
    /// layer-count limit; offline consumers can supply their own finite budget.
    /// The returned plan also respects the scope/node budgets
    /// (`MAX_EXPANDED_SCOPES`, `MAX_STATIC_EXPANDED_NODES`) because it is the
    /// reference expansion used by the CPU evaluator and the cost report.
    /// Generated WGSL no longer grows with the plan: codegen emits one runtime
    /// loop body per (node, scope) pair.
    pub fn compile(
        program: &OpticalProgram,
        max_evaluations: usize,
    ) -> Result<Self, OpticalCodegenError> {
        // Linear layer stacks are emitted as runtime loops by codegen, so their
        // branches do not multiply generated WGSL. Give every rough-capable
        // interface the full micro-facet lobe count and let the caller's
        // evaluation budget bound CPU/reference expansion.
        if let Some(stack) = linear_layer_stack(program) {
            let mut interface_lobes: BTreeMap<OpticalNodeId, usize> = BTreeMap::new();
            for layer in &stack.layers {
                if program.is_rough_capable(layer.interface) {
                    interface_lobes.insert(layer.interface, ROUGH_LOBE_COUNT);
                }
            }
            return Self::compile_with_lobes(program, max_evaluations, &interface_lobes);
        }
        // Allocate GGX branch counts deterministically from the program
        // structure. Start every rough interface at one macro-normal lobe and
        // double outer interfaces round-robin (deepest last) while the plan
        // stays inside the scope and leaf-branch budgets. Runtime roughness
        // edits never change this allocation.
        let order = interface_priority(program);
        let mut interface_lobes: BTreeMap<OpticalNodeId, usize> =
            order.iter().map(|id| (*id, 1)).collect();
        loop {
            let mut changed = false;
            for id in &order {
                let count = interface_lobes[id];
                if count >= ROUGH_LOBE_COUNT {
                    continue;
                }
                let mut trial = interface_lobes.clone();
                trial.insert(*id, count * 2);
                if max_branch_factor(program, &trial) > MAX_LEAF_BRANCHES {
                    continue;
                }
                if let Ok(plan) = Self::compile_with_lobes(program, max_evaluations, &trial) {
                    if plan.scopes.len() <= MAX_EXPANDED_SCOPES {
                        interface_lobes = trial;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let plan = Self::compile_with_lobes(program, max_evaluations, &interface_lobes)?;
        if plan.scopes.len() > MAX_EXPANDED_SCOPES
            || max_branch_factor(program, &interface_lobes) > MAX_LEAF_BRANCHES
        {
            return Err(OpticalCodegenError::SourceTooLarge);
        }
        // The general-DAG reference expansion can exceed the node budget even
        // though the emitted loops are linear in the number of layer
        // occurrences. Reduce the whole program by one common geometric step
        // instead of starving a single interface: each pass halves *every*
        // rough interface (with a floor of one lobe) and recompiles.
        //
        // Why this is balanced: the round-robin allocation above grows every
        // interface by at most one doubling step more than any other, so their
        // levels differ by at most one entering this loop. Subtracting the same
        // level from all of them preserves that difference, so the final counts
        // stay within one power of two (a factor of at most two) and no
        // interface drops to 1 while another keeps 4. The price of a uniform
        // step is that an interface may lose a level even when folding only the
        // over-budget interface would have sufficed; that is the intended
        // trade: equal relative resolution on every interface.
        //
        // Budget: `MAX_STATIC_EXPANDED_NODES` bounds `plan.nodes.len()`, one
        // node per expanded `(source, scope)` pair. Every candidate allocation
        // is recompiled, so the check uses the exact expansion instead of a
        // product estimate. Halving cannot increase the expansion, so the loop
        // is monotone and terminates.
        //
        // Rounding: allocations are powers of two and `count / 2` is exact, so
        // there is nothing to round. The single-lobe floor is the last resort:
        // if the all-ones expansion still exceeds the node budget the plan is
        // rejected instead of being returned over the documented cap.
        let mut plan = plan;
        while plan.nodes.len() > MAX_STATIC_EXPANDED_NODES {
            if interface_lobes.values().all(|lobes| *lobes == 1) {
                break;
            }
            for lobes in interface_lobes.values_mut() {
                *lobes = (*lobes / 2).max(1);
            }
            plan = Self::compile_with_lobes(program, max_evaluations, &interface_lobes)?;
        }
        if plan.nodes.len() > MAX_STATIC_EXPANDED_NODES {
            return Err(OpticalCodegenError::SourceTooLarge);
        }
        Ok(plan)
    }

    fn compile_with_lobes(
        program: &OpticalProgram,
        max_evaluations: usize,
        interface_lobes: &BTreeMap<OpticalNodeId, usize>,
    ) -> Result<Self, OpticalCodegenError> {
        let indices: BTreeMap<OpticalNodeId, usize> = program
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i))
            .collect();
        let index = |id| {
            indices
                .get(&id)
                .copied()
                .ok_or(OpticalCodegenError::MissingDependency {
                    node: program.root(),
                    dependency: id,
                })
        };
        let root = index(program.root())?;
        let mut scopes = vec![TransportScope {
            parent: 0,
            layer: None,
            lobe_weight: 1.0,
            branch: 0,
            branch_count: 1,
        }];
        let mut children = BTreeMap::new();
        let mut discovered = BTreeSet::new();
        let mut resolved = BTreeMap::new();
        let mut pending = vec![((root, 0usize), false)];
        let mut nodes = Vec::new();
        while let Some(((source, scope), finish)) = pending.pop() {
            let key = (source, scope);
            if resolved.contains_key(&key) {
                continue;
            }
            let op = &program.nodes()[source].op;
            if !finish {
                if discovered.insert(key) && discovered.len() > max_evaluations {
                    return Err(OpticalCodegenError::SourceTooLarge);
                }
                pending.push((key, true));
                match *op {
                    OpticalOp::Mix { a, b, .. } => {
                        pending.push(((index(b)?, scope), false));
                        pending.push(((index(a)?, scope), false));
                    }
                    OpticalOp::Coverage { surface, .. } => {
                        pending.push(((index(surface)?, scope), false))
                    }
                    OpticalOp::Layer {
                        top,
                        bottom,
                        interface,
                        ..
                    } => {
                        // Rough-capable interfaces reserve their allocated GGX
                        // branches so runtime roughness edits never recompile.
                        let branch_count = if program.is_rough_capable(interface) {
                            interface_lobes
                                .get(&interface)
                                .copied()
                                .unwrap_or(1)
                                .clamp(1, ROUGH_LOBE_COUNT)
                        } else {
                            1
                        };
                        let lobe_weight = 1.0 / branch_count as f32;
                        for branch in 0..branch_count {
                            let child = *children.entry((key, branch)).or_insert_with(|| {
                                let child = scopes.len();
                                scopes.push(TransportScope {
                                    parent: scope,
                                    layer: Some(source),
                                    lobe_weight,
                                    branch,
                                    branch_count,
                                });
                                child
                            });
                            pending.push(((index(bottom)?, child), false));
                        }
                        pending.push(((index(top)?, scope), false));
                    }
                    OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => {}
                    _ => return Err(OpticalCodegenError::InvalidTerminalPayload),
                }
                continue;
            }
            let get = |id, context| {
                resolved
                    .get(&(index(id)?, context))
                    .copied()
                    .ok_or(OpticalCodegenError::InvalidTerminalPayload)
            };
            let final_index = match *op {
                OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => {
                    let index = nodes.len();
                    nodes.push(TransportNode {
                        source,
                        scope,
                        op: TransportOp::Terminal,
                    });
                    index
                }
                OpticalOp::Mix { a, b, .. } => {
                    let index = nodes.len();
                    nodes.push(TransportNode {
                        source,
                        scope,
                        op: TransportOp::Mix {
                            a: get(a, scope)?,
                            b: get(b, scope)?,
                        },
                    });
                    index
                }
                OpticalOp::Coverage { surface, .. } => {
                    let index = nodes.len();
                    nodes.push(TransportNode {
                        source,
                        scope,
                        op: TransportOp::Coverage {
                            input: get(surface, scope)?,
                        },
                    });
                    index
                }
                OpticalOp::Layer {
                    top,
                    bottom,
                    interface,
                    ..
                } => {
                    let top_index = get(top, scope)?;
                    let branch_count = if program.is_rough_capable(interface) {
                        interface_lobes
                            .get(&interface)
                            .copied()
                            .unwrap_or(1)
                            .clamp(1, ROUGH_LOBE_COUNT)
                    } else {
                        1
                    };
                    let mut previous = None;
                    let mut last = top_index;
                    for branch in 0..branch_count {
                        let bottom_scope = *children
                            .get(&(key, branch))
                            .ok_or(OpticalCodegenError::InvalidTerminalPayload)?;
                        let bottom_index = get(bottom, bottom_scope)?;
                        let index = nodes.len();
                        nodes.push(TransportNode {
                            source,
                            scope,
                            op: TransportOp::Layer {
                                top: top_index,
                                bottom: bottom_index,
                                bottom_scope,
                                previous,
                            },
                        });
                        previous = Some(index);
                        last = index;
                    }
                    last
                }
                _ => return Err(OpticalCodegenError::InvalidTerminalPayload),
            };
            resolved.insert(key, final_index);
        }
        Ok(Self {
            root: resolved[&(root, 0)],
            nodes,
            scopes,
            interface_lobes: interface_lobes.clone(),
        })
    }
}

/// Rough-capable interfaces reachable from the root ordered outer-most first
/// (minimum number of rough interfaces crossed from the root, then node id).
fn interface_priority(program: &OpticalProgram) -> Vec<OpticalNodeId> {
    let index: BTreeMap<OpticalNodeId, usize> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect();
    let mut depths: BTreeMap<OpticalNodeId, usize> = BTreeMap::new();
    let mut interfaces: BTreeMap<OpticalNodeId, usize> = BTreeMap::new();
    let mut pending = vec![(program.root(), 0usize)];
    while let Some((id, depth)) = pending.pop() {
        if let Some(seen) = depths.get(&id) {
            if *seen <= depth {
                continue;
            }
        }
        depths.insert(id, depth);
        let Some(position) = index.get(&id).copied() else {
            continue;
        };
        match program.nodes()[position].op {
            OpticalOp::Mix { a, b, .. } => {
                pending.push((a, depth));
                pending.push((b, depth));
            }
            OpticalOp::Coverage { surface, .. } => pending.push((surface, depth)),
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                ..
            } => {
                pending.push((top, depth));
                if program.is_rough_capable(interface) {
                    interfaces
                        .entry(interface)
                        .and_modify(|seen| *seen = (*seen).min(depth))
                        .or_insert(depth);
                    pending.push((bottom, depth.saturating_add(1)));
                } else {
                    pending.push((bottom, depth));
                }
            }
            _ => {}
        }
    }
    let mut order: Vec<(usize, OpticalNodeId)> =
        interfaces.into_iter().map(|(id, depth)| (depth, id)).collect();
    order.sort_by_key(|(depth, id)| (*depth, *id));
    order.into_iter().map(|(_, id)| id).collect()
}

/// Largest product of rough-interface branch counts along any optical path.
fn max_branch_factor(
    program: &OpticalProgram,
    interface_lobes: &BTreeMap<OpticalNodeId, usize>,
) -> u64 {
    let index: BTreeMap<OpticalNodeId, usize> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id, i))
        .collect();
    let mut factors: BTreeMap<OpticalNodeId, u64> = BTreeMap::new();
    let mut pending = vec![(program.root(), 1u64)];
    let mut maximum = 1u64;
    while let Some((id, factor)) = pending.pop() {
        if let Some(seen) = factors.get(&id) {
            if *seen >= factor {
                continue;
            }
        }
        factors.insert(id, factor);
        maximum = maximum.max(factor);
        let Some(position) = index.get(&id).copied() else {
            continue;
        };
        match program.nodes()[position].op {
            OpticalOp::Mix { a, b, .. } => {
                pending.push((a, factor));
                pending.push((b, factor));
            }
            OpticalOp::Coverage { surface, .. } => pending.push((surface, factor)),
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                ..
            } => {
                pending.push((top, factor));
                let count = if program.is_rough_capable(interface) {
                    interface_lobes.get(&interface).copied().unwrap_or(1) as u64
                } else {
                    1
                };
                pending.push((bottom, factor.saturating_mul(count)));
            }
            _ => {}
        }
    }
    maximum
}

#[cfg(test)]
#[path = "../text/unit/directional_transport.rs"]
mod tests;
