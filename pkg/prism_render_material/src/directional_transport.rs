//! Context-specialized static evaluation of an optical DAG.
//!
//! Texture/parameter nodes stay shared. A closure is evaluated once per optical
//! path because crossing an interface changes its directions. Compilation uses
//! an explicit stack and a caller-owned finite work budget, never recursion.

use crate::{OpticalCodegenError, OpticalNodeId, OpticalOp, OpticalProgram};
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
    Layer {
        top: usize,
        bottom: usize,
        bottom_scope: usize,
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
}

/// Finite compile-time plan. Source IDs never influence emitted ordering.
#[derive(Clone, Debug)]
pub struct DirectionalTransportPlan {
    /// Dependencies precede their consumers.
    pub nodes: Vec<TransportNode>,
    /// Parents precede child contexts.
    pub scopes: Vec<TransportScope>,
    /// Index of the final evaluation.
    pub root: usize,
}

impl DirectionalTransportPlan {
    /// Expand response edges only. ParameterBlend leaves stay parameter inputs.
    /// `max_evaluations` bounds discoveries before stack/map growth and is not a
    /// layer-count limit; offline consumers can supply their own finite budget.
    pub fn compile(
        program: &OpticalProgram,
        max_evaluations: usize,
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
                    OpticalOp::Layer { top, bottom, .. } => {
                        let child = *children.entry(key).or_insert_with(|| {
                            let child = scopes.len();
                            scopes.push(TransportScope {
                                parent: scope,
                                layer: Some(source),
                            });
                            child
                        });
                        pending.push(((index(bottom)?, child), false));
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
            let op = match *op {
                OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. } => {
                    TransportOp::Terminal
                }
                OpticalOp::Mix { a, b, .. } => TransportOp::Mix {
                    a: get(a, scope)?,
                    b: get(b, scope)?,
                },
                OpticalOp::Coverage { surface, .. } => TransportOp::Coverage {
                    input: get(surface, scope)?,
                },
                OpticalOp::Layer { top, bottom, .. } => {
                    let bottom_scope = children[&key];
                    TransportOp::Layer {
                        top: get(top, scope)?,
                        bottom: get(bottom, bottom_scope)?,
                        bottom_scope,
                    }
                }
                _ => return Err(OpticalCodegenError::InvalidTerminalPayload),
            };
            resolved.insert(key, nodes.len());
            nodes.push(TransportNode { source, scope, op });
        }
        Ok(Self {
            root: resolved[&(root, 0)],
            nodes,
            scopes,
        })
    }
}

#[cfg(test)]
#[path = "../text/unit/directional_transport.rs"]
mod tests;
