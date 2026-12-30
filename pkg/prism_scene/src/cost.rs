//! Deterministic scene-plan cost accounting.
//!
//! The cost model is intentionally a count model rather than a platform
//! benchmark. It lets loaders and streaming systems reject work before a frame
//! budget is exceeded, while real benchmark results remain backend-specific.

use crate::plan::InstantiationPlan;

/// Work and memory counts implied by one instantiation plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScenePlanCost {
    /// Number of ECS entities reserved by the base plan.
    pub entities: usize,
    /// Number of component columns copied or decoded.
    pub columns: usize,
    /// Total serialized column payload bytes.
    pub payload_bytes: usize,
    /// Number of hierarchy edges to install.
    pub hierarchy_edges: usize,
    /// Number of entity-valued fields requiring remap.
    pub remap_slots: usize,
}

impl ScenePlanCost {
    /// Returns a conservative scalar work estimate for budget sorting.
    #[must_use]
    pub fn work_units(self) -> usize {
        self.entities
            .saturating_add(self.columns)
            .saturating_add(self.hierarchy_edges)
            .saturating_add(self.remap_slots)
    }
}

impl InstantiationPlan {
    /// Computes deterministic counts without allocating or decoding payloads.
    #[must_use]
    pub fn cost(&self) -> ScenePlanCost {
        ScenePlanCost {
            entities: self.entity_count as usize,
            columns: self.groups.iter().map(|group| group.columns.len()).sum(),
            payload_bytes: self
                .groups
                .iter()
                .flat_map(|group| group.columns.iter())
                .map(|column| column.blob.len())
                .sum(),
            hierarchy_edges: self.hierarchy.len(),
            remap_slots: self.entity_valued_fields.len(),
        }
    }
}
