//! Scene transform hierarchy with dirty propagation (local -> world).
//!
//! A scene instance is a tree: a root instance owns nested slots, a nested slot
//! owns its own children, and every level has its own local transform. This
//! module answers the two questions that tree raises, for the whole scene at
//! once:
//!
//! 1. **Composition.** [`TransformHierarchy`] stores one local transform per
//!    node and one *published* world transform per node. A world transform is
//!    `parent.world ∘ node.local`, computed in [fixed point](Affine3) with
//!    integer arithmetic only, so the same inputs always produce the same bits.
//! 2. **Change locality.** A node whose local transform changes is marked dirty
//!    ([`TransformHierarchy::mark_dirty`] /
//!    [`TransformHierarchy::set_local_transform`]). [`TransformHierarchy::propagate`]
//!    recomposes exactly the dirty descendants of the marked nodes — never the
//!    whole scene — and reports which nodes it rewrote
//!    ([`TransformReport::recomputed`]).
//!
//! [`SceneTransforms`] adds the spatial-index half of the contract: every world
//! transform change rewrites the corresponding instance bounds through the
//! index's own `prepare_update` / `commit_update` path, and the index commit is
//! paid for *after* every budget check passed, so a rejected frame leaves both
//! the transforms and the index exactly as they were.
//!
//! # Storage and scaling
//!
//! The hierarchy is structure-of-arrays: parent, depth, local transform, world
//! transform and subtree extent live in parallel `Vec`s addressed by a dense
//! node index. `LocalEntityId -> node` is a `BTreeMap`, so construction accepts
//! nodes in any order and produces the same tree regardless of that order. A
//! depth-first pre-order pass stores each subtree as one contiguous interval of
//! `order`, which makes "recompute this subtree" a slice walk instead of a
//! pointer chase, and makes the reported order (parents before children, then
//! ascending local id) a pure function of the tree.
//!
//! # Determinism
//!
//! Nothing here reads a clock, a hash seed or an allocation address. The dirty
//! set is a `BTreeSet`, iteration is ascending pre-order, and composition is
//! integer arithmetic, so replaying the same change set produces a
//! field-for-field identical report and identical world transforms.
//!
//! # Budgets
//!
//! Three fail-closed budgets bound one frame, checked in the fixed order
//! [`TransformBudgetScope::Dirty`] -> [`TransformBudgetScope::Work`] ->
//! [`TransformBudgetScope::IndexUpdates`]:
//!
//! - **dirty** — number of world transforms the frame recomposes (the closure of
//!   the marked nodes, including every descendant);
//! - **work** — fixed-point work units, [`VISIT_WORK`] + [`COMPOSE_WORK`] per
//!   recomposed node plus [`BOUNDS_WORK`] per recomposed *indexed* node;
//! - **index updates** — number of `SetBounds` changes the frame would commit.
//!
//! A rejected frame publishes nothing: no world transform is overwritten, no
//! index batch is committed, and the dirty marks survive so the caller can retry
//! with a larger budget.

mod affine;
mod hierarchy;
mod scene;

use alloc::vec::Vec;

use crate::identity::LocalEntityId;
use crate::spatial_index::SpatialIndexError;

pub use affine::{Affine3, Axis3, FIXED_FRACTION_BITS, FIXED_ONE, MAX_BASIS_Q16};
pub use hierarchy::{Children, HierarchyNode, TransformHierarchy};
pub use scene::{FrameReport, SceneInstanceBounds, SceneTransforms};

/// Work charged for visiting one recomposed hierarchy node.
///
/// The closure walk itself is one comparison per node, so a visit is the cheapest
/// unit of the frame.
pub const VISIT_WORK: usize = 1;

/// Work charged for composing one world transform.
///
/// A 3x4 fixed-point composition is 27 basis multiply-adds (3x3 times 3x3) plus 9
/// translation multiply-adds (3x3 times 3), one `i128` accumulator each.
pub const COMPOSE_WORK: usize = 36;

/// Work charged for mapping one local bounding box into world space.
///
/// Exactly the 8 corners of the box times 3 axes; the min/max reduction is not
/// charged because it is the same 24 comparisons the axis loop already performs.
pub const BOUNDS_WORK: usize = 24;

/// What one hierarchy-level [`TransformHierarchy::propagate`] call recomposed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformReport {
    /// How many nodes the caller had marked dirty (a mark already covered by a
    /// dirty ancestor is not counted twice).
    pub requested: usize,
    /// The nodes whose world transform was rewritten, in pre-order.
    pub recomputed: Vec<LocalEntityId>,
    /// Fixed-point work units spent; [`VISIT_WORK`] + [`COMPOSE_WORK`] per
    /// recomposed node.
    pub work: usize,
    /// The deepest root-to-node depth among the recomposed nodes.
    pub max_depth: u32,
}

/// The three budgets one transform frame is admitted under.
///
/// A budget of zero is legal and fails closed. The scope order is fixed
/// (`Dirty` -> `Work` -> `IndexUpdates`) so a batch that violates several
/// budgets always reports the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransformBudget {
    /// Maximum number of world transforms one frame may recompose.
    pub max_dirty: usize,
    /// Maximum fixed-point work one frame may spend; see the module docs for the
    /// per-node charges.
    pub max_work: usize,
    /// Maximum number of index bounds replacements one frame may commit.
    pub max_index_updates: usize,
}

impl TransformBudget {
    /// Builds a budget from its three limits.
    #[must_use]
    pub const fn new(max_dirty: usize, max_work: usize, max_index_updates: usize) -> Self {
        Self {
            max_dirty,
            max_work,
            max_index_updates,
        }
    }

    /// A budget that admits a whole default-sized scene in one frame.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_dirty: 1 << 20,
            max_work: 1 << 26,
            max_index_updates: 1 << 20,
        }
    }
}

impl Default for TransformBudget {
    fn default() -> Self {
        Self::unlimited()
    }
}

/// Which budget rejected a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformBudgetScope {
    /// [`TransformBudget::max_dirty`].
    Dirty,
    /// [`TransformBudget::max_work`].
    Work,
    /// [`TransformBudget::max_index_updates`].
    IndexUpdates,
}

/// One fail-closed budget rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransformBudgetReject {
    /// The budget that rejected the frame.
    pub scope: TransformBudgetScope,
    /// The limit the caller set.
    pub limit: usize,
    /// The value the frame would have reached.
    pub required: usize,
}

impl TransformBudgetReject {
    fn new(scope: TransformBudgetScope, limit: usize, required: usize) -> Self {
        Self {
            scope,
            limit,
            required,
        }
    }
}

/// A transform-hierarchy failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransformError {
    /// Two [`HierarchyNode`] values name the same [`LocalEntityId`].
    DuplicateLocal(LocalEntityId),
    /// Two [`SceneInstanceBounds`] values name the same [`LocalEntityId`].
    DuplicateInstance(LocalEntityId),
    /// A node, instance or lookup named a local id the hierarchy does not hold.
    UnknownLocal(LocalEntityId),
    /// A parent link names a local id that is not a node of this hierarchy.
    MissingParent {
        /// The child whose parent link dangles.
        child: LocalEntityId,
        /// The unresolved parent local id.
        parent: LocalEntityId,
    },
    /// The parent links contain a cycle; the reported node is the smallest local
    /// id that is not reachable from any root.
    Cycle(LocalEntityId),
    /// A hierarchy holds more than `u32::MAX` nodes.
    TooManyNodes,
    /// A fixed-point composition or box mapping left the representable
    /// millimetre range.
    ArithmeticOverflow,
    /// A world transform was requested for a node whose subtree has a pending
    /// change, so the cached value would not describe the current locals.
    Stale {
        /// The node whose world transform was requested.
        local: LocalEntityId,
    },
    /// A [`SceneTransforms`] frame named an instance the scene does not index.
    UnknownInstance(LocalEntityId),
    /// An indexed instance is missing from the spatial index.
    MissingIndexInstance {
        /// The instance the index no longer holds.
        local: LocalEntityId,
    },
    /// A frame exceeded one of its [`TransformBudget`] limits.
    Budget(TransformBudgetReject),
    /// The spatial index refused a query, a build or a commit.
    Index(SpatialIndexError),
}

impl From<SpatialIndexError> for TransformError {
    fn from(error: SpatialIndexError) -> Self {
        Self::Index(error)
    }
}

/// Fails closed unless `required <= limit`.
fn check_budget(
    scope: TransformBudgetScope,
    limit: usize,
    required: usize,
) -> Result<(), TransformError> {
    if required > limit {
        Err(TransformError::Budget(TransformBudgetReject::new(
            scope, limit, required,
        )))
    } else {
        Ok(())
    }
}

/// The locals of `positions`, in the order the closure stores them.
fn locals_at(order: &[u32], locals: &[LocalEntityId], positions: &[u32]) -> Vec<LocalEntityId> {
    positions
        .iter()
        .map(|&position| locals[order[position as usize] as usize])
        .collect()
}
