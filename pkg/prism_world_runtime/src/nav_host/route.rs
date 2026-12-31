//! High-level routing across resident tiles.
//!
//! The high-level graph has one node per `(tile, component)` pair rather than one per
//! tile. A bare tile node would claim that two cells inside the same tile are always
//! connected, which [`NavGrid::component_of`] explicitly denies — a tile can be split
//! by a wall or a cliff. Making the component part of the node identity turns "the
//! entrance port and the exit port of this tile are in the same component" into a
//! property of the node instead of an assumption, so a leg is always searchable.
//!
//! Edges are seam ports: crossing the boundary from `(tile, a)` lands in
//! `(neighbour, b)` where `b` is the component of the entering cell. The cost of an
//! edge is the crossing itself, priced by [`super::seam`]. Interior costs are not part
//! of the high-level price, which is what keeps the graph small; the trade-off is
//! documented in `docs/nav_host_zh.md`.
//!
//! The search is Dijkstra with a fixed tie order — cost, then tile, then component —
//! and it keeps the first parent that reached a node with the smallest cost. Both
//! choices are load-bearing: they are what make two identical calls produce identical
//! routes, counters, and work totals.

use alloc::collections::{BTreeMap, BinaryHeap};
use alloc::vec::Vec;
use core::cmp::Reverse;

use prism_world_terrain::{NavCell, TileEdge, TileKey, NAV_DIAGONAL_COST, NAV_STRAIGHT_COST};

use super::seam::NavSeamPair;
use super::{NavHostError, NavSeamCrossing, QuerySession};

/// One high-level node: a tile plus the walkable component the route uses inside it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RouteNode {
    tile: TileKey,
    component: u32,
}

impl RouteNode {
    pub(crate) const fn new(tile: TileKey, component: u32) -> Self {
        Self { tile, component }
    }

    pub(crate) const fn tile(self) -> TileKey {
        self.tile
    }

    pub(crate) const fn component(self) -> u32 {
        self.component
    }
}

/// A route the high-level search proved, before the legs are searched.
pub(crate) struct PlannedRoute {
    /// Nodes in traversal order, starting at the request's start node.
    pub(crate) nodes: Vec<RouteNode>,
    /// One crossing per boundary, so `nodes.len() == crossings.len() + 1`.
    pub(crate) crossings: Vec<NavSeamCrossing>,
    /// Sum of the crossing costs only.
    pub(crate) cost: u64,
}

/// What the search remembers about a node it has reached.
struct NodeRecord {
    cost: u64,
    parent: Option<RouteNode>,
    crossing: Option<NavSeamCrossing>,
}

/// Searches the resident window for a node route from `start` to `goal`.
///
/// Returns `Ok(None)` when the window holds no route; tiles that are registered but
/// carry no grid are recorded as demands on the session instead of being treated as
/// absent.
pub(crate) fn search(
    session: &mut QuerySession<'_>,
    start: RouteNode,
    goal: RouteNode,
    goal_cell: NavCell,
) -> Result<Option<PlannedRoute>, NavHostError> {
    let mut best: BTreeMap<(TileKey, u32), NodeRecord> = BTreeMap::new();
    let mut open: BinaryHeap<Reverse<(u64, TileKey, u32)>> = BinaryHeap::new();
    let mut chosen: BTreeMap<u32, NavSeamPair> = BTreeMap::new();
    session.charge_node()?;
    best.insert(
        (start.tile(), start.component()),
        NodeRecord {
            cost: 0,
            parent: None,
            crossing: None,
        },
    );
    open.push(Reverse((0, start.tile(), start.component())));
    while let Some(Reverse((cost, tile, component))) = open.pop() {
        let current = best.get(&(tile, component)).map(|record| record.cost);
        if current.is_none_or(|record| record < cost) {
            continue;
        }
        session.charge_expanded(1)?;
        if tile == goal.tile() && component == goal.component() {
            return Ok(Some(rebuild(&best, goal)?));
        }
        let here = session
            .lookup(tile)
            .ok_or(NavHostError::GridMissing { tile })?;
        let cells = here.cells();
        for edge in TileEdge::ALL {
            let neighbour = tile.neighbor(edge);
            if session.lookup(neighbour).is_none() {
                session.note_missing(neighbour);
                continue;
            }
            session.ensure_seam(tile, neighbour, edge)?;
            chosen.clear();
            if let Some(seam) = session.seam(tile, edge) {
                for pair in seam.pairs() {
                    if pair.departure_component() != component {
                        continue;
                    }
                    let score =
                        port_score(neighbour, pair.to_cell(), goal.tile(), goal_cell, cells);
                    match chosen.get_mut(&pair.to_component()) {
                        Some(slot) => {
                            let slot_score = port_score(
                                neighbour,
                                slot.to_cell(),
                                goal.tile(),
                                goal_cell,
                                cells,
                            );
                            if (pair.cost(), score) < (slot.cost(), slot_score) {
                                *slot = *pair;
                            }
                        }
                        None => {
                            chosen.insert(pair.to_component(), *pair);
                        }
                    }
                }
            }
            for (next_component, pair) in chosen.iter() {
                let next_cost = cost.saturating_add(pair.cost());
                let key = (neighbour, *next_component);
                let improved = best.get(&key).is_none_or(|record| next_cost < record.cost);
                if !improved {
                    continue;
                }
                if !best.contains_key(&key) {
                    session.charge_node()?;
                }
                best.insert(
                    key,
                    NodeRecord {
                        cost: next_cost,
                        parent: Some(RouteNode::new(tile, component)),
                        crossing: Some(NavSeamCrossing::new(
                            tile,
                            neighbour,
                            edge,
                            pair.departure_cell(),
                            pair.to_cell(),
                            pair.cost(),
                        )),
                    },
                );
                open.push(Reverse((next_cost, neighbour, *next_component)));
            }
        }
    }
    Ok(None)
}

fn rebuild(
    best: &BTreeMap<(TileKey, u32), NodeRecord>,
    goal: RouteNode,
) -> Result<PlannedRoute, NavHostError> {
    let mut nodes: Vec<RouteNode> = Vec::new();
    let mut crossings: Vec<NavSeamCrossing> = Vec::new();
    let cost = best
        .get(&(goal.tile(), goal.component()))
        .ok_or(NavHostError::RouteShapeInvalid { nodes: 0 })?
        .cost;
    let mut cursor = goal;
    loop {
        let Some(record) = best.get(&(cursor.tile(), cursor.component())) else {
            return Err(NavHostError::RouteShapeInvalid { nodes: nodes.len() });
        };
        nodes.push(cursor);
        match record.parent {
            Some(parent) => {
                let Some(crossing) = record.crossing else {
                    return Err(NavHostError::RouteShapeInvalid { nodes: nodes.len() });
                };
                crossings.push(crossing);
                cursor = parent;
            }
            None => break,
        }
    }
    nodes.reverse();
    crossings.reverse();
    Ok(PlannedRoute {
        nodes,
        crossings,
        cost,
    })
}

/// A cell expressed in the tile grid's own continuous cell frame.
///
/// Same-level tiles of one cube face share this frame exactly, which is what makes the
/// estimate meaningful for a neighbouring tile. Across a face boundary it is only an
/// estimate, and it is used only to prefer one legal port over another legal port.
fn cell_frame(tile: TileKey, cell: NavCell, cells: u32) -> (i64, i64) {
    let side = i64::from(cells);
    (
        i64::from(tile.x()) * side + i64::from(cell.x()),
        i64::from(tile.y()) * side + i64::from(cell.z()),
    )
}

fn port_score(
    neighbour: TileKey,
    cell: NavCell,
    goal_tile: TileKey,
    goal_cell: NavCell,
    cells: u32,
) -> u64 {
    let from = cell_frame(neighbour, cell, cells);
    let to = cell_frame(goal_tile, goal_cell, cells);
    octile(from, to)
}

fn octile(from: (i64, i64), to: (i64, i64)) -> u64 {
    let dx = from.0.abs_diff(to.0);
    let dz = from.1.abs_diff(to.1);
    let diagonal = dx.min(dz);
    let straight = dx.max(dz) - diagonal;
    NAV_DIAGONAL_COST
        .saturating_mul(diagonal)
        .saturating_add(NAV_STRAIGHT_COST.saturating_mul(straight))
}
