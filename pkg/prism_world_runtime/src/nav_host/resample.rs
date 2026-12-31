//! Resampled seam derivation under a declared [`super::contract::NavSeamContract`].
//!
//! This is the only place where a port can be created from two lattices that do not
//! share a sample grid, so the rules here are written to refuse rather than to guess.
//! A port exists when, and only when, all of the following hold for one coarse index:
//!
//! 1. the coarse cell on the shared edge is walkable, and every fine cell that coarse
//!    cell spans is walkable in a single component;
//! 2. the two coarse edge samples and the two fine edge samples that bound the group
//!    are all present, and each fine endpoint stays inside the rise envelope of the
//!    matching coarse endpoint;
//! 3. every fine sample *between* the group's endpoints stays inside the envelope of
//!    both coarse endpoints.
//!
//! Rule 3 is the extra obligation a resampled seam carries. Without it a spike sitting
//! between two coarse samples would be invisible to the crossing test and a mover would
//! be routed straight through it — the exact failure the whole-grid criterion check
//! exists to prevent. Because the check is `|height - coarse| <= limit` for both coarse
//! endpoints, it is an envelope over the group, not an average: a surface that dips
//! below one endpoint and rises above the other is refused even when its mean is flat.
//!
//! The remaining freedom is the choice of representative cell. The crossing is anchored
//! at the group's first fine cell, which is the sample shared with the coarse cell's own
//! start index under the declared ratio; `from`/`to` are then oriented to the derivation
//! direction so the pair means the same thing as on an equal-spacing seam.

use alloc::vec::Vec;

use prism_world_terrain::{NavGrid, TileEdge};

use super::contract::ResolvedContract;
use super::seam::{crossing_cost, edge_cell, edge_sample, rise_ok, NavSeam, NavSeamPair};
use super::NavHostError;

/// Derives a seam between two grids that publish different levels under `plan`.
///
/// # Errors
///
/// * [`NavHostError::SeamIndexMismatch`] when the two edges cannot be paired index for
///   index (a mirrored cross-face seam, or a neighbour that is not the declared tile), or
///   when a sample the derivation needs is missing;
/// * [`NavHostError::SizeOverflow`] when the fine index arithmetic overflows;
/// * [`NavHostError::AllocationFailed`] when the port list cannot be reserved.
pub(crate) fn derive_resampled_seam(
    from: &NavGrid,
    to: &NavGrid,
    edge: TileEdge,
    plan: ResolvedContract,
) -> Result<NavSeam, NavHostError> {
    let from_tile = from.source().tile();
    let to_tile = to.source().tile();
    let from_cells = from.cells();
    let to_cells = to.cells();
    // The plan was resolved against these same grids; a disagreement means the caller
    // handed the derivation a pair the contract was not checked against.
    if (plan.fine_is_from && (from_cells != plan.fine_cells || to_cells != plan.coarse_cells))
        || (!plan.fine_is_from && (from_cells != plan.coarse_cells || to_cells != plan.fine_cells))
    {
        return Err(NavHostError::SeamIndexMismatch {
            from: from_tile,
            to: to_tile,
        });
    }

    // 1. Pair every sample of the `from` edge onto the neighbour edge. A mirrored
    //    cross-face seam reverses the sample index, and a reversed pairing would put the
    //    group boundaries on the wrong samples, so it is refused instead of compensated.
    let mut neighbour_edge: Option<TileEdge> = None;
    for probe in 0..=from_cells {
        let Some((neighbour, edge_to, index)) =
            from_tile.neighbor_edge_index(edge, from_cells + 1, probe)
        else {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        };
        if neighbour != to_tile || index != probe {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        }
        match neighbour_edge {
            None => neighbour_edge = Some(edge_to),
            Some(known) if known == edge_to => {}
            Some(_) => {
                return Err(NavHostError::SeamIndexMismatch {
                    from: from_tile,
                    to: to_tile,
                });
            }
        }
    }
    let Some(to_edge) = neighbour_edge else {
        return Err(NavHostError::SeamIndexMismatch {
            from: from_tile,
            to: to_tile,
        });
    };

    // 2. Orient the two grids into coarse and fine roles for the reduction rule.
    let (coarse, coarse_edge, coarse_cells) = if plan.fine_is_from {
        (to, to_edge, to_cells)
    } else {
        (from, edge, from_cells)
    };
    let (fine, fine_edge, fine_cells) = if plan.fine_is_from {
        (from, edge, from_cells)
    } else {
        (to, to_edge, to_cells)
    };
    let ratio = plan.ratio;

    let mut pairs: Vec<NavSeamPair> = Vec::new();
    pairs
        .try_reserve(coarse_cells as usize)
        .map_err(|_| NavHostError::AllocationFailed)?;

    for index in 0..coarse_cells {
        let coarse_cell = edge_cell(coarse_edge, index, coarse_cells);
        let Some(coarse_component) = coarse.component_of(coarse_cell) else {
            continue;
        };
        let base = index.checked_mul(ratio).ok_or(NavHostError::SizeOverflow)?;

        // 2a. Every fine cell the coarse cell spans must be walkable, and all of them
        //     must sit in one component: a group split across two components is exactly
        //     the case where the coarse side would claim a crossing the fine side
        //     cannot make.
        let mut group_component: Option<u32> = None;
        let mut group_ok = true;
        for offset in 0..ratio {
            let fine_cell = edge_cell(fine_edge, base + offset, fine_cells);
            match (fine.component_of(fine_cell), group_component) {
                (Some(component), None) => group_component = Some(component),
                (Some(component), Some(seen)) if seen == component => {}
                _ => {
                    group_ok = false;
                    break;
                }
            }
        }
        let Some(group_component) = group_component else {
            continue;
        };
        if !group_ok {
            continue;
        }

        // 2b. The group's endpoints must be present and must rise compatibly.
        let coarse_start = sample_at(coarse, coarse_edge, index);
        let coarse_end = sample_at(coarse, coarse_edge, index + 1);
        let fine_start = sample_at(fine, fine_edge, base);
        let fine_end = sample_at(fine, fine_edge, base + ratio);
        let (Some(coarse_start), Some(coarse_end), Some(fine_start), Some(fine_end)) =
            (coarse_start, coarse_end, fine_start, fine_end)
        else {
            return Err(NavHostError::SeamIndexMismatch {
                from: from_tile,
                to: to_tile,
            });
        };
        // The fine lattice's spacing is the stricter of the two slope bounds, and the
        // two grids publish the same slope criterion, so both checks use it.
        if !rise_ok(fine, coarse_start, fine_start) || !rise_ok(fine, coarse_end, fine_end) {
            continue;
        }

        // 2c. The samples the coarse lattice skipped must stay inside both endpoints'
        //     envelope. This is the conservative half of the rule.
        let mut envelope_ok = true;
        for offset in 1..ratio {
            let Some(height) = sample_at(fine, fine_edge, base + offset) else {
                envelope_ok = false;
                break;
            };
            if !rise_ok(fine, height, coarse_start) || !rise_ok(fine, height, coarse_end) {
                envelope_ok = false;
                break;
            }
        }
        if !envelope_ok {
            continue;
        }

        // 2d. Anchor the crossing on the group's first fine cell and orient the pair.
        let anchor = edge_cell(fine_edge, base, fine_cells);
        let (from_cell, to_cell, from_component, to_component, cost) = if plan.fine_is_from {
            (
                anchor,
                coarse_cell,
                group_component,
                coarse_component,
                crossing_cost(coarse, coarse_cell)?,
            )
        } else {
            (
                coarse_cell,
                anchor,
                coarse_component,
                group_component,
                crossing_cost(fine, anchor)?,
            )
        };
        pairs.push(NavSeamPair::new(
            from_cell,
            to_cell,
            from_component,
            to_component,
            cost,
        ));
    }
    Ok(NavSeam::from_pairs(pairs))
}

/// Height at one sample position of an edge, in millimetres.
fn sample_at(grid: &NavGrid, edge: TileEdge, index: u32) -> Option<i32> {
    let (x, z) = edge_sample(edge, index, grid.cells());
    grid.sample_height_mm(x, z)
}
