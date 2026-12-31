//! Stitching per-leg routes into one path.
//!
//! Every leg is a complete route in its own right, so joining them is a matter of
//! removing the seam the legs share rather than merging two half-paths. The shared
//! waypoint cell appears twice — once as the previous leg's last cell, once as the next
//! leg's first cell — and is kept once, in the earlier segment.
//!
//! Consecutive legs can also sit in the *same* tile when a waypoint falls inside it. The
//! two segments then describe one visit, not two, so they are merged; otherwise the
//! segment/tile/crossing invariant (`segments == tiles == crossings + 1`) that the
//! stitched single-leg path relies on would break for a perfectly ordinary request.
//!
//! No cost is recomputed here. A leg's cost is the sum of cheap steps inside its own
//! grids and across the crossings its route took, so the joined cost is the plain sum;
//! recomputing would need the centimetre pricing of every step again and could only
//! disagree with the search that produced it.

use alloc::vec::Vec;

use prism_world_terrain::TileKey;

use super::{NavHostError, NavHostPath, NavSeamCrossing, NavTileSegment};

/// One route stitched from several legs.
pub(crate) struct JoinedChain {
    /// Tiles visited, one per segment.
    pub(crate) tiles: Vec<TileKey>,
    /// In-tile segments, one per distinct tile visit.
    pub(crate) segments: Vec<NavTileSegment>,
    /// Crossings between consecutive segments.
    pub(crate) crossings: Vec<NavSeamCrossing>,
    /// Sum of the legs' costs.
    pub(crate) cost: u64,
}

/// Joins `legs`, in visit order, into one chain.
///
/// # Errors
///
/// [`NavHostError::ChainShapeInvalid`] when a leg's own record is inconsistent, and
/// [`NavHostError::LegJoinMismatch`] when a leg does not begin at the previous leg's last
/// cell — the only way that can happen is a waypoint pair the caller asked for that the
/// host cannot serve as one continuous path, and it must not be papered over by dropping
/// either endpoint.
pub(crate) fn join(legs: &[NavHostPath]) -> Result<JoinedChain, NavHostError> {
    if legs.is_empty() {
        return Err(NavHostError::ChainShapeInvalid {
            segments: 0,
            tiles: 0,
            crossings: 0,
        });
    }
    let mut segments: Vec<NavTileSegment> = Vec::new();
    let mut crossings: Vec<NavSeamCrossing> = Vec::new();
    let mut cost: u64 = 0;
    for (index, leg) in legs.iter().enumerate() {
        let leg_segments = leg.segments();
        if leg_segments.is_empty()
            || leg_segments.len() != leg.tiles().len()
            || leg.tiles().len() != leg.crossings().len() + 1
        {
            return Err(NavHostError::ChainShapeInvalid {
                segments: leg_segments.len(),
                tiles: leg.tiles().len(),
                crossings: leg.crossings().len(),
            });
        }
        if index > 0 {
            let head = leg_segments[0].cells().first().copied();
            let tail = segments
                .last()
                .and_then(|segment| segment.cells().last().copied());
            if head.is_none() || head != tail {
                return Err(NavHostError::LegJoinMismatch { leg: index as u32 });
            }
        }
        cost = cost.saturating_add(leg.cost());
        crossings.extend_from_slice(leg.crossings());
        for (position, segment) in leg_segments.iter().enumerate() {
            let shared = index > 0 && position == 0;
            let cells = if shared {
                let body: &[prism_world_terrain::NavCell] = segment.cells();
                if body.len() > 1 {
                    &body[1..]
                } else {
                    &[]
                }
            } else {
                segment.cells()
            };
            if cells.is_empty() {
                continue;
            }
            if shared
                && let Some(previous) = segments.last_mut()
                && previous.tile() == segment.tile()
                && previous.source() == segment.source()
            {
                previous.extend(
                    cells,
                    segment.cost(),
                    segment.expanded(),
                    segment.work_units(),
                );
                continue;
            }
            segments.push(NavTileSegment::from_parts(
                segment.tile(),
                segment.source(),
                cells,
                segment.cost(),
                segment.expanded(),
                segment.work_units(),
            ));
        }
    }
    let tiles: Vec<TileKey> = segments.iter().map(NavTileSegment::tile).collect();
    Ok(JoinedChain {
        tiles,
        segments,
        crossings,
        cost,
    })
}
