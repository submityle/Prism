//! The `CPU` golden twin for the cloth tearing (break-flag) kernel.
//!
//! The authoritative per-edge break decision lives in [`prism_physics_core`] as
//! [`tear_flag`](prism_physics_core::tear_flag); rather than copy that predicate
//! and risk it drifting, [`cpu_cloth_tearing`] *delegates* every edge to it and
//! only owns the per-edge length sample and the torn tally — exactly the work
//! the [`GpuClothTearing`](super::gpu::GpuClothTearing) kernel performs.
//!
//! The twin is in turn anchored, in this module's tests, against an independent
//! brute-force reference that re-derives the `(len - rest) / rest > break`
//! predicate inline, closing the loop from first principles (no fake parity).
//!
//! # Provenance
//!
//! Removing a constraint whose strain exceeds a threshold is a standard,
//! publicly documented position-based-dynamics technique. No Unreal Engine
//! source or derived code.

use alloc::vec::Vec;

use glam::Vec3;
use prism_physics_core::{tear_flag, TearingParams};

use super::{
    ClothTearEdge, RejectReason, EPS_REST, SPLIT_BASE, TopologyAppend, TopologyCounts,
    TopologyEdge, TopologyPlan, TopologySplit, TopologyVertex,
};

/// Forward-map sentinel for "this slot no longer exists"; must match the `DEAD`
/// constant in `shaders/cloth_topology.wgsl`.
const DEAD: u32 = 0xffff_ffff;

/// Runs one tearing (break-flag) pass on the `CPU`, returning the per-edge break
/// flag (`1` = the edge tears, `0` = it survives) and the number of torn edges.
///
/// This is the golden twin of
/// [`GpuClothTearing::solve`](super::gpu::GpuClothTearing::solve): each edge
/// independently samples its endpoint separation from the read-only `positions`,
/// then delegates the break decision to [`prism_physics_core::tear_flag`]. The
/// returned vector is parallel to `edges` — an edge within the break threshold,
/// with a degenerate rest length, or referencing an out-of-range particle keeps
/// a `0` flag.
///
/// An empty edge slice returns an empty vector and a zero count.
#[must_use]
pub fn cpu_cloth_tearing(
    positions: &[Vec3],
    edges: &[ClothTearEdge],
    params: TearingParams,
) -> (Vec<u32>, u32) {
    let break_strain = params.sanitized().break_strain;
    let mut flags = Vec::with_capacity(edges.len());
    let mut torn = 0u32;
    for edge in edges {
        if edge_tears(positions, edge, break_strain) {
            flags.push(1);
            torn += 1;
        } else {
            flags.push(0);
        }
    }
    (flags, torn)
}

/// Returns whether a single `edge` tears at `break_strain`. The break decision
/// is delegated to [`prism_physics_core::tear_flag`]; only the
/// endpoint-separation sample is owned here. An out-of-range endpoint makes the
/// edge inert (it never tears).
#[inline]
fn edge_tears(positions: &[Vec3], edge: &ClothTearEdge, break_strain: f32) -> bool {
    let (Some(pa), Some(pb)) = (
        positions.get(edge.a as usize),
        positions.get(edge.b as usize),
    ) else {
        return false;
    };
    let length = (*pa - *pb).length();
    tear_flag(edge.rest_length, length, break_strain)
}

/// One rebuild's worth of dense tables, as produced by
/// [`cpu_rebuild_topology`].
///
/// The vectors are full table generations: `vertices` is
/// `plan.vertex_table_capacity()` long with the live prefix first and the split
/// duplicates after it, and `edges` is `plan.edge_table_capacity()` long with
/// the surviving prefix first and the appended edges after it — the same shape
/// the device tables have, so a parity test can compare them elementwise.
///
/// A *rejected* rebuild ([`TopologyCounts::rejection`] is `Some`) publishes
/// nothing: `vertices` and `edges` echo the input generation and the two forward
/// maps are empty, because the device leaves its forward maps from the previous
/// accepted rebuild in place rather than manufacturing a second answer for the
/// same generation.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuTopologyRebuild {
    /// The counter block the rebuild publishes.
    pub counts: TopologyCounts,
    /// The new particle table generation.
    pub vertices: Vec<TopologyVertex>,
    /// The new edge table generation.
    pub edges: Vec<TopologyEdge>,
    /// Old particle slot → dense slot, `DEAD` where the particle vanished.
    pub vertex_forward: Vec<u32>,
    /// Old edge slot → dense slot, `DEAD` where the constraint was removed.
    pub edge_forward: Vec<u32>,
}

/// Runs one resident topology rebuild on the `CPU`.
///
/// This is the golden twin of
/// [`ClothTopologyResident::record`](super::resident::ClothTopologyResident::record):
/// it performs the identical mark-scan-compact sequence — the same survivor
/// predicate, the same order-preserving compaction, the same split tail slots,
/// the same append placement, and the same counter updates — over host memory
/// instead of device buffers. Because both sides gather rather than resample,
/// the outputs are expected to be *byte-identical*, not merely close: every
/// value it moves is integer or a copied float, with no arithmetic in between.
///
/// `previous` is the counter block the last rebuild published (for a fresh
/// table, the one [`ClothTopologyResident::new`](super::resident::ClothTopologyResident::new)
/// seeds), which is where the input live counts and the topology version come
/// from — exactly as the kernel reads them.
///
/// `vertices` and `edges` are the whole table generations (the live prefix
/// first, stale entries after), `tear_flags` is one flag per live edge, and
/// `splits` / `appends` must already satisfy the host admission contract, which
/// [`ClothTopologyResident::record`](super::resident::ClothTopologyResident::record)
/// documents — this twin mirrors the *kernel*, not admission.
///
/// Everything admission cannot decide on the host — a split of a particle the
/// previous rebuild deleted, an appended edge naming such a particle, a table
/// that would overflow its capacity, a tear-flag buffer that does not cover
/// every live edge — is refused here exactly as the device's `validate` pass
/// refuses it: wholesale, with the reason recorded in the counters and the table
/// generations left alone.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the kernel's parameter block exactly"
)]
#[must_use]
pub fn cpu_rebuild_topology(
    previous: TopologyCounts,
    plan: TopologyPlan,
    vertices: &[TopologyVertex],
    edges: &[TopologyEdge],
    tear_flags: &[u32],
    splits: &[TopologySplit],
    appends: &[TopologyAppend],
) -> CpuTopologyRebuild {
    let vertex_table_capacity = plan.vertex_table_capacity();
    let edge_table_capacity = plan.edge_table_capacity();

    // 0. Record validation, the `validate` pass. It runs before any table write
    //    and is wholesale: a rejected rebuild publishes nothing, so the tables
    //    keep the previous generation (the device's abort path copies the front
    //    generation forward for exactly this reason). Candidate refusals are
    //    packed as `reason << 24 | record` and accumulated with `max`, the same
    //    arbitration the device runs with `atomicMax`: the highest reason class
    //    wins and, within it, the highest record index, so the outcome does not
    //    depend on the order the checks happen to run in.
    let mut reject = 0u32;
    for (ordinal, split) in splits.iter().enumerate() {
        if split.source >= previous.live_vertices {
            reject = reject.max(pack_reject(RejectReason::SplitSourceDead, ordinal));
        }
    }
    for (ordinal, append) in appends.iter().enumerate() {
        for endpoint in [append.a, append.b] {
            if endpoint < SPLIT_BASE && endpoint >= previous.live_vertices {
                reject = reject.max(pack_reject(RejectReason::AppendEndpointDead, ordinal));
            }
        }
    }
    if (tear_flags.len() as u32) < previous.live_edges {
        reject = reject.max(pack_reject(RejectReason::TearFlagsTooShort, 0));
    }

    // 1. Survivor flags, with the same admission predicate as `edge_mark`.
    //    The domain is the whole TABLE, not the authored capacity: a rebuild
    //    that grew the live region past the authored capacity still has to visit
    //    its own duplicates and appends on the next pass, or they would silently
    //    vanish from the table while the edges naming them got dropped.
    let mut edge_keep = vec![0u32; edge_table_capacity];
    let mut dropped_edges = 0u32;
    for index in 0..edge_table_capacity {
        if (index as u32) >= previous.live_edges {
            // Padding slot: nothing is live here, so nothing survives.
            continue;
        }
        if tear_flags[index] != 0 {
            // Torn this rebuild; removal is the break, so it is not a defect.
            continue;
        }
        let edge = copy_or_default(edges, index);
        let admitted = edge.a < previous.live_vertices
            && edge.b < previous.live_vertices
            && edge.a != edge.b
            && edge.rest_length > EPS_REST;
        if admitted {
            edge_keep[index] = 1;
        } else {
            dropped_edges += 1;
        }
    }

    // 2. Dense edge slots: the exclusive scan of the keep flags.
    let mut edge_offsets = vec![0u32; edge_table_capacity];
    let mut survivor_total = 0u32;
    for index in 0..edge_table_capacity {
        edge_offsets[index] = survivor_total;
        survivor_total += edge_keep[index];
    }
    if survivor_total.saturating_add(appends.len() as u32) > edge_table_capacity as u32 {
        reject = reject.max(pack_reject(RejectReason::EdgeCapacity, 0));
    }

    // 3. Particle liveness: referenced by a survivor or an appended edge.
    let mut marked = vec![false; vertex_table_capacity];
    for index in 0..edge_table_capacity {
        if edge_keep[index] == 0 {
            continue;
        }
        let edge = copy_or_default(edges, index);
        marked[edge.a as usize] = true;
        marked[edge.b as usize] = true;
    }
    for append in appends {
        for endpoint in [append.a, append.b] {
            if endpoint < SPLIT_BASE {
                marked[endpoint as usize] = true;
            }
        }
    }

    // 4. Dense particle slots.
    let mut vertex_offsets = vec![0u32; vertex_table_capacity];
    let mut live_vertex_total = 0u32;
    for index in 0..vertex_table_capacity {
        vertex_offsets[index] = live_vertex_total;
        if marked[index] {
            live_vertex_total += 1;
        }
    }
    if live_vertex_total.saturating_add(splits.len() as u32) > vertex_table_capacity as u32 {
        reject = reject.max(pack_reject(RejectReason::VertexCapacity, 0));
    }

    if reject != 0 {
        let (reason, detail) = unpack_reject(reject);
        return CpuTopologyRebuild {
            counts: TopologyCounts {
                live_vertices: previous.live_vertices,
                live_edges: previous.live_edges,
                dropped_edges: 0,
                splits: 0,
                appends: 0,
                version: previous.version.wrapping_add(1),
                reject_reason: reason,
                reject_detail: detail,
            },
            vertices: padded(vertices, vertex_table_capacity),
            edges: padded(edges, edge_table_capacity),
            vertex_forward: Vec::new(),
            edge_forward: Vec::new(),
        };
    }

    // 5. Gather the live particles and write the particle forward map.
    let mut out_vertices = vec![TopologyVertex::default(); vertex_table_capacity];
    let mut vertex_forward = vec![DEAD; vertex_table_capacity];
    for index in 0..vertex_table_capacity {
        if !marked[index] {
            continue;
        }
        let dst = vertex_offsets[index] as usize;
        vertex_forward[index] = vertex_offsets[index];
        out_vertices[dst] = copy_or_default(vertices, index);
    }

    // 6. Split duplicates go to the fresh tail slots, in application order.
    //    Each duplicate carries the caller's own root, so two live particles
    //    never share an identity. The source is live and the slot is in bounds
    //    because admission proved both before the rebuild ran.
    for (ordinal, split) in splits.iter().enumerate() {
        let dst = live_vertex_total as usize + ordinal;
        let mut duplicate = copy_or_default(vertices, split.source as usize);
        duplicate.root = split.root;
        out_vertices[dst] = duplicate;
    }

    // 7. Gather the survivors, remapping both endpoints.
    let mut out_edges = vec![TopologyEdge::default(); edge_table_capacity];
    let mut edge_forward = vec![DEAD; edge_table_capacity];
    for index in 0..edge_table_capacity {
        if edge_keep[index] == 0 {
            continue;
        }
        let src = copy_or_default(edges, index);
        let dst = edge_offsets[index] as usize;
        edge_forward[index] = edge_offsets[index];
        out_edges[dst] = TopologyEdge {
            a: vertex_forward[src.a as usize],
            b: vertex_forward[src.b as usize],
            rest_length: src.rest_length,
            compliance: src.compliance,
            damage: src.damage,
        };
    }

    // 8. Appended constraints land after the survivors, in authored order. A
    //    real endpoint resolves through the forward map, which is a dense slot
    //    because a survivor or a mark must reference it; a split endpoint
    //    resolves past the live particles, where section 6 put the duplicate.
    for (ordinal, append) in appends.iter().enumerate() {
        let dst = survivor_total as usize + ordinal;
        let endpoint = |value: u32| {
            if value >= SPLIT_BASE {
                live_vertex_total + (value - SPLIT_BASE)
            } else {
                vertex_forward[value as usize]
            }
        };
        out_edges[dst] = TopologyEdge {
            a: endpoint(append.a),
            b: endpoint(append.b),
            rest_length: append.rest_length,
            compliance: append.compliance,
            damage: 0.0,
        };
    }

    CpuTopologyRebuild {
        counts: TopologyCounts {
            live_vertices: live_vertex_total + splits.len() as u32,
            live_edges: survivor_total + appends.len() as u32,
            dropped_edges,
            splits: splits.len() as u32,
            appends: appends.len() as u32,
            version: previous.version.wrapping_add(1),
            reject_reason: 0,
            reject_detail: 0,
        },
        vertices: out_vertices,
        edges: out_edges,
        vertex_forward,
        edge_forward,
    }
}

/// Bits of a packed rejection that carry the offending record index.
const REJECT_RECORD_MASK: u32 = 0x00ff_ffff;

/// Packs a refusal reason and its record index into the single word the device
/// arbitrates with `atomicMax`, so the highest reason class wins and, within it,
/// the highest index — deterministic regardless of thread order.
#[must_use]
fn pack_reject(reason: RejectReason, record: usize) -> u32 {
    (reason.code() << 24) | ((record as u32) & REJECT_RECORD_MASK)
}

/// Splits a packed rejection back into `(reason, record)`.
#[must_use]
fn unpack_reject(packed: u32) -> (u32, u32) {
    (packed >> 24, packed & REJECT_RECORD_MASK)
}

/// Copies `values` into a fresh buffer of exactly `len` entries, zero-filling the
/// tail — the `CPU` mirror of the device's copy-on-abort, which reproduces the
/// previous table generation byte for byte.
#[must_use]
fn padded<T: Copy + Default>(values: &[T], len: usize) -> Vec<T> {
    let mut out = vec![T::default(); len];
    for (dst, src) in out.iter_mut().zip(values.iter()) {
        *dst = *src;
    }
    out
}

/// Reads `index` from a possibly-short table, treating a missing entry as a
/// zeroed record — the `CPU` mirror of a device read that admission proved in
/// bounds. Never panics on a short table.
#[inline]
fn copy_or_default<T: Copy + Default>(values: &[T], index: usize) -> T {
    values.get(index).copied().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    /// Scalar type shared with [`prism_physics_core`] (`f32`).
    type Real = f32;

    /// Independent brute-force reference re-deriving the break predicate inline,
    /// so the delegating twin is anchored against first-principles math rather
    /// than against the same `prism_physics_core` function it calls.
    fn brute_force(
        positions: &[Vec3],
        edges: &[ClothTearEdge],
        params: TearingParams,
    ) -> (Vec<u32>, u32) {
        const EPS_REST: Real = 1e-9;
        let break_strain = params.sanitized().break_strain;
        let mut flags = Vec::with_capacity(edges.len());
        let mut torn = 0u32;
        for e in edges {
            let in_range = (e.a as usize) < positions.len() && (e.b as usize) < positions.len();
            let tears = if in_range && e.rest_length > EPS_REST {
                let len = (positions[e.a as usize] - positions[e.b as usize]).length();
                let strain = (len - e.rest_length) / e.rest_length;
                strain > break_strain
            } else {
                false
            };
            if tears {
                flags.push(1);
                torn += 1;
            } else {
                flags.push(0);
            }
        }
        (flags, torn)
    }

    fn edge(a: u32, b: u32, rest: f32) -> ClothTearEdge {
        ClothTearEdge::new(a, b, rest)
    }

    #[test]
    fn empty_edges_return_empty() {
        let (flags, torn) = cpu_cloth_tearing(&[], &[], TearingParams::default());
        assert!(flags.is_empty());
        assert_eq!(torn, 0);
    }

    #[test]
    fn over_strained_edge_tears() {
        let positions = [Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0)];
        let edges = [edge(0, 1, 1.0)];
        let (flags, torn) = cpu_cloth_tearing(&positions, &edges, TearingParams::new(0.5));
        assert_eq!(flags, vec![1]);
        assert_eq!(torn, 1);
    }

    #[test]
    fn within_threshold_survives() {
        let positions = [Vec3::ZERO, Vec3::new(1.4, 0.0, 0.0)];
        let edges = [edge(0, 1, 1.0)];
        let (flags, torn) = cpu_cloth_tearing(&positions, &edges, TearingParams::new(0.5));
        assert_eq!(flags, vec![0]);
        assert_eq!(torn, 0);
    }

    #[test]
    fn compression_never_tears() {
        let positions = [Vec3::ZERO, Vec3::new(0.1, 0.0, 0.0)];
        let edges = [edge(0, 1, 1.0)];
        let (flags, torn) = cpu_cloth_tearing(&positions, &edges, TearingParams::new(0.5));
        assert_eq!(flags, vec![0]);
        assert_eq!(torn, 0);
    }

    #[test]
    fn degenerate_and_out_of_range_never_tear() {
        let positions = [Vec3::ZERO, Vec3::new(5.0, 0.0, 0.0)];
        let edges = [edge(0, 1, 0.0), edge(0, 9, 1.0)];
        let (flags, torn) = cpu_cloth_tearing(&positions, &edges, TearingParams::new(0.1));
        assert_eq!(flags, vec![0, 0]);
        assert_eq!(torn, 0);
    }

    #[test]
    fn nan_and_negative_threshold_tear_nothing() {
        let positions = [Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)];
        let edges = [edge(0, 1, 1.0)];
        let (flags_nan, torn_nan) =
            cpu_cloth_tearing(&positions, &edges, TearingParams::new(Real::NAN));
        assert_eq!(flags_nan, vec![0]);
        assert_eq!(torn_nan, 0);
        let (flags_neg, torn_neg) = cpu_cloth_tearing(&positions, &edges, TearingParams::new(-1.0));
        assert_eq!(flags_neg, vec![0]);
        assert_eq!(torn_neg, 0);
    }

    #[test]
    fn matches_brute_force_over_mixed_edges() {
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.3, 0.0),
            Vec3::new(0.1, 1.0, 0.4),
            Vec3::new(-1.5, 0.2, 0.9),
        ];
        let edges = [
            edge(0, 1, 1.0),  // stretched hard -> tears
            edge(1, 2, 1.3),  // at rest
            edge(2, 3, 0.5),  // stretched hard -> tears
            edge(3, 4, 3.0),  // compressed
            edge(0, 4, 0.0),  // degenerate
            edge(0, 42, 1.0), // out of range
        ];
        let params = TearingParams::new(0.4);
        let (flags, torn) = cpu_cloth_tearing(&positions, &edges, params);
        let (ref_flags, ref_torn) = brute_force(&positions, &edges, params);
        assert_eq!(torn, ref_torn);
        assert_eq!(flags, ref_flags);
    }
}
