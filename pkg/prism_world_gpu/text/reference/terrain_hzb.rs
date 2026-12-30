//! Golden twin for the hierarchical Z buffer.
//!
//! This is the CPU mirror of `terrain_hzb.wgsl` plus the host query rule. Per
//! `docs/CODE_RULES.md` §8.1/§8.2 it exists only for parity checks and
//! determinism tests; the device chain stays the production path and nothing in
//! `src/` depends on this file outside `cfg(test)`.
//!
//! The twin reads nothing but flat `u32` words and a base extent, so it shares no
//! type with the crate and cannot agree with it by construction. It lays the
//! chain out from scratch, reduces it with its own loop, and answers queries with
//! its own fold, all in plain integer arithmetic. Because the kernel contains no
//! float and no atomic, the comparison is **exact**: the twin's words must equal
//! the device's words, not approximate them.
//!
//! # The layout it mirrors
//!
//! Level `l` covers `ceil(base / 2^l)` cells on each axis and stores two words
//! per cell: `near` (the nearest recorded occluder depth under the cell) then
//! `far` (the farthest). Levels are concatenated from 0, so level `l` starts at
//! `2 * sum_of_lower_level_cells`. A cell with no recorded geometry is
//! `DEPTH_FAR` in both words.
//!
//! # The rule it mirrors
//!
//! `near(parent) = min(children near)`, `far(parent) = max(children far)`. One
//! unrecorded child therefore poisons every ancestor's `far` to `DEPTH_FAR`,
//! which is what makes an incomplete chain unable to cull anything, while `near`
//! stays the nearest real bound and can still prove a rectangle visible.
//!
//! A query walks levels from the finest, skipping any level whose covering cell
//! count exceeds `QUERY_CELLS`, and answers at the first level that fits:
//!
//! * `nearest >= near_depth` -> visible (the minimum tree proved it),
//! * otherwise `occluded = farthest >=? near_depth` is false, i.e.
//!   `farthest < near_depth`.
//!
//! Comparing the two extremes, and keeping the `far < near_depth` strict
//! inequality, are both load-bearing: the first keeps a partly recorded rectangle
//! alive, the second makes the device one step more conservative than the host's
//! `blocked <= nearest` rule.

// Each test target uses a different subset of the twin.
#![allow(dead_code)]

/// A cell with no recorded occluder; identical to the WGSL constant.
pub const DEPTH_FAR: u32 = u32::MAX;

/// Most level cells one query may fold; identical to the WGSL constant.
pub const QUERY_CELLS: u32 = 4;

/// Most levels a chain may have; identical to the ABI constant.
pub const MAX_LEVELS: u32 = 16;

/// `ceil(value / 2^shift)` without an intermediate overflow.
fn span(value: u32, shift: u32) -> u32 {
    value.div_ceil(1u32 << shift)
}

/// How many levels a chain over `base` has: the widest axis doubled until one.
pub fn levels_of(base: [u32; 2]) -> u32 {
    let widest = base[0].max(base[1]);
    let mut levels = 1;
    let mut covered = 1;
    while covered < widest {
        covered = covered.saturating_mul(2);
        levels += 1;
    }
    levels
}

/// The cell extent of `level`.
pub fn cells_at(base: [u32; 2], level: u32) -> [u32; 2] {
    [span(base[0], level), span(base[1], level)]
}

/// The first word of `level`.
pub fn offset_of(base: [u32; 2], level: u32) -> u32 {
    let mut offset = 0;
    for lower in 0..level {
        let cells = cells_at(base, lower);
        offset += 2 * cells[0] * cells[1];
    }
    offset
}

/// Words in a chain over `base`.
pub fn word_count(base: [u32; 2]) -> u32 {
    let mut words = 0;
    for level in 0..levels_of(base) {
        let cells = cells_at(base, level);
        words += 2 * cells[0] * cells[1];
    }
    words
}

/// Seeds level 0 from `depths`, one word per cell, with `(depth, depth)` pairs.
///
/// The twin writes the pairs directly, without the crate's resize-and-reduce
/// helper, so a disagreement in the empty-cell convention shows up as a word
/// mismatch rather than being papered over.
pub fn seed_words(base: [u32; 2], depths: &[u32]) -> Vec<u32> {
    let entries = (base[0] * base[1]) as usize;
    assert_eq!(depths.len(), entries, "one depth per level-0 cell");
    let mut words = Vec::with_capacity(word_count(base) as usize);
    for depth in depths {
        words.push(*depth);
        words.push(*depth);
    }
    words.resize(word_count(base) as usize, DEPTH_FAR);
    words
}

/// Reduces level 0 into every higher level, in place.
///
/// Written as an explicit parent sweep rather than the crate's `fold` helper:
/// each parent visits its four candidate children by coordinate, so an
/// off-by-one in the child range cannot cancel out.
pub fn reduce_chain(base: [u32; 2], words: &mut [u32]) {
    for level in 1..levels_of(base) {
        let parent = cells_at(base, level);
        let child = cells_at(base, level - 1);
        let parent_offset = offset_of(base, level);
        let child_offset = offset_of(base, level - 1);
        for y in 0..parent[1] {
            for x in 0..parent[0] {
                let mut nearest = DEPTH_FAR;
                let mut farthest = 0u32;
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let cx = 2 * x + dx;
                        let cy = 2 * y + dy;
                        if cx >= child[0] || cy >= child[1] {
                            continue;
                        }
                        let at = (child_offset + 2 * (cy * child[0] + cx)) as usize;
                        nearest = nearest.min(words[at]);
                        farthest = farthest.max(words[at + 1]);
                    }
                }
                let out = (parent_offset + 2 * (y * parent[0] + x)) as usize;
                words[out] = nearest;
                words[out + 1] = farthest;
            }
        }
    }
}

/// Seeds and reduces a whole chain from a level-0 depth source.
pub fn build_chain(base: [u32; 2], depths: &[u32]) -> Vec<u32> {
    let mut words = seed_words(base, depths);
    reduce_chain(base, &mut words);
    words
}

/// One query answer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Answer {
    /// Whether the rectangle is entirely hidden by nearer recorded geometry.
    pub occluded: bool,
    /// Whether the `near` extreme proved the rectangle visible.
    pub proven_visible: bool,
    /// The level the answer came from.
    pub level: u32,
    /// The nearest recorded occluder under the rectangle.
    pub nearest: u32,
    /// The farthest recorded occluder under the rectangle.
    pub farthest: u32,
}

/// Answers one query, or `None` when the rectangle is refused.
///
/// A refused rectangle is out of range, inverted or wider than the level-0 grid;
/// the caller must treat it as "not occluded", exactly as the kernel does.
pub fn query(
    words: &[u32],
    base: [u32; 2],
    min: [u32; 2],
    max: [u32; 2],
    near_depth: u32,
) -> Option<Answer> {
    if min[0] > max[0] || min[1] > max[1] {
        return None;
    }
    if max[0] >= base[0] || max[1] >= base[1] {
        return None;
    }
    for level in 0..levels_of(base) {
        let x0 = min[0] / (1u32 << level);
        let x1 = max[0] / (1u32 << level);
        let y0 = min[1] / (1u32 << level);
        let y1 = max[1] / (1u32 << level);
        let cells = (x1 - x0 + 1) * (y1 - y0 + 1);
        if cells > QUERY_CELLS {
            continue;
        }
        let extent = cells_at(base, level);
        let offset = offset_of(base, level);
        let mut nearest = DEPTH_FAR;
        let mut farthest = 0u32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let at = (offset + 2 * (y * extent[0] + x)) as usize;
                nearest = nearest.min(words[at]);
                farthest = farthest.max(words[at + 1]);
            }
        }
        let proven_visible = nearest >= near_depth;
        return Some(Answer {
            occluded: !proven_visible && farthest < near_depth,
            proven_visible,
            level,
            nearest,
            farthest,
        });
    }
    None
}

/// The host angular-pyramid rule evaluated on one claimed cell.
///
/// `terrain_occlusion.rs` culls a tile when `cell_depth > 0` and
/// `cell_depth <= nearest`, i.e. the occluder's claimed depth is at least as near
/// as the tile. The twin spells that out so a test can put the two rules side by
/// side on the same integer depth: the host keeps the equality case, the device
/// does not.
pub fn host_rule(claimed_depth: u32, near_depth: u32) -> bool {
    claimed_depth != 0 && claimed_depth != DEPTH_FAR && claimed_depth <= near_depth
}
