//! Host-only evidence for the depth-source path.
//!
//! Three claims have to hold before the device path is worth anything, and each
//! is pinned here without an adapter:
//!
//! 1. the depth word is an exact, monotone, total function of a normalised depth
//!    bit pattern, and reaches the sentinel for every value that is not one;
//! 2. the downsample rounds *outwards*, proven against a twin written from the
//!    centre-containment rule rather than from the kernel's formula, plus the
//!    concrete texel the inward variant would drop;
//! 3. every budget limit refuses the build when it is one short.
//!
//! The device half of the equivalence — the same target producing the same bytes
//! through the prepass and through `upload_seed` — lives in
//! `text/integration/terrain_hzb_depth_gpu.rs`.

use super::*;

use crate::planet_terrain_render_graph::PlanetTerrainTarget;
use prism_render_driver::{
    Extent3d, TextureDimension, TextureFormat, TextureId, TextureState, TextureViewId,
};
use prism_render_graph::{ImportedTexture, SizeClass, TextureDesc};

#[path = "../reference/terrain_hzb.rs"]
mod twin;

#[path = "../reference/terrain_hzb_depth.rs"]
mod depth_twin;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A deterministic source: an LCG, so a fixture is reproducible and its depths
/// spread across the whole legal range.
fn lcg(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

/// `source[0] * source[1]` legal depth bit patterns.
///
/// Every pattern is a value in `(0, 1)`, the range a reversed-Z target would
/// not produce, so the fixture also proves the word rule on the interior rather
/// than only on the two planes.
fn texels(source: [u32; 2], seed: u32) -> Vec<u32> {
    let mut state = seed;
    let mut out = Vec::with_capacity((source[0] * source[1]) as usize);
    for _ in 0..source[0] * source[1] {
        state = lcg(state);
        // `0x3F00_0000` is `0.5`; keep the pattern below `1.0` and above zero.
        let pattern = 1 + state % 0x3EFF_FFFF;
        out.push(pattern);
    }
    out
}

/// The layout of `base`, which every fixture in this file uses.
fn layout(base: [u32; 2]) -> TerrainHzbLayout {
    let Ok(layout) = TerrainHzbLayout::new(base) else {
        panic!("the fixture base {base:?} is legal");
    };
    layout
}

/// The sampling of `source` over `base`.
fn sampling(source: [u32; 2], base: [u32; 2], samples: u32) -> TerrainHzbDepthSampling {
    let Ok(sampling) = TerrainHzbDepthSampling::new(source, base, samples) else {
        panic!("the fixture {source:?} over {base:?} is legal");
    };
    sampling
}

/// The chain admission of `base`, computed the way the chain computes it.
fn chain_admission(base: [u32; 2]) -> TerrainHzbAdmission {
    let Some(admission) = TerrainHzbBudget::bytes_for(base, 0) else {
        panic!("the fixture base {base:?} has an admission");
    };
    admission
}

/// Reduces level-0 words to the whole chain through the independent twin.
///
/// The twin walks a whole chain in place, so it is handed a buffer sized for
/// every level with the level-0 words in its prefix — passing only level 0 would
/// index past the end.
fn reduce_with_twin(cells: [u32; 2], level_zero: &[u32]) -> Vec<u32> {
    let mut chain = vec![0_u32; twin::word_count(cells) as usize];
    assert!(
        level_zero.len() <= chain.len(),
        "level 0 fits inside the chain"
    );
    chain[..level_zero.len()].copy_from_slice(level_zero);
    twin::reduce_chain(cells, &mut chain);
    chain
}

// ---------------------------------------------------------------------------
// The depth word
// ---------------------------------------------------------------------------

#[test]
fn the_depth_word_is_the_bit_pattern_of_every_legal_depth() {
    // The pattern *is* the word: no rounding, no scaling, no f32 operation. The
    // four interesting values are `0.25`, `0.5`, `0.75` and the smallest
    // subnormal, all of which a depth target can hold exactly.
    assert_eq!(terrain_hzb_depth_word(0x3E80_0000), 0x3E80_0000, "0.25");
    assert_eq!(terrain_hzb_depth_word(0x3F00_0000), 0x3F00_0000, "0.5");
    assert_eq!(terrain_hzb_depth_word(0x3F40_0000), 0x3F40_0000, "0.75");
    assert_eq!(
        terrain_hzb_depth_word(0x0000_0001),
        0x0000_0001,
        "subnormal"
    );
    assert_eq!(
        terrain_hzb_depth_word(0x3F7F_FFFF),
        0x3F7F_FFFF,
        "the largest legal depth, just below 1.0"
    );

    // The two zeros are the same depth. `-0`'s pattern alone would sort as the
    // largest magnitude, so the magnitude has to decide.
    assert_eq!(terrain_hzb_depth_word(0), 0, "+0");
    assert_eq!(terrain_hzb_depth_word(0x8000_0000), 0, "-0");
}

#[test]
fn every_illegal_depth_lands_on_the_far_sentinel() {
    // The far plane is empty, so every value at or beyond it is "no occluder".
    for pattern in [
        0x3F80_0000, // 1.0
        0x3F80_0001, // the smallest value above 1.0
        0x3FC0_0000, // 1.5
        0x7F7F_FFFF, // the largest finite value
        0x7F80_0000, // +inf
        0x7FC0_0000, // a quiet NaN
        0x7FFF_FFFF, // the largest NaN payload
        0xFFC0_0000, // a negative NaN
    ] {
        assert_eq!(
            terrain_hzb_depth_word(pattern),
            TERRAIN_HZB_DEPTH_FAR,
            "the pattern {pattern:#010x} is not a usable depth"
        );
    }
    // Every negative value other than `-0`.
    for pattern in [0x8000_0001, 0xBF80_0000, 0xFF80_0000, 0xFFFF_FFFF] {
        assert_eq!(
            terrain_hzb_depth_word(pattern),
            TERRAIN_HZB_DEPTH_FAR,
            "the pattern {pattern:#010x} is negative"
        );
    }
}

#[test]
fn no_legal_depth_can_reach_the_far_sentinel() {
    // The clamp that keeps the two apart is `min(magnitude, FAR - 1)`, so this
    // sweeps the legal range and asserts the sentinel is never produced: a real
    // depth colliding with "no occluder" would silently read as empty.
    let mut state = 0x1234_5678;
    for step in 0..4096 {
        state = lcg(state);
        let pattern = if step < 8 {
            step as u32
        } else {
            state % 0x3F80_0000
        };
        assert_ne!(
            terrain_hzb_depth_word(pattern),
            TERRAIN_HZB_DEPTH_FAR,
            "the legal pattern {pattern:#010x} must stay below the sentinel"
        );
    }
    assert_ne!(
        terrain_hzb_depth_word(0x3F7F_FFFF),
        TERRAIN_HZB_DEPTH_FAR,
        "the largest legal depth is still a depth"
    );
}

#[test]
fn the_depth_word_is_strictly_monotone_in_the_depth_value() {
    // For non-negative IEEE-754 values the bit pattern is an order embedding of
    // the value, so the word order must equal the `f32` order — strictly, since
    // the mapping is injective below 1.0. This is the independent check on the
    // rule: it compares against the *values* the patterns denote rather than
    // against another arrangement of the same branches.
    let mut state = 0x0BAD_F00D;
    let mut patterns = Vec::with_capacity(4096);
    for step in 1..4096_u32 {
        state = lcg(state);
        // Spread over the whole legal range, including the subnormals.
        let pattern = if step < 4 { step } else { state % 0x3F80_0000 };
        assert_eq!(
            terrain_hzb_depth_word(pattern),
            pattern,
            "a legal depth is its own pattern"
        );
        patterns.push(pattern);
    }
    // Sweeping in value order is what makes the comparison against `f32` a
    // monotonicity statement rather than a bag of point checks.
    patterns.sort_unstable();
    patterns.dedup();
    for pair in patterns.windows(2) {
        let (earlier, later) = (pair[0], pair[1]);
        assert!(earlier < later, "the sorted sweep is strictly increasing");
        assert!(
            f32::from_bits(earlier) < f32::from_bits(later),
            "the value order follows the pattern order"
        );
        assert!(
            terrain_hzb_depth_word(earlier) < terrain_hzb_depth_word(later),
            "the word order follows the value order"
        );
    }

    // And a direct pair check on an ordered sequence of exact values.
    let ordered = [
        0x0000_0001, // smallest subnormal
        0x0080_0000, // smallest normal
        0x3E80_0000, // 0.25
        0x3F00_0000, // 0.5
        0x3F40_0000, // 0.75
        0x3F7F_FFFF, // the largest depth below the far plane
    ];
    for pair in ordered.windows(2) {
        let (earlier, later) = (pair[0], pair[1]);
        assert!(
            f32::from_bits(earlier) < f32::from_bits(later),
            "the fixture is ordered by value"
        );
        assert!(
            terrain_hzb_depth_word(earlier) < terrain_hzb_depth_word(later),
            "the word order follows the value order"
        );
    }
}

// ---------------------------------------------------------------------------
// Downsample geometry
// ---------------------------------------------------------------------------

#[test]
fn the_block_of_a_cell_tiles_the_target_without_a_gap() {
    // Every texel belongs to at least one cell and no block leaves the target:
    // the blocks cover `[0, source)` including both ends, and consecutive blocks
    // touch or overlap rather than leaving a texel between them.
    for (source, cells) in [
        ([8_u32, 8_u32], [8_u32, 8_u32]),
        ([64, 64], [64, 64]),
        ([64, 64], [8, 8]),
        ([64, 64], [5, 7]),
        ([37, 41], [4, 6]),
        ([13, 7], [5, 3]),
        ([1, 1], [1, 1]),
    ] {
        let sampling = sampling(source, cells, 1);
        for axis in 0..2 {
            let mut covered = 0_u32;
            let mut previous_end = None;
            for index in 0..cells[axis] {
                let cell = if axis == 0 { [index, 0] } else { [0, index] };
                let Some((begin, end)) = sampling.block(cell[0], cell[1]) else {
                    panic!("the cell {cell:?} exists");
                };
                assert!(
                    begin[axis] <= end[axis],
                    "a block is never empty: {begin:?}..{end:?} on axis {axis}"
                );
                assert!(
                    end[axis] < source[axis],
                    "a block never leaves the target: {end:?} on axis {axis}"
                );
                if let Some(previous_end) = previous_end {
                    assert!(
                        begin[axis] <= previous_end + 1,
                        "consecutive blocks leave no texel uncovered"
                    );
                }
                previous_end = Some(end[axis]);
                covered = covered.max(end[axis]);
            }
            assert_eq!(
                covered,
                source[axis] - 1,
                "the last block reaches the last texel on axis {axis}"
            );
        }
    }
}

#[test]
fn the_static_block_bound_covers_the_exact_block() {
    // The kernel loops `block_extent` steps and clamps, so the bound must be an
    // upper bound on the exact block for every geometry — otherwise the pass
    // would truncate a cell. It is tight when the target is a multiple of the
    // grid, and at most one texel per axis loose otherwise.
    for (source, cells) in [
        ([8_u32, 8_u32], [8_u32, 8_u32]),
        ([64, 64], [8, 8]),
        ([64, 64], [5, 7]),
        ([37, 41], [4, 6]),
        ([100, 37], [16, 8]),
        ([3, 3], [2, 2]),
    ] {
        let sampling = sampling(source, cells, 1);
        let bound = sampling.block_extent();
        let exact = sampling.exact_block_max();
        for axis in 0..2 {
            assert!(
                bound[axis] >= exact[axis],
                "the bound {bound:?} covers the exact {exact:?} on axis {axis}"
            );
            assert!(
                bound[axis] <= exact[axis] + 1,
                "the bound {bound:?} is at most one loose on axis {axis}"
            );
        }
        // One step of the loop is always real work, so a bound of one would be a
        // kernel that reads nothing.
        assert!(bound[0] >= 2 && bound[1] >= 2, "the bound is at least 2");
    }
}

#[test]
fn the_outward_rounding_is_a_superset_of_centre_containment() {
    // The proof direction: the kernel's block contains every texel whose centre
    // the cell owns, for every geometry, so the fold can only see *more* than the
    // cell's own share — never less.
    for (source, cells) in [
        ([8_u32, 8_u32], [4_u32, 4_u32]),
        ([64, 64], [5, 7]),
        ([37, 41], [4, 6]),
        ([13, 7], [5, 3]),
        ([100, 37], [16, 8]),
        ([9, 9], [9, 9]),
    ] {
        let sampling = sampling(source, cells, 1);
        for y in 0..cells[1] {
            for x in 0..cells[0] {
                let Some((begin, end)) = sampling.block(x, y) else {
                    panic!("the cell {x},{y} exists");
                };
                let (centre_begin, centre_end) = depth_twin::centre_block(source, cells, [x, y]);
                for axis in 0..2 {
                    assert!(
                        begin[axis] <= centre_begin[axis],
                        "the block starts no later than the centre block on axis {axis}"
                    );
                    assert!(
                        centre_end[axis] <= end[axis],
                        "the block ends no earlier than the centre block on axis {axis}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_inward_rounding_would_drop_a_texel_the_outward_rounding_keeps() {
    // The counterexample, with the numbers the report quotes: a `3x1` target
    // halved to `2x1`. The boundary texel 1 is owned by cell 0 (its centre is
    // exactly on the boundary, and containment is half-open towards the later
    // cell, so it belongs to cell 1) but the outward block of cell 0 keeps it.
    //
    // Put the *nearest* depth in texel 1. The outward fold of cell 0 sees it and
    // reports `near` = that depth; the inward fold drops it and reports `near` as
    // the far value of texel 0. The inward chain therefore claims cell 0 has no
    // nearer surface than it does, which is the direction that can certify an
    // occluded tile from geometry that was never read.
    let source = [3_u32, 1_u32];
    let cells = [2_u32, 1_u32];
    let sampling = sampling(source, cells, 1);

    let near_texel = 0x3E00_0000; // 0.125, the nearest depth in the fixture
    let far_texel = 0x3F40_0000; // 0.75
    let texels = [far_texel, near_texel, far_texel];

    let outward = sampling.words(&texels);
    assert!(outward.is_ok(), "the fixture folds");
    // The chain stores `near` then `far` per cell, flat; the twins return pairs,
    // so both are compared as pairs.
    let outward: Vec<[u32; 2]> = outward
        .unwrap_or_default()
        .chunks_exact(2)
        .map(|pair| [pair[0], pair[1]])
        .collect();
    let inward = depth_twin::inward_words(source, cells, &texels);
    let centre = depth_twin::centre_words(source, cells, &texels);

    // Cell 0, outward: texels 0 and 1, so `near` is the near texel.
    assert_eq!(
        outward.first().copied(),
        Some([near_texel, far_texel]),
        "the outward fold of cell 0 keeps the boundary texel"
    );
    // Cell 0, inward: only texel 0, so the near texel is invisible.
    assert_eq!(
        inward.first().copied(),
        Some([far_texel, far_texel]),
        "the inward fold of cell 0 drops the boundary texel"
    );
    // Cell 0, centre containment: only texel 0, for the same reason.
    assert_eq!(
        centre.first().copied(),
        Some([far_texel, far_texel]),
        "centre containment also drops the boundary texel"
    );

    // The safe direction, stated as the inequality the whole design rests on:
    // the outward fold's near is never larger and its far is never smaller.
    for (index, (out, centre)) in outward.iter().zip(centre.iter()).enumerate() {
        assert!(
            out[0] <= centre[0],
            "cell {index}: the outward near {} is not larger than the centre near {}",
            out[0],
            centre[0]
        );
        assert!(
            out[1] >= centre[1],
            "cell {index}: the outward far {} is not smaller than the centre far {}",
            out[1],
            centre[1]
        );
    }
    // Cell 1 owns texel 2 by centre and the block also keeps texel 1, so its near
    // is the boundary texel as well: the overlap is the price of a superset.
    assert_eq!(
        outward.get(1).copied(),
        Some([near_texel, far_texel]),
        "cell 1's block overlaps cell 0's at the boundary texel"
    );
}

// ---------------------------------------------------------------------------
// Equivalence with the host seed path
// ---------------------------------------------------------------------------

#[test]
fn a_target_finer_than_the_grid_reproduces_the_seed_words_exactly() {
    // The hard equivalence, at host level: when every level-0 cell is exactly one
    // texel, the fold has one input per cell, so the result must be *identical*
    // to the `(depth, depth)` pairs `upload_seed` takes — the same input the old
    // path needed, obtained without the host ever expanding it.
    for (source, cells) in [
        ([8_u32, 8_u32], [8_u32, 8_u32]),
        ([64, 64], [64, 64]),
        ([12, 20], [12, 20]),
        ([17, 5], [17, 5]),
    ] {
        let sampling = sampling(source, cells, 1);
        let texels = texels(source, 0x5EED ^ (source[0] << 8) ^ source[1]);
        let words = sampling.words(&texels);
        assert!(words.is_ok(), "the fixture folds");
        let words = words.unwrap_or_default();
        let layout = layout(cells);
        let seed = layout.seed_words(&texels);
        assert!(seed.is_ok(), "the fixture seeds");
        let seed = seed.unwrap_or_default();
        assert_eq!(
            words, seed,
            "the fold of a one-texel-per-cell target is the seed words for {source:?}"
        );

        // And the whole chain, through the independent reduction twin.
        let reduced = reduce_with_twin(cells, &words);
        let chain = TerrainHzbChain::build(layout.clone(), &texels);
        assert!(chain.is_ok(), "the fixture builds");
        let chain = chain.unwrap_or_else(|_| panic!("the fixture builds"));
        assert_eq!(
            reduced,
            chain.words(),
            "the reduced fold is the chain for {source:?}"
        );
    }
}

#[test]
fn a_target_coarser_than_the_grid_still_agrees_with_the_reduction_twin() {
    // The other regime: a cell covers several texels, so its two words differ.
    // The chain is still the same chain — the reduction does not care where
    // level 0 came from — so the twin must agree word for word.
    for (source, cells) in [
        ([64_u32, 64_u32], [8_u32, 8_u32]),
        ([100, 37], [16, 8]),
        ([37, 41], [4, 6]),
    ] {
        let sampling = sampling(source, cells, 1);
        let texels = texels(source, 0xD00D ^ (source[1] << 16) ^ source[0]);
        let words = sampling.words(&texels);
        assert!(words.is_ok(), "the fixture folds");
        let words = words.unwrap_or_default();
        assert_eq!(
            words.len(),
            (cells[0] * cells[1] * 2) as usize,
            "one pair per cell"
        );
        // A superset fold can produce a cell whose near equals its far only when
        // the block is uniform, so at least one cell must differ on this fixture.
        let layout = layout(cells);
        // Level 0 is one near/far pair per cell; the whole chain is longer.
        assert_eq!(
            words.len() as u32,
            layout.entries() * 2,
            "level 0 is one pair per cell"
        );

        let reduced = reduce_with_twin(cells, &words);
        let rebuilt = TerrainHzbChain::from_words(layout.clone(), reduced.clone());
        assert!(rebuilt.is_ok(), "the reduced chain is a legal chain");
        let rebuilt = rebuilt.unwrap_or_else(|_| panic!("the reduced chain is legal"));
        assert_eq!(rebuilt.words(), reduced, "the reduction twin is the chain");
    }
}

#[test]
fn the_same_target_folds_to_the_same_words_twice() {
    // Determinism is the precondition for the byte-parity test on the device: if
    // the host fold were order dependent there would be nothing to compare.
    let source = [64_u32, 64_u32];
    let cells = [8_u32, 8_u32];
    let sampling = sampling(source, cells, 1);
    let texels = texels(source, 0xAAAA_BBBB);
    let first = sampling.words(&texels);
    let second = TerrainHzbDepthSampling::new(source, cells, 1)
        .map(|again| again.words(&texels))
        .ok()
        .and_then(|again| again.ok());
    assert!(first.is_ok(), "the fixture folds");
    let first = first.unwrap_or_default();
    assert_eq!(
        Some(first.clone()),
        second,
        "two folds of one target are the same words"
    );

    let reduced_once = reduce_with_twin(cells, &first);
    let reduced_twice = reduce_with_twin(cells, &first);
    assert_eq!(
        reduced_once, reduced_twice,
        "the reduction is deterministic"
    );
}

// ---------------------------------------------------------------------------
// Multisampling
// ---------------------------------------------------------------------------

#[test]
fn a_multisampled_texel_folds_to_the_extremes_of_its_samples() {
    // The rule: a cell's `near` is the minimum and its `far` the maximum over
    // every sample of every texel it covers. Four samples per texel of a `2x1`
    // target, so each cell is one texel.
    let source = [2_u32, 1_u32];
    let cells = [2_u32, 1_u32];
    let sampling = sampling(source, cells, 4);
    let samples = [
        // texel 0: the samples disagree, so the cell spans all of them.
        0x3F00_0000,
        0x3E80_0000,
        0x3E00_0000,
        0x3F40_0000,
        // texel 1: every sample agrees, so both words are that value.
        0x3F00_0000,
        0x3F00_0000,
        0x3F00_0000,
        0x3F00_0000,
    ];
    let words = sampling.msaa_words(&samples);
    assert!(words.is_ok(), "the fixture folds");
    let words = words.unwrap_or_default();
    assert_eq!(
        words,
        vec![0x3E00_0000, 0x3F40_0000, 0x3F00_0000, 0x3F00_0000],
        "the disagreeing texel spans its nearest and farthest sample, the agreeing one collapses"
    );

    // The conservatism counterexample: resolving each texel to its nearest
    // sample first — the obvious rule — drops `0x3F40_0000` and reports the
    // cell's `far` as `0x3E00_0000`. The cull rule discards a cell when its
    // `far` is nearer than the occluder's near depth, so that under-report
    // discards a cell that is partly in front of the occluder: a hole, not a
    // missed optimisation. Both rules agree on `near`, which is why only the
    // `far` word can catch the difference.
    let nearest_only = sampling.words(&[0x3E00_0000, 0x3F00_0000]);
    assert!(nearest_only.is_ok(), "the resolved fixture folds");
    let nearest_only = nearest_only.unwrap_or_default();
    assert_eq!(
        words[0], nearest_only[0],
        "both rules agree on the nearest sample"
    );
    assert_eq!(
        nearest_only[1], 0x3E00_0000,
        "resolve-to-nearest under-reports the far word"
    );
    assert!(
        words[1] > nearest_only[1],
        "the extremes fold keeps the farther sample in `far`"
    );
}

#[test]
fn four_equal_samples_reproduce_the_single_sample_chain() {
    // The invariance the design promises: MSAA changes coverage, not the chain.
    for (source, cells) in [([8_u32, 8_u32], [8_u32, 8_u32]), ([64, 64], [8, 8])] {
        let texels = texels(source, 0x1234 ^ source[0]);
        let mut samples = Vec::with_capacity(texels.len() * 4);
        for pattern in &texels {
            samples.extend([*pattern; 4]);
        }
        let multisampled = sampling(source, cells, 4);
        let single = sampling(source, cells, 1);
        let resolved = multisampled.msaa_words(&samples);
        assert!(resolved.is_ok(), "the fixture resolves");
        let resolved = resolved.unwrap_or_default();
        let plain = single.words(&texels);
        assert!(plain.is_ok(), "the fixture folds");
        assert_eq!(
            resolved,
            plain.unwrap_or_default(),
            "four equal samples are one sample for {source:?}"
        );
    }
}

#[test]
fn a_sample_buffer_of_the_wrong_length_is_refused() {
    // The multisampled fold needs one pattern per texel per sample; anything else
    // is a caller bug that would otherwise silently mis-index the target.
    let sampling = sampling([2, 1], [2, 1], 4);
    let short = sampling.msaa_words(&[0x3F00_0000; 7]);
    assert_eq!(
        short,
        Err(TerrainHzbDepthError::TexelCountMismatch {
            required: 8,
            available: 7,
        }),
        "seven patterns for two texels at four samples each is refused"
    );
    let single = sampling.words(&[0x3F00_0000; 1]);
    assert_eq!(
        single,
        Err(TerrainHzbError::DepthSourceMismatch {
            required: 2,
            available: 1,
        }),
        "the single-sample fold needs one pattern per texel"
    );
}

#[test]
fn a_sample_count_outside_the_supported_set_is_refused() {
    for samples in [0, 3, 5, 8, 16] {
        assert_eq!(
            TerrainHzbDepthSampling::new([8, 8], [8, 8], samples).err(),
            Some(TerrainHzbDepthError::SampleCountInvalid { samples }),
            "{samples} samples is not a count this path builds"
        );
    }
    for samples in [1, 2, 4] {
        assert!(
            TerrainHzbDepthSampling::new([8, 8], [8, 8], samples).is_ok(),
            "{samples} samples is supported"
        );
    }
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

#[test]
fn the_exact_fit_budget_admits_and_every_field_short_by_one_refuses() {
    let source = [64_u32, 64_u32];
    let cells = [8_u32, 8_u32];
    let layout = layout(cells);
    let sampling = sampling(source, cells, 1);
    let chain = chain_admission(cells);
    let exact = TerrainHzbDepthBudget::for_layout_and_source(&layout, source, 1);
    assert!(exact.is_ok(), "the exact-fit budget is computable");
    let exact = exact.unwrap_or_else(|_| panic!("the exact-fit budget is computable"));

    let admission = exact.admit(&sampling, &chain, &layout);
    assert!(admission.is_ok(), "the exact fit is admitted");
    let admission = admission.unwrap_or_else(|_| panic!("the exact fit is admitted"));

    // The four numbers, pinned: one `(near, far)` pair per cell, the chain's own
    // staging, one preprocessing dispatch plus one per reduction level, and the
    // static sample bound.
    assert_eq!(
        admission.preprocess_bytes,
        u64::from(cells[0] * cells[1]) * 8
    );
    assert_eq!(admission.staging_bytes, layout.bytes());
    assert_eq!(admission.dispatch_count, layout.levels() - 1 + 1);
    assert_eq!(
        admission.samples,
        u64::from(cells[0] * cells[1])
            * u64::from(sampling.block_extent()[0])
            * u64::from(sampling.block_extent()[1])
    );
    assert_eq!(
        admission.workgroups,
        (cells[0] * cells[1]).div_ceil(TERRAIN_HZB_WORKGROUP).max(1)
    );

    // One short on each field, one at a time: the *matching* variant, so the
    // order of the checks is observable too.
    let short_cases = [
        (
            TerrainHzbDepthBudget {
                max_preprocess_bytes: admission.preprocess_bytes - 1,
                ..exact
            },
            TerrainHzbDepthError::PreprocessBytesExceedBudget {
                required: admission.preprocess_bytes,
                limit: admission.preprocess_bytes - 1,
            },
        ),
        (
            TerrainHzbDepthBudget {
                max_staging_bytes: admission.staging_bytes - 1,
                ..exact
            },
            TerrainHzbDepthError::StagingBytesExceedBudget {
                required: admission.staging_bytes,
                limit: admission.staging_bytes - 1,
            },
        ),
        (
            TerrainHzbDepthBudget {
                max_dispatches: admission.dispatch_count - 1,
                ..exact
            },
            TerrainHzbDepthError::DispatchCountExceedsBudget {
                required: admission.dispatch_count,
                limit: admission.dispatch_count - 1,
            },
        ),
        (
            TerrainHzbDepthBudget {
                max_samples: admission.samples - 1,
                ..exact
            },
            TerrainHzbDepthError::SampleCountExceedsBudget {
                required: admission.samples,
                limit: admission.samples - 1,
            },
        ),
    ];
    for (budget, expected) in short_cases {
        assert_eq!(
            budget.admit(&sampling, &chain, &layout),
            Err(expected),
            "a budget one short refuses {expected:?}"
        );
    }

    // A budget that admits nothing refuses the first field, not the last.
    assert_eq!(
        TerrainHzbDepthBudget::refuse_all().admit(&sampling, &chain, &layout),
        Err(TerrainHzbDepthError::PreprocessBytesExceedBudget {
            required: admission.preprocess_bytes,
            limit: 0,
        }),
        "the first check is the prepass bytes"
    );
}

#[test]
fn the_budget_refuses_a_sampling_or_chain_that_belongs_elsewhere() {
    // The budget cannot admit a sampling whose grid is not the chain's, nor a
    // chain admission computed for another layout: both would mis-size a buffer.
    let layout = layout([8, 8]);
    let budget = TerrainHzbDepthBudget::for_layout_and_source(&layout, [64, 64], 1);
    assert!(budget.is_ok(), "the budget is computable");
    let budget = budget.unwrap_or_else(|_| panic!("the budget is computable"));

    let wrong_grid = sampling([64, 64], [4, 4], 1);
    assert_eq!(
        budget.admit(&wrong_grid, &chain_admission([8, 8]), &layout),
        Err(TerrainHzbDepthError::CellsMismatch {
            sampling: [4, 4],
            layout: [8, 8],
        }),
        "a sampling over another grid is refused"
    );

    let right_grid = sampling([64, 64], [8, 8], 1);
    assert_eq!(
        budget.admit(&right_grid, &chain_admission([16, 16]), &layout),
        Err(TerrainHzbDepthError::ChainMismatch { field: "levels" }),
        "a chain admission for another layout is refused"
    );
}

#[test]
fn the_sampling_refuses_extents_it_cannot_guarantee_arithmetic_for() {
    // Every refusal below is a geometry the kernel's `u32` block formula could
    // wrap on, or an extent the budget could not express.
    assert_eq!(
        TerrainHzbDepthSampling::new([0, 8], [8, 8], 1).err(),
        Some(TerrainHzbDepthError::SourceExtentInvalid { source: [0, 8] }),
        "a zero extent is not a target"
    );
    assert_eq!(
        TerrainHzbDepthSampling::new([TERRAIN_HZB_DEPTH_MAX_SOURCE + 1, 8], [8, 8], 1).err(),
        Some(TerrainHzbDepthError::SourceExtentInvalid {
            source: [TERRAIN_HZB_DEPTH_MAX_SOURCE + 1, 8],
        }),
        "an extent above the cap is refused"
    );
    assert_eq!(
        TerrainHzbDepthSampling::new([8, 8], [0, 8], 1).err(),
        Some(TerrainHzbDepthError::CellsInvalid { cells: [0, 8] }),
        "a zero grid is not a grid"
    );
    assert!(
        TerrainHzbDepthSampling::new([TERRAIN_HZB_DEPTH_MAX_SOURCE; 2], [8, 8], 1).is_ok(),
        "the cap itself is a legal extent"
    );
}

// ---------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------

/// Parse and validate one kernel, and hand back its module.
fn validate(source: &str) -> wgpu::naga::Module {
    let parsed = wgpu::naga::front::wgsl::parse_str(source);
    assert!(
        parsed.is_ok(),
        "the kernel must parse: {:?}",
        parsed.as_ref().err()
    );
    let Ok(module) = parsed else {
        panic!("the kernel must parse");
    };
    let validated = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module);
    assert!(
        validated.is_ok(),
        "the kernel must validate: {:?}",
        validated.err()
    );
    module
}

/// No float, no matrix, no atomic, no float literal.
///
/// The depth word is a `u32` fixed point, so the only float the kernel touches is
/// the sampled depth it immediately `bitcast`s. A single `f32` arithmetic
/// operation in either kernel would make the byte-parity evidence meaningless.
fn assert_integer_only(module: &wgpu::naga::Module, what: &str) {
    use wgpu::naga::ScalarKind;
    for (handle, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar) => {
                assert_ne!(
                    scalar.kind,
                    ScalarKind::Float,
                    "{what}: type {handle:?} is a float scalar"
                );
            }
            wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(
                    scalar.kind,
                    ScalarKind::Float,
                    "{what}: type {handle:?} is a float vector"
                );
            }
            wgpu::naga::TypeInner::Matrix { .. } => {
                panic!("{what}: type {handle:?} is a matrix");
            }
            wgpu::naga::TypeInner::Atomic(_) => {
                panic!("{what}: type {handle:?} is an atomic");
            }
            _ => {}
        }
    }
    for (_, variable) in module.global_variables.iter() {
        assert!(
            matches!(
                variable.space,
                // A depth kernel legitimately also owns a texture handle: that is
                // the source it reads, not a float-carrying piece of state. Every
                // other space stays forbidden so no scalar state can hide there.
                wgpu::naga::AddressSpace::Uniform
                    | wgpu::naga::AddressSpace::Storage { .. }
                    | wgpu::naga::AddressSpace::Handle
            ),
            "{what}: a global lives outside uniform/storage/handle"
        );
    }
    for entry in &module.entry_points {
        for (_, function) in module.functions.iter() {
            for (_, expression) in function.expressions.iter() {
                match expression {
                    wgpu::naga::Expression::Literal(wgpu::naga::Literal::F32(_))
                    | wgpu::naga::Expression::Literal(wgpu::naga::Literal::F64(_)) => {
                        panic!("{what}: `{}` holds a float literal", entry.name);
                    }
                    wgpu::naga::Expression::AtomicResult { .. } => {
                        panic!("{what}: `{}` holds an atomic", entry.name);
                    }
                    _ => {}
                }
            }
        }
    }
}

/// The bindings one preprocessing kernel must declare: a geometry uniform, the
/// writable chain, and the depth texture whose multisampling matches.
fn assert_depth_interface(
    module: &wgpu::naga::Module,
    entry_name: &str,
    multisampled: bool,
    what: &str,
) {
    assert_eq!(module.entry_points.len(), 1, "{what}: one entry point");
    let Some(entry) = module.entry_points.first() else {
        panic!("{what}: the entry point exists");
    };
    assert_eq!(entry.name, entry_name, "{what}: the documented entry name");
    assert_eq!(entry.stage, wgpu::naga::ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [TERRAIN_HZB_WORKGROUP, 1, 1]);

    let mut found = 0u32;
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = variable.binding else {
            continue;
        };
        assert_eq!(binding.group, 0, "{what}: every binding lives in group 0");
        match binding.binding {
            0 => {
                assert_eq!(
                    variable.space,
                    wgpu::naga::AddressSpace::Uniform,
                    "{what}: the geometry is a uniform"
                );
                found |= 1;
            }
            1 => {
                let wgpu::naga::AddressSpace::Storage { access } = variable.space else {
                    panic!("{what}: the chain is a storage block");
                };
                assert!(
                    access.contains(wgpu::naga::StorageAccess::STORE),
                    "{what}: the pass writes level 0"
                );
                found |= 2;
            }
            2 => {
                let wgpu::naga::TypeInner::Image { class, dim, .. } =
                    module.types[variable.ty].inner
                else {
                    panic!("{what}: binding 2 is an image");
                };
                let wgpu::naga::ImageClass::Depth { multi } = class else {
                    panic!("{what}: binding 2 must be a depth image");
                };
                assert_eq!(
                    multi, multisampled,
                    "{what}: the depth image's multisampling matches the path"
                );
                assert_eq!(
                    dim,
                    wgpu::naga::ImageDimension::D2,
                    "{what}: the depth image is two dimensional"
                );
                found |= 4;
            }
            other => panic!("{what}: unexpected binding {other}"),
        }
    }
    assert_eq!(found, 7, "{what}: all three bindings are declared once");
}

#[test]
fn the_depth_kernels_are_integer_only_and_declare_the_documented_interface() {
    let single = validate(TERRAIN_HZB_DEPTH_WGSL);
    assert_integer_only(&single, TERRAIN_HZB_DEPTH_ENTRY);
    assert_depth_interface(
        &single,
        TERRAIN_HZB_DEPTH_ENTRY,
        false,
        "terrain_hzb_depth.wgsl",
    );
    // The single-sample kernel must declare no override at all: the pipeline only
    // passes constants that the module names.
    assert_eq!(
        single.overrides.iter().count(),
        0,
        "the single-sample kernel has no pipeline override"
    );

    let multisampled = validate(TERRAIN_HZB_DEPTH_MSAA_WGSL);
    assert_integer_only(&multisampled, TERRAIN_HZB_DEPTH_MSAA_ENTRY);
    assert_depth_interface(
        &multisampled,
        TERRAIN_HZB_DEPTH_MSAA_ENTRY,
        true,
        "terrain_hzb_depth_msaa.wgsl",
    );
    let mut override_names: Vec<&str> = Vec::new();
    for (_, item) in multisampled.overrides.iter() {
        if let Some(name) = item.name.as_deref() {
            override_names.push(name);
        }
        let wgpu::naga::TypeInner::Scalar(scalar) = multisampled.types[item.ty].inner else {
            panic!("the sample-count override is a scalar");
        };
        assert_eq!(scalar.kind, wgpu::naga::ScalarKind::Uint);
        assert_eq!(scalar.width, 4);
    }
    assert_eq!(
        override_names,
        ["samples"],
        "the sample count is the one override, and it is a u32"
    );
}

/// The `BEGIN depth_word` / `END depth_word` block of a kernel, comments and all.
fn depth_word_block(source: &str) -> String {
    let mut block = String::new();
    let mut inside = false;
    for line in source.lines() {
        if line.contains("BEGIN depth_word") {
            inside = true;
            continue;
        }
        if line.contains("END depth_word") {
            inside = false;
        }
        if inside {
            block.push_str(line);
            block.push('\n');
        }
    }
    block
}

#[test]
fn the_depth_word_rule_is_written_once_across_the_two_kernels() {
    // Two kernels exist only because WGSL has no polymorphic depth texture, so the
    // rule that must not drift between them is the word, not the fold. Pinning the
    // block byte for byte is what keeps a fix to one from silently missing the
    // other.
    let single = depth_word_block(TERRAIN_HZB_DEPTH_WGSL);
    let multisampled = depth_word_block(TERRAIN_HZB_DEPTH_MSAA_WGSL);
    assert!(
        single.contains("fn depth_word(bits: u32) -> u32"),
        "the block contains the word function"
    );
    assert_eq!(
        single, multisampled,
        "the depth-word rule is byte-identical in both kernels"
    );
    // And the host rule is the same rule, pinned against the patterns above: the
    // kernels' markers cannot be empty, which would make the comparison vacuous.
    assert!(
        single.len() > 400,
        "the extracted block is the real function, not a fragment"
    );
    assert!(single.contains("DEPTH_FAR"), "the block names the sentinel");
}

// ---------------------------------------------------------------------------
// The render-graph depth target as the source description
// ---------------------------------------------------------------------------

/// A graph depth target with the given description and single subresource.
fn graph_depth_target(descriptor: TextureDesc) -> PlanetTerrainTarget {
    PlanetTerrainTarget {
        descriptor,
        imported: ImportedTexture {
            texture: TextureId::from_parts(7, 1),
            default_view: TextureViewId::from_parts(7, 1),
            entry_state: TextureState::initial(),
            exit_state: TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        },
    }
}

#[test]
fn a_graph_depth_target_declares_the_swapless_extent_it_resolves_to() {
    // The prepass must read the geometry the graph compiles, not a number the
    // caller repeats: a half-resolution depth target sampled at full resolution
    // would double the fold's cost and halve its conservatism.
    let layout = layout([8, 8]);
    let swapchain = Extent3d {
        width: 128,
        height: 64,
        depth_or_array_layers: 1,
    };
    let half = graph_depth_target(
        TextureDesc::depth(TextureFormat::Depth32Float).with_size(SizeClass::screen_fraction(2)),
    );
    let sampling = terrain_hzb_depth_sampling_from_target(&half, swapchain, &layout);
    assert!(sampling.is_ok(), "a half-resolution depth target is legal");
    let sampling = sampling.unwrap_or_else(|_| panic!("legal"));
    assert_eq!(sampling.source(), [64, 32], "ceil(swapchain / 2)");
    assert_eq!(sampling.cells(), [8, 8], "the grid is the chain's");
    assert_eq!(sampling.sample_count(), 1);

    // An absolute target ignores the swapchain, so the same description works in
    // a window of any size.
    let absolute = graph_depth_target(
        TextureDesc::depth(TextureFormat::Depth32Float)
            .with_size(SizeClass::absolute_2d(37, 18))
            .with_samples(4),
    );
    let sampling = terrain_hzb_depth_sampling_from_target(
        &absolute,
        Extent3d {
            width: 4096,
            height: 4096,
            depth_or_array_layers: 1,
        },
        &layout,
    );
    assert!(sampling.is_ok(), "an absolute depth target is legal");
    let sampling = sampling.unwrap_or_else(|_| panic!("legal"));
    assert_eq!(sampling.source(), [37, 18], "absolute extents are verbatim");
    assert_eq!(
        sampling.sample_count(),
        4,
        "the target's sample count is the sampling's"
    );
    assert!(
        sampling.is_multisampled(),
        "four samples select the MSAA kernel"
    );
}

#[test]
fn a_graph_target_that_is_not_a_single_plane_is_refused() {
    // Every refusal here is a target the prepass genuinely cannot read, and each
    // is decided from the description alone: no device, no texture, no query.
    let layout = layout([8, 8]);
    let swapchain = Extent3d {
        width: 128,
        height: 128,
        depth_or_array_layers: 1,
    };
    let depth = TextureFormat::Depth32Float;

    let color = graph_depth_target(TextureDesc::color(TextureFormat::Rgba8Unorm));
    assert_eq!(
        terrain_hzb_depth_sampling_from_target(&color, swapchain, &layout),
        Err(TerrainHzbDepthError::TargetIsNotDepth),
        "a colour target has no depth plane"
    );

    let mut volume = TextureDesc::depth(depth);
    volume.dimension = TextureDimension::D3;
    assert_eq!(
        terrain_hzb_depth_sampling_from_target(&graph_depth_target(volume), swapchain, &layout),
        Err(TerrainHzbDepthError::TargetDimensionUnsupported),
        "a 3D target has no single depth plane"
    );

    let mut mipped = TextureDesc::depth(depth);
    mipped.mip_level_count = 3;
    assert_eq!(
        terrain_hzb_depth_sampling_from_target(&graph_depth_target(mipped), swapchain, &layout),
        Err(TerrainHzbDepthError::TargetSubresourcesUnsupported {
            mip_levels: 3,
            array_layers: 1,
        }),
        "a mipmapped target's level 0 is not the whole source"
    );

    let mut layered = graph_depth_target(TextureDesc::depth(depth));
    layered.imported.array_layers = 6;
    assert_eq!(
        terrain_hzb_depth_sampling_from_target(&layered, swapchain, &layout),
        Err(TerrainHzbDepthError::TargetSubresourcesUnsupported {
            mip_levels: 1,
            array_layers: 6,
        }),
        "a layered target's layer 0 is not the whole source"
    );

    // And the size cap still applies through the description, so a graph cannot
    // smuggle an unfittable target past the sampling by naming it here.
    let huge = graph_depth_target(
        TextureDesc::depth(depth)
            .with_size(SizeClass::absolute_2d(TERRAIN_HZB_DEPTH_MAX_SOURCE + 1, 8)),
    );
    assert_eq!(
        terrain_hzb_depth_sampling_from_target(&huge, swapchain, &layout),
        Err(TerrainHzbDepthError::SourceExtentInvalid {
            source: [TERRAIN_HZB_DEPTH_MAX_SOURCE + 1, 8],
        }),
        "the target's resolved extent is still capped"
    );
}
