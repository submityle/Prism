//! Independent specification of the depth-source fold.
//!
//! The device kernel and `TerrainHzbDepthSampling::words` are one implementation
//! written twice from the same formula, which is the weakest form of agreement.
//! This twin is written from a *different rule*: a texel belongs to a cell when
//! its **centre** falls inside the cell's share of the target, decided with exact
//! integer rational arithmetic rather than with the kernel's block formula.
//!
//! The two rules are not equal, and that is the point. Centre containment is a
//! *subset* of the outward-rounded block the kernel uses, so the twin proves the
//! direction the kernel rounds in: a superset can only push `near` down and `far`
//! up, and both are the direction that keeps an occluder.
//!
//! The depth-word rule itself is not re-derived here: it is the chain's ABI, and
//! restating it in a second shape would only prove the restatement. Its exactness
//! is pinned instead by the monotonicity test, against the `f32` values the bit
//! patterns denote.

/// The chain's "no occluder" sentinel.
pub const FAR: u32 = u32::MAX;

/// One normalised-depth bit pattern as a chain word.
///
/// Classified by sign and magnitude, which is a different arrangement of the
/// kernel's branches but the same rule: `+/-0` is nearest, a negative value is
/// not a depth, `1.0` and everything above it (including `+inf` and NaN, whose
/// magnitude is larger still) is empty, and the rest is the pattern itself.
#[must_use]
pub fn word(bits: u32) -> u32 {
    let sign = bits >> 31;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude == 0 {
        return 0;
    }
    if sign == 1 {
        return FAR;
    }
    if magnitude >= 0x3f80_0000 {
        return FAR;
    }
    magnitude
}

/// The texels of `cell` whose centres lie inside the cell, inclusive, per axis.
///
/// The cell owns the target interval `[x/D, (x+1)/D)`; texel `t`'s centre is
/// `(t + 1/2)/S`. Multiplied through by `2*S*D` both bounds become integers, so
/// the comparison is exact:
///
/// ```text
/// 2*x*S <= (2*t + 1)*D < 2*(x + 1)*S
/// ```
#[must_use]
pub fn centre_block(source: [u32; 2], cells: [u32; 2], cell: [u32; 2]) -> ([u32; 2], [u32; 2]) {
    let mut begin = [0_u32; 2];
    let mut end = [0_u32; 2];
    for axis in 0..2 {
        let finer = u128::from(source[axis]);
        let coarser = u128::from(cells[axis]);
        let index = u128::from(cell[axis]);
        let lower = 2 * index * finer;
        let upper = 2 * (index + 1) * finer;
        let mut first = None;
        let mut last = 0_u32;
        for texel in 0..source[axis] {
            let centre = (2 * u128::from(texel) + 1) * coarser;
            if lower <= centre && centre < upper {
                if first.is_none() {
                    first = Some(texel);
                }
                last = texel;
            }
        }
        // A cell always owns at least one texel centre: the cell's interval has
        // width `1/D` and the texel grid has spacing `1/S`, and `D <= S` cannot
        // leave an interval without a centre (the kernel's own cap keeps the grid
        // no finer than the target in every fixture this is used with). The
        // fallback keeps the return type total for the finer-grid case.
        begin[axis] = first.unwrap_or(0);
        end[axis] = first.map_or(0, |_| last);
    }
    (begin, end)
}

/// Per cell `(near, far)` from the centre-containment rule.
#[must_use]
pub fn centre_words(source: [u32; 2], cells: [u32; 2], texels: &[u32]) -> Vec<[u32; 2]> {
    let mut words = Vec::with_capacity((cells[0] * cells[1]) as usize);
    for y in 0..cells[1] {
        for x in 0..cells[0] {
            let (begin, end) = centre_block(source, cells, [x, y]);
            let mut near = FAR;
            let mut far = 0_u32;
            for texel_y in begin[1]..=end[1] {
                for texel_x in begin[0]..=end[0] {
                    let at = (texel_y * source[0] + texel_x) as usize;
                    let word = word(texels.get(at).copied().unwrap_or(FAR));
                    near = near.min(word);
                    far = far.max(word);
                }
            }
            words.push([near, far]);
        }
    }
    words
}

/// Per cell `(near, far)` from the inward-rounded rule.
///
/// The wrong variant the kernel must not use: `begin` rounded up and `end`
/// rounded down, so a partially covered boundary texel is dropped. It is here so
/// the tests can exhibit the counterexample the outward rule avoids rather than
/// only asserting the outward rule.
#[must_use]
pub fn inward_words(source: [u32; 2], cells: [u32; 2], texels: &[u32]) -> Vec<[u32; 2]> {
    let mut words = Vec::with_capacity((cells[0] * cells[1]) as usize);
    for y in 0..cells[1] {
        for x in 0..cells[0] {
            let mut near = FAR;
            let mut far = 0_u32;
            let begin = [
                div_ceil(u64::from(x) * u64::from(source[0]), u64::from(cells[0])) as u32,
                div_ceil(u64::from(y) * u64::from(source[1]), u64::from(cells[1])) as u32,
            ];
            let end = [
                (u64::from(x + 1) * u64::from(source[0]) / u64::from(cells[0])) as u32,
                (u64::from(y + 1) * u64::from(source[1]) / u64::from(cells[1])) as u32,
            ];
            let end = [
                end[0].saturating_sub(1).max(begin[0]),
                end[1].saturating_sub(1).max(begin[1]),
            ];
            for texel_y in begin[1]..=end[1] {
                for texel_x in begin[0]..=end[0] {
                    let at = (texel_y * source[0] + texel_x) as usize;
                    let word = word(texels.get(at).copied().unwrap_or(FAR));
                    near = near.min(word);
                    far = far.max(word);
                }
            }
            words.push([near, far]);
        }
    }
    words
}

/// `ceil(numerator / denominator)` in `u64`.
fn div_ceil(numerator: u64, denominator: u64) -> u64 {
    if denominator == 0 {
        return 0;
    }
    numerator.div_ceil(denominator)
}
