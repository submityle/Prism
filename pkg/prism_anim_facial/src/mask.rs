//! Bitmasks over morph-target indices.
//!
//! Target masks are the facial counterpart of
//! [`prism_anim_core::JointMask`]: the same word-based layout, but indexed by
//! [`MorphId`] instead of joint. Additive layers and the override layer use
//! them to gate which morph targets they touch, so a layer can be authored
//! for a region of the face (brows, mouth corners, one eye) without
//! re-specifying the full weight array.
//!
//! Masks are allocated once, when a layer is built; solving only reads them.

use alloc::vec;
use alloc::vec::Vec;

use crate::rig::MorphId;

/// A fixed-size bitmask over morph-target indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TargetMask {
    words: Vec<u64>,
    len: usize,
}

impl TargetMask {
    /// Creates an empty mask covering `target_count` targets.
    pub fn new(target_count: usize) -> Self {
        Self {
            words: vec![0; target_count.div_ceil(64)],
            len: target_count,
        }
    }

    /// Creates a mask with every target set.
    pub fn all(target_count: usize) -> Self {
        let mut mask = Self::new(target_count);
        for word in &mut mask.words {
            *word = u64::MAX;
        }
        mask.clear_tail_bits();
        mask
    }

    /// Creates a mask from an explicit target list; unknown ids are ignored.
    pub fn from_ids(target_count: usize, targets: &[MorphId]) -> Self {
        let mut mask = Self::new(target_count);
        for &target in targets {
            mask.set(target, true);
        }
        mask
    }

    /// Number of targets the mask covers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the mask covers no targets.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sets or clears `target`; out-of-range writes are ignored.
    pub fn set(&mut self, target: MorphId, value: bool) {
        self.set_index(target.index(), value);
    }

    /// Sets or clears the target at `index`; out-of-range writes are ignored.
    pub fn set_index(&mut self, index: usize, value: bool) {
        if index >= self.len {
            return;
        }
        let word = index / 64;
        let bit = 1_u64 << (index % 64);
        if value {
            self.words[word] |= bit;
        } else {
            self.words[word] &= !bit;
        }
    }

    /// Returns `true` when `target` is set.
    pub fn get(&self, target: MorphId) -> bool {
        self.get_index(target.index())
    }

    /// Returns `true` when the target at `index` is set.
    pub fn get_index(&self, index: usize) -> bool {
        if index >= self.len {
            return false;
        }
        self.words[index / 64] & (1_u64 << (index % 64)) != 0
    }

    /// Number of set bits.
    pub fn count_ones(&self) -> u32 {
        self.words.iter().map(|word| word.count_ones()).sum()
    }

    /// Returns `true` when no bit is set.
    pub fn is_none(&self) -> bool {
        self.words.iter().all(|word| *word == 0)
    }

    /// Clears every bit.
    pub fn clear(&mut self) {
        for word in &mut self.words {
            *word = 0;
        }
    }

    /// Iterates set target ids in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = MorphId> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(word_index, word)| {
                let mut remaining = *word;
                core::iter::from_fn(move || {
                    if remaining == 0 {
                        return None;
                    }
                    let bit = remaining.trailing_zeros() as usize;
                    remaining &= remaining - 1;
                    Some(MorphId::new((word_index * 64 + bit) as u16))
                })
            })
            .take(self.len)
    }

    fn clear_tail_bits(&mut self) {
        let used = self.len % 64;
        if used != 0
            && let Some(last) = self.words.last_mut()
        {
            *last &= (1_u64 << used) - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_covers_exactly_len_targets() {
        for len in [0_usize, 1, 63, 64, 65, 130] {
            let mask = TargetMask::all(len);
            assert_eq!(mask.count_ones() as usize, len, "len={len}");
            assert_eq!(mask.iter().count(), len, "len={len}");
        }
    }

    #[test]
    fn set_get_ignores_out_of_range() {
        let mut mask = TargetMask::new(4);
        mask.set(MorphId::new(2), true);
        assert!(mask.get(MorphId::new(2)));
        mask.set(MorphId::new(9), true);
        assert_eq!(mask.count_ones(), 1);
        assert!(!mask.get(MorphId::new(9)));
    }

    #[test]
    fn iteration_is_ascending() {
        let mask = TargetMask::from_ids(
            130,
            &[MorphId::new(1), MorphId::new(64), MorphId::new(129)],
        );
        let ids: Vec<u16> = mask.iter().map(MorphId::get).collect();
        assert_eq!(ids, vec![1, 64, 129]);
        assert!(!mask.is_none());
        let mut cleared = mask.clone();
        cleared.clear();
        assert!(cleared.is_none());
    }
}
