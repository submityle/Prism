//! Joint bitmasks.
//!
//! Masks are used for additive layer filtering, montage slot occupancy and
//! LOD channel gating. They are word-based (`u64` chunks) so `AND`/`OR` are
//! cheap vectorisable loops, and they never allocate during evaluation once
//! constructed alongside the pose.

use crate::ids::JointIndex;

/// A fixed-size bitmask over joint indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JointMask {
    words: Vec<u64>,
    len: usize,
}

impl JointMask {
    /// Creates an empty mask covering `joint_count` joints.
    pub fn new(joint_count: usize) -> Self {
        Self {
            words: vec![0; joint_count.div_ceil(64)],
            len: joint_count,
        }
    }

    /// Creates a mask with every joint set.
    pub fn all(joint_count: usize) -> Self {
        let mut mask = Self::new(joint_count);
        for word in &mut mask.words {
            *word = u64::MAX;
        }
        mask.clear_tail_bits();
        mask
    }

    /// Creates a mask from an explicit joint list.
    pub fn from_indices(joint_count: usize, joints: &[JointIndex]) -> Self {
        let mut mask = Self::new(joint_count);
        for &joint in joints {
            mask.set(joint, true);
        }
        mask
    }

    /// Number of joints the mask covers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the mask covers no joints.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Sets or clears `joint`; out-of-range writes are ignored.
    pub fn set(&mut self, joint: JointIndex, value: bool) {
        let index = joint.get() as usize;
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

    /// Returns `true` when `joint` is set.
    pub fn get(&self, joint: JointIndex) -> bool {
        let index = joint.get() as usize;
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

    /// Intersects in place.
    pub fn and_assign(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= *b;
        }
    }

    /// Unites in place.
    pub fn or_assign(&mut self, other: &Self) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= *b;
        }
    }

    /// Inverts in place, keeping tail bits clear.
    pub fn invert_assign(&mut self) {
        for word in &mut self.words {
            *word = !*word;
        }
        self.clear_tail_bits();
    }

    /// Iterates set joint indices in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = JointIndex> + '_ {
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
                    Some(JointIndex::new((word_index * 64 + bit) as u16))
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
    fn empty_mask_has_nothing() {
        let mask = JointMask::new(70);
        assert!(mask.is_none());
        assert_eq!(mask.count_ones(), 0);
        assert_eq!(mask.iter().count(), 0);
    }

    #[test]
    fn all_mask_covers_exactly_len_joints() {
        for len in [0_usize, 1, 63, 64, 65, 128, 130] {
            let mask = JointMask::all(len);
            assert_eq!(mask.count_ones() as usize, len, "len={len}");
            assert_eq!(mask.iter().count(), len);
        }
    }

    #[test]
    fn set_get_ignores_out_of_range() {
        let mut mask = JointMask::new(4);
        mask.set(JointIndex::new(2), true);
        assert!(mask.get(JointIndex::new(2)));
        mask.set(JointIndex::new(9), true);
        assert_eq!(mask.count_ones(), 1);
        assert!(!mask.get(JointIndex::new(9)));
    }

    #[test]
    fn or_and_invert_behave() {
        let mut a = JointMask::from_indices(8, &[JointIndex::new(0), JointIndex::new(3)]);
        let b = JointMask::from_indices(8, &[JointIndex::new(3), JointIndex::new(5)]);
        let mut union = a.clone();
        union.or_assign(&b);
        assert_eq!(union.count_ones(), 3);
        a.and_assign(&b);
        assert_eq!(a.count_ones(), 1);
        assert!(a.get(JointIndex::new(3)));

        let mut inverted = b.clone();
        inverted.invert_assign();
        assert_eq!(inverted.count_ones(), 6);
        assert!(!inverted.get(JointIndex::new(5)));
    }

    #[test]
    fn iteration_is_ascending_and_bounded() {
        let mask = JointMask::from_indices(
            130,
            &[JointIndex::new(1), JointIndex::new(64), JointIndex::new(129)],
        );
        let indices: Vec<u16> = mask.iter().map(|joint| joint.get()).collect();
        assert_eq!(indices, vec![1, 64, 129]);
    }
}
