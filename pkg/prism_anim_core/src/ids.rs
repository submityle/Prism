//! Strongly-typed identifiers used across the animation crates.
//!
//! Each newtype prevents accidentally feeding a clip index into a joint slot
//! (a class of bug the engine had in its pre-rewrite prototype). All ids are
//! `Copy`, cheap to hash and safe to zero-initialise as "invalid" sentinels.

use core::fmt;

macro_rules! id_type {
    ($(#[$meta:meta])* $name:ident, $inner:ty, $doc:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        #[repr(transparent)]
        pub struct $name(pub $inner);

        impl $name {
            /// The all-zero sentinel. Valid ids start at `0`, so callers must
            /// treat a sentinel as "unset" rather than as element zero.
            pub const SENTINEL: Self = Self(<$inner>::MAX);

            #[doc = $doc]
            pub const fn new(raw: $inner) -> Self {
                Self(raw)
            }

            /// Raw integer value, for logging and wire formats.
            pub const fn get(self) -> $inner {
                self.0
            }

            /// Returns `true` when this id has not been assigned.
            pub const fn is_sentinel(self) -> bool {
                self.0 == <$inner>::MAX
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                if self.is_sentinel() {
                    f.write_str(concat!(stringify!($name), "(sentinel)"))
                } else {
                    write!(f, concat!(stringify!($name), "({})"), self.0)
                }
            }
        }
    };
}

id_type!(
    /// Index of a joint inside a [`Skeleton`](crate::Skeleton).
    ///
    /// The hierarchy guarantees `parent < self`, so a joint index is also a
    /// valid topological order for skinning and evaluation.
    JointIndex,
    u16,
    "Creates a joint index from a raw joint slot."
);

id_type!(
    /// Stable identifier of a clip in the runtime clip table.
    ClipId,
    u32,
    "Creates a clip id from the raw table index."
);

id_type!(
    /// Authoring-visible identifier of a graph node, stable across rebuilds.
    NodeId,
    u32,
    "Creates a node id from the authoring number."
);

id_type!(
    /// Registered node-type discriminator; unknown ids must pass through.
    TypeId,
    u32,
    "Creates a type id from its registered number."
);

id_type!(
    /// Sync marker index inside a clip or graph.
    SyncMarkerId,
    u16,
    "Creates a sync marker id."
);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
/// Index of an animation slot on an animated character.
///
/// Slots own a graph sub-tree and a phase; there are at most
/// [`MAX_SLOTS_PER_CHARACTER`] of them, so the id is a `u8`.
pub struct SlotIndex(pub u8);

/// Upper bound on slots per character enforced by the runtime.
pub const MAX_SLOTS_PER_CHARACTER: u8 = 8;

impl SlotIndex {
    /// The all-`0xFF` sentinel meaning "no slot".
    pub const SENTINEL: Self = Self(u8::MAX);

    /// Creates a slot index from a raw number.
    pub const fn new(raw: u8) -> Self {
        Self(raw)
    }

    /// Raw slot number.
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Returns `true` when this index is the "no slot" sentinel.
    pub const fn is_sentinel(self) -> bool {
        self.0 == u8::MAX
    }
}

impl fmt::Debug for SlotIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_sentinel() {
            f.write_str("SlotIndex(sentinel)")
        } else {
            write!(f, "SlotIndex({})", self.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_is_distinct_from_zero() {
        assert!(!JointIndex::new(0).is_sentinel());
        assert!(JointIndex::SENTINEL.is_sentinel());
        assert!(SlotIndex::SENTINEL.is_sentinel());
        assert_ne!(SlotIndex::new(0), SlotIndex::SENTINEL);
    }

    #[test]
    fn joint_index_preserves_raw_value() {
        let id = JointIndex::new(7);
        assert_eq!(id.get(), 7);
        assert_eq!(format!("{id:?}"), "JointIndex(7)");
    }
}
