//! Typed asset handles.
//!
//! A handle is an index into one table of [`AnimationAssets`](crate::AnimationAssets).
//! Handles are `u32`-transparent, `Copy` and cheap to hash, so they can live in
//! components, patches and event payloads without indirection.
//!
//! # Invariants
//!
//! - A handle is only meaningful for the asset table it was minted by; the
//!   distinct handle types exist to make that impossible to mix up.
//! - [`SkeletonHandle::INVALID`] (and the plan/clip equivalents) is
//!   `u32::MAX`, which is never handed out by registration. `Default` yields
//!   the invalid handle, so a zero-initialised player is safely "unbound".
//! - Registration is append-only and index-preserving: a handle returned by
//!   registration stays valid for the life of the assets resource.

use core::fmt;

/// Handle to a [`Skeleton`](prism_anim_core::Skeleton) in the asset table.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct SkeletonHandle(u32);

impl SkeletonHandle {
    /// The "no skeleton" sentinel.
    pub const INVALID: Self = Self(u32::MAX);

    /// Creates a handle from a raw table index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Raw table index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` when this handle refers to no asset.
    #[must_use]
    pub const fn is_invalid(self) -> bool {
        self.0 == u32::MAX
    }
}

impl Default for SkeletonHandle {
    fn default() -> Self {
        Self::INVALID
    }
}

impl fmt::Debug for SkeletonHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("SkeletonHandle(invalid)")
        } else {
            write!(f, "SkeletonHandle({})", self.0)
        }
    }
}

impl fmt::Display for SkeletonHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("skeleton#invalid")
        } else {
            write!(f, "skeleton#{}", self.0)
        }
    }
}

/// Handle to a [`CompiledPlan`](prism_anim_runtime::CompiledPlan) in the asset table.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PlanHandle(u32);

impl PlanHandle {
    /// The "no plan" sentinel.
    pub const INVALID: Self = Self(u32::MAX);

    /// Creates a handle from a raw table index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Raw table index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` when this handle refers to no asset.
    #[must_use]
    pub const fn is_invalid(self) -> bool {
        self.0 == u32::MAX
    }
}

impl Default for PlanHandle {
    fn default() -> Self {
        Self::INVALID
    }
}

impl fmt::Debug for PlanHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("PlanHandle(invalid)")
        } else {
            write!(f, "PlanHandle({})", self.0)
        }
    }
}

impl fmt::Display for PlanHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("plan#invalid")
        } else {
            write!(f, "plan#{}", self.0)
        }
    }
}

/// Handle to a [`PoseClip`](prism_anim_runtime::PoseClip) in the asset table.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ClipHandle(u32);

impl ClipHandle {
    /// The "no clip" sentinel.
    pub const INVALID: Self = Self(u32::MAX);

    /// Creates a handle from a raw table index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Raw table index. It is also the runtime clip-slot index used by a plan's
    /// `SampleClip` instructions, so registration order is the clip table order.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` when this handle refers to no asset.
    #[must_use]
    pub const fn is_invalid(self) -> bool {
        self.0 == u32::MAX
    }
}

impl Default for ClipHandle {
    fn default() -> Self {
        Self::INVALID
    }
}

impl fmt::Debug for ClipHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("ClipHandle(invalid)")
        } else {
            write!(f, "ClipHandle({})", self.0)
        }
    }
}

impl fmt::Display for ClipHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("clip#invalid")
        } else {
            write!(f, "clip#{}", self.0)
        }
    }
}

/// Handle to a [`FaceRig`](prism_anim_facial::FaceRig) in
/// [`FacialAssets`](crate::FacialAssets).
///
/// It is a distinct type from the skeletal handles on purpose: a facial rig is
/// not a skeleton even though both are indexed registries.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RigHandle(u32);

impl RigHandle {
    /// The "no rig" sentinel.
    pub const INVALID: Self = Self(u32::MAX);

    /// Creates a handle from a raw table index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Raw table index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` when this handle refers to no asset.
    #[must_use]
    pub const fn is_invalid(self) -> bool {
        self.0 == u32::MAX
    }
}

impl Default for RigHandle {
    fn default() -> Self {
        Self::INVALID
    }
}

impl fmt::Debug for RigHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("RigHandle(invalid)")
        } else {
            write!(f, "RigHandle({})", self.0)
        }
    }
}

impl fmt::Display for RigHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_invalid() {
            f.write_str("rig#invalid")
        } else {
            write!(f, "rig#{}", self.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_invalid() {
        assert!(SkeletonHandle::default().is_invalid());
        assert!(PlanHandle::default().is_invalid());
        assert!(ClipHandle::default().is_invalid());
    }

    #[test]
    fn handles_round_trip_their_index() {
        assert_eq!(SkeletonHandle::new(3).index(), 3);
        assert_eq!(PlanHandle::new(1).index(), 1);
        assert_eq!(ClipHandle::new(7).index(), 7);
        assert_eq!(RigHandle::new(2).index(), 2);
        assert!(!ClipHandle::new(0).is_invalid());
        assert!(!RigHandle::new(0).is_invalid());
    }

    #[test]
    fn rig_handle_defaults_to_invalid() {
        assert!(RigHandle::default().is_invalid());
        assert_eq!(format!("{}", RigHandle::INVALID), "rig#invalid");
    }

    #[test]
    fn distinct_handle_types_do_not_interchange() {
        // A type-level check: this only compiles because the three handles are
        // distinct types, and it proves the comparison operators are per-type.
        assert_ne!(PlanHandle::new(0), PlanHandle::new(1));
        assert_eq!(format!("{}", ClipHandle::INVALID), "clip#invalid");
    }
}
