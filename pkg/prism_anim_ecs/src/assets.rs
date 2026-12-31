//! The animation asset registry.
//!
//! [`AnimationAssets`] is the single owner of every skeleton, compiled plan and
//! pose clip the layer can play. Handles are indices into its three tables, so a
//! lookup is an array index and never a hash or a string compare.
//!
//! # Invariants
//!
//! - A handle is only produced by a successful registration, so a handle that
//!   resolves once resolves for the lifetime of the registry. Handles are
//!   therefore stable ids: removing assets is not part of the contract.
//! - Names are unique **per asset kind**. A duplicate name is an error rather
//!   than a silent rebind, because two skeletons with one name would make a
//!   data-driven binding ambiguous.
//! - A skeleton must have at least one joint, and a plan or clip registered
//!   against a skeleton must have exactly that skeleton's joint count. This is
//!   checked at registration, so evaluation can never index past a pose.
//! - `plans` and `clips` are keyed by registration order. `ClipHandle::index()`
//!   is the position in [`AnimationAssets::clips`], which is also the table the
//!   evaluator indexes: a plan compiled with `ClipId::new(i)` must be registered
//!   after the clip it references has become index `i`.
//! - Notify timelines are owned here (the runtime clip type has no notify
//!   channel). Every notify lies in `[0, duration)` and has a unique name.

use alloc::sync::Arc;
use std::collections::HashSet;

use prism_anim_core::{AnimError, AnimResult, JointMask, Skeleton, Tick};
use prism_anim_runtime::CompiledPlan;
use prism_anim_runtime::PoseClip;
use prism_ecs::prelude::Resource;

use crate::handle::{ClipHandle, PlanHandle, SkeletonHandle};
use crate::notify::AnimNotify;

/// One registered skeleton and the metadata registration validated.
#[derive(Clone, Debug)]
struct SkeletonEntry {
    name: Box<str>,
    skeleton: Arc<Skeleton>,
}

/// One registered plan plus the skeleton it is bound to.
#[derive(Clone, Debug)]
struct PlanEntry {
    name: Box<str>,
    plan: Arc<CompiledPlan>,
    masks: Arc<[JointMask]>,
    skeleton: SkeletonHandle,
}

/// Per-clip metadata, aligned by index with [`AnimationAssets::clips`].
#[derive(Clone, Debug)]
struct ClipMeta {
    name: Box<str>,
    skeleton: SkeletonHandle,
    notifies: Vec<AnimNotify>,
}

/// The registry of skeletons, plans and clips.
///
/// The resource is deliberately not interior-mutable: systems that only read
/// assets take `Res<AnimationAssets>`, and the (rare) registration path runs at
/// setup time through `ResMut`.
#[derive(Default)]
pub struct AnimationAssets {
    skeletons: Vec<SkeletonEntry>,
    plans: Vec<PlanEntry>,
    clips: Vec<PoseClip>,
    clip_meta: Vec<ClipMeta>,
    skeleton_names: HashSet<Box<str>>,
    plan_names: HashSet<Box<str>>,
    clip_names: HashSet<Box<str>>,
}

impl AnimationAssets {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `skeleton` under `name`.
    ///
    /// # Errors
    ///
    /// - `Malformed` when the skeleton has no joints or `name` is blank.
    /// - `Malformed` when a skeleton with that name is already registered.
    pub fn add_skeleton(
        &mut self,
        name: impl Into<Box<str>>,
        skeleton: Skeleton,
    ) -> AnimResult<SkeletonHandle> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(AnimError::malformed("skeleton name"));
        }
        if skeleton.is_empty() {
            return Err(AnimError::malformed("skeleton joints"));
        }
        if !self.skeleton_names.insert(name.clone()) {
            return Err(AnimError::malformed("duplicate skeleton name"));
        }
        let handle = SkeletonHandle::new(index_of(self.skeletons.len()));
        self.skeletons.push(SkeletonEntry {
            name,
            skeleton: Arc::new(skeleton),
        });
        Ok(handle)
    }

    /// Registers a compiled plan for `skeleton`.
    ///
    /// # Errors
    ///
    /// - `InvalidReference` when `skeleton` does not resolve.
    /// - `Malformed` for a blank or duplicate name.
    /// - `Malformed` when the plan's joint count differs from the skeleton's.
    pub fn add_plan(
        &mut self,
        name: impl Into<Box<str>>,
        plan: CompiledPlan,
        skeleton: SkeletonHandle,
    ) -> AnimResult<PlanHandle> {
        let name = name.into();
        let joint_count = self
            .skeleton(skeleton)
            .ok_or_else(|| AnimError::invalid_reference("plan skeleton"))?
            .len();
        if name.trim().is_empty() {
            return Err(AnimError::malformed("plan name"));
        }
        if plan.template().joint_count() != joint_count {
            return Err(AnimError::malformed("plan joint count"));
        }
        if !self.plan_names.insert(name.clone()) {
            return Err(AnimError::malformed("duplicate plan name"));
        }
        let handle = PlanHandle::new(index_of(self.plans.len()));
        let masks: Arc<[JointMask]> = Arc::from(plan.masks().to_vec().into_boxed_slice());
        self.plans.push(PlanEntry {
            name,
            plan: Arc::new(plan),
            masks,
            skeleton,
        });
        Ok(handle)
    }

    /// Registers a pose clip for `skeleton`.
    ///
    /// # Errors
    ///
    /// - `InvalidReference` when `skeleton` does not resolve.
    /// - `Malformed` for a blank or duplicate name.
    /// - `Malformed` when the clip's joint count differs from the skeleton's.
    pub fn add_clip(
        &mut self,
        name: impl Into<Box<str>>,
        clip: PoseClip,
        skeleton: SkeletonHandle,
    ) -> AnimResult<ClipHandle> {
        let name = name.into();
        let joint_count = self
            .skeleton(skeleton)
            .ok_or_else(|| AnimError::invalid_reference("clip skeleton"))?
            .len();
        if name.trim().is_empty() {
            return Err(AnimError::malformed("clip name"));
        }
        if clip.joint_count() != joint_count {
            return Err(AnimError::malformed("clip joint count"));
        }
        if !self.clip_names.insert(name.clone()) {
            return Err(AnimError::malformed("duplicate clip name"));
        }
        let handle = ClipHandle::new(index_of(self.clips.len()));
        self.clips.push(clip);
        self.clip_meta.push(ClipMeta {
            name,
            skeleton,
            notifies: Vec::new(),
        });
        Ok(handle)
    }

    /// Replaces the notify timeline of `clip`.
    ///
    /// Notifies are sorted by [`AnimNotify::at`] so emission order inside one
    /// crossing is deterministic.
    ///
    /// # Errors
    ///
    /// - `InvalidReference` when `clip` does not resolve.
    /// - `Malformed` when a name is blank or duplicated, or when a notify's
    ///   `at` lies outside `[0, duration)`.
    pub fn set_notifies(
        &mut self,
        clip: ClipHandle,
        mut notifies: Vec<AnimNotify>,
    ) -> AnimResult<()> {
        let duration = self
            .clips
            .get(clip.index())
            .ok_or_else(|| AnimError::invalid_reference("clip notifies"))?
            .duration();
        let entry = self
            .clip_meta
            .get_mut(clip.index())
            .ok_or_else(|| AnimError::invalid_reference("clip notifies"))?;
        let mut names = HashSet::new();
        for notify in &notifies {
            if notify.name.trim().is_empty() {
                return Err(AnimError::malformed("notify name"));
            }
            if notify.at < Tick::ZERO || notify.at >= duration {
                return Err(AnimError::malformed("notify tick"));
            }
            if !names.insert(notify.name.clone()) {
                return Err(AnimError::malformed("duplicate notify name"));
            }
        }
        notifies.sort_by_key(|notify| notify.at);
        entry.notifies = notifies;
        Ok(())
    }

    /// The skeleton registered at `handle`, if any.
    #[must_use]
    pub fn skeleton(&self, handle: SkeletonHandle) -> Option<&Skeleton> {
        self.skeletons
            .get(handle.index())
            .map(|entry| entry.skeleton.as_ref())
    }

    /// The compiled plan registered at `handle`, if any.
    #[must_use]
    pub fn plan(&self, handle: PlanHandle) -> Option<&CompiledPlan> {
        self.plans
            .get(handle.index())
            .map(|entry| entry.plan.as_ref())
    }

    /// The compiled plan at `handle` as a shared handle.
    #[must_use]
    pub fn plan_shared(&self, handle: PlanHandle) -> Option<Arc<CompiledPlan>> {
        self.plans
            .get(handle.index())
            .map(|entry| entry.plan.clone())
    }

    /// The clip registered at `handle`, if any.
    #[must_use]
    pub fn clip(&self, handle: ClipHandle) -> Option<&PoseClip> {
        self.clips.get(handle.index())
    }

    /// The joint masks of the plan at `handle` as a shared slice.
    #[must_use]
    pub fn masks_shared(&self, handle: PlanHandle) -> Option<Arc<[JointMask]>> {
        self.plans
            .get(handle.index())
            .map(|entry| Arc::clone(&entry.masks))
    }

    /// The skeleton a plan was registered against.
    #[must_use]
    pub fn plan_skeleton(&self, handle: PlanHandle) -> Option<SkeletonHandle> {
        self.plans.get(handle.index()).map(|entry| entry.skeleton)
    }

    /// The skeleton a clip was registered against.
    #[must_use]
    pub fn clip_skeleton(&self, handle: ClipHandle) -> Option<SkeletonHandle> {
        self.clip_meta
            .get(handle.index())
            .map(|entry| entry.skeleton)
    }

    /// The clip table in registration order, for the evaluator.
    #[must_use]
    pub fn clip_table(&self) -> &[PoseClip] {
        &self.clips
    }

    /// The notify timeline of `clip`, empty when the clip has none.
    #[must_use]
    pub fn notifies(&self, clip: ClipHandle) -> &[AnimNotify] {
        self.clip_meta
            .get(clip.index())
            .map_or(&[], |entry| entry.notifies.as_slice())
    }

    /// The name a skeleton was registered under.
    #[must_use]
    pub fn skeleton_name(&self, handle: SkeletonHandle) -> Option<&str> {
        self.skeletons.get(handle.index()).map(|entry| &*entry.name)
    }

    /// The name a plan was registered under.
    #[must_use]
    pub fn plan_name(&self, handle: PlanHandle) -> Option<&str> {
        self.plans.get(handle.index()).map(|entry| &*entry.name)
    }

    /// The name a clip was registered under.
    #[must_use]
    pub fn clip_name(&self, handle: ClipHandle) -> Option<&str> {
        self.clip_meta.get(handle.index()).map(|entry| &*entry.name)
    }

    /// Number of registered skeletons.
    #[must_use]
    pub fn skeleton_count(&self) -> usize {
        self.skeletons.len()
    }

    /// Number of registered plans.
    #[must_use]
    pub fn plan_count(&self) -> usize {
        self.plans.len()
    }

    /// Number of registered clips.
    #[must_use]
    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    /// Joint count of the skeleton at `handle`.
    #[must_use]
    pub fn joint_count(&self, handle: SkeletonHandle) -> Option<usize> {
        self.skeleton(handle).map(Skeleton::len)
    }
}

impl Resource for AnimationAssets {}

impl std::fmt::Debug for AnimationAssets {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AnimationAssets")
            .field("skeletons", &self.skeletons.len())
            .field("plans", &self.plans.len())
            .field("clips", &self.clips.len())
            .finish()
    }
}

/// Narrowing conversion for table indices.
///
/// Registration returns `u32`-backed handles; a registry cannot realistically
/// reach `u32::MAX` entries, and the saturated value would be the invalid
/// handle, so the conversion caps at `u32::MAX - 1`.
fn index_of(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX - 1)
}
