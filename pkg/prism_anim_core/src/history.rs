//! Bounded pose history.
//!
//! Inertialization, URO interpolation and LOD switch blending all need the
//! previous few poses. They must **not** each keep their own copy (that was
//! the pre-rewrite design's biggest hidden memory cost, and the reason a
//! re-evaluation was required whenever two subsystems disagreed). Instead the
//! runtime owns one [`PoseHistory`] per animated character and every consumer
//! reads from it.
//!
//! The buffer is a fixed-capacity ring of preallocated poses: [`PoseHistory::push`]
//! copies channels in place and never allocates, so it is safe to call from
//! the evaluation loop (`PERF-03`).

use crate::ids::JointIndex;
use crate::pose::Pose;
use crate::time::Tick;
use prism_math::Vec3;

/// Number of poses retained per character.
///
/// Four frames cover the longest inertialization window (documented default is
/// two frames) plus one frame of slack for URO interpolation at 1/4 rate.
pub const HISTORY_DEPTH: usize = 4;

/// One retained pose together with the tick it was produced at.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryEntry {
    /// Tick the pose belongs to.
    pub tick: Tick,
    /// The pose itself.
    pub pose: Pose,
}

/// A fixed-depth ring of the most recent poses.
#[derive(Clone, Debug)]
pub struct PoseHistory {
    poses: Vec<Pose>,
    ticks: Vec<Tick>,
    /// Next slot to write.
    head: usize,
    /// Number of valid entries, saturating at `depth`.
    count: usize,
    depth: usize,
}

impl PoseHistory {
    /// Creates a history that can hold [`HISTORY_DEPTH`] poses.
    pub fn new(joint_count: usize) -> Self {
        Self::with_depth(joint_count, HISTORY_DEPTH)
    }

    /// Creates a history with a custom depth.
    ///
    /// `depth` is clamped to at least one so the ring always has a valid
    /// "latest" slot.
    pub fn with_depth(joint_count: usize, depth: usize) -> Self {
        let depth = depth.max(1);
        Self {
            poses: vec![Pose::new(joint_count); depth],
            ticks: vec![Tick::ZERO; depth],
            head: 0,
            count: 0,
            depth,
        }
    }

    /// Number of joint slots per retained pose.
    pub fn joint_count(&self) -> usize {
        self.poses.first().map_or(0, Pose::len)
    }

    /// Configured depth.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Number of valid entries currently retained.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when nothing has been pushed yet.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns `true` when the ring has wrapped at least once.
    pub fn is_full(&self) -> bool {
        self.count == self.depth
    }

    /// Discards every entry without reallocating.
    pub fn clear(&mut self) {
        self.count = 0;
        self.head = 0;
    }

    /// Records `pose` at `tick`, copying channels into the ring.
    ///
    /// A pose with a different joint count is truncated/zero-extended to the
    /// history's capacity; the runtime builds both from one skeleton, so this
    /// only matters for defensive callers.
    pub fn push(&mut self, tick: Tick, pose: &Pose) {
        if self.poses.is_empty() {
            self.poses.push(Pose::new(pose.len()));
            self.ticks.push(Tick::ZERO);
            self.depth = 1;
        }
        let slot = self.head;
        self.poses[slot].copy_from(pose);
        self.ticks[slot] = tick;
        self.head = (self.head + 1) % self.depth;
        if self.count < self.depth {
            self.count += 1;
        }
    }

    /// Returns the pose `age` frames back (`0` = latest) with its tick.
    pub fn get(&self, age: usize) -> Option<(&Pose, Tick)> {
        if age >= self.count {
            return None;
        }
        let index = (self.head + self.depth - 1 - age) % self.depth;
        Some((&self.poses[index], self.ticks[index]))
    }

    /// Most recent pose.
    pub fn latest(&self) -> Option<(&Pose, Tick)> {
        self.get(0)
    }

    /// Oldest retained pose.
    pub fn oldest(&self) -> Option<(&Pose, Tick)> {
        self.get(self.count.saturating_sub(1))
    }

    /// Number of ticks between two retained ages, if both exist.
    pub fn tick_span(&self, newer_age: usize, older_age: usize) -> Option<Tick> {
        let (_, newer) = self.get(newer_age)?;
        let (_, older) = self.get(older_age)?;
        Some(newer.saturating_sub(older))
    }

    /// Linear velocity of a joint translation between two retained ages.
    ///
    /// Returns `None` when either age is missing or the ticks do not differ.
    /// Used by inertialization to inherit motion instead of restarting it.
    pub fn translation_velocity(
        &self,
        joint: JointIndex,
        newer_age: usize,
        older_age: usize,
    ) -> Option<Vec3> {
        let (newer_pose, newer_tick) = self.get(newer_age)?;
        let (older_pose, older_tick) = self.get(older_age)?;
        let span = newer_tick.raw() - older_tick.raw();
        if span <= 0 {
            return None;
        }
        let newer = newer_pose.get(joint)?.translation;
        let older = older_pose.get(joint)?.translation;
        let seconds = span as f32 / crate::time::TICKS_PER_SECOND as f32;
        Some((newer - older) * (1.0 / seconds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::JointTransform;
    use prism_math::Quat;

    fn pose_with_x(x: f32) -> Pose {
        let mut pose = Pose::new(1);
        pose.set(
            JointIndex::new(0),
            JointTransform {
                translation: Vec3::new(x, 0.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        pose
    }

    #[test]
    fn empty_history_returns_none() {
        let history = PoseHistory::new(2);
        assert!(history.is_empty());
        assert!(history.latest().is_none());
        assert!(history.get(0).is_none());
    }

    #[test]
    fn push_and_get_by_age() {
        let mut history = PoseHistory::new(1);
        for i in 0..3 {
            history.push(Tick::new(i as i64), &pose_with_x(i as f32));
        }
        assert_eq!(history.len(), 3);
        let (latest, tick) = history.latest().unwrap();
        assert_eq!(tick, Tick::new(2));
        assert_eq!(latest.get(JointIndex::new(0)).unwrap().translation.x, 2.0);
        let (older, tick) = history.get(2).unwrap();
        assert_eq!(tick, Tick::new(0));
        assert_eq!(older.get(JointIndex::new(0)).unwrap().translation.x, 0.0);
        assert!(history.get(3).is_none());
    }

    #[test]
    fn ring_wraps_and_keeps_newest() {
        let mut history = PoseHistory::new(1);
        for i in 0..10 {
            history.push(Tick::new(i), &pose_with_x(i as f32));
        }
        assert!(history.is_full());
        assert_eq!(history.len(), HISTORY_DEPTH);
        assert_eq!(history.latest().unwrap().1, Tick::new(9));
        assert_eq!(history.oldest().unwrap().1, Tick::new(6));
    }

    #[test]
    fn velocity_matches_finite_difference() {
        let mut history = PoseHistory::new(1);
        // 1 unit per 0.5 s => 2 units/s.
        history.push(Tick::from_seconds(0.0), &pose_with_x(0.0));
        history.push(Tick::from_seconds(0.5), &pose_with_x(1.0));
        let velocity = history
            .translation_velocity(JointIndex::new(0), 0, 1)
            .unwrap();
        assert!((velocity.x - 2.0).abs() < 1e-4, "v={velocity:?}");
    }

    #[test]
    fn zero_span_has_no_velocity() {
        let mut history = PoseHistory::new(1);
        history.push(Tick::new(5), &pose_with_x(0.0));
        history.push(Tick::new(5), &pose_with_x(1.0));
        assert!(
            history
                .translation_velocity(JointIndex::new(0), 0, 1)
                .is_none()
        );
    }
}
