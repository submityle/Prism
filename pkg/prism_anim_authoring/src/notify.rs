//! Notify compilation and exactly-once cursors.
//!
//! Design §8.6 gives the runtime four notify guarantees: none dropped when a
//! frame spans several notifies, none duplicated across a loop wrap, gameplay
//! notifies fired on the authoritative side and replayed, and at most 64 per
//! character per frame with excess rejected. This module implements them.
//!
//! # Flat, sorted, section-local
//!
//! [`NotifyPlan::compile`] flattens every track into one list per section,
//! sorted by tick. Ties keep declaration order — track index, then index inside
//! the track — so "same tick fires in declaration order" needs no extra
//! machinery. Ticks in a [`ScheduledNotify`] are **section-local** because that
//! is the coordinate the runtime moves in; [`NotifyPlan::global_tick`] converts
//! back to the montage timeline for replay logs.
//!
//! # Exactly once
//!
//! [`NotifyCursor`] records the last *unwrapped* local tick it fired through, not
//! the position. An occurrence at pass `p` is `p * section_len + local_tick`, so a
//! cursor that stores one integer handles any number of wraps in a single frame,
//! including a frame longer than the whole section. A wrap resets nothing in the
//! cursor — the unwrapped coordinate never decreases, which is precisely why a
//! wrap cannot duplicate a notify.

use alloc::boxed::Box;
use alloc::vec::Vec;

use prism_anim_core::Tick;

use crate::error::{AuthoringError, AuthoringResult};
use crate::montage::{check_token, MontageAsset, NotifyKind, MAX_NOTIFIES, MAX_TRACKS};

/// Maximum notifies emitted by one character in one frame (§8.6).
///
/// A frame that would exceed this is rejected with
/// [`AuthoringError::NotifyBound`] rather than truncated, so a runaway montage
/// surfaces as a diagnostic instead of a silently lossy replay.
pub const MAX_NOTIFIES_PER_FRAME: u32 = 64;

/// One compiled notify, positioned inside its section.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScheduledNotify {
    /// Tick relative to the section start.
    pub tick: Tick,
    /// Gameplay or cosmetic weight.
    pub kind: NotifyKind,
    /// Notify name, unique per `(tick, kind)` within the montage.
    pub name: Box<str>,
}

/// The compiled notify list of one section.
#[derive(Clone, Debug, PartialEq)]
pub struct NotifySection {
    /// Index of the section in [`MontageAsset::sections`].
    pub section: u32,
    /// Section start on the montage timeline.
    pub start: Tick,
    /// Section end on the montage timeline (exclusive).
    pub end: Tick,
    /// Notifies sorted by local tick, then declaration order.
    pub notifies: Box<[ScheduledNotify]>,
}

impl NotifySection {
    /// Section length in ticks.
    #[must_use]
    pub fn len(&self) -> Tick {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when the section covers no ticks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    /// Local tick `notify` as a montage-timeline tick.
    #[must_use]
    pub fn global_tick(&self, notify: &ScheduledNotify) -> Tick {
        self.start.saturating_add(notify.tick)
    }
}

/// Every section's notifies, indexed for `O(1)` lookup and `O(log n)` seeking.
///
/// Constructed by [`NotifyPlan::compile`] from a montage; also built by
/// [`MontageAsset::validate`](crate::MontageAsset::validate) so a validated
/// montage never needs to recompile.
#[derive(Clone, Debug, PartialEq)]
pub struct NotifyPlan {
    /// Sections sorted by start tick (they are disjoint, so this is a total
    /// order on the tick axis).
    sections: Box<[NotifySection]>,
    /// `by_section[i]` is the position of section `i` in [`Self::sections`].
    by_section: Box<[u32]>,
}

impl NotifyPlan {
    /// Compiles a montage's tracks into per-section sorted notify lists.
    ///
    /// # Errors
    ///
    /// - [`AuthoringError::Limit`] when the track count or total notify count
    ///   exceeds the format caps.
    /// - [`AuthoringError::InvalidToken`] for a non-canonical track or notify
    ///   name.
    /// - [`AuthoringError::NonFinite`] when a payload carries an `NaN` or
    ///   infinity.
    /// - [`AuthoringError::NotifyOutsideSection`] when a notify lands outside
    ///   every section (the tick is locatable, which is what §22.1 asks for).
    /// - [`AuthoringError::NotifyDuplicate`] when two notifies share
    ///   `(tick, kind, name)`; an exact replay would not know which one
    ///   happened.
    pub fn compile(asset: &MontageAsset) -> AuthoringResult<Self> {
        if asset.notify_tracks.len() > MAX_TRACKS {
            return Err(AuthoringError::Limit {
                what: "notify_tracks",
                limit: MAX_TRACKS as u64,
                actual: asset.notify_tracks.len() as u64,
            });
        }
        let total: usize = asset.notify_tracks.iter().map(|t| t.notifies.len()).sum();
        if total > MAX_NOTIFIES {
            return Err(AuthoringError::Limit {
                what: "notifies",
                limit: MAX_NOTIFIES as u64,
                actual: total as u64,
            });
        }

        for (index, track) in asset.notify_tracks.iter().enumerate() {
            check_token("track.name", &track.name)?;
            for other in &asset.notify_tracks[..index] {
                if other.name == track.name {
                    return Err(AuthoringError::NotifyTrackDuplicateName {
                        track: index as u32,
                    });
                }
            }
        }

        // Bucket by section, preserving (track, notify) declaration order inside
        // each bucket so the stable sort below only has to order by tick.
        let mut buckets: Vec<Vec<(u32, u32, ScheduledNotify)>> =
            (0..asset.sections.len()).map(|_| Vec::new()).collect();
        for (track_index, track) in asset.notify_tracks.iter().enumerate() {
            for (notify_index, notify) in track.notifies.iter().enumerate() {
                check_token("notify.name", &notify.name)?;
                if !notify.payload.is_finite() {
                    return Err(AuthoringError::NonFinite {
                        field: "notify.payload",
                    });
                }
                let section = asset
                    .sections
                    .iter()
                    .position(|s| notify.time >= s.start && notify.time < s.end)
                    .ok_or(AuthoringError::NotifyOutsideSection {
                        track: track_index as u32,
                        notify: notify_index as u32,
                    })?;
                let local = notify.time.saturating_sub(asset.sections[section].start);
                buckets[section].push((
                    track_index as u32,
                    notify_index as u32,
                    ScheduledNotify {
                        tick: local,
                        kind: notify.kind,
                        name: notify.name.clone(),
                    },
                ));
            }
        }

        let mut sections: Vec<NotifySection> = Vec::with_capacity(asset.sections.len());
        for (index, mut bucket) in buckets.into_iter().enumerate() {
            bucket.sort_by_key(|(track, notify, scheduled)| (scheduled.tick, *track, *notify));
            let section = &asset.sections[index];
            for pair in bucket.windows(2) {
                let (_, _, left) = &pair[0];
                let (track, notify_index, right) = &pair[1];
                if left.tick == right.tick && left.kind == right.kind && left.name == right.name {
                    return Err(AuthoringError::NotifyDuplicate {
                        track: *track,
                        notify: *notify_index,
                    });
                }
            }
            sections.push(NotifySection {
                section: index as u32,
                start: section.start,
                end: section.end,
                notifies: bucket
                    .into_iter()
                    .map(|(_, _, notify)| notify)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            });
        }

        sections.sort_by_key(|section| (section.start, section.section));
        let mut by_section = vec![0_u32; asset.sections.len()];
        for (position, section) in sections.iter().enumerate() {
            by_section[section.section as usize] = position as u32;
        }

        Ok(Self {
            sections: sections.into_boxed_slice(),
            by_section: by_section.into_boxed_slice(),
        })
    }

    /// Number of sections in the plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sections.len()
    }

    /// Returns `true` when the montage declares no sections.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }

    /// Sections sorted by start tick.
    #[must_use]
    pub fn sections(&self) -> &[NotifySection] {
        &self.sections
    }

    /// The compiled entry for section `section`, if it exists.
    #[must_use]
    pub fn for_section(&self, section: u32) -> Option<&NotifySection> {
        let position = *self.by_section.get(section as usize)?;
        self.sections.get(position as usize)
    }

    /// The section covering `tick`, if any.
    ///
    /// Sections are disjoint, so at most one can match; the lookup is a binary
    /// search over the start ticks and then one bounds check.
    #[must_use]
    pub fn section_at(&self, tick: Tick) -> Option<&NotifySection> {
        let position = self
            .sections
            .partition_point(|section| section.start <= tick);
        let section = self.sections.get(position.checked_sub(1)?)?;
        (tick < section.end).then_some(section)
    }

    /// Notifies of `section`, sorted by local tick.
    #[must_use]
    pub fn notifies(&self, section: u32) -> &[ScheduledNotify] {
        self.for_section(section)
            .map_or(&[], |entry| &entry.notifies)
    }

    /// Converts a section-local tick to a montage-timeline tick.
    ///
    /// # Errors
    ///
    /// Returns [`AuthoringError::UnknownSection`] when `section` does not exist.
    pub fn global_tick(&self, section: u32, local: Tick) -> AuthoringResult<Tick> {
        let entry = self
            .for_section(section)
            .ok_or(AuthoringError::UnknownSection { section })?;
        Ok(entry.start.saturating_add(local))
    }
}

/// Tracks which notify occurrences have already been emitted.
///
/// The stored value is the last **unwrapped** section-local tick emitted
/// through, starting at `-1` for a fresh section entry so an occurrence at local
/// tick `0` fires. Because the unwrapped coordinate never decreases, a loop wrap
/// in the middle of a frame cannot re-emit anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotifyCursor {
    fired_through: i64,
}

impl Default for NotifyCursor {
    fn default() -> Self {
        Self::new()
    }
}

impl NotifyCursor {
    /// Creates a cursor that has fired nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self { fired_through: -1 }
    }

    /// Forgets everything fired so far; call when entering a section.
    pub fn reset(&mut self) {
        self.fired_through = -1;
    }

    /// Last unwrapped local tick emitted through, or `None` for a fresh cursor.
    #[must_use]
    pub const fn fired_through(&self) -> Option<Tick> {
        if self.fired_through < 0 {
            None
        } else {
            Some(Tick::new(self.fired_through))
        }
    }

    /// Appends every notify crossed in `(fired_through, raw_local]`.
    ///
    /// `raw_local` is the **unwrapped** local position: ticks since the section
    /// was entered, before any modulo. Callers that clamp at a section end (the
    /// non-looping case) pass `section_len - 1`, which emits the final tick's
    /// notifies exactly once.
    ///
    /// Notifies are appended in ascending tick order, ties in declaration order,
    /// so a single call that spans several notifies preserves the authored
    /// sequence.
    ///
    /// # Errors
    ///
    /// - [`AuthoringError::UnknownSection`] when `section` is not in the plan.
    /// - [`AuthoringError::NotifyBound`] when this one call would emit more than
    ///   [`MAX_NOTIFIES_PER_FRAME`]; nothing is appended in that case.
    pub fn advance(
        &mut self,
        plan: &NotifyPlan,
        section: u32,
        raw_local: Tick,
        out: &mut Vec<ScheduledNotify>,
    ) -> AuthoringResult<()> {
        let entry = plan
            .for_section(section)
            .ok_or(AuthoringError::UnknownSection { section })?;
        if entry.notifies.is_empty() || raw_local.raw() <= self.fired_through {
            self.fired_through = self.fired_through.max(raw_local.raw());
            return Ok(());
        }

        let len = entry.len().raw();
        let from = self.fired_through.max(-1);
        let to = raw_local.raw();
        let mut emitted = 0_u32;
        let mut scratch: Vec<ScheduledNotify> = Vec::new();

        if len <= 0 {
            // Degenerate section: only the first pass exists.
            for notify in entry.notifies.iter() {
                let abs = notify.tick.raw();
                if abs > from && abs <= to {
                    scratch.push(notify.clone());
                    emitted += 1;
                }
            }
        } else {
            let first_pass = from.div_euclid(len).max(0);
            let last_pass = to.div_euclid(len);
            let mut pass = first_pass;
            while pass <= last_pass {
                let base = pass * len;
                for notify in entry.notifies.iter() {
                    let abs = base + notify.tick.raw();
                    if abs > from && abs <= to {
                        scratch.push(notify.clone());
                        emitted += 1;
                    }
                }
                pass += 1;
            }
        }

        if emitted > MAX_NOTIFIES_PER_FRAME {
            return Err(AuthoringError::NotifyBound { emitted });
        }
        self.fired_through = to;
        out.append(&mut scratch);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montage::{AnimNotify, LoopMode, MontageSection, NotifyTrack};
    use prism_anim_core::ClipId;

    fn montage_with_notifies(times: &[i64], len: i64, mode: LoopMode) -> MontageAsset {
        let mut montage =
            MontageAsset::new("test", ClipId::new(1), Tick::new(len * 2), Tick::new(1_000));
        montage.push_section(MontageSection::new(
            "act",
            Tick::new(0),
            Tick::new(len),
            mode,
        ));
        let mut track = NotifyTrack::new("combat");
        for (index, time) in times.iter().enumerate() {
            track.push(AnimNotify::new(
                Tick::new(*time),
                NotifyKind::Gameplay,
                alloc::format!("hit{index}"),
            ));
        }
        montage.push_track(track);
        montage
    }

    #[test]
    fn compile_sorts_and_keeps_local_ticks() {
        let montage = montage_with_notifies(&[900, 100, 500], 1_000, LoopMode::Once);
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        let notifies = plan.notifies(0);
        assert_eq!(
            notifies.iter().map(|n| n.tick.raw()).collect::<Vec<_>>(),
            vec![100, 500, 900]
        );
        assert_eq!(
            plan.global_tick(0, notifies[0].tick).unwrap(),
            Tick::new(100)
        );
    }

    #[test]
    fn section_at_finds_covering_section_only() {
        let mut montage = montage_with_notifies(&[10], 1_000, LoopMode::Once);
        montage.push_section(MontageSection::new(
            "tail",
            Tick::new(1_000),
            Tick::new(2_000),
            LoopMode::Once,
        ));
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        assert_eq!(plan.section_at(Tick::new(0)).unwrap().section, 0);
        assert_eq!(plan.section_at(Tick::new(999)).unwrap().section, 0);
        assert_eq!(plan.section_at(Tick::new(1_000)).unwrap().section, 1);
        assert!(plan.section_at(Tick::new(2_000)).is_none());
    }

    #[test]
    fn notify_outside_every_section_is_rejected() {
        let montage = montage_with_notifies(&[5_000], 1_000, LoopMode::Once);
        assert!(matches!(
            NotifyPlan::compile(&montage),
            Err(AuthoringError::NotifyOutsideSection { .. })
        ));
    }

    #[test]
    fn duplicate_notify_is_rejected() {
        let mut montage = montage_with_notifies(&[100], 1_000, LoopMode::Once);
        montage.notify_tracks[0].push(AnimNotify::new(
            Tick::new(100),
            NotifyKind::Gameplay,
            "hit0",
        ));
        assert!(matches!(
            NotifyPlan::compile(&montage),
            Err(AuthoringError::NotifyDuplicate { .. })
        ));
    }

    #[test]
    fn same_tick_different_kind_is_allowed() {
        let mut montage = montage_with_notifies(&[100], 1_000, LoopMode::Once);
        montage.notify_tracks[0].push(AnimNotify::new(
            Tick::new(100),
            NotifyKind::Cosmetic,
            "hit0",
        ));
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        assert_eq!(plan.notifies(0).len(), 2);
    }

    #[test]
    fn cursor_emits_each_notify_once_across_loop_wrap() {
        let montage = montage_with_notifies(&[100, 500], 1_000, LoopMode::Loop);
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        let mut cursor = NotifyCursor::new();
        let mut out = Vec::new();
        for step in 1..=2_000 {
            cursor.advance(&plan, 0, Tick::new(step), &mut out).unwrap();
        }
        // 2000 ticks / 1000 per pass = two passes, two notifies each.
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].tick.raw(), 100);
        assert_eq!(out[1].tick.raw(), 500);
        assert_eq!(out[2].tick.raw(), 100);
        assert_eq!(out[3].tick.raw(), 500);
    }

    #[test]
    fn cursor_emits_three_notifies_in_one_jump() {
        let montage = montage_with_notifies(&[10, 20, 30], 1_000, LoopMode::Once);
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        let mut cursor = NotifyCursor::new();
        let mut out = Vec::new();
        cursor.advance(&plan, 0, Tick::new(30), &mut out).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(
            out.iter().map(|n| n.tick.raw()).collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
        // A second call at the same position must not re-emit.
        cursor.advance(&plan, 0, Tick::new(30), &mut out).unwrap();
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn cursor_handles_frame_longer_than_section() {
        let montage = montage_with_notifies(&[10], 100, LoopMode::Loop);
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        let mut cursor = NotifyCursor::new();
        let mut out = Vec::new();
        cursor.advance(&plan, 0, Tick::new(350), &mut out).unwrap();
        // Occurrences at 10, 110, 210, 310.
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn cursor_bound_rejects_runaway_frame() {
        let montage = montage_with_notifies(&[5], 10, LoopMode::Loop);
        let plan = NotifyPlan::compile(&montage).expect("compiles");
        let mut cursor = NotifyCursor::new();
        let mut out = Vec::new();
        assert!(matches!(
            cursor.advance(&plan, 0, Tick::new(10_000), &mut out),
            Err(AuthoringError::NotifyBound { .. })
        ));
        assert!(out.is_empty());
    }
}
