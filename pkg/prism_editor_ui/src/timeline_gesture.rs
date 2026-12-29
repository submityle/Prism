//! Bounded pointer previews; release publishes exactly one inverse transaction.
use crate::{
    timeline::{lookup, modified},
    BoundTimelinePanel, SelectionMode, TimelineKeySelection, TimelinePanelController,
    TimelinePanelError as Error,
};
use prism_editor_timeline::{Keyframe, TimelineEdit, TimelineEditor, TimelineSnapshotToken, Track};
use std::sync::Arc;

/// Independent Hermite slopes use value units per integer tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimelineTangentSide {
    /// Slope entering the selected key.
    Incoming,
    /// Slope leaving the selected key.
    Outgoing,
}
/// Actual handle geometry, relative to the curve canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelineTangentHandle {
    /// Which slope the handle controls.
    pub side: TimelineTangentSide,
    /// Selected stable key.
    pub target: TimelineKeySelection,
    /// Selected channel.
    pub channel: usize,
    /// Key center in logical curve pixels.
    pub anchor: [f64; 2],
    /// Handle center in logical curve pixels.
    pub position: [f64; 2],
    /// Value units per vertical logical pixel.
    pub value_per_pixel: f64,
    /// Ticks per horizontal logical pixel.
    pub ticks_per_pixel: f64,
}
/// Transient feedback, with no mutation of document or undo history.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TimelineDragPreview {
    /// Group tick offset, including offsets larger than signed u64.
    Keys {
        /// Signed integer delta; ticks never convert to absolute floating point.
        delta: i128,
    },
    /// The one channel's candidate Hermite slope.
    Tangent {
        /// Handle whose coordinate system remains fixed during capture.
        handle: TimelineTangentHandle,
        /// Candidate slope, always finite.
        slope: f64,
    },
}
pub(crate) struct TimelineDrag {
    token: TimelineSnapshotToken,
    identity: Arc<()>,
    originals: Vec<(TimelineKeySelection, Keyframe)>,
    start_x: f64,
    ticks_per_pixel: f64,
    preview: TimelineDragPreview,
}
impl TimelinePanelController {
    /// Current preview for a host overlay; the authoring model stays untouched.
    #[must_use]
    pub fn drag_preview(&self) -> Option<TimelineDragPreview> {
        self.drag.as_ref().map(|drag| drag.preview)
    }
    /// Capture a visible marker from an exact view. Dragging an already-selected
    /// marker retains the group. Other markers apply the supplied selection mode.
    /// local_x is relative to that marker's lane, not the native window.
    pub fn begin_key_drag(
        &mut self,
        editor: &mut TimelineEditor,
        view: &BoundTimelinePanel,
        target: TimelineKeySelection,
        local_x: f64,
        mode: SelectionMode,
    ) -> Result<(), Error> {
        self.check_drag_view(editor, view)?;
        if !local_x.is_finite()
            || local_x < 0.0
            || local_x > f64::from(self.window.width)
            || !view.visible_targets.contains(&target)
        {
            return Err(Error::InvalidValue);
        }
        let selected = if self.selection.contains(&target) {
            self.selection.clone()
        } else {
            self.selected(editor, target, mode)?
        };
        if !selected.contains(&target) || selected.len() * 2 > editor.limits().max_edits {
            return Err(Error::InvalidValue);
        }
        let originals = selected
            .iter()
            .map(|target| Ok((*target, lookup(editor, *target)?.clone())))
            .collect::<Result<Vec<_>, Error>>()?;
        if !self.selection.contains(&target) {
            if mode != SelectionMode::Extend {
                self.anchor = Some(target);
            }
            self.channel = 0;
        }
        self.selection = selected;
        self.playback.pause();
        self.identity = Arc::new(());
        self.drag = Some(TimelineDrag {
            token: editor.snapshot_token(),
            identity: self.identity.clone(),
            originals,
            start_x: local_x,
            ticks_per_pixel: self.window.span as f64 / f64::from(self.window.width),
            preview: TimelineDragPreview::Keys { delta: 0 },
        });
        Ok(())
    }
    /// Capture a displayed tangent handle; its value scale stays fixed for the
    /// entire gesture. Only the selected channel and side will change.
    pub fn begin_tangent_drag(
        &mut self,
        editor: &TimelineEditor,
        view: &BoundTimelinePanel,
        side: TimelineTangentSide,
    ) -> Result<(), Error> {
        self.check_drag_view(editor, view)?;
        let handle = *view
            .tangent_handles
            .iter()
            .find(|handle| handle.side == side)
            .ok_or(Error::InvalidValue)?;
        let key = lookup(editor, handle.target)?.clone();
        let slope = match side {
            TimelineTangentSide::Incoming => key.incoming()[handle.channel],
            TimelineTangentSide::Outgoing => key.outgoing()[handle.channel],
        };
        self.playback.pause();
        self.identity = Arc::new(());
        self.drag = Some(TimelineDrag {
            token: editor.snapshot_token(),
            identity: self.identity.clone(),
            originals: vec![(handle.target, key)],
            start_x: 0.0,
            ticks_per_pixel: handle.ticks_per_pixel,
            preview: TimelineDragPreview::Tangent { handle, slope },
        });
        Ok(())
    }
    /// Update a pointer captured outside the canvas as well as inside. Invalid
    /// geometry, tick overflow and occupied target ticks keep the previous preview.
    /// Cost is bounded by 1024 selected keys and indexed track lookups.
    pub fn update_drag(
        &mut self,
        editor: &TimelineEditor,
        position: [f64; 2],
    ) -> Result<(), Error> {
        let drag = self.drag.as_ref().ok_or(Error::GestureState)?;
        drag.check(editor, &self.identity)?;
        if position
            .iter()
            .any(|n| !n.is_finite() || n.abs() > 1_000_000.0)
        {
            return Err(Error::InvalidValue);
        }
        let preview = match drag.preview {
            TimelineDragPreview::Keys { .. } => {
                let delta = ((position[0] - drag.start_x) * drag.ticks_per_pixel).round();
                if !delta.is_finite() || delta.abs() >= 2.0_f64.powi(65) {
                    return Err(Error::InvalidValue);
                }
                let delta = delta as i128;
                for (target, key) in &drag.originals {
                    let tick = shifted(key.tick(), delta)?;
                    if let Some(occupied) = editor
                        .timeline()
                        .track(target.track)
                        .and_then(|track| track.keys_in(tick..=tick).next())
                        && !self.selection.contains(&TimelineKeySelection {
                            track: target.track,
                            key: occupied.id(),
                        })
                    {
                        return Err(Error::Timeline(
                            prism_editor_timeline::TimelineError::DuplicateTick(tick),
                        ));
                    }
                }
                TimelineDragPreview::Keys { delta }
            }
            TimelineDragPreview::Tangent { handle, .. } => {
                let dx = position[0] - handle.anchor[0];
                let correct_side = match handle.side {
                    TimelineTangentSide::Incoming => dx <= -2.0,
                    TimelineTangentSide::Outgoing => dx >= 2.0,
                };
                if !correct_side {
                    return Err(Error::InvalidValue);
                }
                let initial_ratio = (handle.anchor[1] - handle.position[1])
                    / (handle.position[0] - handle.anchor[0]);
                let change = ((handle.anchor[1] - position[1]) / dx - initial_ratio)
                    * (handle.value_per_pixel / handle.ticks_per_pixel);
                let original = &drag.originals[0].1;
                let base = match handle.side {
                    TimelineTangentSide::Incoming => original.incoming()[handle.channel],
                    TimelineTangentSide::Outgoing => original.outgoing()[handle.channel],
                };
                let slope = base + change;
                if !slope.is_finite() {
                    return Err(Error::InvalidValue);
                }
                TimelineDragPreview::Tangent { handle, slope }
            }
        };
        let drag = self.drag.as_mut().expect("validated active gesture");
        drag.preview = preview;
        self.identity = Arc::new(());
        drag.identity = self.identity.clone();
        Ok(())
    }
    /// Release into one atomic, undoable document command. A failure retains the
    /// preview so the host can cancel or correct it. Zero movement adds no history.
    pub fn commit_drag(&mut self, editor: &mut TimelineEditor) -> Result<(), Error> {
        let drag = self.drag.as_ref().ok_or(Error::GestureState)?;
        drag.check(editor, &self.identity)?;
        match drag.preview {
            TimelineDragPreview::Keys { delta } if delta != 0 => {
                let mut edits = Vec::with_capacity(drag.originals.len() * 2);
                for (target, _) in &drag.originals {
                    edits.push(TimelineEdit::RemoveKey {
                        track: target.track,
                        key: target.key,
                    });
                }
                for (target, key) in &drag.originals {
                    edits.push(TimelineEdit::PutKey {
                        track: target.track,
                        key: modified(key, Some(shifted(key.tick(), delta)?), None, None, None)?,
                    });
                }
                editor.execute("Drag keyframes", edits)?;
            }
            TimelineDragPreview::Keys { .. } => {}
            TimelineDragPreview::Tangent { handle, slope } => {
                let key = &drag.originals[0].1;
                let mut incoming = key.incoming().to_vec();
                let mut outgoing = key.outgoing().to_vec();
                match handle.side {
                    TimelineTangentSide::Incoming => incoming[handle.channel] = slope,
                    TimelineTangentSide::Outgoing => outgoing[handle.channel] = slope,
                }
                let next = modified(key, None, None, None, Some((incoming, outgoing)))?;
                if next != *key {
                    editor.execute(
                        "Drag tangent",
                        vec![TimelineEdit::PutKey {
                            track: handle.target.track,
                            key: next,
                        }],
                    )?;
                }
            }
        }
        self.cancel_drag();
        Ok(())
    }
    /// Escape, focus loss, pointer cancellation or document replacement discards
    /// preview data immediately. No inverse transaction is needed.
    pub fn cancel_drag(&mut self) {
        if self.drag.take().is_some() {
            self.identity = Arc::new(());
        }
    }
    fn check_drag_view(
        &self,
        editor: &TimelineEditor,
        view: &BoundTimelinePanel,
    ) -> Result<(), Error> {
        if self.drag.is_some() {
            return Err(Error::GestureState);
        }
        if view.token != editor.snapshot_token() || !Arc::ptr_eq(&view.identity, &self.identity) {
            return Err(Error::StaleView);
        }
        Ok(())
    }
    pub(crate) fn preview_tick(&self, target: TimelineKeySelection, tick: u64) -> u64 {
        match self.drag_preview() {
            Some(TimelineDragPreview::Keys { delta }) if self.selection.contains(&target) => {
                shifted(tick, delta).unwrap_or(tick)
            }
            _ => tick,
        }
    }
    pub(crate) fn preview_sample(
        &self,
        track: &Track,
        tick: u64,
    ) -> Result<Option<Vec<f64>>, Error> {
        let Some(drag) = &self.drag else {
            return Ok(track.sample(tick)?);
        };
        // Only surrounding original keys and the bounded captured keys matter.
        // Reuse the kernel sampler, with at most two keys in the temporary track.
        let retained = |key: &&Keyframe| {
            let target = TimelineKeySelection {
                track: track.id(),
                key: key.id(),
            };
            match drag.preview {
                TimelineDragPreview::Keys { .. } => !self.selection.contains(&target),
                TimelineDragPreview::Tangent { handle, .. } => handle.target != target,
            }
        };
        let mut left = track
            .keys_in(0..=tick)
            .rev()
            .find(retained)
            .map(|key| (key, key.tick()));
        let mut right = track
            .keys_in(tick..=u64::MAX)
            .find(retained)
            .map(|key| (key, key.tick()));
        for (target, original) in &drag.originals {
            if target.track != track.id() {
                continue;
            }
            let at = match drag.preview {
                TimelineDragPreview::Keys { delta } => shifted(original.tick(), delta)?,
                TimelineDragPreview::Tangent { .. } => original.tick(),
            };
            if at <= tick && left.is_none_or(|(_, previous)| previous < at) {
                left = Some((original, at));
            }
            if at >= tick && right.is_none_or(|(_, previous)| previous > at) {
                right = Some((original, at));
            }
        }
        let candidate = |(key, at): (&Keyframe, u64)| -> Result<Keyframe, Error> {
            let tangents = if let TimelineDragPreview::Tangent { handle, slope } = drag.preview
                && handle.target.track == track.id()
                && handle.target.key == key.id()
            {
                let mut incoming = key.incoming().to_vec();
                let mut outgoing = key.outgoing().to_vec();
                match handle.side {
                    TimelineTangentSide::Incoming => incoming[handle.channel] = slope,
                    TimelineTangentSide::Outgoing => outgoing[handle.channel] = slope,
                }
                Some((incoming, outgoing))
            } else {
                None
            };
            Ok(modified(key, Some(at), None, None, tangents)?)
        };
        let mut local = Track::new(track.id(), "Preview", track.dimension())?;
        if let Some(key) = left {
            local.insert(candidate(key)?)?;
        }
        if let Some(key) = right
            && left.is_none_or(|left| left.0.id() != key.0.id())
        {
            local.insert(candidate(key)?)?;
        }
        Ok(local.sample(tick)?)
    }
}
impl TimelineDrag {
    pub(crate) fn matches(&self, editor: &TimelineEditor) -> bool {
        self.token == editor.snapshot_token()
    }
    fn check(&self, editor: &TimelineEditor, identity: &Arc<()>) -> Result<(), Error> {
        if self.token != editor.snapshot_token() || !Arc::ptr_eq(&self.identity, identity) {
            return Err(Error::StaleView);
        }
        Ok(())
    }
}
fn shifted(tick: u64, delta: i128) -> Result<u64, Error> {
    i128::from(tick)
        .checked_add(delta)
        .and_then(|tick| u64::try_from(tick).ok())
        .ok_or(Error::InvalidValue)
}
