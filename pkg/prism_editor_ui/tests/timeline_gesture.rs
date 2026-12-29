//! Pointer capture, atomic release and actual Hermite preview evidence.
use prism_editor_timeline::*;
use prism_editor_ui::{
    SelectionMode, TimelineDragPreview, TimelineKeySelection, TimelinePanelAction as A,
    TimelinePanelController, TimelinePanelError as E, TimelineTangentSide, TimelineWindow,
};
use std::time::Duration;

fn target(id: u128) -> TimelineKeySelection {
    TimelineKeySelection {
        track: TrackId::from_raw(1),
        key: KeyId::from_raw(id),
    }
}
fn fixture() -> (TimelineEditor, TimelinePanelController) {
    let mut track = Track::new(TrackId::from_raw(1), "Transform", 2).unwrap();
    for (id, tick, value) in [(1, 0, 0.), (2, 10, 1.), (3, 30, 2.)] {
        track
            .insert(Keyframe::new(
                KeyId::from_raw(id),
                tick,
                vec![value, value * 10.],
                Interpolation::Cubic,
            ))
            .unwrap();
    }
    let mut timeline = Timeline::default();
    timeline.add_track(track).unwrap();
    let mut editor = TimelineEditor::new(timeline, TimelineLimits::default()).unwrap();
    let mut controller = TimelinePanelController::default();
    controller
        .apply(
            &mut editor,
            A::Window(TimelineWindow {
                span: 30,
                ..Default::default()
            }),
        )
        .unwrap();
    (editor, controller)
}
fn tick(editor: &TimelineEditor, id: u128) -> u64 {
    editor
        .timeline()
        .track(target(id).track)
        .unwrap()
        .key(target(id).key)
        .unwrap()
        .tick()
}
fn select(c: &mut TimelinePanelController, e: &mut TimelineEditor, id: u128, mode: SelectionMode) {
    c.apply(
        e,
        A::Select {
            target: target(id),
            mode,
        },
    )
    .unwrap();
}

#[test]
fn hundreds_of_moves_preview_without_edit_and_release_one_atomic_undo() {
    let (mut e, mut c) = fixture();
    select(&mut c, &mut e, 1, SelectionMode::Replace);
    select(&mut c, &mut e, 2, SelectionMode::Add);
    let token = e.snapshot_token();
    let view = c.build(&e).unwrap();
    c.begin_key_drag(&mut e, &view, target(1), 0., SelectionMode::Replace)
        .unwrap();
    for n in 0..=200 {
        c.update_drag(&e, [f64::from(n) / 200. * 640. / 3., 14.])
            .unwrap();
        assert_eq!(e.snapshot_token(), token);
        assert_eq!(e.undo_len(), 0);
    }
    assert_eq!(c.selection().len(), 2);
    assert_eq!(
        c.drag_preview(),
        Some(TimelineDragPreview::Keys { delta: 10 })
    );
    assert_eq!((tick(&e, 1), tick(&e, 2)), (0, 10));
    c.commit_drag(&mut e).unwrap();
    assert!(c.drag_preview().is_none());
    assert_eq!(e.undo_len(), 1);
    assert_eq!((tick(&e, 1), tick(&e, 2)), (10, 20));
    c.apply(&mut e, A::Undo).unwrap();
    assert_eq!((tick(&e, 1), tick(&e, 2)), (0, 10));
    c.apply(&mut e, A::Redo).unwrap();
    assert_eq!((tick(&e, 1), tick(&e, 2)), (10, 20));
}

#[test]
fn collision_underflow_and_nonfinite_keep_last_valid_preview() {
    let (mut e, mut c) = fixture();
    select(&mut c, &mut e, 2, SelectionMode::Replace);
    let view = c.build(&e).unwrap();
    let x = 640. / 3.;
    c.begin_key_drag(&mut e, &view, target(2), x, SelectionMode::Replace)
        .unwrap();
    c.update_drag(&e, [x + 64., 0.]).unwrap();
    let before = c.drag_preview();
    assert_eq!(
        c.update_drag(&e, [640., 0.]),
        Err(E::Timeline(TimelineError::DuplicateTick(30)))
    );
    assert_eq!(c.update_drag(&e, [-640., 0.]), Err(E::InvalidValue));
    assert_eq!(c.update_drag(&e, [f64::NAN, 0.]), Err(E::InvalidValue));
    assert_eq!(c.drag_preview(), before);
    c.commit_drag(&mut e).unwrap();
    assert_eq!(tick(&e, 2), 13);
    assert_eq!(e.undo_len(), 1);
}

#[test]
fn cancellation_zero_movement_and_capture_exclusion_preserve_history() {
    let (mut e, mut c) = fixture();
    let token = e.snapshot_token();
    let view = c.build(&e).unwrap();
    c.begin_key_drag(&mut e, &view, target(1), 0., SelectionMode::Replace)
        .unwrap();
    assert_eq!(c.apply(&mut e, A::Seek(4)), Err(E::GestureState));
    assert!(matches!(
        c.advance(&e, Duration::ZERO),
        Err(E::GestureState)
    ));
    assert_eq!(
        c.begin_key_drag(&mut e, &view, target(1), 0., SelectionMode::Replace),
        Err(E::GestureState)
    );
    c.commit_drag(&mut e).unwrap();
    assert_eq!(e.undo_len(), 0);
    let view = c.build(&e).unwrap();
    c.begin_key_drag(&mut e, &view, target(1), 0., SelectionMode::Replace)
        .unwrap();
    c.update_drag(&e, [64., 0.]).unwrap();
    c.cancel_drag();
    c.cancel_drag();
    assert_eq!(e.snapshot_token(), token);
    assert_eq!(c.commit_drag(&mut e), Err(E::GestureState));
    assert_eq!(e.undo_len(), 0);
}

#[test]
fn external_edits_and_independent_documents_fence_every_gesture_step() {
    let (mut e, mut c) = fixture();
    let (mut other, _) = fixture();
    let view = c.build(&e).unwrap();
    assert_eq!(
        c.begin_key_drag(&mut other, &view, target(1), 0., SelectionMode::Replace),
        Err(E::StaleView)
    );
    c.begin_key_drag(&mut e, &view, target(1), 0., SelectionMode::Replace)
        .unwrap();
    assert_eq!(c.update_drag(&other, [20., 0.]), Err(E::StaleView));
    assert_eq!(c.commit_drag(&mut other), Err(E::StaleView));
    e.execute(
        "external event",
        vec![TimelineEdit::AddEvent(TimelineEvent {
            id: 1,
            tick: 1,
            name: "event".into(),
        })],
    )
    .unwrap();
    assert_eq!(c.update_drag(&e, [20., 0.]), Err(E::StaleView));
    assert_eq!(c.commit_drag(&mut e), Err(E::StaleView));
    c.build(&e).unwrap();
    assert!(c.drag_preview().is_none());
    assert_eq!(tick(&e, 1), 0);
    assert_eq!(e.undo_len(), 1);
}

#[test]
fn tangent_preview_changes_real_curve_and_only_selected_channel_on_commit() {
    let (mut e, mut c) = fixture();
    select(&mut c, &mut e, 2, SelectionMode::Replace);
    let original = e.timeline().sample(20).unwrap();
    let token = e.snapshot_token();
    let view = c.build(&e).unwrap();
    let handle = *view
        .tangent_handles()
        .iter()
        .find(|handle| handle.side == TimelineTangentSide::Outgoing)
        .unwrap();
    c.begin_tangent_drag(&e, &view, handle.side).unwrap();
    c.update_drag(&e, handle.position).unwrap();
    assert!(matches!(
        c.drag_preview(),
        Some(TimelineDragPreview::Tangent { slope: 0., .. })
    ));
    let position = [
        handle.position[0],
        handle.position[1]
            - 0.5 * (handle.position[0] - handle.anchor[0]) * handle.ticks_per_pixel
                / handle.value_per_pixel,
    ];
    c.update_drag(&e, position).unwrap();
    let preview = c.build(&e).unwrap();
    let original_midpoint = view
        .curve()
        .iter()
        .find(|point| point.tick == 20)
        .unwrap()
        .value;
    let midpoint = preview
        .curve()
        .iter()
        .find(|point| point.tick == 20)
        .unwrap()
        .value;
    assert!((midpoint - original_midpoint - 1.25).abs() < 1e-10);
    assert_eq!(e.snapshot_token(), token);
    assert_eq!(e.timeline().sample(20).unwrap(), original);
    assert_eq!(
        c.update_drag(&e, [handle.anchor[0], handle.anchor[1]]),
        Err(E::InvalidValue)
    );
    c.commit_drag(&mut e).unwrap();
    let sample = e.timeline().sample(20).unwrap();
    assert!((sample[&TrackId::from_raw(1)][0] - midpoint).abs() < 1e-10);
    assert_eq!(
        sample[&TrackId::from_raw(1)][1],
        original[&TrackId::from_raw(1)][1]
    );
    assert_eq!(e.undo_len(), 1);
    e.undo().unwrap();
    assert_eq!(e.timeline().sample(20).unwrap(), original);
}

#[test]
fn high_u64_tick_drag_keeps_integer_offset_and_rejects_overflow() {
    let mut track = Track::new(TrackId::from_raw(1), "Extreme", 1).unwrap();
    track
        .insert(Keyframe::new(
            KeyId::from_raw(1),
            u64::MAX - 2,
            vec![1.],
            Interpolation::Linear,
        ))
        .unwrap();
    let mut timeline = Timeline::default();
    timeline.add_track(track).unwrap();
    let mut e = TimelineEditor::new(timeline, TimelineLimits::default()).unwrap();
    let mut c = TimelinePanelController::default();
    c.apply(
        &mut e,
        A::Window(TimelineWindow {
            start: u64::MAX - 10,
            span: 10,
            ..Default::default()
        }),
    )
    .unwrap();
    let view = c.build(&e).unwrap();
    c.begin_key_drag(&mut e, &view, target(1), 512., SelectionMode::Replace)
        .unwrap();
    c.update_drag(&e, [576., 0.]).unwrap();
    assert_eq!(
        c.drag_preview(),
        Some(TimelineDragPreview::Keys { delta: 1 })
    );
    assert_eq!(c.update_drag(&e, [800., 0.]), Err(E::InvalidValue));
    c.commit_drag(&mut e).unwrap();
    assert_eq!(tick(&e, 1), u64::MAX - 1);
    e.undo().unwrap();
    assert_eq!(tick(&e, 1), u64::MAX - 2);
}

#[test]
fn rejected_capture_keeps_selection_view_and_document_unchanged() {
    let (original, mut c) = fixture();
    let mut e = TimelineEditor::new(
        original.timeline().clone(),
        TimelineLimits {
            max_edits: 1,
            ..Default::default()
        },
    )
    .unwrap();
    select(&mut c, &mut e, 1, SelectionMode::Replace);
    let before = c.selection().clone();
    let token = e.snapshot_token();
    let view = c.build(&e).unwrap();
    assert_eq!(
        c.begin_key_drag(&mut e, &view, target(2), 640. / 3., SelectionMode::Replace),
        Err(E::InvalidValue),
    );
    assert_eq!(c.selection(), &before);
    assert_eq!(e.snapshot_token(), token);
    assert!(c.drag_preview().is_none());
    // A failed capture must not stale the original view.
    c.begin_tangent_drag(&e, &view, TimelineTangentSide::Outgoing)
        .unwrap();
    c.cancel_drag();
}

#[test]
fn tangent_geometry_stems_and_preview_are_real_retained_pixels() {
    use prism_ui::{
        layout::{AvailableSpace, Size},
        Element, Key, Ui,
    };
    use prism_ui_render_backend::{rasterize, RetainedScene};
    fn names(element: &Element, keys: &mut Vec<Option<String>>) {
        keys.push(match element.explicit_key() {
            Some(Key::Str(key)) => Some(key.clone()),
            _ => None,
        });
        for child in element.child_elements() {
            names(child, keys);
        }
    }
    let (mut e, mut c) = fixture();
    select(&mut c, &mut e, 2, SelectionMode::Replace);
    let original = c.build(&e).unwrap();
    let handle = *original
        .tangent_handles()
        .iter()
        .find(|h| h.side == TimelineTangentSide::Outgoing)
        .unwrap();
    c.begin_tangent_drag(&e, &original, handle.side).unwrap();
    c.update_drag(&e, [handle.position[0], handle.position[1] - 12.])
        .unwrap();
    let view = c.build(&e).unwrap();
    assert!(view
        .curve()
        .iter()
        .all(|p| p.x.is_finite() && p.y.is_finite()));
    let handles = view.tangent_handles();
    assert_eq!(handles.len(), 2);
    assert_eq!(handles[1].anchor, handle.anchor);
    assert!((handles[1].position[1] - handle.position[1] + 12.).abs() < 1e-10);
    let mut keys = Vec::new();
    names(view.element(), &mut keys);
    let mut ui = Ui::new(RetainedScene::new());
    ui.mount(view.element());
    ui.compute_layout(Size::new(
        AvailableSpace::Definite(1800.),
        AvailableSpace::MaxContent,
    ));
    let mut rects = Vec::new();
    ui.backend().visit_layout(|_, rect| rects.push(rect));
    assert_eq!(keys.len(), rects.len());
    let keyed: std::collections::BTreeMap<_, _> = keys
        .into_iter()
        .zip(rects)
        .filter_map(|(k, r)| k.map(|k| (k, r)))
        .collect();
    let canvas = keyed["timeline:curve"];
    let image = rasterize(&ui.backend().to_draw_list(), 1800, 1600);
    for (name, handle) in ["incoming", "outgoing"].into_iter().zip(handles) {
        let rect = keyed[&format!("timeline:tangent:{name}")];
        assert!((rect.left() - canvas.left() + 4. - handle.position[0] as f32).abs() < 0.1);
        assert!((rect.top() - canvas.top() + 4. - handle.position[1] as f32).abs() < 0.1);
        assert!(rect.top() + 4. < 1600.);
        let pixel = image.pixel((rect.left() + 4.) as u32, (rect.top() + 4.) as u32);
        // The default light palette paints color.text as #111827.
        for (actual, expected) in pixel
            .into_iter()
            .zip([17. / 255., 24. / 255., 39. / 255., 1.])
        {
            assert!((actual - expected).abs() < 0.001, "{pixel:?}");
        }
        for index in 1..8 {
            assert!(keyed.contains_key(&format!("timeline:tangent:{name}:stem:{index}")));
        }
    }
    assert_eq!(e.undo_len(), 0);
}

#[test]
fn extreme_finite_values_keep_captured_curve_coordinates_finite() {
    for magnitude in [f64::MAX / 4., f64::MIN_POSITIVE, f64::from_bits(1)] {
        let mut track = Track::new(TrackId::from_raw(1), "Scale", 1).unwrap();
        for (id, tick, value) in [
            (1, 0, magnitude),
            (2, 10, magnitude * 2.),
            (3, 30, magnitude),
        ] {
            track
                .insert(Keyframe::new(
                    KeyId::from_raw(id),
                    tick,
                    vec![value],
                    Interpolation::Linear,
                ))
                .unwrap();
        }
        let mut timeline = Timeline::default();
        timeline.add_track(track).unwrap();
        let mut e = TimelineEditor::new(timeline, TimelineLimits::default()).unwrap();
        let mut c = TimelinePanelController::default();
        c.apply(
            &mut e,
            A::Window(TimelineWindow {
                span: 30,
                ..Default::default()
            }),
        )
        .unwrap();
        select(&mut c, &mut e, 2, SelectionMode::Replace);
        let view = c.build(&e).unwrap();
        let handle = *view
            .tangent_handles()
            .iter()
            .find(|h| h.side == TimelineTangentSide::Outgoing)
            .unwrap();
        c.begin_tangent_drag(&e, &view, handle.side).unwrap();
        c.update_drag(&e, handle.position).unwrap();
        let preview = c.build(&e).unwrap();
        assert!(preview
            .curve()
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite()));
        assert!(preview
            .tangent_handles()
            .iter()
            .all(|h| h.position.iter().all(|n| n.is_finite())));
        c.commit_drag(&mut e).unwrap();
        assert_eq!(e.undo_len(), 0);
    }
}
