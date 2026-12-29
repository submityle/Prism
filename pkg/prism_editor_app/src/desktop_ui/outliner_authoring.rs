//! Explicit row authoring, deliberately independent of object Selection aliases.

use super::*;
use alloc::collections::BTreeSet;
use prism_editor_core::SelectionKind;
use prism_editor_panels::{OutlinerError, OutlinerId};

#[derive(Default)]
pub(super) struct OutlinerAuthoring {
    pub(super) active: Option<OutlinerId>,
    pub(super) moving: Option<MoveSubtree>,
    shape: u64,
    pub(super) stale: bool,
}

impl OutlinerAuthoring {
    pub(super) fn clear(&mut self) {
        self.active = None;
        self.moving = None;
    }
}

pub(super) struct MoveSubtree {
    source: OutlinerId,
    model_revision: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RowOperation {
    Duplicate,
    BeginMove,
    ToRoot,
    ConfirmMove,
    CancelMove,
}

impl RowOperation {
    pub(super) fn from_target(target: &str) -> Option<Self> {
        Some(match target {
            "outliner-authoring:duplicate" => Self::Duplicate,
            "outliner-authoring:move" => Self::BeginMove,
            "outliner-authoring:root" => Self::ToRoot,
            "outliner-authoring:confirm" => Self::ConfirmMove,
            "outliner-authoring:cancel" => Self::CancelMove,
            _ => return None,
        })
    }

    fn target(self) -> &'static str {
        match self {
            Self::Duplicate => "outliner-authoring:duplicate",
            Self::BeginMove => "outliner-authoring:move",
            Self::ToRoot => "outliner-authoring:root",
            Self::ConfirmMove => "outliner-authoring:confirm",
            Self::CancelMove => "outliner-authoring:cancel",
        }
    }
}

pub(super) fn is_target(target: &str) -> bool {
    target.starts_with("outliner:")
        || target.starts_with("outliner-disclosure:")
        || RowOperation::from_target(target).is_some()
}

impl EditorDesktopUi {
    pub(super) fn reconcile_outliner_authoring(&mut self) {
        let state = &mut self.outliner_authoring;
        let shape = self.controller.shape_revision();
        if state.shape != shape {
            state.clear();
            state.shape = shape;
            self.invalidated = true;
        }
        if state
            .moving
            .as_ref()
            .is_some_and(|moving| moving.model_revision != self.controller.model_revision())
        {
            // An intervening edit/history operation invalidates the captured
            // source transaction, even when every row ID still exists.
            state.clear();
            self.invalidated = true;
        }
    }

    pub(super) fn select_authoring_row(
        &mut self,
        node: OutlinerId,
        mode: SelectionMode,
    ) -> Result<ControllerOutcome, DesktopUiError> {
        self.reconcile_outliner_authoring();
        let Some(row) = self.controller.outliner().node(node) else {
            return self.reject(ControllerError::from(OutlinerError::MissingNode(node)).into());
        };
        let has_object = row.selection().is_some();
        if self.controller.has_active_edit() || self.panel_pointer_active() {
            return self.reject(ControllerError::EditConflict.into());
        }
        let picking_destination = self.outliner_authoring.moving.is_some();
        if picking_destination {
            self.fence_outliner_authoring()?;
        }
        let mut outcome = if has_object && !picking_destination {
            // Only the exact bound row action enters object selection. Group
            // focus and destination picking never expand or replace Selection.
            match self
                .controller
                .execute(EditorAction::SelectOutliner { node, mode })
            {
                Ok(outcome) => outcome,
                Err(error) => return self.reject(error.into()),
            }
        } else {
            self.row_ui_outcome(false)
        };
        let row_changed = self.outliner_authoring.active != Some(node);
        self.outliner_authoring.active = Some(node);
        let cancelled = self.focus.take().is_some();
        let cleared_error = self.error.take().is_some();
        self.invalidated |= row_changed || cancelled || cleared_error;
        outcome.changed |= row_changed || cancelled || cleared_error;
        self.refresh()?;
        Ok(outcome)
    }

    fn row_ui_outcome(&self, changed: bool) -> ControllerOutcome {
        ControllerOutcome {
            changed,
            model_changed: false,
            revision: self.controller.revision(),
            model_revision: self.controller.model_revision(),
        }
    }

    fn row_authoring_blocked(&self) -> bool {
        self.has_uncommitted_edit() || self.panel_pointer_active()
    }

    fn fence_outliner_authoring(&mut self) -> Result<(), DesktopUiError> {
        if self.row_authoring_blocked() {
            return self.reject(DesktopUiError::Validation(
                "Commit or cancel the draft/IME and finish the gesture or pending panel write before copying or moving a subtree".into(),
            ));
        }
        Ok(())
    }

    fn row_source(&self) -> Option<OutlinerId> {
        self.outliner_authoring
            .moving
            .as_ref()
            .map(|moving| moving.source)
            .or(self.outliner_authoring.active)
            .filter(|id| self.controller.outliner().node(*id).is_some())
    }

    // A cheap topology-only check. The controller remains authoritative for
    // depth, history, budgets and schema admission; no preparation/cloning here.
    fn row_destination_valid(&self, source: OutlinerId, destination: OutlinerId) -> bool {
        let mut current = Some(destination);
        while let Some(id) = current {
            if id == source {
                return false;
            }
            let Some(node) = self.controller.outliner().node(id) else {
                return false;
            };
            current = node.parent();
        }
        true
    }

    // Walk only this subtree, then query each distinct object's own registry.
    // No document-wide iteration, root cloning, reflected field traversal or
    // duplicator callbacks occur. Tree/set/object lookups retain their normal
    // indexing costs; this is not a subtree-only bound for the actual command.
    fn row_duplicate_supported(&self, source: OutlinerId) -> bool {
        let mut objects = BTreeSet::new();
        let mut pending = vec![source];
        while let Some(id) = pending.pop() {
            let Some(row) = self.controller.outliner().node(id) else {
                return false;
            };
            if let Some(item) = row.selection() {
                if !matches!(item.kind(), SelectionKind::Entity(_)) {
                    return false;
                }
                objects.insert(item);
            }
            pending.extend_from_slice(row.children());
        }
        objects.into_iter().all(|item| {
            self.controller
                .object_supports_duplication(item)
                .unwrap_or(false)
        })
    }

    pub(super) fn row_operation_enabled(&self, operation: RowOperation) -> bool {
        if operation == RowOperation::CancelMove {
            return self.outliner_authoring.moving.is_some();
        }
        if self.row_authoring_blocked() {
            return false;
        }
        let Some(source) = self.row_source() else {
            return false;
        };
        match operation {
            RowOperation::Duplicate => {
                self.outliner_authoring.moving.is_none() && self.row_duplicate_supported(source)
            }
            RowOperation::BeginMove => self.outliner_authoring.moving.is_none(),
            RowOperation::ToRoot => true,
            RowOperation::ConfirmMove => {
                self.outliner_authoring.moving.is_some()
                    && self
                        .outliner_authoring
                        .active
                        .is_some_and(|destination| self.row_destination_valid(source, destination))
            }
            RowOperation::CancelMove => true,
        }
    }

    pub(super) fn outliner_authoring_event(
        &mut self,
        operation: RowOperation,
    ) -> Result<bool, DesktopUiError> {
        // Also fence direct/internal dispatch, not only native pointer clicks.
        // Do not turn a stale source into an operation on a freshly focused row.
        let stale = self.outliner_authoring.stale
            || self.rendered_revision != Some(self.controller.revision());
        self.refresh()?;
        if stale {
            return Ok(false);
        }
        if operation == RowOperation::CancelMove {
            return self.cancel_outliner_move();
        }
        self.fence_outliner_authoring()?;
        if !self.row_operation_enabled(operation) {
            return Ok(false);
        }
        let source = self.row_source().expect("enabled operation has a source");
        if operation == RowOperation::BeginMove {
            self.outliner_authoring.moving = Some(MoveSubtree {
                source,
                model_revision: self.controller.model_revision(),
            });
            self.outliner_authoring.active = None;
            self.error = None;
            self.invalidated = true;
            self.refresh()?;
            return Ok(true);
        }
        let result = match operation {
            RowOperation::Duplicate => self.controller.duplicate_rows(&[source]),
            RowOperation::ToRoot => self.controller.reparent_rows(&[source], None),
            RowOperation::ConfirmMove => self
                .controller
                .reparent_rows(&[source], self.outliner_authoring.active),
            RowOperation::BeginMove | RowOperation::CancelMove => unreachable!(),
        };
        let was_moving = self.outliner_authoring.moving.is_some();
        let had_error = self.error.is_some();
        match result {
            Ok(outcome) => {
                // Source row is known explicitly. Duplication selects new
                // objects but supplies no row map: never guess a copied alias.
                self.outliner_authoring.clear();
                self.outliner_authoring.shape = self.controller.shape_revision();
                if operation != RowOperation::Duplicate {
                    self.outliner_authoring.active = Some(source);
                }
                self.error = None;
                self.invalidated = true;
                self.refresh()?;
                Ok(outcome.changed || was_moving || had_error)
            }
            Err(error) => self.reject(error.into()),
        }
    }

    pub(super) fn cancel_outliner_move(&mut self) -> Result<bool, DesktopUiError> {
        let Some(moving) = self.outliner_authoring.moving.take() else {
            return Ok(false);
        };
        self.outliner_authoring.active = self
            .controller
            .outliner()
            .node(moving.source)
            .map(|row| row.id());
        self.invalidated = true;
        self.refresh()?;
        Ok(true)
    }

    fn row_description(&self, id: OutlinerId) -> String {
        self.controller.outliner().node(id).map_or_else(
            || format!("missing [{}]", id.raw()),
            |row| {
                format!(
                    "{} [{}]",
                    row.label().chars().take(16).collect::<String>(),
                    id.raw()
                )
            },
        )
    }

    pub(super) fn outliner_authoring_tools(&self) -> Element {
        // Compact two-line strip shares the existing toolbar height. It does
        // not consume virtualized Outliner rows or introduce another panel.
        let moving = self.outliner_authoring.moving.as_ref();
        let status = if let Some(moving) = moving {
            let destination = self.outliner_authoring.active.map_or_else(
                || "click destination row".into(),
                |id| self.row_description(id),
            );
            format!(
                "Move {} -> {destination}",
                self.row_description(moving.source)
            )
        } else {
            self.outliner_authoring.active.map_or_else(
                || "Subtree actions: click an Outliner row".into(),
                |id| format!("Subtree: {} (row hierarchy only)", self.row_description(id)),
            )
        };
        let operations = if moving.is_some() {
            [
                (RowOperation::ConfirmMove, "Move subtree here"),
                (RowOperation::ToRoot, "To root"),
                (RowOperation::CancelMove, "Cancel"),
            ]
        } else {
            [
                (RowOperation::Duplicate, "Duplicate subtree"),
                (RowOperation::BeginMove, "Move subtree"),
                (RowOperation::ToRoot, "To root"),
            ]
        };
        let mut buttons = Element::box_()
            .style(StyleProp::Height, StyleValue::px(18.0))
            .style(StyleProp::FlexShrink, StyleValue::Number(0.0))
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::ColumnGap, StyleValue::px(4.0));
        for (operation, label) in operations {
            let enabled = self.row_operation_enabled(operation);
            buttons = buttons.child(
                Element::box_()
                    .key_str(operation.target())
                    .class("desktop-button")
                    .style(StyleProp::Width, StyleValue::px(116.0))
                    .style(StyleProp::Height, StyleValue::px(18.0))
                    .style(StyleProp::FontSize, StyleValue::px(11.0))
                    .style(
                        StyleProp::Opacity,
                        StyleValue::Number(if enabled { 1.0 } else { 0.45 }),
                    )
                    .child(Element::text(format!(
                        "{label}{}",
                        if enabled { "" } else { " —" }
                    ))),
            );
        }
        Element::box_()
            .key_str("outliner-authoring:tools")
            .style(StyleProp::Width, StyleValue::px(356.0))
            .style(StyleProp::Height, StyleValue::px(36.0))
            .style(StyleProp::FlexShrink, StyleValue::Number(0.0))
            .style(
                StyleProp::FlexDirection,
                StyleValue::keyword(Keyword::Column),
            )
            .child(
                Element::text(status)
                    .style(StyleProp::Height, StyleValue::px(16.0))
                    .style(StyleProp::FlexShrink, StyleValue::Number(0.0))
                    .style(StyleProp::FontSize, StyleValue::px(11.0)),
            )
            .child(buttons)
    }
}
