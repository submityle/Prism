//! Native material layer-stack authoring panel.
//!
//! The panel consumes the real [`LayerStackWorkbench`] so every displayed
//! layer, parameter, dynamic override name and preview diagnostic comes from
//! the authoring model and its compile report.

use super::*;
use prism_render_material_authoring::compile_report::{CompileObservation, CompileReportProfile};
use prism_render_material_authoring::{
    AuthoringSession, Document, LayerParameter, LayerParameterValue, LayerSpec, LayerStack,
    LayerStackError, LayerStackPreview, LayerStackWorkbench, MAX_IDENTITY_BYTES,
};

const PANEL_KEY: &str = "material:panel";
const INSERT_TOP_KEY: &str = "material:insert-top";
const INSERT_BOTTOM_KEY: &str = "material:insert-bottom";
const UNDO_KEY: &str = "material:undo";
const REDO_KEY: &str = "material:redo";
const ROUGHNESS_STEP: f32 = 0.1;

/// Mountable panel over one material layer-stack workbench.
///
/// Edits go through the workbench and therefore keep its revision, history,
/// selection reconciliation and compile-preview semantics. Action failures are
/// reported as panel status text; only unknown event targets are errors.
pub struct MaterialLayerStackPanel {
    workbench: LayerStackWorkbench,
    profile: CompileReportProfile,
    template: LayerSpec,
    status: String,
}

impl MaterialLayerStackPanel {
    /// Build from an existing workbench, the target profile and an insertion
    /// template. The template's layer id is made unique at insertion time.
    #[must_use]
    pub fn new(
        workbench: LayerStackWorkbench,
        profile: CompileReportProfile,
        template: LayerSpec,
    ) -> Self {
        Self {
            workbench,
            profile,
            template,
            status: "ready".into(),
        }
    }

    /// Build from a validated layer stack.
    pub fn from_layer_stack(
        stack: LayerStack,
        profile: CompileReportProfile,
        template: LayerSpec,
    ) -> Result<Self, LayerStackError> {
        Ok(Self::new(
            LayerStackWorkbench::from_layer_stack(stack)?,
            profile,
            template,
        ))
    }

    /// Build from MaterialX XML using the workbench's real parser.
    pub fn open_materialx(
        source: &str,
        profile: CompileReportProfile,
        template: LayerSpec,
    ) -> Result<Self, LayerStackError> {
        Ok(Self::new(
            LayerStackWorkbench::open_materialx(source)?,
            profile,
            template,
        ))
    }

    /// Build from an already parsed MaterialX document.
    pub fn from_document(
        document: Document,
        profile: CompileReportProfile,
        template: LayerSpec,
    ) -> Result<Self, LayerStackError> {
        Ok(Self::new(
            LayerStackWorkbench::from_document(document)?,
            profile,
            template,
        ))
    }

    /// Build from an existing authoring session.
    pub fn from_session(
        session: AuthoringSession,
        profile: CompileReportProfile,
        template: LayerSpec,
    ) -> Result<Self, LayerStackError> {
        Ok(Self::new(
            LayerStackWorkbench::from_session(session)?,
            profile,
            template,
        ))
    }

    /// Read-only access to the real workbench.
    #[must_use]
    pub fn workbench(&self) -> &LayerStackWorkbench {
        &self.workbench
    }

    /// Target policy used for every preview.
    #[must_use]
    pub fn profile(&self) -> &CompileReportProfile {
        &self.profile
    }

    /// Layer template used by top/bottom insertion.
    #[must_use]
    pub fn template(&self) -> &LayerSpec {
        &self.template
    }

    /// Current panel status, including the last action failure.
    #[must_use]
    pub fn status(&self) -> &str {
        &self.status
    }

    /// Current validated stack snapshot.
    pub fn layer_stack(&self) -> Result<LayerStack, LayerStackError> {
        self.workbench.layer_stack()
    }

    /// Current real compile preview.
    pub fn preview(&self) -> Result<LayerStackPreview, LayerStackError> {
        self.workbench.preview(&self.profile)
    }

    /// Acknowledge the current document as saved; this clears the dirty fence.
    pub fn mark_clean(&mut self) {
        self.workbench.mark_clean();
        self.status = "marked clean".into();
    }

    fn fail(&mut self, error: impl fmt::Display) {
        self.status = format!("error: {error}");
    }

    fn select(&mut self, id: &str) -> Result<(), String> {
        self.workbench
            .select_layer(id)
            .map_err(|error| error.to_string())?;
        self.status = format!("selected layer {id}");
        Ok(())
    }

    fn insert(&mut self, top: bool) -> Result<(), String> {
        let (template_id, surface, eta_a, eta_b, absorption, thickness, roughness) = {
            let template = &self.template;
            let (eta_a, eta_b) = template.interface();
            let (absorption, thickness) = template.medium();
            (
                template.id().to_owned(),
                template.surface(),
                eta_a,
                eta_b,
                absorption,
                thickness,
                template.interface_roughness(),
            )
        };
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let id = unique_layer_id(&stack, &template_id);
        let spec = LayerSpec::new(&id, surface, eta_a, eta_b, absorption, thickness)
            .map_err(|error| error.to_string())?;
        let mut draft = stack;
        let index = if top { 0 } else { draft.layer_count() };
        draft
            .insert_layer(index, spec)
            .map_err(|error| error.to_string())?;
        if roughness != 0.0 {
            draft
                .set_parameter(
                    &id,
                    LayerParameter::InterfaceRoughness,
                    LayerParameterValue::Scalar(roughness),
                )
                .map_err(|error| error.to_string())?;
        }
        let configured = draft.layer(&id).map_err(|error| error.to_string())?.clone();
        let revision = self
            .workbench
            .insert_layer(index, configured)
            .map_err(|error| error.to_string())?;
        if let Err(error) = self.workbench.select_layer(&id) {
            self.status = format!(
                "inserted layer {id} at revision {revision}, but selection failed: {error}"
            );
            return Ok(());
        }
        self.status = format!(
            "inserted layer {id} at {} (revision {revision})",
            if top { "top" } else { "bottom" }
        );
        Ok(())
    }

    fn remove(&mut self, id: &str) -> Result<(), String> {
        self.workbench
            .remove_layer(id)
            .map_err(|error| error.to_string())?;
        self.status = format!("removed layer {id}");
        Ok(())
    }

    fn move_layer(&mut self, id: &str, up: bool) -> Result<(), String> {
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let index = stack
            .layer_index(id)
            .ok_or_else(|| format!("unknown layer: {id}"))?;
        let target = if up {
            if index == 0 {
                self.status = format!("error: layer {id} is already at the top");
                return Ok(());
            }
            index - 1
        } else {
            if index + 1 >= stack.layer_count() {
                self.status = format!("error: layer {id} is already at the bottom");
                return Ok(());
            }
            index + 1
        };
        self.workbench
            .move_layer(index, target)
            .map_err(|error| error.to_string())?;
        self.status = format!("moved layer {id} to index {target}");
        Ok(())
    }

    fn adjust_roughness(&mut self, id: &str, delta: f32) -> Result<(), String> {
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let current = stack
            .layer(id)
            .map_err(|error| error.to_string())?
            .interface_roughness();
        let next = ((current + delta).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
        if (next - current).abs() <= f32::EPSILON {
            self.status = format!("error: roughness of layer {id} is already {current:.3}");
            return Ok(());
        }
        self.workbench
            .set_parameter(
                id,
                LayerParameter::InterfaceRoughness,
                LayerParameterValue::Scalar(next),
            )
            .map_err(|error| error.to_string())?;
        self.status = format!("updated roughness of layer {id} to {next:.3}");
        Ok(())
    }

    fn undo(&mut self) -> Result<(), String> {
        match self.workbench.undo().map_err(|error| error.to_string())? {
            true => self.status = "undid last edit".into(),
            false => self.status = "nothing to undo".into(),
        }
        Ok(())
    }

    fn redo(&mut self) -> Result<(), String> {
        match self.workbench.redo().map_err(|error| error.to_string())? {
            true => self.status = "redid last edit".into(),
            false => self.status = "nothing to redo".into(),
        }
        Ok(())
    }
}

impl DesktopPanel for MaterialLayerStackPanel {
    fn build(&mut self) -> Result<DesktopPanelView, String> {
        let view = self
            .workbench
            .view(&self.profile)
            .map_err(|error| error.to_string())?;
        let mut bindings = Vec::new();
        let mut root = Element::box_()
            .key_str(PANEL_KEY)
            .class("desktop-browser")
            .style(
                StyleProp::FlexDirection,
                StyleValue::keyword(Keyword::Column),
            )
            .style(StyleProp::RowGap, StyleValue::px(4.0))
            .style(StyleProp::PaddingTop, StyleValue::px(8.0))
            .style(StyleProp::PaddingBottom, StyleValue::px(8.0))
            .style(StyleProp::PaddingLeft, StyleValue::px(8.0))
            .style(StyleProp::PaddingRight, StyleValue::px(8.0));

        let mut toolbar = Element::box_()
            .class("desktop-toolbar")
            .style(StyleProp::Width, StyleValue::percent(100.0))
            .style(StyleProp::PaddingLeft, StyleValue::px(8.0))
            .style(StyleProp::PaddingRight, StyleValue::px(8.0));
        for (key, label, width) in [
            (INSERT_TOP_KEY, "Insert top", 96.0),
            (INSERT_BOTTOM_KEY, "Insert bottom", 112.0),
            (UNDO_KEY, "Undo", 72.0),
            (REDO_KEY, "Redo", 72.0),
        ] {
            toolbar = toolbar.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        root = root.child(toolbar);

        root = root.child(Element::text(format!("status: {}", self.status)));
        root = root.child(Element::text(format!(
            "stack: {} graph={} layers={} revision={} dirty={} selected={}",
            view.name,
            view.graph,
            view.layer_count,
            view.revision,
            view.dirty,
            view.selected_layer.as_deref().unwrap_or("none"),
        )));
        root = root.child(Element::text(format!(
            "substrate: schema={} hash={}",
            view.substrate.schema().get(),
            view.substrate.content_hash(),
        )));
        root = root.child(Element::text(format!(
            "preview: version={} decision={:?} strategy={:?} admitted={} blocked={}",
            view.preview.version,
            view.preview.decision,
            view.preview.strategy,
            view.preview.admitted,
            view.preview.is_blocked(),
        )));
        if let Some(reason) = &view.preview.blocking_reason {
            root = root.child(Element::text(format!("blocking reason: {reason}")));
        }
        if view.preview.blocking.is_empty() {
            root = root.child(Element::text("blocking: none"));
        } else {
            for diagnostic in &view.preview.blocking {
                root = root.child(Element::text(format!(
                    "blocking: {:?} [{:?}]: {}",
                    diagnostic.code, diagnostic.decision, diagnostic.reason,
                )));
            }
        }
        if view.preview.incomplete.is_empty() {
            root = root.child(Element::text("incomplete: none"));
        } else {
            for diagnostic in &view.preview.incomplete {
                root = root.child(Element::text(format!(
                    "incomplete: {:?} [{:?}]: {}",
                    diagnostic.code, diagnostic.decision, diagnostic.reason,
                )));
            }
        }
        if view.preview.admitted_diagnostics.is_empty() {
            root = root.child(Element::text("admitted diagnostics: none"));
        } else {
            for diagnostic in &view.preview.admitted_diagnostics {
                root = root.child(Element::text(format!(
                    "admitted diagnostic: {:?}: {}",
                    diagnostic.code, diagnostic.reason,
                )));
            }
        }
        match &view.preview.source_blocker {
            Some(blocker) => root = root.child(Element::text(format!(
                "source blocker: version={} stage={:?} code={:?} reason={} limit_bytes={:?} observed_bytes={:?}",
                blocker.version,
                blocker.stage,
                blocker.code,
                blocker.reason,
                blocker.limit_bytes,
                blocker.observed_bytes,
            ))),
            None => root = root.child(Element::text("source blocker: none")),
        }
        if view.layers.is_empty() {
            root = root.child(Element::text("layers: none"));
        }
        for layer in &view.layers {
            let selected = view.selected_layer.as_deref() == Some(layer.id.as_str());
            let row_key = layer_key(&layer.id);
            let mut row = Element::box_()
                .key_str(&row_key)
                .style(
                    StyleProp::FlexDirection,
                    StyleValue::keyword(Keyword::Column),
                )
                .style(StyleProp::MinHeight, StyleValue::px(28.0))
                .style(StyleProp::RowGap, StyleValue::px(2.0))
                .style(StyleProp::PaddingTop, StyleValue::px(4.0))
                .style(StyleProp::PaddingBottom, StyleValue::px(4.0))
                .style(StyleProp::PaddingLeft, StyleValue::px(6.0))
                .style(StyleProp::PaddingRight, StyleValue::px(6.0));
            if selected {
                row = row.class("is-selected");
            }
            bindings.push((row_key, UiTrigger::Activate));
            let marker = if selected { "[selected] " } else { "" };
            row = row.child(Element::text(format!(
                "{marker}layer {}: id={} surface schema={} hash={} interface eta_a={:.3} eta_b={:.3} roughness={:.3} medium absorption=[{:.3},{:.3},{:.3}] thickness={:.3}",
                layer.index,
                layer.id,
                layer.surface.schema().get(),
                layer.surface.content_hash(),
                layer.interface_eta_a,
                layer.interface_eta_b,
                layer.interface_roughness,
                layer.medium_absorption[0],
                layer.medium_absorption[1],
                layer.medium_absorption[2],
                layer.medium_thickness,
            )));
            match &layer.dynamic_override_names {
                Some(names) => {
                    row = row.child(Element::text(format!(
                        "overrides: eta_a={} eta_b={} roughness={} absorption={} thickness={}",
                        names.eta_a,
                        names.eta_b,
                        names.roughness,
                        names.absorption,
                        names.thickness,
                    )))
                }
                None => row = row.child(Element::text("overrides: none")),
            }
            let mut buttons = Element::box_()
                .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
                .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
                .style(StyleProp::ColumnGap, StyleValue::px(6.0));
            if layer.index > 0 {
                let key = action_key(&layer.id, "up");
                buttons = buttons.child(button(&key, "Move up", 76.0));
                bindings.push((key, UiTrigger::Activate));
            }
            if layer.index + 1 < view.layer_count {
                let key = action_key(&layer.id, "down");
                buttons = buttons.child(button(&key, "Move down", 84.0));
                bindings.push((key, UiTrigger::Activate));
            }
            let key = action_key(&layer.id, "roughness-down");
            buttons = buttons.child(button(&key, "Rough -", 76.0));
            bindings.push((key, UiTrigger::Activate));
            let key = action_key(&layer.id, "roughness-up");
            buttons = buttons.child(button(&key, "Rough +", 76.0));
            bindings.push((key, UiTrigger::Activate));
            let key = action_key(&layer.id, "remove");
            buttons = buttons.child(button(&key, "Remove", 76.0));
            bindings.push((key, UiTrigger::Activate));
            row = row.child(buttons);
            let parameters = layer
                .parameters
                .iter()
                .map(|parameter| {
                    let kind = if parameter.descriptor.dynamic {
                        "dynamic"
                    } else {
                        "static"
                    };
                    let override_name = parameter.override_name.as_deref().unwrap_or("none");
                    format!(
                        "parameter {}: {} type={} [{}] override={}",
                        parameter.descriptor.parameter.name(),
                        format_value(parameter.value),
                        parameter.descriptor.materialx_type,
                        kind,
                        override_name,
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            row = row.child(Element::text(format!("parameters: {parameters}")));
            root = root.child(row);
        }
        if view.preview.costs.is_empty() {
            root = root.child(Element::text("costs: none"));
        } else {
            let costs = view
                .preview
                .costs
                .iter()
                .map(|(resource, observation)| {
                    format!("{resource:?}={}", format_observation(observation))
                })
                .collect::<Vec<_>>()
                .join(", ");
            root = root.child(Element::text(format!("costs: {costs}")));
        }
        if view.preview.budgets.is_empty() {
            root = root.child(Element::text("budgets: none"));
        } else {
            let budgets = view
                .preview
                .budgets
                .iter()
                .map(|budget| {
                    format!(
                        "{:?}: limit={} status={:?} observation={}",
                        budget.resource,
                        budget.limit,
                        budget.status,
                        format_observation(&budget.observation),
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            root = root.child(Element::text(format!("budgets: {budgets}")));
        }
        Ok(DesktopPanelView {
            element: root,
            bindings,
        })
    }

    fn event(&mut self, target: &str, event: &UiEvent) -> Result<(), String> {
        enum Action {
            InsertTop,
            InsertBottom,
            Undo,
            Redo,
            Select(String),
            MoveUp(String),
            MoveDown(String),
            RoughnessDown(String),
            RoughnessUp(String),
            Remove(String),
        }
        let action = match target {
            INSERT_TOP_KEY => Action::InsertTop,
            INSERT_BOTTOM_KEY => Action::InsertBottom,
            UNDO_KEY => Action::Undo,
            REDO_KEY => Action::Redo,
            _ => {
                if let Some(rest) = target.strip_prefix("material:layer:") {
                    if rest.is_empty() {
                        return Err(format!("unknown material panel target: {target}"));
                    }
                    match rest.split_once(':') {
                        Some((id, suffix)) if !id.is_empty() => match suffix {
                            "up" => Action::MoveUp(id.to_owned()),
                            "down" => Action::MoveDown(id.to_owned()),
                            "roughness-down" => Action::RoughnessDown(id.to_owned()),
                            "roughness-up" => Action::RoughnessUp(id.to_owned()),
                            "remove" => Action::Remove(id.to_owned()),
                            _ => {
                                return Err(format!("unknown material panel target: {target}"));
                            }
                        },
                        Some(_) => {
                            return Err(format!("unknown material panel target: {target}"));
                        }
                        None => Action::Select(rest.to_owned()),
                    }
                } else if let Some(id) = target.strip_prefix("material:select:") {
                    if id.is_empty() {
                        return Err(format!("unknown material panel target: {target}"));
                    }
                    Action::Select(id.to_owned())
                } else {
                    return Err(format!("unknown material panel target: {target}"));
                }
            }
        };
        if !matches!(event, UiEvent::Activate) {
            self.status = format!("ignored event for {target}: expected Activate");
            return Ok(());
        }
        let result = match action {
            Action::InsertTop => self.insert(true),
            Action::InsertBottom => self.insert(false),
            Action::Undo => self.undo(),
            Action::Redo => self.redo(),
            Action::Select(id) => self.select(&id),
            Action::MoveUp(id) => self.move_layer(&id, true),
            Action::MoveDown(id) => self.move_layer(&id, false),
            Action::RoughnessDown(id) => self.adjust_roughness(&id, -ROUGHNESS_STEP),
            Action::RoughnessUp(id) => self.adjust_roughness(&id, ROUGHNESS_STEP),
            Action::Remove(id) => self.remove(&id),
        };
        if let Err(error) = result {
            self.fail(error);
        }
        Ok(())
    }

    fn fenced(&self) -> bool {
        self.workbench.is_dirty()
    }

    fn draft_revision(&self) -> u64 {
        self.workbench.revision()
    }
}

fn button(key: &str, label: &str, width: f32) -> Element {
    Element::box_()
        .key_str(key)
        .class("desktop-button")
        .style(StyleProp::Width, StyleValue::px(width))
        .child(Element::text(label))
}

fn layer_key(id: &str) -> String {
    format!("material:layer:{id}")
}

fn action_key(id: &str, action: &str) -> String {
    format!("material:layer:{id}:{action}")
}

fn unique_layer_id(stack: &LayerStack, base: &str) -> String {
    if stack.layer_index(base).is_none() {
        return base.to_owned();
    }
    for ordinal in 2..u32::MAX {
        let suffix = format!("-{ordinal}");
        let max_base = MAX_IDENTITY_BYTES.saturating_sub(suffix.len());
        let prefix = if base.len() > max_base {
            &base[..max_base]
        } else {
            base
        };
        let candidate = format!("{prefix}{suffix}");
        if stack.layer_index(&candidate).is_none() {
            return candidate;
        }
    }
    base.to_owned()
}

fn format_value(value: LayerParameterValue) -> String {
    match value {
        LayerParameterValue::Schema(schema) => format!("schema={}", schema.get()),
        LayerParameterValue::ContentHash(hash) => format!("hash={hash}"),
        LayerParameterValue::Scalar(value) => format!("scalar={value:.3}"),
        LayerParameterValue::Color([red, green, blue]) => {
            format!("color=[{red:.3},{green:.3},{blue:.3}]")
        }
    }
}

fn format_observation<T: fmt::Debug>(observation: &CompileObservation<T>) -> String {
    match observation {
        CompileObservation::Known(value) => format!("Known({value:?})"),
        CompileObservation::Estimated(value) => format!("Estimated({value:?})"),
        CompileObservation::Unknown(unknown) => format!("Unknown({unknown:?})"),
    }
}
