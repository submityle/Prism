//! Native material layer-stack authoring panel.
//!
//! The panel consumes the real [`LayerStackWorkbench`] so every displayed
//! layer, parameter, dynamic override name and preview diagnostic comes from
//! the authoring model and its compile report.

use super::*;
use prism_render_material::ClosureSchemaId;
use prism_render_material_authoring::compile_report::{CompileObservation, CompileReportProfile};
use prism_render_material_authoring::{
    AuthoringSession, Document, LayerParameter, LayerParameterValue, LayerSpec, LayerStack,
    LayerStackError, LayerStackPreview, LayerStackValidationOptions, LayerStackValidationReport,
    LayerStackWorkbench, MAX_IDENTITY_BYTES, SurfaceIdentity,
};
use prism_render_shading::layered::LayeredSurfaceProvider;
use std::time::Duration;

const PANEL_KEY: &str = "material:panel";
const INSERT_TOP_KEY: &str = "material:insert-top";
const INSERT_BOTTOM_KEY: &str = "material:insert-bottom";
const UNDO_KEY: &str = "material:undo";
const REDO_KEY: &str = "material:redo";
const SAVE_KEY: &str = "material:save";
const SAVE_XML_KEY: &str = "material:save-xml";
const VALIDATE_KEY: &str = "material:validate";
const SUBSTRATE_SCHEMA_KEY: &str = "material:substrate:schema";
const SUBSTRATE_HASH_KEY: &str = "material:substrate:hash";
const ROUGHNESS_STEP: f32 = 0.1;
const DEFAULT_VALIDATION_TIME_BUDGET: Duration = Duration::from_secs(5);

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
    validation_options: LayerStackValidationOptions,
    provider: Option<Box<dyn LayeredSurfaceProvider>>,
    validation: Option<LayerStackValidationReport>,
    validation_error: Option<String>,
    validated_revision: Option<u64>,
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
            validation_options: LayerStackValidationOptions::bounded_within(
                DEFAULT_VALIDATION_TIME_BUDGET,
            ),
            provider: None,
            validation: None,
            validation_error: None,
            validated_revision: None,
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

    /// Sets the realtime terminal provider used by explicit validation runs.
    /// Without a provider, directional checks are reported as skipped and a
    /// required skip makes the report `incomplete`.
    pub fn set_provider(&mut self, provider: Option<Box<dyn LayeredSurfaceProvider>>) {
        self.provider = provider;
        self.status = "updated validation provider".into();
    }

    /// Builder-style provider assignment for explicit validation runs.
    #[must_use]
    pub fn with_provider(mut self, provider: Box<dyn LayeredSurfaceProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Options used by explicit validation runs, including sampling and
    /// wall-clock budgets.
    #[must_use]
    pub fn validation_options(&self) -> &LayerStackValidationOptions {
        &self.validation_options
    }

    /// Replaces validation options; the next explicit validation run uses
    /// them. Existing reports stay visible and are marked stale after edits.
    pub fn set_validation_options(&mut self, options: LayerStackValidationOptions) {
        self.validation_options = options;
        self.status = "updated validation options".into();
    }

    /// Last successful validation report, retained when it becomes stale.
    #[must_use]
    pub fn validation(&self) -> Option<&LayerStackValidationReport> {
        self.validation.as_ref()
    }

    /// Last validation error message, cleared by the next successful run.
    #[must_use]
    pub fn validation_error(&self) -> Option<&str> {
        self.validation_error.as_deref()
    }

    /// Whether a stored report belongs to an older document revision.
    #[must_use]
    pub fn validation_is_stale(&self) -> bool {
        self.validation.is_some() && self.validated_revision != Some(self.workbench.revision())
    }

    /// Runs validation once for the current revision and stores the report or
    /// error as panel state.
    ///
    /// This is explicit: [`DesktopPanel::build`] only renders stored state and
    /// never calls validation. A successful run records the validated
    /// revision; later edits make the stored report stale until the next run.
    /// Any validation error is returned and stored in `validation_error`.
    pub fn validate(&mut self) -> Result<(), String> {
        let revision = self.workbench.revision();
        match self.workbench.validate(
            &self.profile,
            self.provider.as_deref(),
            &self.validation_options,
        ) {
            Ok(report) => {
                self.status = format!(
                    "validated revision {revision}: {}",
                    report.status.as_str()
                );
                self.validation = Some(report);
                self.validation_error = None;
                self.validated_revision = Some(revision);
                Ok(())
            }
            Err(error) => {
                let message = error.to_string();
                self.status = format!("error: validation failed: {message}");
                self.validation = None;
                self.validation_error = Some(message.clone());
                self.validated_revision = None;
                Err(message)
            }
        }
    }

    /// Deterministic full MaterialX export of the current document.
    #[must_use]
    pub fn export_document(&self) -> String {
        self.workbench.export()
    }

    /// Deterministic stack-only XML export of the current document.
    pub fn export_xml(&self) -> Result<String, LayerStackError> {
        self.workbench.xml()
    }

    /// Exports the full MaterialX document and records the current revision
    /// as saved/clean; this clears the dirty fence.
    pub fn save(&mut self) -> String {
        let exported = self.workbench.save();
        self.status = format!(
            "saved revision {} ({} bytes)",
            self.workbench.revision(),
            exported.len()
        );
        exported
    }

    /// Exports the stack XML and records the current revision as saved; a
    /// failed export leaves the workbench dirty.
    pub fn save_xml(&mut self) -> Result<String, String> {
        match self.workbench.save_xml() {
            Ok(xml) => {
                self.status = format!(
                    "saved XML revision {} ({} bytes)",
                    self.workbench.revision(),
                    xml.len()
                );
                Ok(xml)
            }
            Err(error) => Err(error.to_string()),
        }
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

    fn commit_parameter(
        &mut self,
        id: &str,
        name: &str,
        value: &ActionValue,
    ) -> Result<(), String> {
        let parameter = parameter_by_name(name)
            .ok_or_else(|| format!("unknown layer parameter: {name}"))?;
        let parsed = parse_parameter_value(parameter, value)?;
        self.workbench
            .set_parameter(id, parameter, parsed)
            .map_err(|error| error.to_string())?;
        self.status = format!(
            "updated {} of layer {id} to {}",
            parameter.name(),
            format_value(parsed)
        );
        Ok(())
    }

    fn commit_substrate(&mut self, part: &str, value: &ActionValue) -> Result<(), String> {
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let current = stack.substrate();
        let (schema, hash) = match part {
            "schema" => (parse_unsigned(value)?, current.content_hash()),
            "hash" => (current.schema().get(), parse_unsigned(value)?),
            _ => return Err(format!("unknown substrate field: {part}")),
        };
        let surface = SurfaceIdentity::new(ClosureSchemaId::new(schema), hash)
            .map_err(|error| error.to_string())?;
        self.workbench
            .set_substrate(surface)
            .map_err(|error| error.to_string())?;
        self.status = format!("updated substrate schema={schema} hash={hash}");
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
            (SAVE_KEY, "Save", 72.0),
            (SAVE_XML_KEY, "Save XML", 88.0),
            (VALIDATE_KEY, "Validate", 88.0),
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
        let substrate_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0))
            .child(Element::text(format!(
                "substrate: schema={} hash={}",
                view.substrate.schema().get(),
                view.substrate.content_hash(),
            )))
            .child(edit_field(
                SUBSTRATE_SCHEMA_KEY,
                format!("schema={}", view.substrate.schema().get()),
            ))
            .child(edit_field(
                SUBSTRATE_HASH_KEY,
                format!("hash={}", view.substrate.content_hash()),
            ));
        root = root.child(substrate_row);
        bindings.push((SUBSTRATE_SCHEMA_KEY.to_owned(), UiTrigger::Commit));
        bindings.push((SUBSTRATE_HASH_KEY.to_owned(), UiTrigger::Commit));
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
            bindings.push((row_key.clone(), UiTrigger::Activate));
            let marker = if selected { "[selected] " } else { "" };
            row = row.child(Element::box_().key_str(&row_key).child(Element::text(format!(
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
            ))));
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
            let mut parameter_editor = Element::box_()
                .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
                .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
                .style(StyleProp::ColumnGap, StyleValue::px(6.0));
            for parameter in &layer.parameters {
                let key = format!(
                    "material:layer:{}:param:{}",
                    layer.id,
                    parameter.descriptor.parameter.name()
                );
                let text = format!(
                    "{}={}",
                    short_parameter_name(parameter.descriptor.parameter.name()),
                    format_input_value(parameter.value),
                );
                parameter_editor = parameter_editor.child(edit_field(&key, text));
                bindings.push((key, UiTrigger::Commit));
            }
            row = row.child(buttons.child(parameter_editor));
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
        match &self.validation {
            Some(report) => {
                let revision = self
                    .validated_revision
                    .map_or_else(|| "unknown".to_owned(), |revision| revision.to_string());
                root = root.child(Element::text(format!(
                    "validation: status={} revision={} stale={} checks={} issues={}",
                    report.status.as_str(),
                    revision,
                    self.validation_is_stale(),
                    report.checks.len(),
                    report.issues.len(),
                )));
                for check in &report.checks {
                    root = root.child(Element::text(format!(
                        "validation check {}: status={} required={} summary={}",
                        check.id,
                        check.status.as_str(),
                        check.required,
                        check.summary,
                    )));
                }
                if report.issues.is_empty() {
                    root = root.child(Element::text("validation issues: none"));
                } else {
                    for issue in &report.issues {
                        root = root.child(Element::text(format!(
                            "validation issue {}: {}",
                            issue.code, issue.message,
                        )));
                    }
                }
            }
            None => root = root.child(Element::text("validation: none")),
        }
        if let Some(error) = &self.validation_error {
            root = root.child(Element::text(format!("validation error: {error}")));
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
            Save,
            SaveXml,
            Validate,
            Select(String),
            MoveUp(String),
            MoveDown(String),
            RoughnessDown(String),
            RoughnessUp(String),
            Remove(String),
            Parameter {
                id: String,
                name: String,
            },
            SubstrateSchema,
            SubstrateHash,
        }
        let action = match target {
            INSERT_TOP_KEY => Action::InsertTop,
            INSERT_BOTTOM_KEY => Action::InsertBottom,
            UNDO_KEY => Action::Undo,
            REDO_KEY => Action::Redo,
            SAVE_KEY => Action::Save,
            SAVE_XML_KEY => Action::SaveXml,
            VALIDATE_KEY => Action::Validate,
            SUBSTRATE_SCHEMA_KEY => Action::SubstrateSchema,
            SUBSTRATE_HASH_KEY => Action::SubstrateHash,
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
                                if let Some(name) = suffix.strip_prefix("param:") {
                                    if name.is_empty() || parameter_by_name(name).is_none() {
                                        return Err(format!(
                                            "unknown material panel target: {target}"
                                        ));
                                    }
                                    Action::Parameter {
                                        id: id.to_owned(),
                                        name: name.to_owned(),
                                    }
                                } else {
                                    return Err(format!(
                                        "unknown material panel target: {target}"
                                    ));
                                }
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
        match &action {
            Action::Parameter { id, name } => {
                let UiEvent::Commit { value } = event else {
                    self.status = format!("ignored event for {target}: expected Commit");
                    return Ok(());
                };
                if let Err(error) = self.commit_parameter(id, name, value) {
                    self.fail(error);
                }
                return Ok(());
            }
            Action::SubstrateSchema => {
                let UiEvent::Commit { value } = event else {
                    self.status = format!("ignored event for {target}: expected Commit");
                    return Ok(());
                };
                if let Err(error) = self.commit_substrate("schema", value) {
                    self.fail(error);
                }
                return Ok(());
            }
            Action::SubstrateHash => {
                let UiEvent::Commit { value } = event else {
                    self.status = format!("ignored event for {target}: expected Commit");
                    return Ok(());
                };
                if let Err(error) = self.commit_substrate("hash", value) {
                    self.fail(error);
                }
                return Ok(());
            }
            _ => {}
        }
        if !matches!(event, UiEvent::Activate) {
            self.status = format!("ignored event for {target}: expected Activate");
            return Ok(());
        }
        let result = match action {
            Action::InsertTop => self.insert(true),
            Action::InsertBottom => self.insert(false),
            Action::Undo => self.undo(),
            Action::Redo => self.redo(),
            Action::Save => {
                self.save();
                Ok(())
            }
            Action::SaveXml => self.save_xml().map(|_| ()),
            Action::Validate => {
                let _ = self.validate();
                Ok(())
            }
            Action::Select(id) => self.select(&id),
            Action::MoveUp(id) => self.move_layer(&id, true),
            Action::MoveDown(id) => self.move_layer(&id, false),
            Action::RoughnessDown(id) => self.adjust_roughness(&id, -ROUGHNESS_STEP),
            Action::RoughnessUp(id) => self.adjust_roughness(&id, ROUGHNESS_STEP),
            Action::Remove(id) => self.remove(&id),
            Action::Parameter { .. } | Action::SubstrateSchema | Action::SubstrateHash => Ok(()),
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

fn edit_field(key: &str, label: String) -> Element {
    Element::box_()
        .key_str(key)
        .class("desktop-edit")
        .style(StyleProp::MinHeight, StyleValue::px(24.0))
        .style(StyleProp::PaddingLeft, StyleValue::px(4.0))
        .style(StyleProp::PaddingRight, StyleValue::px(4.0))
        .style(StyleProp::PaddingTop, StyleValue::px(2.0))
        .style(StyleProp::PaddingBottom, StyleValue::px(2.0))
        .child(
            Element::text(label).class("prism-editor-inspector__value"),
        )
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

fn parameter_by_name(name: &str) -> Option<LayerParameter> {
    LayerParameter::ALL
        .into_iter()
        .find(|parameter| parameter.name() == name)
}

fn short_parameter_name(name: &str) -> &str {
    match name {
        "surface_schema" => "schema",
        "surface_content_hash" => "hash",
        "interface_eta_a" => "eta_a",
        "interface_eta_b" => "eta_b",
        "interface_roughness" => "roughness",
        "medium_absorption" => "absorption",
        "medium_thickness" => "thickness",
        other => other,
    }
}

fn parse_f32(value: &ActionValue) -> Result<f32, String> {
    let parsed = if let Some(scalar) = value.as_float() {
        scalar
    } else if let Some(scalar) = value.as_integer() {
        scalar as f64
    } else if let Some(scalar) = value.as_unsigned() {
        scalar as f64
    } else if let Some(text) = value.as_text() {
        return text
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|parsed| parsed.is_finite())
            .ok_or_else(|| format!("invalid number '{text}'"));
    } else {
        return Err("expected a finite number".into());
    };
    if !parsed.is_finite() || parsed > f64::from(f32::MAX) || parsed < f64::from(f32::MIN) {
        return Err(format!("number {parsed} is outside the finite f32 range"));
    }
    Ok(parsed as f32)
}

fn parse_unsigned(value: &ActionValue) -> Result<u64, String> {
    if let Some(unsigned) = value.as_unsigned() {
        return Ok(unsigned);
    }
    if let Some(integer) = value.as_integer() {
        return u64::try_from(integer)
            .map_err(|_| format!("expected a non-negative integer, got {integer}"));
    }
    if let Some(text) = value.as_text() {
        return text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid unsigned integer '{text}'"));
    }
    Err("expected an unsigned integer".into())
}

fn parse_color(value: &ActionValue) -> Result<[f32; 3], String> {
    let text = value
        .as_text()
        .ok_or_else(|| "expected color text 'r,g,b'".to_owned())?;
    let parts = text.split(',').map(str::trim).collect::<Vec<_>>();
    if parts.len() != 3 {
        return Err(format!(
            "expected three comma-separated color channels, got '{text}'"
        ));
    }
    let mut color = [0.0f32; 3];
    for (channel, part) in color.iter_mut().zip(parts) {
        *channel = part
            .parse::<f32>()
            .ok()
            .filter(|channel| channel.is_finite())
            .ok_or_else(|| format!("invalid color channel '{part}'"))?;
    }
    Ok(color)
}

fn parse_parameter_value(
    parameter: LayerParameter,
    value: &ActionValue,
) -> Result<LayerParameterValue, String> {
    Ok(match parameter {
        LayerParameter::SurfaceSchema => {
            LayerParameterValue::Schema(ClosureSchemaId::new(parse_unsigned(value)?))
        }
        LayerParameter::SurfaceContentHash => {
            LayerParameterValue::ContentHash(parse_unsigned(value)?)
        }
        LayerParameter::InterfaceEtaA
        | LayerParameter::InterfaceEtaB
        | LayerParameter::InterfaceRoughness
        | LayerParameter::MediumThickness => {
            LayerParameterValue::Scalar(parse_f32(value)?)
        }
        LayerParameter::MediumAbsorption => LayerParameterValue::Color(parse_color(value)?),
    })
}

fn format_input_value(value: LayerParameterValue) -> String {
    match value {
        LayerParameterValue::Schema(schema) => schema.get().to_string(),
        LayerParameterValue::ContentHash(hash) => hash.to_string(),
        LayerParameterValue::Scalar(value) => format!("{value}"),
        LayerParameterValue::Color([red, green, blue]) => format!("{red},{green},{blue}"),
    }
}

fn format_observation<T: fmt::Debug>(observation: &CompileObservation<T>) -> String {
    match observation {
        CompileObservation::Known(value) => format!("Known({value:?})"),
        CompileObservation::Estimated(value) => format!("Estimated({value:?})"),
        CompileObservation::Unknown(unknown) => format!("Unknown({unknown:?})"),
    }
}
