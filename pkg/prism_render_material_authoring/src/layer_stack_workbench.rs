//! Headless author-view workbench over [`AuthoringSession`].
//!
//! This module is the editor/CLI-facing read model for a layer-stack
//! document. It owns the same validated [`AuthoringSession`] used by the
//! authoring frontend and exposes:
//!
//! - an immutable, top-to-bottom [`LayerStackWorkbenchView`] with every
//!   parameter value, descriptor metadata, runtime override name and preview
//!   diagnostics;
//! - transactional edit commands that go through
//!   [`AuthoringSession::apply_layer_stack`] and therefore share its revision,
//!   undo/redo history and atomic failure semantics; and
//! - deterministic export retrieval (full MaterialX document or layer-stack
//!   XML) together with simple saved/clean tracking.
//!
//! # Publish gate
//!
//! [`LayerStackWorkbench::validate_and_record`] runs the automatic reference
//! validation and records the report together with the revision it measured.
//! [`LayerStackWorkbench::preview_for_publish`] is the only publish entry
//! point: it refuses to hand out a preview unless the target admits the stack
//! *and* the recorded validation for the current revision did not fail or go
//! incomplete. The gate is three-state, never a silent pass:
//!
//! - a blocked preview is refused as [`LayerStackPublishRejection::PreviewBlocked`];
//! - a recorded `Failed` validation is refused as
//!   [`LayerStackPublishRejection::ValidationFailed`];
//! - a missing or stale validation, and an `Incomplete` validation, are
//!   refused as `ValidationMissing`, `ValidationStale` and
//!   `ValidationIncomplete`.
//!
//! Every validation-driven refusal appends
//! [`CompileReportDiagnosticCode::ValidationNotAuthorized`] to the compile
//! report carried by the error, so a caller can judge the refusal from the
//! report alone.
//!
//! Nothing in this module touches a UI toolkit or publishes runtime state: it
//! only reads and edits the validated authoring document and asks
//! [`LayerStack::preview`] for target diagnostics against a caller-supplied
//! compile report profile.
//!
//! # Selection
//!
//! The selected layer is editor cursor state, not document data. Selecting a
//! layer validates that the layer exists but never changes the revision,
//! document, export or undo/redo history. A successful edit or undo/redo clears
//! the selection when its layer no longer exists; a failed edit leaves both
//! the document and the selection untouched.

use std::collections::BTreeMap;
use std::time::Duration;

use prism_render_material::optical::MediumScattering;
use prism_render_material::spectral::FilmSpectrum;
use prism_render_shading::layered::LayeredSurfaceProvider;

use crate::compile_report::{
    CompileBudgetDecision, CompileDecision, CompileFallback, CompileObservation, CompileReport,
    CompileReportDiagnostic, CompileReportDiagnosticCode, CompileReportProfile, CompileResource,
};
use crate::layer_stack::{
    LayerIdentity, LayerNodeMap, LayerOverrideNames, LayerParameter, LayerParameterDescriptor,
    LayerParameterValue, LayerSpec, LayerStack, LayerStackError, LayerStackPreview,
    LayerStackSourceDiagnostic, LayerStackStrategy, SurfaceIdentity,
};
use crate::layer_stack_validation::{
    validate_layer_stack, LayerStackValidationError, LayerStackValidationIssue,
    LayerStackValidationOptions, LayerStackValidationReport, LayerStackValidationStatus,
};
use crate::session::{AuthoringEditError, AuthoringSession, LayerStackEdit};
use crate::Document;
use crate::ExteriorMedium;
use crate::MaterialPreset;

/// Version of the headless workbench diagnostic view contract.
///
/// Version 2 adds `exterior`, the declared exterior medium of the stack.
/// Version 3 adds the layered response structure resources to `preview.costs`
/// and `preview.budgets`.
/// Version 4 adds `validation`, the recorded automatic reference-validation
/// summary, to [`LayerStackWorkbenchView`]. The field is `None` until
/// [`LayerStackWorkbench::validate_and_record`] has run, so an unvalidated
/// document is distinguishable from a validated one instead of looking like an
/// empty pass.
pub const LAYER_STACK_WORKBENCH_VIEW_VERSION: u16 = 4;

/// Why on-demand validation of the current workbench stack was rejected.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackWorkbenchValidationError {
    /// The current document could not be read as a valid layer stack.
    Stack(LayerStackError),
    /// The validation options, reference substrate or reference path were
    /// rejected before any measurement ran.
    Validation(LayerStackValidationError),
}

impl std::fmt::Display for LayerStackWorkbenchValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stack(error) => write!(formatter, "layer stack validation failed: {error}"),
            Self::Validation(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for LayerStackWorkbenchValidationError {}

impl From<LayerStackError> for LayerStackWorkbenchValidationError {
    fn from(error: LayerStackError) -> Self {
        Self::Stack(error)
    }
}

impl From<LayerStackValidationError> for LayerStackWorkbenchValidationError {
    fn from(error: LayerStackValidationError) -> Self {
        Self::Validation(error)
    }
}

/// Recorded summary of the most recent automatic reference validation.
///
/// One record exists per validation run and carries the revision it measured,
/// so an editor can tell a fresh report from a stale one without re-running
/// the reference tracer. An edit never clears the record: the report stays
/// visible and is only marked stale.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackWorkbenchValidation {
    /// Authoring revision the recorded report was measured against.
    pub validated_revision: u64,
    /// `true` when the document changed after the measurement, so the report
    /// no longer describes the current revision.
    pub stale: bool,
    /// Overall status recorded by the report.
    pub status: LayerStackValidationStatus,
    /// `true` when this record must block publication.
    ///
    /// A stale record always blocks, even when its status passed, because the
    /// measured revision is not the authored revision. A fresh record blocks
    /// only when its status is [`LayerStackValidationStatus::Failed`] or
    /// [`LayerStackValidationStatus::Incomplete`].
    pub blocking: bool,
    /// Every issue of the recorded report in deterministic order.
    pub issues: Vec<LayerStackValidationIssue>,
    /// First blocking issue of the recorded report rendered as
    /// `[code] message`, when the report has one.
    pub error: Option<String>,
    /// Version of the validation report contract that produced this record.
    pub report_version: u16,
}

impl LayerStackWorkbenchValidation {
    /// Returns `true` when this record forbids publication.
    #[must_use]
    pub const fn blocks_publish(&self) -> bool {
        self.blocking
    }
}

/// Why the publish gate refused to hand out a preview.
///
/// The variants are the three gate states plus the validation states that make
/// the "not verified" arm concrete. `PreviewBlocked` and `ValidationFailed` are
/// hard rejections; the remaining variants are incomplete evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerStackPublishRejection {
    /// Target admission or bound directional source generation blocked the
    /// authored stack. The refusal reuses the blocking compile diagnostics.
    PreviewBlocked,
    /// The recorded validation for the current revision is `Failed`.
    ValidationFailed,
    /// No validation was ever recorded for this workbench.
    ValidationMissing,
    /// The document changed after the recorded validation was measured.
    ValidationStale,
    /// The recorded validation for the current revision is `Incomplete`: a
    /// required check was skipped, the work budget was exhausted, or no
    /// provider was supplied.
    ValidationIncomplete,
}

impl LayerStackPublishRejection {
    /// Stable lowercase name used in text output and tests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreviewBlocked => "preview_blocked",
            Self::ValidationFailed => "validation_failed",
            Self::ValidationMissing => "validation_missing",
            Self::ValidationStale => "validation_stale",
            Self::ValidationIncomplete => "validation_incomplete",
        }
    }

    /// `true` when the refusal is a hard rejection rather than incomplete
    /// evidence. Hard rejections stamp a `Rejected` compile decision;
    /// incomplete evidence stamps `Incomplete`, so the compile report never
    /// claims admission it does not have.
    #[must_use]
    pub const fn is_rejected(self) -> bool {
        matches!(self, Self::PreviewBlocked | Self::ValidationFailed)
    }
}

/// One refused publish attempt together with the report that explains it.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackPublishRefusal {
    /// Gate verdict.
    pub rejection: LayerStackPublishRejection,
    /// Deterministic explanation of the refusal.
    pub reason: String,
    /// Compile report of the refused preview.
    ///
    /// For validation-driven refusals this report ends with the stable
    /// [`CompileReportDiagnosticCode::ValidationNotAuthorized`] diagnostic whose
    /// decision distinguishes a rejection from incomplete evidence. For a
    /// blocked preview it carries the existing blocking diagnostics unchanged.
    pub report: CompileReport,
    /// Validation issues that drove the refusal; empty when the refusal came
    /// from preview admission before validation was consulted.
    pub issues: Vec<LayerStackValidationIssue>,
}

impl LayerStackPublishRefusal {
    /// Compile diagnostics of the refused preview, in deterministic order.
    #[must_use]
    pub fn diagnostics(&self) -> &[CompileReportDiagnostic] {
        &self.report.diagnostics
    }

    /// The publish-gate diagnostic, when the refusal was driven by validation.
    #[must_use]
    pub fn gate_diagnostic(&self) -> Option<&CompileReportDiagnostic> {
        self.report.diagnostics.iter().find(|diagnostic| {
            diagnostic.code == CompileReportDiagnosticCode::ValidationNotAuthorized
        })
    }
}

/// Why [`LayerStackWorkbench::preview_for_publish`] refused a preview.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackPublishError {
    /// The authored document could not be read as a layer stack, so no preview
    /// and no compile report exist for the attempt.
    Stack(LayerStackError),
    /// A preview was built and the gate refused it.
    Refused(LayerStackPublishRefusal),
}

impl LayerStackPublishError {
    /// Refusal details, when a preview was built and then refused.
    #[must_use]
    pub fn refusal(&self) -> Option<&LayerStackPublishRefusal> {
        match self {
            Self::Refused(refusal) => Some(refusal),
            Self::Stack(_) => None,
        }
    }

    /// Gate verdict, when a preview was built and then refused.
    #[must_use]
    pub fn rejection(&self) -> Option<LayerStackPublishRejection> {
        self.refusal().map(|refusal| refusal.rejection)
    }

    /// Compile report of the refused preview, when one exists.
    #[must_use]
    pub fn report(&self) -> Option<&CompileReport> {
        self.refusal().map(|refusal| &refusal.report)
    }
}

impl std::fmt::Display for LayerStackPublishError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stack(error) => write!(formatter, "layer stack publish failed: {error}"),
            Self::Refused(refusal) => write!(
                formatter,
                "layer stack publish refused ({}): {}",
                refusal.rejection.as_str(),
                refusal.reason
            ),
        }
    }
}

impl std::error::Error for LayerStackPublishError {}

impl From<LayerStackError> for LayerStackPublishError {
    fn from(error: LayerStackError) -> Self {
        Self::Stack(error)
    }
}

/// Validation record owned by the workbench: the report plus the revision and
/// staleness marker it was measured with.
#[derive(Clone, Debug)]
struct RecordedValidation {
    revision: u64,
    stale: bool,
    report: LayerStackValidationReport,
}

/// Transactional, headless layer-stack authoring state and read model.
///
/// Construct one from a [`LayerStack`], a parsed [`Document`], MaterialX XML or
/// an existing [`AuthoringSession`]. `saved_revision` starts equal to the
/// session revision, so a freshly opened workbench is clean; call
/// [`Self::mark_clean`] after persisting a new revision.
#[derive(Clone, Debug)]
pub struct LayerStackWorkbench {
    session: AuthoringSession,
    saved_revision: u64,
    selected_layer: Option<String>,
    validation: Option<RecordedValidation>,
}

impl LayerStackWorkbench {
    /// Opens a workbench from a validated [`LayerStack`].
    ///
    /// The stack becomes the only element of a fresh MaterialX document.
    pub fn from_layer_stack(stack: LayerStack) -> Result<Self, LayerStackError> {
        let mut document = Document::default();
        stack.apply_to_document(&mut document)?;
        Self::from_document(document)
    }

    /// Opens a workbench from MaterialX XML.
    ///
    /// Fails when the XML does not parse or validate, or when the document does
    /// not contain exactly one `prism_layer_stack` element.
    pub fn open_materialx(xml: &str) -> Result<Self, LayerStackError> {
        let session = AuthoringSession::open(xml).map_err(LayerStackError::from)?;
        Self::from_session(session)
    }

    /// Opens a workbench from an already parsed MaterialX document.
    pub fn from_document(document: Document) -> Result<Self, LayerStackError> {
        let session = AuthoringSession::from_document(document).map_err(LayerStackError::from)?;
        Self::from_session(session)
    }

    /// Opens a workbench around an existing authoring session.
    ///
    /// The session revision is recorded as the clean revision. The document
    /// must contain exactly one `prism_layer_stack` element.
    pub fn from_session(session: AuthoringSession) -> Result<Self, LayerStackError> {
        session.layer_stack()?;
        let saved_revision = session.revision();
        Ok(Self {
            session,
            saved_revision,
            selected_layer: None,
            validation: None,
        })
    }

    /// Borrows the underlying authoring session.
    #[must_use]
    pub fn session(&self) -> &AuthoringSession {
        &self.session
    }

    /// Consumes the workbench and returns the underlying session.
    #[must_use]
    pub fn into_session(self) -> AuthoringSession {
        self.session
    }

    /// Borrows the current validated MaterialX document.
    #[must_use]
    pub fn document(&self) -> &Document {
        self.session.document()
    }

    /// Exports the full MaterialX document deterministically.
    #[must_use]
    pub fn export(&self) -> String {
        self.session.export()
    }

    /// Returns the deterministic stack-only XML representation.
    pub fn xml(&self) -> Result<String, LayerStackError> {
        self.layer_stack()?.to_xml()
    }

    /// Extracts the current stack from the validated document.
    pub fn layer_stack(&self) -> Result<LayerStack, LayerStackError> {
        self.session.layer_stack()
    }

    /// Current monotonic authoring revision.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.session.revision()
    }

    /// Returns `true` when the current revision differs from the last clean
    /// revision.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.session.revision() != self.saved_revision
    }

    /// Marks the current revision as saved/clean.
    pub fn mark_clean(&mut self) {
        self.saved_revision = self.session.revision();
    }

    /// Exports the full MaterialX document and records the current revision as
    /// saved/clean.
    ///
    /// Export is deterministic and infallible; the returned string is the
    /// exact document that corresponds to the now-clean revision. The document
    /// and history are unchanged.
    #[must_use]
    pub fn save(&mut self) -> String {
        let exported = self.session.export();
        self.mark_clean();
        exported
    }

    /// Exports the stack-only XML and records the current revision as
    /// saved/clean.
    ///
    /// When extraction or serialization fails, the error is returned and the
    /// clean revision is left unchanged, so the workbench stays dirty.
    pub fn save_xml(&mut self) -> Result<String, LayerStackError> {
        let xml = self.xml()?;
        self.mark_clean();
        Ok(xml)
    }

    /// Current selected layer identity, if any.
    #[must_use]
    pub fn selected_layer(&self) -> Option<&str> {
        self.selected_layer.as_deref()
    }

    /// Selects an existing layer by stable identity.
    ///
    /// Selection is editor state: it does not change the document, revision or
    /// undo/redo history.
    pub fn select_layer(&mut self, id: &str) -> Result<(), LayerStackError> {
        let stack = self.session.layer_stack()?;
        stack.layer(id)?;
        self.selected_layer = Some(id.to_owned());
        Ok(())
    }

    /// Clears the current selection.
    pub fn clear_selection(&mut self) {
        self.selected_layer = None;
    }

    /// Applies a raw [`LayerStackEdit`] atomically and returns the new revision.
    ///
    /// Failed edits leave the document, revision, history and selection
    /// unchanged. A successful edit marks a recorded validation stale instead
    /// of clearing it, so the previously measured report stays visible and the
    /// publish gate keeps refusing it.
    pub fn apply_edit(&mut self, edit: LayerStackEdit) -> Result<u64, AuthoringEditError> {
        let revision = self.session.apply_layer_stack(edit)?;
        self.reconcile_selection();
        self.mark_validation_stale();
        Ok(revision)
    }

    /// Applies a sequence of edits as one atomic transaction and returns the
    /// final revision.
    ///
    /// Every edit is first replayed on a private clone of the workbench. The
    /// live workbench is replaced only when all edits succeed, so a failure at
    /// any position leaves the document, revision, undo/redo history and
    /// selection exactly as they were. An empty sequence succeeds without
    /// changing anything.
    pub fn apply_edits(
        &mut self,
        edits: impl IntoIterator<Item = LayerStackEdit>,
    ) -> Result<u64, AuthoringEditError> {
        let mut trial = self.clone();
        let mut revision = trial.revision();
        for edit in edits {
            revision = trial.apply_edit(edit)?;
        }
        *self = trial;
        Ok(revision)
    }

    /// Inserts `layer` at top-to-bottom `index` (`0` is topmost, `len` appends
    /// at the bottom).
    pub fn insert_layer(
        &mut self,
        index: usize,
        layer: LayerSpec,
    ) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::InsertLayer { index, layer })
    }

    /// Inserts `layer` as the new topmost layer.
    pub fn insert_top(&mut self, layer: LayerSpec) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::insert_top(layer))
    }

    /// Appends `layer` as the new bottommost layer.
    pub fn insert_bottom(&mut self, layer: LayerSpec) -> Result<u64, AuthoringEditError> {
        let index = self.session.layer_stack()?.layer_count();
        self.apply_edit(LayerStackEdit::InsertLayer { index, layer })
    }

    /// Removes the layer with stable identity `id`.
    pub fn remove_layer(&mut self, id: &str) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::remove(id))
    }

    /// Moves the layer at `from` so it ends up at top-to-bottom index `to`.
    pub fn move_layer(&mut self, from: usize, to: usize) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::MoveLayer { from, to })
    }

    /// Swaps two top-to-bottom layer positions.
    pub fn swap_layers(&mut self, first: usize, second: usize) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::SwapLayers { first, second })
    }

    /// Sets one validated parameter on `layer_id`.
    pub fn set_parameter(
        &mut self,
        layer_id: &str,
        parameter: LayerParameter,
        value: LayerParameterValue,
    ) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::SetParameter {
            layer: layer_id.to_owned(),
            parameter,
            value,
        })
    }

    /// Replaces the static substrate surface identity.
    pub fn set_substrate(&mut self, substrate: SurfaceIdentity) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::SetSubstrate { substrate })
    }

    /// Declares, replaces or clears the exterior medium of the stack.
    ///
    /// `None` restores the legacy implicit vacuum. The edit participates in
    /// undo/redo and dirty tracking like every other stack edit.
    pub fn set_external_medium(
        &mut self,
        exterior: Option<ExteriorMedium>,
    ) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::SetExteriorMedium { exterior })
    }

    /// Selects the film evaluation mode of the stack.
    ///
    /// The edit is a normal stack edit: it bumps the revision, clears redo,
    /// enters the undo history and marks a recorded validation stale.
    pub fn set_film_spectrum(
        &mut self,
        spectrum: FilmSpectrum,
    ) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::SetFilmSpectrum { spectrum })
    }

    /// Sets or clears the isotropic single-scatter strength of one medium.
    ///
    /// The edit is a normal stack edit: it bumps the revision, clears redo,
    /// enters the undo history and marks a recorded validation stale. Passing
    /// `None` — or a `Some` value whose `sigma_s` is zero, which the layer
    /// normalizes — removes the authored input and restores the bit-identical
    /// absorption-only optical program.
    pub fn set_medium_scattering(
        &mut self,
        layer_id: &str,
        scattering: Option<MediumScattering>,
    ) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::SetMediumScattering {
            layer: layer_id.to_owned(),
            scattering,
        })
    }

    /// Loads a built-in AAA preset, replacing the whole stack.
    ///
    /// The load is one normal stack edit: it bumps the revision, clears redo,
    /// enters the undo history as a single step and marks a recorded validation
    /// stale, exactly like a hand-authored replacement would.
    pub fn load_preset(&mut self, preset: MaterialPreset) -> Result<u64, AuthoringEditError> {
        self.apply_edit(LayerStackEdit::preset(preset))
    }

    /// Undoes the last successful edit and marks a recorded validation stale.
    pub fn undo(&mut self) -> Result<bool, AuthoringEditError> {
        let changed = self.session.undo()?;
        self.reconcile_selection();
        if changed {
            self.mark_validation_stale();
        }
        Ok(changed)
    }

    /// Redoes the last undone edit and marks a recorded validation stale.
    pub fn redo(&mut self) -> Result<bool, AuthoringEditError> {
        let changed = self.session.redo()?;
        self.reconcile_selection();
        if changed {
            self.mark_validation_stale();
        }
        Ok(changed)
    }

    /// Validates the current stack with explicit sampling and work budgets,
    /// delegating to [`validate_layer_stack`].
    ///
    /// This runs the realtime response and independent reference tracer, so it
    /// is intended for an explicit user action, never for a render or view
    /// build pass. The stack, document, revision, history and selection are
    /// never modified. Invalid inputs or a broken reference path are returned
    /// as a [`LayerStackWorkbenchValidationError`]; budget exhaustion inside a
    /// valid call is reported in the returned report as a `Failed` or
    /// `Incomplete` status (depending on whether a required check failed)
    /// plus a `time_budget_exhausted`/`budget_exhausted` issue.
    pub fn validate(
        &self,
        profile: &CompileReportProfile,
        provider: Option<&dyn LayeredSurfaceProvider>,
        options: &LayerStackValidationOptions,
    ) -> Result<LayerStackValidationReport, LayerStackWorkbenchValidationError> {
        let stack = self.session.layer_stack()?;
        Ok(validate_layer_stack(&stack, profile, provider, options)?)
    }

    /// Convenience wrapper around [`Self::validate`] using the deterministic
    /// bounded preset ([`LayerStackValidationOptions::bounded`]).
    pub fn validate_bounded(
        &self,
        profile: &CompileReportProfile,
        provider: Option<&dyn LayeredSurfaceProvider>,
    ) -> Result<LayerStackValidationReport, LayerStackWorkbenchValidationError> {
        self.validate(profile, provider, &LayerStackValidationOptions::bounded())
    }

    /// Convenience wrapper around [`Self::validate`] using the bounded preset
    /// with an explicit wall-clock ceiling ([`LayerStackValidationOptions::bounded_within`]).
    pub fn validate_bounded_within(
        &self,
        profile: &CompileReportProfile,
        provider: Option<&dyn LayeredSurfaceProvider>,
        time_budget: Duration,
    ) -> Result<LayerStackValidationReport, LayerStackWorkbenchValidationError> {
        self.validate(
            profile,
            provider,
            &LayerStackValidationOptions::bounded_within(time_budget),
        )
    }

    /// Runs the automatic reference validation and records its result.
    ///
    /// This is the recording entry point behind the publish gate: it stores the
    /// report together with the revision it measured and returns a borrow of
    /// the stored report. A successful call always stores a fresh record
    /// (`stale = false`); a failed call stores nothing, so a previously
    /// recorded report and its staleness survive an invalid attempt. The
    /// document, revision, history and selection are never modified, and a
    /// missing provider is reported as a report with an `Incomplete` status
    /// carrying the `missing_provider` issue rather than an error.
    pub fn validate_and_record(
        &mut self,
        profile: &CompileReportProfile,
        provider: Option<&dyn LayeredSurfaceProvider>,
        options: &LayerStackValidationOptions,
    ) -> Result<&LayerStackValidationReport, LayerStackWorkbenchValidationError> {
        let report = self.validate(profile, provider, options)?;
        let revision = self.session.revision();
        self.validation = Some(RecordedValidation {
            revision,
            stale: false,
            report,
        });
        Ok(&self
            .validation
            .as_ref()
            .expect("record was just stored")
            .report)
    }

    /// Convenience wrapper around [`Self::validate_and_record`] using
    /// [`LayerStackValidationOptions::bounded`].
    pub fn validate_bounded_and_record(
        &mut self,
        profile: &CompileReportProfile,
        provider: Option<&dyn LayeredSurfaceProvider>,
    ) -> Result<&LayerStackValidationReport, LayerStackWorkbenchValidationError> {
        self.validate_and_record(profile, provider, &LayerStackValidationOptions::bounded())
    }

    /// Returns the recorded validation report, including a stale one.
    #[must_use]
    pub fn recorded_validation(&self) -> Option<&LayerStackValidationReport> {
        self.validation.as_ref().map(|record| &record.report)
    }

    /// Returns the recorded validation summary, including a stale one.
    ///
    /// Unlike [`LayerStackWorkbenchView::validation`] this never hides a stale
    /// record; it only reports `None` before the first validation.
    #[must_use]
    pub fn validation_summary(&self) -> Option<LayerStackWorkbenchValidation> {
        self.validation_view()
    }

    fn validation_view(&self) -> Option<LayerStackWorkbenchValidation> {
        self.validation.as_ref().map(|record| {
            let stale = self.validation_is_stale(record);
            LayerStackWorkbenchValidation {
                stale,
                blocking: stale || record.report.status.blocks_publish(),
                ..LayerStackWorkbenchValidation::from(record)
            }
        })
    }

    fn mark_validation_stale(&mut self) {
        if let Some(record) = self.validation.as_mut() {
            record.stale = true;
        }
    }

    fn validation_is_stale(&self, record: &RecordedValidation) -> bool {
        record.stale || record.revision != self.session.revision()
    }

    /// Runs the publish gate and returns the preview only when publication is
    /// authorized.
    ///
    /// The gate is three-state and never treats missing evidence as a pass:
    ///
    /// 1. The authored stack is compiled with `replacement` exactly like
    ///    [`Self::preview_with_replacement`]. When the target does not admit the
    ///    stack, the attempt is refused as
    ///    [`LayerStackPublishRejection::PreviewBlocked`]; the refusal carries
    ///    the unchanged preview report, whose existing diagnostics already
    ///    explain the block.
    /// 2. Otherwise the recorded validation is consulted. No record is
    ///    [`LayerStackPublishRejection::ValidationMissing`]; a record measured
    ///    against another revision, or marked stale by an edit, undo or redo, is
    ///    [`LayerStackPublishRejection::ValidationStale`].
    /// 3. A fresh record authorizes publication only for
    ///    [`LayerStackValidationStatus::Passed`] and
    ///    [`LayerStackValidationStatus::PassedWithWarnings`].
    ///    `PassedWithWarnings` publishes and the recorded report stays visible
    ///    in the view: a warning is advisory evidence a human can accept, while
    ///    `Failed` ([`LayerStackPublishRejection::ValidationFailed`]) and
    ///    `Incomplete` ([`LayerStackPublishRejection::ValidationIncomplete`])
    ///    never publish.
    ///
    /// Every validation-driven refusal appends the stable
    /// [`CompileReportDiagnosticCode::ValidationNotAuthorized`] diagnostic to
    /// the report and re-derives the report decision, so the refusal is
    /// determinable from the report alone: a `Rejected` decision for a failed
    /// validation and `Incomplete` for missing, stale or incomplete evidence.
    pub fn preview_for_publish(
        &self,
        profile: &CompileReportProfile,
        replacement: Option<CompileFallback>,
    ) -> Result<LayerStackPreview, LayerStackPublishError> {
        let stack = self.session.layer_stack()?;
        let preview = stack.preview_with_replacement(profile, replacement);
        if !preview.target_admitted() {
            let reason = summarize_blocking(&preview.report);
            return Err(LayerStackPublishError::Refused(LayerStackPublishRefusal {
                rejection: LayerStackPublishRejection::PreviewBlocked,
                reason: format!("the target does not admit the authored stack: {reason}"),
                report: preview.report.clone(),
                issues: Vec::new(),
            }));
        }
        let Some(record) = self.validation.as_ref() else {
            return Err(self.refuse_validation(
                &preview,
                LayerStackPublishRejection::ValidationMissing,
                "no automatic reference validation has been recorded for this workbench",
            ));
        };
        let revision = self.session.revision();
        if self.validation_is_stale(record) {
            return Err(self.refuse_validation(
                &preview,
                LayerStackPublishRejection::ValidationStale,
                &format!(
                    "the recorded validation measured revision {} but the document is at \
                     revision {revision}; re-run validation before publishing",
                    record.revision
                ),
            ));
        }
        match record.report.status {
            LayerStackValidationStatus::Passed | LayerStackValidationStatus::PassedWithWarnings => {
                Ok(preview)
            }
            LayerStackValidationStatus::Failed => Err(self.refuse_validation(
                &preview,
                LayerStackPublishRejection::ValidationFailed,
                &format!(
                    "the recorded validation failed: {}",
                    summarize_validation_error(&record.report)
                ),
            )),
            LayerStackValidationStatus::Incomplete => Err(self.refuse_validation(
                &preview,
                LayerStackPublishRejection::ValidationIncomplete,
                &format!(
                    "the recorded validation is incomplete: {}",
                    summarize_validation_error(&record.report)
                ),
            )),
        }
    }

    fn refuse_validation(
        &self,
        preview: &LayerStackPreview,
        rejection: LayerStackPublishRejection,
        reason: &str,
    ) -> LayerStackPublishError {
        let mut report = preview.report.clone();
        report.diagnostics.push(CompileReportDiagnostic {
            code: CompileReportDiagnosticCode::ValidationNotAuthorized,
            decision: if rejection.is_rejected() {
                CompileDecision::Rejected
            } else {
                CompileDecision::Incomplete
            },
            reason: reason.to_owned(),
            nodes: Vec::new(),
        });
        report.decision = derive_decision(&report.diagnostics);
        let issues = self
            .validation
            .as_ref()
            .map(|record| record.report.issues.clone())
            .unwrap_or_default();
        LayerStackPublishError::Refused(LayerStackPublishRefusal {
            rejection,
            reason: reason.to_owned(),
            report,
            issues,
        })
    }

    /// Runs the production bounded-source preview for the current stack.
    pub fn preview(
        &self,
        profile: &CompileReportProfile,
    ) -> Result<LayerStackPreview, LayerStackError> {
        Ok(self.session.layer_stack()?.preview(profile))
    }

    /// Runs the production preview and offers `replacement` when blocked.
    pub fn preview_with_replacement(
        &self,
        profile: &CompileReportProfile,
        replacement: Option<CompileFallback>,
    ) -> Result<LayerStackPreview, LayerStackError> {
        Ok(self
            .session
            .layer_stack()?
            .preview_with_replacement(profile, replacement))
    }

    /// Builds the deterministic author view against `profile`.
    pub fn view(
        &self,
        profile: &CompileReportProfile,
    ) -> Result<LayerStackWorkbenchView, LayerStackError> {
        self.view_with_replacement(profile, None)
    }

    /// Builds the author view and includes `replacement` in the preview
    /// strategy when the authored stack is blocked.
    pub fn view_with_replacement(
        &self,
        profile: &CompileReportProfile,
        replacement: Option<CompileFallback>,
    ) -> Result<LayerStackWorkbenchView, LayerStackError> {
        let stack = self.session.layer_stack()?;
        let preview = stack.preview_with_replacement(profile, replacement);
        let layers = stack
            .layers()
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let nodes = preview
                    .layer_nodes
                    .iter()
                    .find(|nodes| nodes.layer == layer.id());
                Self::layer_view(index, layer, nodes)
            })
            .collect::<Result<Vec<_>, LayerStackError>>()?;
        let preview_view = Self::preview_view(&preview);
        Ok(LayerStackWorkbenchView {
            version: LAYER_STACK_WORKBENCH_VIEW_VERSION,
            name: stack.name().to_owned(),
            graph: stack.graph().to_owned(),
            revision: self.session.revision(),
            dirty: self.is_dirty(),
            selected_layer: self.selected_layer.clone(),
            substrate: stack.substrate(),
            exterior: stack.exterior_medium(),
            film_spectrum: stack.film_spectrum(),
            layer_count: layers.len(),
            layers,
            preview: preview_view,
            validation: self.validation_view(),
        })
    }

    fn layer_view(
        index: usize,
        layer: &LayerSpec,
        nodes: Option<&LayerNodeMap>,
    ) -> Result<LayerStackWorkbenchLayer, LayerStackError> {
        let overrides = nodes.map(LayerNodeMap::dynamic_override_names);
        let parameters = LayerParameter::ALL
            .into_iter()
            .map(|parameter| {
                let value = layer.parameter(parameter)?;
                let override_name = overrides
                    .as_ref()
                    .and_then(|names| override_name(parameter, names));
                Ok(LayerStackWorkbenchParameter {
                    descriptor: parameter.descriptor(),
                    value,
                    override_name,
                })
            })
            .collect::<Result<Vec<_>, LayerStackError>>()?;
        let (interface_eta_a, interface_eta_b) = layer.interface();
        let (medium_absorption, medium_thickness) = layer.medium();
        Ok(LayerStackWorkbenchLayer {
            index,
            identity: layer.identity(),
            id: layer.id().to_owned(),
            surface: layer.surface(),
            interface_eta_a,
            interface_eta_b,
            interface_roughness: layer.interface_roughness(),
            interface_normal_variance: layer.interface_normal_variance(),
            medium_absorption,
            medium_thickness,
            medium_scattering: layer.medium_scattering().map(|scattering| scattering.sigma_s()),
            parameters,
            dynamic_override_names: overrides,
        })
    }

    fn preview_view(preview: &LayerStackPreview) -> LayerStackWorkbenchPreview {
        let blocking: Vec<CompileReportDiagnostic> = preview
            .blocking_diagnostics()
            .into_iter()
            .cloned()
            .collect();
        let incomplete = blocking
            .iter()
            .filter(|diagnostic| diagnostic.decision == CompileDecision::Incomplete)
            .cloned()
            .collect();
        let admitted_diagnostics = preview
            .report
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.decision == CompileDecision::Admitted)
            .cloned()
            .collect();
        let blocking_reason = (!blocking.is_empty()).then(|| summarize_diagnostics(&blocking));
        LayerStackWorkbenchPreview {
            version: LAYER_STACK_WORKBENCH_VIEW_VERSION,
            decision: preview.report.decision,
            strategy: preview.strategy.clone(),
            admitted: preview.target_admitted(),
            blocking,
            incomplete,
            admitted_diagnostics,
            blocking_reason,
            source_blocker: preview.source_diagnostic.clone(),
            costs: preview.report.costs.clone(),
            budgets: preview.report.budgets.clone(),
        }
    }

    fn reconcile_selection(&mut self) {
        let Some(selected) = self.selected_layer.as_deref() else {
            return;
        };
        let still_exists = self
            .session
            .layer_stack()
            .is_ok_and(|stack| stack.layer_index(selected).is_some());
        if !still_exists {
            self.selected_layer = None;
        }
    }
}

fn override_name(parameter: LayerParameter, names: &LayerOverrideNames) -> Option<String> {
    match parameter {
        // Static parameters (identity and interface anisotropy) change the
        // permutation, so they have no runtime override name.
        LayerParameter::SurfaceSchema
        | LayerParameter::SurfaceContentHash
        | LayerParameter::InterfaceAnisotropy
        | LayerParameter::InterfaceRotation
        | LayerParameter::FilmIor
        | LayerParameter::FilmThickness
        | LayerParameter::GlintDensity
        | LayerParameter::GlintScale
        | LayerParameter::SheenWeight
        | LayerParameter::SheenRoughness
        | LayerParameter::MediumAnisotropy => None,
        LayerParameter::InterfaceEtaA => Some(names.eta_a.clone()),
        LayerParameter::InterfaceEtaB => Some(names.eta_b.clone()),
        LayerParameter::InterfaceRoughness => Some(names.roughness.clone()),
        LayerParameter::NormalVariance => Some(names.normal_variance.clone()),
        LayerParameter::MediumAbsorption => Some(names.absorption.clone()),
        LayerParameter::MediumThickness => Some(names.thickness.clone()),
    }
}

fn summarize_diagnostics(diagnostics: &[CompileReportDiagnostic]) -> String {
    diagnostics
        .iter()
        .map(|diagnostic| format!("{:?}: {}", diagnostic.code, diagnostic.reason))
        .collect::<Vec<_>>()
        .join("; ")
}

fn summarize_blocking(report: &CompileReport) -> String {
    let blocking = report
        .diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.decision != CompileDecision::Admitted
                && diagnostic.code != CompileReportDiagnosticCode::MissingOpticalSource
        })
        .cloned()
        .collect::<Vec<_>>();
    summarize_diagnostics(&blocking)
}

fn summarize_validation_error(report: &LayerStackValidationReport) -> String {
    match report.error.as_ref() {
        Some(issue) => format!("[{}] {}", issue.code, issue.message),
        None => report
            .issues
            .iter()
            .map(|issue| format!("[{}] {}", issue.code, issue.message))
            .collect::<Vec<_>>()
            .join("; "),
    }
}

fn derive_decision(diagnostics: &[CompileReportDiagnostic]) -> CompileDecision {
    if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.decision == CompileDecision::Rejected)
    {
        CompileDecision::Rejected
    } else if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.decision == CompileDecision::Incomplete)
    {
        CompileDecision::Incomplete
    } else {
        CompileDecision::Admitted
    }
}

/// Immutable, deterministic author view of one layer stack and its target
/// preview.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackWorkbenchView {
    /// Version of this view contract.
    pub version: u16,
    /// Stable stack identity.
    pub name: String,
    /// Containing graph identity.
    pub graph: String,
    /// Monotonic authoring revision.
    pub revision: u64,
    /// Whether the current revision differs from the last clean revision.
    pub dirty: bool,
    /// Editor selection, if any.
    pub selected_layer: Option<String>,
    /// Static substrate surface below the bottom layer.
    pub substrate: SurfaceIdentity,
    /// Declared exterior medium, or `None` for the legacy implicit vacuum.
    pub exterior: Option<ExteriorMedium>,
    /// Film evaluation mode selected for this stack.
    pub film_spectrum: FilmSpectrum,
    /// Number of layers; equals `layers.len()`.
    pub layer_count: usize,
    /// Layer rows in top-to-bottom order (index `0` is topmost).
    pub layers: Vec<LayerStackWorkbenchLayer>,
    /// Target profile preview diagnostics and costs.
    pub preview: LayerStackWorkbenchPreview,
    /// Recorded automatic reference-validation summary.
    ///
    /// `None` means no validation has ever been recorded for this workbench, so
    /// the document has not been verified. A record whose `stale` flag is set
    /// still describes a past revision and remains visible: an edit never turns
    /// unverified work into a pass.
    pub validation: Option<LayerStackWorkbenchValidation>,
}

impl LayerStackWorkbenchView {
    /// Finds a row by stable layer identity.
    #[must_use]
    pub fn layer(&self, id: &str) -> Option<&LayerStackWorkbenchLayer> {
        self.layers.iter().find(|layer| layer.id == id)
    }
}

/// One ordered layer row in the author view.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackWorkbenchLayer {
    /// Top-to-bottom position; index `0` is topmost.
    ///
    /// Rendering may use this, but anything that must survive a reorder — a
    /// state binding, an edit, an undo check — resolves [`Self::identity`]
    /// instead.
    pub index: usize,
    /// Stable layer identity.
    pub identity: LayerIdentity,
    /// Stable layer identity.
    pub id: String,
    /// Static terminal surface identity (`schema` + `content_hash`).
    pub surface: SurfaceIdentity,
    /// Refractive index on the incident side of the interface.
    pub interface_eta_a: f32,
    /// Refractive index on the transmitted side of the interface.
    pub interface_eta_b: f32,
    /// GGX interface roughness in `[0, 1]`.
    pub interface_roughness: f32,
    /// Geometric interface normal variance in `[0, 1]`.
    pub interface_normal_variance: f32,
    /// Linear-sRGB absorption coefficient per scene unit.
    pub medium_absorption: [f32; 3],
    /// Homogeneous medium thickness in scene units.
    pub medium_thickness: f32,
    /// Isotropic single-scatter strength of the layer medium, when authored.
    ///
    /// `None` is the absorption-only medium; a value of `0.0` is normalized to
    /// `None` by [`LayerSpec::set_medium_scattering`] and is therefore never
    /// observable here.
    pub medium_scattering: Option<f32>,
    /// All eight parameters in declaration order with their descriptors.
    pub parameters: Vec<LayerStackWorkbenchParameter>,
    /// Runtime override names for dynamic parameters, or `None` when lowering
    /// failed before node identities were produced.
    pub dynamic_override_names: Option<LayerOverrideNames>,
}

impl LayerStackWorkbenchLayer {
    /// Finds one parameter record by parameter identity.
    #[must_use]
    pub fn parameter(&self, parameter: LayerParameter) -> Option<&LayerStackWorkbenchParameter> {
        self.parameters
            .iter()
            .find(|record| record.descriptor.parameter == parameter)
    }
}

/// One parameter value together with its static/dynamic metadata and runtime
/// override name.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackWorkbenchParameter {
    /// Type, unit, color space, range, dynamic flag, permutation impact and
    /// invalidation policy.
    pub descriptor: LayerParameterDescriptor,
    /// Validated parameter value.
    pub value: LayerParameterValue,
    /// Runtime override name for dynamic parameters; `None` for static
    /// parameters or when lowering did not produce a layer node map.
    pub override_name: Option<String>,
}

/// Target preview diagnostics and costs for a workbench view.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerStackWorkbenchPreview {
    /// Version of this preview view contract.
    pub version: u16,
    /// Overall compile report decision.
    pub decision: CompileDecision,
    /// Explicit keep/retain/offer-replacement strategy.
    pub strategy: LayerStackStrategy,
    /// `true` only when the target admits the authored stack and its bound
    /// directional sources fit their fixed budgets (`KeepAuthored`).
    pub admitted: bool,
    /// All diagnostics that prevent admission (non-`Admitted`, excluding the
    /// legacy `MissingOpticalSource` inspection placeholder).
    pub blocking: Vec<CompileReportDiagnostic>,
    /// Subset of `blocking` whose decision is `CompileDecision::Incomplete`.
    pub incomplete: Vec<CompileReportDiagnostic>,
    /// Informational diagnostics whose decision is `CompileDecision::Admitted`.
    pub admitted_diagnostics: Vec<CompileReportDiagnostic>,
    /// Deterministic summary of `blocking` diagnostics, when blocked.
    pub blocking_reason: Option<String>,
    /// Versioned blocker from bound directional source generation, when that
    /// stage failed.
    pub source_blocker: Option<LayerStackSourceDiagnostic>,
    /// Exact/estimated/unknown resource observations from the compile report.
    ///
    /// Includes the layered response structure resources
    /// (`CompileResource::LayeredTransportOperations`, `LayeredTransportNodes`,
    /// `LayeredTransportScopes`, `LayeredTerminalEvaluations`,
    /// `LayeredLeafBranches`) whenever the preview lowered a layered program.
    pub costs: BTreeMap<CompileResource, CompileObservation<u64>>,
    /// Per-resource budget decisions from the compile report.
    pub budgets: Vec<CompileBudgetDecision>,
}

impl LayerStackWorkbenchPreview {
    /// Returns `true` when at least one diagnostic blocks admission.
    #[must_use]
    pub fn is_blocked(&self) -> bool {
        !self.blocking.is_empty()
    }
}

impl From<&RecordedValidation> for LayerStackWorkbenchValidation {
    fn from(record: &RecordedValidation) -> Self {
        Self {
            validated_revision: record.revision,
            stale: record.stale,
            status: record.report.status,
            blocking: record.stale || record.report.status.blocks_publish(),
            issues: record.report.issues.clone(),
            error: record
                .report
                .error
                .as_ref()
                .map(|issue| format!("[{}] {}", issue.code, issue.message)),
            report_version: record.report.version,
        }
    }
}
