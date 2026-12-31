//! Native material layer-stack authoring panel.
//!
//! The panel consumes the real [`LayerStackWorkbench`] so every displayed
//! layer, parameter, dynamic override name and preview diagnostic comes from
//! the authoring model and its compile report.

use super::*;
use prism_render_material::state_graph::{
    MaterialStateGraph, MaterialStateKey, MaterialStateKind, MaterialStateValue,
    MaterialStateValues,
};
use prism_render_material::optical::MediumScattering;
use prism_render_material::spectral::FilmSpectrum;
use prism_render_material::{ClosureSchemaId, OpticalOp};
use prism_render_material_authoring::compile_report::{
    CompileBudgetDecision, CompileBudgetStatus, CompileDecision, CompileObservation, CompileReport,
    CompileReportProfile, CompileResource,
};
use prism_render_material_authoring::{
    sample_and_apply, AuthoringSession, Document, ExteriorMedium, LayerParameter,
    LayerParameterValue, LayerSpec, LayerStack, LayerStackError, LayerStackPreview,
    LayerStackPublishError, LayerStackPublishRejection, LayerStackValidationIssue,
    LayerStackValidationOptions, LayerStackValidationReport, LayerStackValidationStatus,
    LayerStackWorkbench, LayerStackWorkbenchLayer, LayerStackWorkbenchView, MaterialPreset,
    StateBinding, StateBindingPrecedence, StateBindingSet, SurfaceIdentity,
    MAX_IDENTITY_BYTES, PRESET_MANIFEST_VERSION,
};
use prism_render_shading::layered::LayeredSurfaceProvider;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

const PANEL_KEY: &str = "material:panel";
const INSERT_TOP_KEY: &str = "material:insert-top";
const INSERT_BOTTOM_KEY: &str = "material:insert-bottom";
const UNDO_KEY: &str = "material:undo";
const REDO_KEY: &str = "material:redo";
const SAVE_KEY: &str = "material:save";
const SAVE_XML_KEY: &str = "material:save-xml";
const VALIDATE_KEY: &str = "material:validate";
pub(crate) const PUBLISH_KEY: &str = "material:publish";
/// Action key that writes a one-line asset report into the panel status.
pub(crate) const REPORT_KEY: &str = "material:report";
/// Action key that prints the shipped preset catalogue, read from the same
/// manifest external pipelines consume.
pub(crate) const PRESETS_KEY: &str = "material:presets";
/// Action keys selecting the panel's body projection. The views are
/// presentation state only: switching never edits the document.
const VIEW_LAYERS_KEY: &str = "material:view:layers";
const VIEW_GRAPH_KEY: &str = "material:view:graph";
const VIEW_MEDIUM_KEY: &str = "material:view:medium";
/// Width shared by the three view buttons in the existing toolbar row, so the
/// row stays one line and every row below keeps its historic position.
const VIEW_BUTTON_WIDTH: f32 = 104.0;
/// Prefix of the graph-view layer pick, followed by the layer's stable id.
///
/// The graph view is a reorder/inspection surface: picking a row only moves the
/// workbench selection, exactly like clicking a layer row in the layers view.
const GRAPH_SELECT_PREFIX: &str = "material:view:graph:select:";
/// Prefix of the medium-view layer pick, followed by the layer's stable id.
///
/// The medium steps apply to the selected layer, so the medium view needs its
/// own pick row: switching views never changes the selection, but a reader of
/// the medium view must be able to choose a target without leaving it.
const MEDIUM_SELECT_PREFIX: &str = "material:view:medium:select:";
/// Graph-view reorder actions. Both move the selected layer one position
/// through the workbench, so the layer identity and every binding that uses it
/// survive the move.
const GRAPH_UP_KEY: &str = "material:view:graph:up";
const GRAPH_DOWN_KEY: &str = "material:view:graph:down";
/// Graph-view deletion of the selected layer.
///
/// The graph view is where a reader sees order and cost, so it must also be
/// able to drop a layer without going back to the layer list. Deletion is a
/// normal stack edit (revision, dirty, stale validation, undo) and keeps the
/// neighbour selected; it refuses to empty the stack, because a stack without
/// layers has no substrate interface to compile.
const GRAPH_DELETE_KEY: &str = "material:view:graph:delete";
/// Medium-view deletion of the selected layer, same contract as the graph one.
const MEDIUM_DELETE_KEY: &str = "material:view:medium:delete";
/// Medium-view reorder actions. Ordering is a stack property, not a graph one,
/// so the medium view offers the same move as the graph view; both go through
/// the same workbench edit and keep the layer identity.
const MEDIUM_UP_KEY: &str = "material:view:medium:up";
const MEDIUM_DOWN_KEY: &str = "material:view:medium:down";
/// Medium-view step actions. Each one is a normal stack edit of the selected
/// layer's medium, so it bumps the revision, dirties the stack, stales a
/// recorded validation and enters the undo history.
const MEDIUM_SCATTERING_UP_KEY: &str = "material:view:medium:scattering:up";
const MEDIUM_SCATTERING_DOWN_KEY: &str = "material:view:medium:scattering:down";
const MEDIUM_ABSORPTION_UP_KEY: &str = "material:view:medium:absorption-up";
const MEDIUM_ABSORPTION_DOWN_KEY: &str = "material:view:medium:absorption-down";
const MEDIUM_THICKNESS_UP_KEY: &str = "material:view:medium:thickness-up";
const MEDIUM_THICKNESS_DOWN_KEY: &str = "material:view:medium:thickness-down";
/// One medium step. The clamps are the authored medium contracts: scattering is
/// a scattering coefficient, absorption a non-negative coefficient triplet and
/// thickness a non-negative path length.
pub(crate) const MEDIUM_STEP: f32 = 0.05;
pub(crate) const MEDIUM_SCATTERING_MAX: f32 = 4.0;
pub(crate) const MEDIUM_ABSORPTION_MAX: f32 = 64.0;
pub(crate) const MEDIUM_THICKNESS_MAX: f32 = 100.0;
/// Medium values are rounded to this grid so repeated `±0.05` steps land on the
/// same decimal the rows print instead of accumulating float drift.
pub(crate) const MEDIUM_STEP_SCALE: f32 = 1_000.0;
/// Suffix on every editable medium row. It marks which numbers the row accepts
/// `[+/-]` steps for and is pinned by a test, so the affordance cannot silently
/// disappear.
pub(crate) const MEDIUM_EDIT_HINT: &str = "[+/-]";
/// Prefix of the publish action that also selects a directory for the run.
const PUBLISH_DIR_PREFIX: &str = "material:publish:";
/// Prefix of the one-click preset load, followed by the preset's stable tag.
///
/// The row is generated from [`MaterialPreset::ALL`], so a new catalogue entry
/// gains its action key without touching this panel.
const PRESET_PREFIX: &str = "material:preset:";
/// Manifest format version written next to every published XML export.
const PUBLISH_MANIFEST_VERSION: u32 = 1;
/// File names inside one published package directory.
///
/// A publish is a **directory** transaction: `<publish dir>/<stem>/` holds both
/// artefacts, and the directory is swapped in with a single `rename`. Two files
/// in a shared directory can never be made atomic, so the package carries its
/// own consistency instead of asking readers to poll two names.
/// Manifest member that carries the per-resource cost table.
const LAYERED_COSTS_FIELD: &str = "layered_costs";
/// Action key that opens the package in the configured publish directory.
pub(crate) const OPEN_PACKAGE_KEY: &str = "material:package:open";
/// Prefix for [`OPEN_PACKAGE_KEY`] with an explicit directory.
pub(crate) const PACKAGE_OPEN_PREFIX: &str = "material:package:open:";
pub(crate) const PUBLISH_XML_FILE: &str = "stack.xml";
pub(crate) const PUBLISH_MANIFEST_FILE: &str = "publish.json";
/// Panel status for a publish run without any recorded validation.
const PUBLISH_MISSING_STATUS: &str = "publish blocked: validation missing (run validate first)";
/// Panel status for a publish run whose recorded validation is stale.
const PUBLISH_STALE_STATUS: &str = "publish blocked: validation stale (re-validate)";
const SUBSTRATE_SCHEMA_KEY: &str = "material:substrate:schema";
const SUBSTRATE_HASH_KEY: &str = "material:substrate:hash";
const EXTERIOR_DECLARE_KEY: &str = "material:exterior:declare";
const EXTERIOR_CLEAR_KEY: &str = "material:exterior:clear";
const EXTERIOR_IOR_KEY: &str = "material:exterior:ior";
const EXTERIOR_ABSORPTION_KEY: &str = "material:exterior:absorption";
const EXTERIOR_THICKNESS_KEY: &str = "material:exterior:thickness";
const EXTERIOR_IOR_UP_KEY: &str = "material:exterior:ior-up";
const EXTERIOR_IOR_DOWN_KEY: &str = "material:exterior:ior-down";
const EXTERIOR_THICKNESS_UP_KEY: &str = "material:exterior:thickness-up";
const EXTERIOR_THICKNESS_DOWN_KEY: &str = "material:exterior:thickness-down";
/// Toggles the stack's film evaluation mode through the real edit pipeline.
const SPECTRAL_TOGGLE_KEY: &str = "material:spectral:toggle";
/// Explicitly selects the historic three channel film path.
const SPECTRAL_THREE_CHANNEL_KEY: &str = "material:spectral:three-channel";
/// Explicitly selects the baked spectral film path.
const SPECTRAL_SPECTRAL_KEY: &str = "material:spectral:spectral";
const EXTERIOR_IOR_STEP: f32 = 0.01;
const EXTERIOR_ABSORPTION_STEP: f32 = 0.05;
const EXTERIOR_THICKNESS_STEP: f32 = 0.01;
/// Lowest exterior IOR the panel's step controls can reach. The model itself
/// only requires a finite positive IOR; the stepper stays at or above vacuum so
/// a stray click cannot walk a declared medium into a non-physical value.
const EXTERIOR_IOR_MIN: f32 = 1.0;
/// Steps are rounded to this many subdivisions so repeated clicks stay exact.
const EXTERIOR_STEP_SCALE: f32 = 10_000.0;
const ABSORPTION_CHANNELS: [(&str, usize); 3] = [("r", 0), ("g", 1), ("b", 2)];
/// Layered transport resources rendered as per-resource cost rows.
pub(crate) const LAYERED_COST_RESOURCES: [(&str, CompileResource); 5] = [
    ("operations", CompileResource::LayeredTransportOperations),
    ("nodes", CompileResource::LayeredTransportNodes),
    ("scopes", CompileResource::LayeredTransportScopes),
    (
        "terminal-evaluations",
        CompileResource::LayeredTerminalEvaluations,
    ),
    ("leaf-branches", CompileResource::LayeredLeafBranches),
];
const ROUGHNESS_STEP: f32 = 0.1;
const DEFAULT_VALIDATION_TIME_BUDGET: Duration = Duration::from_secs(5);
const STATE_TIME_KEY: &str = "material:state:time";
const STATE_TIME_UP_KEY: &str = "material:state:time-up";
const STATE_TIME_DOWN_KEY: &str = "material:state:time-down";
const STATE_BINDING_ADD_KEY: &str = "material:state:add";
const STATE_BINDING_CLEAR_KEY: &str = "material:state:clear";
/// Milliseconds one timeline step button advances the cursor.
const STATE_TIME_STEP_MS: u64 = 100;
/// Upper bound on the cursor, so stepping never wraps and the summary stays
/// readable; an hour of state time is far beyond any authoring preview.
pub(crate) const STATE_TIME_MAX_MS: u64 = 3_600_000;
/// Demo binding range for wetness onto interface roughness: dry to standing
/// water. Roughness is normalized, so the parameter's own `[0, 1]` descriptor
/// range is exactly this interval.
pub(crate) const STATE_BINDING_ROUGHNESS_RANGE: (f32, f32) = (0.0, 1.0);
/// Timeline position at which the built-in demo graph reaches full wetness.
const STATE_DEMO_WETNESS_MS: u64 = 1_000;

/// Which projection of the authored stack the panel body renders.
///
/// The view is presentation state: switching it never goes through the
/// workbench, so it cannot enter undo history, bump the document revision or
/// dirty the save fence. [`MaterialPanelView::Layers`] is the historic layout
/// and stays the default, which keeps every existing row, action and hit box
/// exactly where it was.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MaterialPanelView {
    /// Full authoring rows: layers, state, costs, validation, exterior, presets.
    #[default]
    Layers,
    /// Read-only optical graph topology summary.
    Graph,
    /// Read-only medium stack summary.
    Medium,
}

impl MaterialPanelView {
    /// Every view in toolbar order.
    pub const ALL: [Self; 3] = [Self::Layers, Self::Graph, Self::Medium];

    /// Stable lower-case label used by the status prefix and the buttons.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Layers => "layers",
            Self::Graph => "graph",
            Self::Medium => "medium",
        }
    }

    /// Action key that selects this view.
    #[must_use]
    pub const fn action_key(self) -> &'static str {
        match self {
            Self::Layers => VIEW_LAYERS_KEY,
            Self::Graph => VIEW_GRAPH_KEY,
            Self::Medium => VIEW_MEDIUM_KEY,
        }
    }
}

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
    /// Body projection; presentation state, never part of the document.
    view: MaterialPanelView,
    validation_options: LayerStackValidationOptions,
    provider: Option<Box<dyn LayeredSurfaceProvider>>,
    validation: Option<LayerStackValidationReport>,
    validation_error: Option<String>,
    validated_revision: Option<u64>,
    publish_dir: Option<PathBuf>,
    state_graph: Option<MaterialStateGraph>,
    state_bindings: StateBindingSet,
    state_time_ms: u64,
}

/// Outcome of one [`MaterialLayerStackPanel::publish`] run.
///
/// `Blocked` is a gate verdict: nothing was written and the panel status names
/// the rejection. `Failed` is an environment or stack failure (no publish
/// directory configured, I/O error, unreadable stack); it also writes nothing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaterialPublishOutcome {
    /// The gate approved the current revision and both files were written.
    Published {
        /// Stack (material) name the files are named after.
        name: String,
        /// Document revision that was published.
        revision: u64,
        /// Directory the files were written into.
        dir: PathBuf,
        /// Size of the written XML export in bytes.
        xml_bytes: usize,
        /// Size of the written publish manifest in bytes.
        manifest_bytes: usize,
    },
    /// The publish gate refused the current revision; nothing was written.
    Blocked {
        /// Gate rejection that produced the refusal.
        rejection: LayerStackPublishRejection,
    },
    /// The run could not produce output; nothing was written.
    Failed {
        /// Environment or stack failure message, also stored as panel status.
        message: String,
    },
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
            view: MaterialPanelView::Layers,
            validation_options: LayerStackValidationOptions::bounded_within(
                DEFAULT_VALIDATION_TIME_BUDGET,
            ),
            provider: None,
            validation: None,
            validation_error: None,
            validated_revision: None,
            publish_dir: None,
            state_graph: Some(default_state_graph()),
            state_bindings: StateBindingSet::new(),
            state_time_ms: 0,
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

    /// Current body view. Switching it is presentation state only: it never
    /// edits the document, bumps the revision or dirties the save fence.
    #[must_use]
    pub const fn view(&self) -> MaterialPanelView {
        self.view
    }

    /// Current state-timeline cursor in milliseconds.
    #[must_use]
    pub fn state_time_ms(&self) -> u64 {
        self.state_time_ms
    }

    /// State bindings currently driving the previewed stack.
    #[must_use]
    pub fn state_bindings(&self) -> &StateBindingSet {
        &self.state_bindings
    }

    /// Replaces the state graph behind the timeline; `None` disables it, after
    /// which time steps report a status line instead of driving anything.
    pub fn set_state_graph(&mut self, graph: Option<MaterialStateGraph>) {
        self.state_graph = graph;
    }

    /// Owning access to the state graph, for callers that want to author keys.
    pub fn state_graph_mut(&mut self) -> Option<&mut MaterialStateGraph> {
        self.state_graph.as_mut()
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
    ///
    /// The report is recorded in the workbench as well, so the publish gate
    /// ([`LayerStackWorkbench::preview_for_publish`]) sees the same evidence the
    /// panel renders instead of answering `validation_missing`.
    pub fn validate(&mut self) -> Result<(), String> {
        let revision = self.workbench.revision();
        let result = match self.workbench.validate_and_record(
            &self.profile,
            self.provider.as_deref(),
            &self.validation_options,
        ) {
            Ok(report) => Ok(report.clone()),
            Err(error) => Err(error),
        };
        match result {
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

    /// Directory the publish action writes into, when one is configured.
    #[must_use]
    pub fn publish_dir(&self) -> Option<&Path> {
        self.publish_dir.as_deref()
    }

    /// Selects (or clears) the directory the publish action writes into.
    ///
    /// This is pure configuration: it neither validates nor publishes, and it
    /// does not touch the document revision, the dirty fence or a stored
    /// validation report. Publishing without a directory fails without writing
    /// anything.
    pub fn set_publish_dir(&mut self, dir: Option<PathBuf>) {
        self.status = match &dir {
            Some(dir) => format!("publish directory: {}", dir.display()),
            None => "publish directory: none".into(),
        };
        self.publish_dir = dir;
    }

    /// Publishes the current revision through the authoring publish gate.
    ///
    /// The panel checks its own recorded validation first so a refusal carries
    /// the documented status text, then asks
    /// [`LayerStackWorkbench::preview_for_publish`] for the authoritative
    /// verdict. Only an admitted preview writes files, and publishing never
    /// changes the revision, the dirty fence or the stored validation.
    ///
    /// A successful run writes exactly two files into the publish directory:
    /// `<material>.xml`, byte-identical to the `material:save-xml` export, and
    /// `<material>.publish.json`. Both are written under temporary names and
    /// renamed into place, so a refused or failed run leaves no new file.
    pub fn publish(&mut self) -> MaterialPublishOutcome {
        let revision = self.workbench.revision();
        let stale = self.validation_is_stale();
        let Some(report) = self.validation.clone() else {
            self.status = PUBLISH_MISSING_STATUS.into();
            return MaterialPublishOutcome::Blocked {
                rejection: LayerStackPublishRejection::ValidationMissing,
            };
        };
        if stale {
            self.status = PUBLISH_STALE_STATUS.into();
            return MaterialPublishOutcome::Blocked {
                rejection: LayerStackPublishRejection::ValidationStale,
            };
        }
        if report.status.blocks_publish() {
            let rejection = if matches!(report.status, LayerStackValidationStatus::Failed) {
                LayerStackPublishRejection::ValidationFailed
            } else {
                LayerStackPublishRejection::ValidationIncomplete
            };
            self.status = refusal_status(rejection, revision, &issue_codes(&report.issues));
            return MaterialPublishOutcome::Blocked { rejection };
        }
        let preview = match self.workbench.preview_for_publish(&self.profile, None) {
            Ok(preview) => preview,
            Err(error) => {
                self.status = publish_error_status(revision, &error);
                return match error.rejection() {
                    Some(rejection) => MaterialPublishOutcome::Blocked { rejection },
                    None => MaterialPublishOutcome::Failed {
                        message: error.to_string(),
                    },
                };
            }
        };
        let name = match self.workbench.layer_stack() {
            Ok(stack) => stack.name().to_owned(),
            Err(error) => {
                let message = error.to_string();
                self.status = format!("publish failed: {message}");
                return MaterialPublishOutcome::Failed { message };
            }
        };
        let Some(dir) = self.publish_dir.clone() else {
            let message = "no publish directory configured (see set_publish_dir)".to_owned();
            self.status = format!("publish failed: {message}");
            return MaterialPublishOutcome::Failed { message };
        };
        let xml = match self.export_xml() {
            Ok(xml) => xml,
            Err(error) => {
                let message = error.to_string();
                self.status = format!("publish failed: {message}");
                return MaterialPublishOutcome::Failed { message };
            }
        };
        let stem = publish_file_stem(&name);
        let manifest = publish_manifest(
            &name,
            revision,
            &report,
            &preview,
            PUBLISH_XML_FILE,
            xml.len(),
            PUBLISH_MANIFEST_FILE,
        );
        match write_publish_package(&dir, &stem, xml.as_bytes(), manifest.as_bytes()) {
            Ok(package) => {
                self.status = format!("published {name} rev {revision} -> {}", package.display());
                MaterialPublishOutcome::Published {
                    name,
                    revision,
                    dir: package,
                    xml_bytes: xml.len(),
                    manifest_bytes: manifest.len(),
                }
            }
            Err(error) => {
                let message = format!("{}: {error}", dir.display());
                self.status = format!("publish failed: {message}");
                MaterialPublishOutcome::Failed { message }
            }
        }
    }

    /// Opens a package written by [`Self::publish`].
    ///
    /// The manifest is treated as data, never as authority: the stack is
    /// re-parsed from `stack.xml`, its byte length must match the manifest, and
    /// the program hash recorded at publish time is compared against the hash
    /// this panel recompiles. A mismatch lands in the status line but the stack
    /// still opens, so an operator can inspect a package that drifted instead
    /// of being locked out of it.
    pub fn open_package(&mut self, dir: &Path) -> Result<MaterialPublishedPackage, String> {
        let package = read_published_package(dir)?;
        let xml_path = dir.join(PUBLISH_XML_FILE);
        let xml = std::fs::read_to_string(&xml_path)
            .map_err(|error| format!("{}: {error}", xml_path.display()))?;
        let stack = LayerStack::from_xml(&xml).map_err(|error| error.to_string())?;
        self.workbench =
            LayerStackWorkbench::from_layer_stack(stack).map_err(|error| error.to_string())?;
        self.validation = None;
        self.validation_error = None;
        self.validated_revision = None;
        self.state_graph = None;
        self.state_bindings = StateBindingSet::new();
        self.state_time_ms = 0;
        self.publish_dir = Some(dir.to_path_buf());
        let recompiled = self
            .preview()
            .ok()
            .and_then(|preview| preview.program.as_ref().map(|program| program.hash().get()));
        let verdict = match (package.program_hash, recompiled) {
            (Some(declared), Some(found)) if declared == found => "hash ok".to_owned(),
            (Some(declared), Some(found)) => {
                format!("hash mismatch: manifest {declared}, recompiled {found}")
            }
            (Some(declared), None) => {
                format!("hash unverified: manifest {declared}, no admitted program")
            }
            (None, _) => "hash not recorded".to_owned(),
        };
        self.status = format!(
            "opened package {} rev {} ({verdict}; recorded costs: {})",
            package.material,
            package.revision,
            if package.recorded_costs.is_empty() {
                "none".to_owned()
            } else {
                package
                    .recorded_costs
                    .iter()
                    .map(|(label, _)| label.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        Ok(package)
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

    /// Inserts a layer immediately above or below `id`.
    ///
    /// The new layer copies its neighbour's surface, interface refractive
    /// indices, medium and roughness, which is what "insert here" means when
    /// the author is splitting an existing stack. Its id comes from
    /// [`unique_layer_id`], so repeated inserts never collide, and the insert
    /// goes through the workbench edit path (revision, dirty fence, undo).
    /// Prints the preset catalogue from the shipped manifest.
    ///
    /// The panel deliberately does not enumerate `MaterialPreset::ALL` itself:
    /// the manifest is the external contract (`preset_manifest`), so the UI and
    /// any asset pipeline read exactly the same text, and a stale manifest fails
    /// the catalogue gate instead of drifting.
    fn list_presets(&mut self) -> Result<(), String> {
        let text = prism_render_material_authoring::preset_manifest()
            .map_err(|error| error.to_string())?;
        let entries = prism_render_material_authoring::check_preset_manifest(&text)
            .map_err(|error| error.to_string())?;
        let listing = entries
            .iter()
            .map(|entry| format!("{} layers={}", entry.tag, entry.layers))
            .collect::<Vec<_>>()
            .join(", ");
        self.status = format!(
            "presets: {listing} (manifest version {PRESET_MANIFEST_VERSION})"
        );
        Ok(())
    }

    /// Duplicates a layer, parameters included, directly above its source.
    ///
    /// Copy is a *copy*, not an insert: every authored parameter is read from the
    /// source layer through [`LayerStack::parameter`] and written to the new one,
    /// so no field can silently fall back to its default. The new layer gets a
    /// fresh identity from the stack allocator and the whole thing is one edit, so
    /// a single undo removes it.
    fn copy_layer(&mut self, id: &str) -> Result<(), String> {
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let index = stack
            .layer_index(id)
            .ok_or_else(|| format!("unknown layer {id}"))?;
        let source = stack.layer(id).map_err(|error| error.to_string())?;
        let surface = source.surface();
        let (eta_a, eta_b) = source.interface();
        let (absorption, thickness) = source.medium();
        let new_id = unique_layer_id(&stack, "layer");
        let spec = LayerSpec::new(&new_id, surface, eta_a, eta_b, absorption, thickness)
            .map_err(|error| error.to_string())?;
        // Read every parameter from the untouched stack before editing a draft:
        // a copy must be the source's authored values, not whatever the draft
        // happens to hold after the insert.
        let mut source_values = Vec::with_capacity(LayerParameter::ALL.len());
        for parameter in LayerParameter::ALL {
            if matches!(
                parameter,
                LayerParameter::SurfaceSchema | LayerParameter::SurfaceContentHash
            ) {
                continue;
            }
            let value = stack
                .parameter(id, parameter)
                .map_err(|error| error.to_string())?;
            source_values.push((parameter, value));
        }
        let mut draft = stack;
        draft
            .insert_layer(index, spec)
            .map_err(|error| error.to_string())?;
        for (parameter, value) in source_values {
            draft
                .set_parameter(&new_id, parameter, value)
                .map_err(|error| error.to_string())?;
        }
        let configured = draft
            .layer(&new_id)
            .map_err(|error| error.to_string())?
            .clone();
        let revision = self
            .workbench
            .insert_layer(index, configured)
            .map_err(|error| error.to_string())?;
        let selection = self.workbench.select_layer(&new_id);
        self.status = match selection {
            Ok(()) => format!("copied layer {id} to {new_id} (revision {revision})"),
            Err(error) => format!(
                "copied layer {id} to {new_id} at revision {revision}, but selection failed: {error}"
            ),
        };
        Ok(())
    }

    fn insert_relative(&mut self, id: &str, below: bool) -> Result<(), String> {
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let index = stack
            .layer_index(id)
            .ok_or_else(|| format!("unknown layer {id}"))?;
        let neighbour = stack.layer(id).map_err(|error| error.to_string())?;
        let surface = neighbour.surface();
        let (eta_a, eta_b) = neighbour.interface();
        let (absorption, thickness) = neighbour.medium();
        let roughness = neighbour.interface_roughness();
        let at = if below { index + 1 } else { index };
        let new_id = unique_layer_id(&stack, "layer");
        let spec = LayerSpec::new(&new_id, surface, eta_a, eta_b, absorption, thickness)
            .map_err(|error| error.to_string())?;
        let mut draft = stack;
        draft
            .insert_layer(at, spec)
            .map_err(|error| error.to_string())?;
        if roughness != 0.0 {
            draft
                .set_parameter(
                    &new_id,
                    LayerParameter::InterfaceRoughness,
                    LayerParameterValue::Scalar(roughness),
                )
                .map_err(|error| error.to_string())?;
        }
        let configured = draft
            .layer(&new_id)
            .map_err(|error| error.to_string())?
            .clone();
        let revision = self
            .workbench
            .insert_layer(at, configured)
            .map_err(|error| error.to_string())?;
        let selection = self.workbench.select_layer(&new_id);
        self.status = match selection {
            Ok(()) => format!(
                "inserted layer {new_id} {} {id} (revision {revision})",
                if below { "below" } else { "above" }
            ),
            Err(error) => format!(
                "inserted layer {new_id} at revision {revision}, but selection failed: {error}"
            ),
        };
        Ok(())
    }

    /// Writes a one-line asset report for the current revision into the status.
    ///
    /// The report is read-only: it re-derives the preview, the recorded
    /// validation verdict and the XML size, and never bumps the revision, the
    /// dirty fence or a stored validation report. It exists so an author can
    /// copy one line into a submission ticket without opening three views.
    fn report(&mut self) -> Result<(), String> {
        let view = self
            .workbench
            .view(&self.profile)
            .map_err(|error| error.to_string())?;
        let xml_bytes = self.export_xml().map_err(|error| error.to_string())?.len();
        let validation = match self.validation.as_ref() {
            Some(report) => format!("{:?}", report.status),
            None => "not run".to_owned(),
        };
        let stale = match self.validated_revision {
            Some(revision) if revision != view.revision => " (stale)",
            _ => "",
        };
        self.status = format!(
            "report: {name} rev={revision} layers={layers} film={film} \
             validation={validation}{stale} decision={decision:?} admitted={admitted} \
             hash={hash:016x} xml={xml_bytes}B",
            name = view.name,
            revision = view.revision,
            layers = view.layer_count,
            film = film_spectrum_label(view.film_spectrum),
            decision = view.preview.decision,
            admitted = view.preview.admitted,
            hash = self
                .preview()
                .ok()
                .and_then(|preview| preview.program.as_ref().map(|program| program.hash().get()))
                .unwrap_or(0),
        );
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

    /// Moves the selected layer one position from the graph view.
    ///
    /// The move is the same workbench edit the layers view performs, so the
    /// layer keeps its identity and an out-of-range request only reports the
    /// boundary in the status line without touching the document.
    fn graph_move(&mut self, up: bool) -> Result<(), String> {
        let Some(id) = self.selected_layer_id() else {
            self.status = "error: select a layer before moving it".to_owned();
            return Ok(());
        };
        self.move_layer(&id, up)
    }

    /// Deletes the selected layer and keeps its neighbour selected.
    ///
    /// The stack keeps at least one layer: a layer stack is compiled top layer
    /// first down to the substrate interface, so an empty stack has nothing to
    /// compile. The refusal is a panel policy, reported in the status line, and
    /// it leaves the document untouched.
    fn graph_delete(&mut self) -> Result<(), String> {
        let Some(id) = self.selected_layer_id() else {
            self.status = "error: select a layer in the graph view before deleting it".to_owned();
            return Ok(());
        };
        let (index, count) = {
            let stack = self
                .workbench
                .layer_stack()
                .map_err(|error| error.to_string())?;
            let index = stack
                .layer_index(&id)
                .ok_or_else(|| format!("unknown layer: {id}"))?;
            (index, stack.layer_count())
        };
        if count <= 1 {
            self.status =
                format!("error: cannot delete layer {id}: a stack keeps at least one layer");
            return Ok(());
        }
        let neighbour = {
            let stack = self
                .workbench
                .layer_stack()
                .map_err(|error| error.to_string())?;
            let next = if index + 1 < count { index + 1 } else { index - 1 };
            stack.layers().get(next).map(|layer| layer.id().to_owned())
        };
        let revision = self
            .workbench
            .remove_layer(&id)
            .map_err(|error| error.to_string())?;
        self.status = format!("deleted layer {id} (revision {revision})");
        if let Some(neighbour) = neighbour {
            if self.workbench.select_layer(&neighbour).is_ok() {
                self.status = format!(
                    "deleted layer {id}, selected {neighbour} (revision {revision})"
                );
            }
        }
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

    fn exterior_medium(&self) -> Result<Option<ExteriorMedium>, String> {
        self.workbench
            .layer_stack()
            .map(|stack| stack.exterior_medium())
            .map_err(|error| error.to_string())
    }

    /// Declared exterior medium, or the values a first edit starts from.
    ///
    /// The implicit-vacuum basis takes its IOR from the topmost layer interface
    /// so declaring the exterior keeps the IOR chain continuous; absorption and
    /// thickness start lossless.
    fn exterior_basis(&self) -> Result<ExteriorMedium, String> {
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        Ok(stack
            .exterior_medium()
            .unwrap_or_else(|| default_exterior(&stack)))
    }

    /// Stores one declared medium through the workbench edit pipeline.
    ///
    /// A failed store leaves the document, revision and history untouched; the
    /// caller only records the message in [`Self::status`].
    fn store_exterior(&mut self, exterior: ExteriorMedium, status: String) -> Result<(), String> {
        self.workbench
            .set_external_medium(Some(exterior))
            .map_err(|error| error.to_string())?;
        self.status = status;
        Ok(())
    }

    /// Selects the stack's film evaluation mode through the workbench.
    ///
    /// This is a real stack edit: it bumps the revision, enters the undo
    /// history and clears redo, exactly like a parameter change.
    fn set_film_spectrum(&mut self, spectrum: FilmSpectrum) -> Result<(), String> {
        let revision = self
            .workbench
            .set_film_spectrum(spectrum)
            .map_err(|error| error.to_string())?;
        self.status = format!(
            "spectral film: {} (revision {revision})",
            film_spectrum_label(spectrum)
        );
        Ok(())
    }

    fn toggle_film_spectrum(&mut self) -> Result<(), String> {
        let current = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?
            .film_spectrum();
        let next = if current.is_spectral() {
            FilmSpectrum::ThreeChannel
        } else {
            FilmSpectrum::Spectral
        };
        self.set_film_spectrum(next)
    }

    /// Loads a built-in AAA preset, replacing the whole authored stack.
    ///
    /// This is the one panel action that rewrites every layer, the substrate,
    /// the exterior medium and the film mode at once. It still runs through the
    /// workbench, so it advances the revision, enters the undo history as a
    /// single step, clears redo and marks a recorded validation stale exactly
    /// like a hand-authored replacement would. A preset that cannot be built
    /// leaves the book unchanged and reports a readable status, never a panic.
    fn load_preset(&mut self, preset: MaterialPreset) -> Result<(), String> {
        let revision = self
            .workbench
            .load_preset(preset)
            .map_err(|error| error.to_string())?;
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        self.status = format!(
            "loaded preset {} ({} layers, film {}, revision {revision})",
            preset.name(),
            stack.layer_count(),
            film_spectrum_label(stack.film_spectrum()),
        );
        Ok(())
    }

    fn declare_exterior(&mut self) -> Result<(), String> {
        if self.exterior_medium()?.is_some() {
            self.status = "exterior medium is already declared".into();
            return Ok(());
        }
        let exterior = self.exterior_basis()?;
        self.store_exterior(
            exterior,
            format!(
                "declared exterior medium ior={:.4} absorption=[{:.4},{:.4},{:.4}] thickness={:.4}",
                exterior.ior(),
                exterior.absorption()[0],
                exterior.absorption()[1],
                exterior.absorption()[2],
                exterior.thickness(),
            ),
        )
    }

    fn clear_exterior(&mut self) -> Result<(), String> {
        if self.exterior_medium()?.is_none() {
            self.status = "exterior medium is already undeclared".into();
            return Ok(());
        }
        self.workbench
            .set_external_medium(None)
            .map_err(|error| error.to_string())?;
        self.status = "cleared exterior medium (implicit vacuum)".into();
        Ok(())
    }

    fn step_exterior_ior(&mut self, delta: f32) -> Result<(), String> {
        let current = self.exterior_basis()?;
        let ior = round_exterior_step(current.ior() + delta).max(EXTERIOR_IOR_MIN);
        if ior == current.ior() {
            self.status = format!("error: exterior ior is already {:.4}", current.ior());
            return Ok(());
        }
        let next = ExteriorMedium::new(ior, current.absorption(), current.thickness())
            .map_err(|error| error.to_string())?;
        self.store_exterior(next, format!("updated exterior ior to {:.4}", next.ior()))
    }

    fn step_exterior_absorption(&mut self, channel: usize, delta: f32) -> Result<(), String> {
        let current = self.exterior_basis()?;
        let mut absorption = current.absorption();
        let Some(slot) = absorption.get_mut(channel) else {
            return Err(format!("unknown exterior absorption channel: {channel}"));
        };
        let updated = round_exterior_step(*slot + delta).max(0.0);
        if updated == *slot {
            self.status = format!(
                "error: exterior absorption channel {channel} is already {:.4}",
                *slot,
            );
            return Ok(());
        }
        *slot = updated;
        let next = ExteriorMedium::new(current.ior(), absorption, current.thickness())
            .map_err(|error| error.to_string())?;
        self.store_exterior(
            next,
            format!(
                "updated exterior absorption to [{:.4},{:.4},{:.4}]",
                absorption[0], absorption[1], absorption[2],
            ),
        )
    }

    fn step_exterior_thickness(&mut self, delta: f32) -> Result<(), String> {
        let current = self.exterior_basis()?;
        let thickness = round_exterior_step(current.thickness() + delta).max(0.0);
        if thickness == current.thickness() {
            self.status = format!(
                "error: exterior thickness is already {:.4}",
                current.thickness(),
            );
            return Ok(());
        }
        let next = ExteriorMedium::new(current.ior(), current.absorption(), thickness)
            .map_err(|error| error.to_string())?;
        self.store_exterior(
            next,
            format!("updated exterior thickness to {:.4}", next.thickness()),
        )
    }

    /// Commits one exterior editor field, validating through the model type so
    /// NaN, infinite, negative IOR, negative absorption and negative thickness
    /// are rejected before any edit reaches the document.
    fn commit_exterior(&mut self, field: &str, value: &ActionValue) -> Result<(), String> {
        let current = self.exterior_basis()?;
        let next = match field {
            "ior" => ExteriorMedium::new(
                parse_f32(value)?,
                current.absorption(),
                current.thickness(),
            ),
            "absorption" => ExteriorMedium::new(
                current.ior(),
                parse_color(value)?,
                current.thickness(),
            ),
            "thickness" => ExteriorMedium::new(
                current.ior(),
                current.absorption(),
                parse_f32(value)?,
            ),
            _ => return Err(format!("unknown exterior field: {field}")),
        }
        .map_err(|error| error.to_string())?;
        self.store_exterior(
            next,
            format!(
                "updated exterior {field}: ior={:.4} absorption=[{:.4},{:.4},{:.4}] thickness={:.4}",
                next.ior(),
                next.absorption()[0],
                next.absorption()[1],
                next.absorption()[2],
                next.thickness(),
            ),
        )
    }

    /// One readable line for the last validation state, including staleness.
    ///
    /// This only reads the panel's own stored report; it never re-runs
    /// validation during rendering.
    fn validation_summary(&self) -> String {
        if let Some(error) = &self.validation_error {
            return format!("validation summary: error - {error}");
        }
        let Some(report) = &self.validation else {
            return "validation summary: not run".into();
        };
        let revision = self
            .validated_revision
            .map_or_else(|| "unknown".to_owned(), |revision| revision.to_string());
        if self.validation_is_stale() {
            return format!(
                "validation summary: stale (last {} at rev {revision}, current rev {})",
                report.status.as_str(),
                self.workbench.revision(),
            );
        }
        if report.status.as_str() == "failed" {
            let codes = if report.issues.is_empty() {
                "none".to_owned()
            } else {
                report
                    .issues
                    .iter()
                    .map(|issue| issue.code)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return format!("validation summary: FAILED (rev {revision}) - codes: {codes}");
        }
        format!(
            "validation summary: {} (rev {revision})",
            report.status.as_str(),
        )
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

    /// State values sampled at the current cursor, or `None` when the timeline
    /// is not configured.
    fn state_sample(&self) -> Option<MaterialStateValues> {
        self.state_graph
            .as_ref()
            .map(|graph| graph.sample_at(self.state_time_ms))
    }

    /// The one-line timeline summary row.
    fn state_summary(&self) -> String {
        let Some(sampled) = self.state_sample() else {
            return format!(
                "state: unconfigured (bindings: {})",
                self.state_bindings.len()
            );
        };
        format!(
            "state: t={}ms wetness={:.3} snow={:.3} (bindings: {})",
            self.state_time_ms,
            sampled.get(MaterialStateKind::Wetness),
            sampled.get(MaterialStateKind::Snow),
            self.state_bindings.len(),
        )
    }

    /// One row per binding, in canonical `(identity, parameter)` order.
    ///
    /// The row names the layer by its stable identity and, when the stack still
    /// holds it, by its current position. A binding whose layer was removed is
    /// spelled out as `(removed)` rather than silently dropped or re-pointed at
    /// whatever layer now sits in the old slot, because a dead binding is
    /// exactly what an author needs to see.
    fn state_binding_lines(&self, layers: &[LayerStackWorkbenchLayer]) -> Vec<String> {
        let mut ordered: Vec<&StateBinding> = self.state_bindings.iter().collect();
        ordered.sort_by_key(|binding| (binding.layer(), binding.parameter()));
        ordered
            .into_iter()
            .map(|binding| {
                let identity = binding.layer();
                let layer = match layers.iter().find(|layer| layer.identity == identity) {
                    Some(current) => format!("{identity} (index {})", current.index),
                    None => format!("{identity} (removed)"),
                };
                // A dynamic target is reachable by a runtime override slot, so
                // the row must say the baked value may lose at draw time.
                let shadow = if binding.is_shadowable() {
                    " (runtime override may win)"
                } else {
                    ""
                };
                format!(
                    "state binding {} -> layer {} {} [{:.3}, {:.3}]{shadow}",
                    state_kind_name(binding.kind()),
                    layer,
                    binding.parameter().name(),
                    binding.range().0,
                    binding.range().1,
                )
            })
            .collect()
    }

    /// Moves the cursor by `delta_ms` and re-drives the bound parameters.
    fn step_state_time(&mut self, delta_ms: i64) -> Result<(), String> {
        let stepped = if delta_ms < 0 {
            self.state_time_ms.saturating_sub(delta_ms.unsigned_abs())
        } else {
            self.state_time_ms
                .saturating_add(delta_ms.unsigned_abs())
                .min(STATE_TIME_MAX_MS)
        };
        self.set_state_time(stepped)
    }

    /// Samples the graph at `time_ms` and writes every bound value into the
    /// stack through the workbench, so the preview follows the state exactly as
    /// it follows a hand edit: the change is a real, undoable, dirtying edit and
    /// the revision moves with it.
    ///
    /// Parameters the state did not change are left untouched, so a step that
    /// samples the same value does not manufacture a revision.
    fn set_state_time(&mut self, time_ms: u64) -> Result<(), String> {
        let time_ms = time_ms.min(STATE_TIME_MAX_MS);
        let authored = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let driven = {
            let Some(graph) = self.state_graph.as_ref() else {
                return Err("no state graph is configured for this panel".to_owned());
            };
            sample_and_apply(&authored, graph, &self.state_bindings, time_ms)
                .map_err(|error| error.to_string())?
        };
        let mut driven_values = Vec::new();
        for binding in self.state_bindings.iter() {
            // `sample_and_apply` already refused a removed identity, so this
            // lookup only ever fails for a stack that changed underneath the
            // set; skipping is safe because no value is written for it.
            let Some(index) = binding.layer_index(&driven) else {
                continue;
            };
            let id = driven.layers()[index].id().to_owned();
            let value = driven
                .parameter(&id, binding.parameter())
                .map_err(|error| error.to_string())?;
            driven_values.push((id, binding.parameter(), value));
        }
        let mut edited = 0_usize;
        for (id, parameter, value) in driven_values {
            if authored
                .parameter(&id, parameter)
                .map_err(|error| error.to_string())?
                == value
            {
                continue;
            }
            self.workbench
                .set_parameter(&id, parameter, value)
                .map_err(|error| error.to_string())?;
            edited += 1;
        }
        self.state_time_ms = time_ms;
        self.status = format!(
            "state t={time_ms}ms: {} binding(s), {edited} parameter(s) driven",
            self.state_bindings.len(),
        );
        Ok(())
    }

    /// Binds the selected layer's interface roughness to wetness over
    /// [`STATE_BINDING_ROUGHNESS_RANGE`].
    ///
    /// Roughness is a runtime-overridden parameter, so the demo binding declares
    /// [`StateBindingPrecedence::RuntimeOverrideWins`]: the sampled value is
    /// baked into the preview and a published override still wins at draw time.
    fn add_state_binding(&mut self) -> Result<(), String> {
        if self.state_graph.is_none() {
            return Err("no state graph is configured for this panel".to_owned());
        }
        let Some(selected) = self.workbench.selected_layer().map(str::to_owned) else {
            return Err("select a layer before binding its roughness".to_owned());
        };
        let stack = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?;
        let identity = stack
            .layer(&selected)
            .map_err(|error| error.to_string())?
            .identity();
        let binding = StateBinding::new_with_precedence(
            MaterialStateKind::Wetness,
            identity,
            LayerParameter::InterfaceRoughness,
            STATE_BINDING_ROUGHNESS_RANGE,
            StateBindingPrecedence::RuntimeOverrideWins,
        )
        .map_err(|error| error.to_string())?;
        self.state_bindings
            .push(binding)
            .map_err(|error| error.to_string())?;
        self.set_state_time(self.state_time_ms)?;
        self.status = format!(
            "bound wetness -> layer {selected} interface_roughness [{:.3}, {:.3}] \
             (runtime override may win)",
            STATE_BINDING_ROUGHNESS_RANGE.0, STATE_BINDING_ROUGHNESS_RANGE.1,
        );
        Ok(())
    }

    /// Drops every state binding.
    ///
    /// The last sampled values stay in the stack: the timeline writes through
    /// the workbench, so clearing stops future driving rather than rewinding
    /// history (undo does that).
    fn clear_state_bindings(&mut self) {
        let removed = self.state_bindings.len();
        if removed == 0 {
            self.status = "no state bindings to clear".to_owned();
            return;
        }
        self.state_bindings = StateBindingSet::new();
        self.status =
            format!("cleared {removed} state binding(s); driven values stay in the stack");
    }

    /// Read-only optical graph summary rows for [`MaterialPanelView::Graph`].
    ///
    /// Everything is read from the same real preview the authoring rows use:
    /// node and terminal/interface/medium counts come from the admitted program
    /// (falling back to its compile report, then to the authored chain), the
    /// decision and the per-resource transport costs from the workbench view.
    /// A program that cannot be obtained is reported as `graph: unavailable`
    /// with its reason instead of being invented.
    fn graph_view_lines(&self, view: &LayerStackWorkbenchView) -> Vec<String> {
        let mut lines = Vec::new();
        // The authored chain is the fallback topology: lowering walks one
        // terminal plus one interface and one medium per layer row.
        let authored = view.layers.len();
        let (topology, identity, failure) = match self.preview() {
            Ok(preview) => {
                let topology = match &preview.program {
                    Some(program) => topology_counts(program.nodes().iter().map(|node| &node.op)),
                    None => {
                        topology_counts(preview.report.nodes.iter().map(|node| &node.operation))
                    }
                };
                let identity = match &preview.program {
                    Some(program) => Some((program.hash().get(), program.root().get() as usize)),
                    None => preview
                        .report
                        .topology_hash
                        .zip(preview.report.root)
                        .map(|(hash, root)| (hash.get(), root)),
                };
                (topology, identity, None)
            }
            Err(error) => (
                (1 + 3 * authored, 1, authored, authored, authored),
                None,
                Some(error.to_string()),
            ),
        };
        let (nodes, terminals, interfaces, media, layer_nodes) = topology;
        match (identity, failure) {
            (Some((hash, root)), _) => lines.push(format!(
                "graph: program hash={hash:016x} root={root} nodes={nodes}"
            )),
            (None, Some(error)) => lines.push(format!("graph: unavailable ({error})")),
            (None, None) => lines.push(
                "graph: unavailable (no admitted optical program for this profile)".to_owned(),
            ),
        }
        lines.push(format!(
            "graph: terminals={terminals} interfaces={interfaces} media={media} layers={} \
             layer-nodes={layer_nodes}",
            view.layer_count,
        ));
        // Bound-source presence needs a preview; the absent case reads as
        // not-bound rather than as an error, which is what a blocked preview
        // actually means.
        let (response, coverage, composed) = match self.preview() {
            Ok(preview) => (
                preview.response_source.is_some(),
                preview.coverage_source.is_some(),
                preview.transport_cost.is_some(),
            ),
            Err(_) => (false, false, false),
        };
        let layered = if composed { "composed" } else { "absent" };
        lines.push(format!(
            "graph: decision={:?} blocked={} layered response={layered} strategy={:?}",
            view.preview.decision,
            view.preview.is_blocked(),
            view.preview.strategy,
        ));
        lines.push(format!(
            "graph: bound response={} bound coverage={}",
            response, coverage,
        ));
        lines.extend(layered_cost_lines(
            &view.preview.costs,
            &view.preview.budgets,
            view.preview
                .source_blocker
                .as_ref()
                .map(|blocker| format!("source blocker {:?}: {}", blocker.code, blocker.reason)),
            view.preview.blocking_reason.clone(),
            view.preview.is_blocked(),
        ));
        lines
    }

    /// Read-only medium summary rows for [`MaterialPanelView::Medium`].
    ///
    /// The exterior and per-layer absorption/thickness are the authored values
    /// the layer rows already show. The absolute medium stack is reported
    /// separately: a chain the bridge rejects surfaces as
    /// `medium: unavailable (<error>)` with the bridge's own reason rather than
    /// as a silently repaired number.
    fn medium_view_lines(&self, view: &LayerStackWorkbenchView) -> Vec<String> {
        let mut lines = Vec::new();
        let (ior, absorption, thickness) = match view.exterior {
            Some(exterior) => (
                exterior.ior(),
                exterior.absorption(),
                exterior.thickness(),
            ),
            None => {
                let ior = view
                    .layers
                    .first()
                    .map(|layer| layer.interface_eta_a)
                    .filter(|ior| ior.is_finite() && *ior > 0.0)
                    .map_or(EXTERIOR_IOR_MIN, |ior| ior.max(EXTERIOR_IOR_MIN));
                (ior, [0.0; 3], 0.0)
            }
        };
        lines.push(match view.exterior {
            Some(_) => format!(
                "medium exterior: declared ior={ior:.4} absorption=[{:.4},{:.4},{:.4}] \
                 thickness={thickness:.4}",
                absorption[0], absorption[1], absorption[2],
            ),
            None => format!(
                "medium exterior: undeclared (implicit vacuum; bridge uses ior={ior:.4} \
                 absorption=[{:.4},{:.4},{:.4}] thickness={thickness:.4})",
                absorption[0], absorption[1], absorption[2],
            ),
        });
        for layer in &view.layers {
            lines.push(format!(
                "medium layer {} {}: ior={:.3} absorption=[{:.3},{:.3},{:.3}] thickness={:.3}",
                layer.index,
                layer.id,
                layer.interface_eta_b,
                layer.medium_absorption[0],
                layer.medium_absorption[1],
                layer.medium_absorption[2],
                layer.medium_thickness,
            ));
            // The step affordance is part of the row, not a separate legend:
            // the scattering value and the `[+/-]` hint are appended after the
            // historic prefix so every previously pinned row stays a prefix of
            // what the panel prints.
            let row = lines.last_mut().expect("row was just pushed");
            row.push_str(&format!(
                " scattering={:.3} {MEDIUM_EDIT_HINT}",
                layer.medium_scattering.unwrap_or(0.0),
            ));
        }
        let bridge = self
            .layer_stack()
            .map_err(|error| error.to_string())
            .and_then(|stack| stack.to_medium_stack().map_err(|error| error.to_string()));
        match bridge {
            Ok(stack) => {
                let scattering = if stack
                    .layers()
                    .iter()
                    .all(|layer| layer.is_non_scattering())
                {
                    "none"
                } else {
                    "present"
                };
                lines.push(format!(
                    "medium stack: name={} layers={} interfaces={} thickness={:.4} \
                     scattering={scattering}",
                    stack.stack_name(),
                    stack.len(),
                    stack.interface_count(),
                    stack.total_thickness(),
                ));
            }
            Err(error) => lines.push(format!("medium: unavailable ({error})")),
        }
        lines
    }

    /// Graph-view body: the program summary followed by the editing rows.
    ///
    /// The graph view exposes exactly two mutations — pick a layer, and move
    /// the picked layer one position — and both go through the workbench.
    /// Reordering keeps [`LayerIdentity`](prism_render_material_authoring::LayerIdentity)
    /// with its layer, so a state binding recorded against a layer keeps
    /// targeting that layer after the move instead of the old index.
    fn graph_view_body(
        &self,
        view: &LayerStackWorkbenchView,
        bindings: &mut Vec<(String, UiTrigger)>,
    ) -> Element {
        let mut body = Element::box_()
            .style(
                StyleProp::FlexDirection,
                StyleValue::keyword(Keyword::Column),
            )
            .style(StyleProp::RowGap, StyleValue::px(4.0));
        for row in self.graph_view_lines(view) {
            body = body.child(Element::text(row));
        }
        let selected = view.selected_layer.as_deref();
        body = body.child(Self::layer_pick_row(view, GRAPH_SELECT_PREFIX, bindings));
        let mut move_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0));
        for (key, label, width) in [
            (GRAPH_UP_KEY, "Move up", 76.0),
            (GRAPH_DOWN_KEY, "Move down", 84.0),
            (GRAPH_DELETE_KEY, "Delete", 68.0),
        ] {
            move_row = move_row.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        body = body.child(move_row);
        body = body.child(Element::text(format!(
            "graph edit: selected={}; a move keeps the layer identity and any binding on it",
            selected.unwrap_or("none"),
        )));
        body
    }

    /// One pick row: a button per layer, bound to `prism:…:select:<id>`.
    fn layer_pick_row(
        view: &LayerStackWorkbenchView,
        prefix: &str,
        bindings: &mut Vec<(String, UiTrigger)>,
    ) -> Element {
        let selected = view.selected_layer.as_deref();
        let mut row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0));
        for layer in &view.layers {
            let key = format!("{prefix}{}", layer.id);
            let marker = if selected == Some(layer.id.as_str()) {
                "[*]"
            } else {
                "[ ]"
            };
            row = row.child(button(&key, &format!("{marker} {}", layer.id), 120.0));
            bindings.push((key, UiTrigger::Activate));
        }
        row
    }

    /// Medium-view body: the bridged medium summary plus the step rows.
    ///
    /// Every step edits the selected layer's medium through the workbench, so
    /// it bumps the revision, marks the stack dirty, stales a recorded
    /// validation and is undoable. Scattering steps down to zero remove the
    /// authored scattering entirely, which restores the absorption-only
    /// program hash.
    fn medium_view_body(
        &self,
        view: &LayerStackWorkbenchView,
        bindings: &mut Vec<(String, UiTrigger)>,
    ) -> Element {
        let mut body = Element::box_()
            .style(
                StyleProp::FlexDirection,
                StyleValue::keyword(Keyword::Column),
            )
            .style(StyleProp::RowGap, StyleValue::px(4.0));
        for row in self.medium_view_lines(view) {
            body = body.child(Element::text(row));
        }
        let selected = view.selected_layer.as_deref().unwrap_or("none");
        body = body.child(Element::text(format!(
            "medium edit: selected={selected} (steps apply to the selected layer; \
             {MEDIUM_EDIT_HINT} marks the editable numbers)"
        )));
        body = body.child(Self::layer_pick_row(view, MEDIUM_SELECT_PREFIX, bindings));
        let mut step_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0));
        for (key, label, width) in [
            (MEDIUM_SCATTERING_DOWN_KEY, "Scatter -", 84.0),
            (MEDIUM_SCATTERING_UP_KEY, "Scatter +", 84.0),
            (MEDIUM_ABSORPTION_DOWN_KEY, "Absorb -", 84.0),
            (MEDIUM_ABSORPTION_UP_KEY, "Absorb +", 84.0),
            (MEDIUM_THICKNESS_DOWN_KEY, "Thick -", 76.0),
            (MEDIUM_THICKNESS_UP_KEY, "Thick +", 76.0),
            (MEDIUM_UP_KEY, "Move up", 76.0),
            (MEDIUM_DOWN_KEY, "Move down", 84.0),
        ] {
            step_row = step_row.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        body.child(step_row)
    }

    /// Layer the medium and graph edit rows act on, if one is selected.
    fn selected_layer_id(&self) -> Option<String> {
        self.workbench
            .view(&self.profile)
            .ok()
            .and_then(|view| view.selected_layer)
    }

    /// Steps the selected layer's isotropic scattering strength.
    ///
    /// A step to zero clears the authored scattering instead of writing a zero
    /// input, so the lowered program returns to the exact absorption-only hash.
    fn step_medium_scattering(&mut self, delta: f32) -> Result<(), String> {
        let Some(id) = self.selected_layer_id() else {
            self.status = "error: select a layer before stepping its medium".to_owned();
            return Ok(());
        };
        let current = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?
            .layer(&id)
            .map_err(|error| error.to_string())?
            .medium_scattering()
            .map_or(0.0, |scattering| scattering.sigma_s());
        let next = (((current + delta).clamp(0.0, MEDIUM_SCATTERING_MAX)) * MEDIUM_STEP_SCALE)
            .round()
            / MEDIUM_STEP_SCALE;
        if (next - current).abs() <= f32::EPSILON {
            self.status = format!(
                "error: medium scattering of layer {id} is already {current:.3}",
            );
            return Ok(());
        }
        let scattering = if next == 0.0 {
            None
        } else {
            Some(
                MediumScattering::isotropic(next)
                    .map_err(|reason| format!("invalid medium scattering: {reason:?}"))?,
            )
        };
        self.workbench
            .set_medium_scattering(&id, scattering)
            .map_err(|error| error.to_string())?;
        self.status = format!("updated medium scattering of layer {id} to {next:.3}");
        Ok(())
    }

    /// Steps all three absorption coefficients of the selected medium together.
    ///
    /// The channels move in lockstep so the authored colour keeps its hue; the
    /// clamp is applied per channel because a channel that already sits at the
    /// maximum must not drag the others back down.
    fn step_medium_absorption(&mut self, delta: f32) -> Result<(), String> {
        let Some(id) = self.selected_layer_id() else {
            self.status = "error: select a layer before stepping its medium".to_owned();
            return Ok(());
        };
        let (current, _) = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?
            .layer(&id)
            .map_err(|error| error.to_string())?
            .medium();
        let mut next = [0.0f32; 3];
        for (slot, value) in next.iter_mut().zip(current) {
            *slot = (((value + delta).clamp(0.0, MEDIUM_ABSORPTION_MAX)) * MEDIUM_STEP_SCALE).round()
                / MEDIUM_STEP_SCALE;
        }
        if next == current {
            self.status = format!(
                "error: medium absorption of layer {id} is already \
                 [{:.3},{:.3},{:.3}]",
                current[0], current[1], current[2],
            );
            return Ok(());
        }
        self.workbench
            .set_parameter(
                &id,
                LayerParameter::MediumAbsorption,
                LayerParameterValue::Color(next),
            )
            .map_err(|error| error.to_string())?;
        self.status = format!(
            "updated medium absorption of layer {id} to [{:.3},{:.3},{:.3}]",
            next[0], next[1], next[2],
        );
        Ok(())
    }

    /// Steps the selected layer's medium thickness.
    fn step_medium_thickness(&mut self, delta: f32) -> Result<(), String> {
        let Some(id) = self.selected_layer_id() else {
            self.status = "error: select a layer before stepping its medium".to_owned();
            return Ok(());
        };
        let (_, current) = self
            .workbench
            .layer_stack()
            .map_err(|error| error.to_string())?
            .layer(&id)
            .map_err(|error| error.to_string())?
            .medium();
        let next = (((current + delta).clamp(0.0, MEDIUM_THICKNESS_MAX)) * MEDIUM_STEP_SCALE)
            .round()
            / MEDIUM_STEP_SCALE;
        if (next - current).abs() <= f32::EPSILON {
            self.status = format!(
                "error: medium thickness of layer {id} is already {current:.3}",
            );
            return Ok(());
        }
        self.workbench
            .set_parameter(
                &id,
                LayerParameter::MediumThickness,
                LayerParameterValue::Scalar(next),
            )
            .map_err(|error| error.to_string())?;
        self.status = format!("updated medium thickness of layer {id} to {next:.3}");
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
            (PUBLISH_KEY, "Publish", 80.0),
            (REPORT_KEY, "Report", 80.0),
            (PRESETS_KEY, "Presets", 80.0),
            (OPEN_PACKAGE_KEY, "Open", 64.0),
        ] {
            toolbar = toolbar.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        // View switches live on the existing toolbar row: appending them there
        // keeps every row below at its historic position, so the authoring
        // hit boxes the click tests use do not move.
        for view in MaterialPanelView::ALL {
            let key = view.action_key();
            let label = if view == self.view {
                format!("[{}]", view.label())
            } else {
                view.label().to_owned()
            };
            toolbar = toolbar.child(button(key, &label, VIEW_BUTTON_WIDTH));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        root = root.child(toolbar);
        root = root.child(Element::text(format!(
            "view: {} | status: {}",
            self.view.label(),
            self.status,
        )));
        root = root.child(Element::text(format!(
            "stack: {} graph={} layers={} revision={} dirty={} selected={}",
            view.name,
            view.graph,
            view.layer_count,
            view.revision,
            view.dirty,
            view.selected_layer.as_deref().unwrap_or("none"),
        )));
        // The summary views replace the whole authoring body: their rows are
        // short on purpose, so they fit the same clipped 900px panel body the
        // layer rows already fill.
        let summary = match self.view {
            MaterialPanelView::Layers => None,
            MaterialPanelView::Graph => Some(self.graph_view_body(&view, &mut bindings)),
            MaterialPanelView::Medium => Some(self.medium_view_body(&view, &mut bindings)),
        };
        if let Some(body) = summary {
            return Ok(DesktopPanelView {
                element: root.child(body),
                bindings,
            });
        }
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
            for (suffix, label) in [
                ("insert-above", "Add ^"),
                ("insert-below", "Add v"),
                ("copy", "Copy"),
            ] {
                let key = action_key(&layer.id, suffix);
                buttons = buttons.child(button(&key, label, 60.0));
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
        root = root.child(Element::text(self.state_summary()));
        let mut state_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0));
        for (key, label, width) in [
            (STATE_TIME_DOWN_KEY, "-100ms", 64.0),
            (STATE_TIME_UP_KEY, "+100ms", 64.0),
            (STATE_BINDING_ADD_KEY, "Bind roughness", 112.0),
            (STATE_BINDING_CLEAR_KEY, "Clear bindings", 104.0),
        ] {
            state_row = state_row.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        state_row = state_row.child(edit_field(
            STATE_TIME_KEY,
            format!("time ms: {}", self.state_time_ms),
        ));
        bindings.push((STATE_TIME_KEY.to_owned(), UiTrigger::Commit));
        root = root.child(state_row);
        for line in self.state_binding_lines(&view.layers) {
            root = root.child(Element::text(line));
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
        let (exterior_ior, exterior_absorption, exterior_thickness) = match view.exterior {
            Some(exterior) => (
                exterior.ior(),
                exterior.absorption(),
                exterior.thickness(),
            ),
            None => {
                let ior = view
                    .layers
                    .first()
                    .map(|layer| layer.interface_eta_a)
                    .filter(|ior| ior.is_finite() && *ior > 0.0)
                    .map_or(EXTERIOR_IOR_MIN, |ior| ior.max(EXTERIOR_IOR_MIN));
                (ior, [0.0; 3], 0.0)
            }
        };
        let exterior_line = match view.exterior {
            Some(_) => format!(
                "exterior medium: declared ior={exterior_ior:.4} absorption=[{:.4},{:.4},{:.4}] thickness={exterior_thickness:.4}",
                exterior_absorption[0], exterior_absorption[1], exterior_absorption[2],
            ),
            None => format!(
                "exterior medium: undeclared (implicit vacuum; first edit starts from ior={exterior_ior:.4} absorption=[{:.4},{:.4},{:.4}] thickness={exterior_thickness:.4})",
                exterior_absorption[0], exterior_absorption[1], exterior_absorption[2],
            ),
        };
        let mut exterior_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0))
            .child(Element::text(exterior_line));
        for (key, label, width) in [
            (EXTERIOR_DECLARE_KEY, "Declare exterior", 116.0),
            (EXTERIOR_CLEAR_KEY, "Clear exterior", 104.0),
            (EXTERIOR_IOR_DOWN_KEY, "IOR -", 64.0),
            (EXTERIOR_IOR_UP_KEY, "IOR +", 64.0),
            (EXTERIOR_THICKNESS_DOWN_KEY, "Thick -", 72.0),
            (EXTERIOR_THICKNESS_UP_KEY, "Thick +", 72.0),
        ] {
            exterior_row = exterior_row.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        root = root.child(exterior_row);
        let mut exterior_editor = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0));
        for (channel, _) in ABSORPTION_CHANNELS {
            for (direction, label) in [("down", " -"), ("up", " +")] {
                let key = format!("material:exterior:absorption:{channel}:{direction}");
                exterior_editor = exterior_editor.child(button(
                    &key,
                    &format!("{}{label}", channel.to_uppercase()),
                    56.0,
                ));
                bindings.push((key, UiTrigger::Activate));
            }
        }
        exterior_editor = exterior_editor
            .child(edit_field(
                EXTERIOR_IOR_KEY,
                format!("ior={exterior_ior}"),
            ))
            .child(edit_field(
                EXTERIOR_ABSORPTION_KEY,
                format!(
                    "absorption={},{},{}",
                    exterior_absorption[0], exterior_absorption[1], exterior_absorption[2],
                ),
            ))
            .child(edit_field(
                EXTERIOR_THICKNESS_KEY,
                format!("thickness={exterior_thickness}"),
            ));
        for key in [
            EXTERIOR_IOR_KEY,
            EXTERIOR_ABSORPTION_KEY,
            EXTERIOR_THICKNESS_KEY,
        ] {
            bindings.push((key.to_owned(), UiTrigger::Commit));
        }
        root = root.child(exterior_editor);
        // Film evaluation mode: an authoring choice that is carried into
        // directional code generation without changing the optical IR.
        let mut spectral_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0))
            .child(Element::text(format!(
                "spectral film: {}",
                film_spectrum_label(view.film_spectrum),
            )));
        for (key, label, width) in [
            (SPECTRAL_TOGGLE_KEY, "Toggle film", 104.0),
            (SPECTRAL_THREE_CHANNEL_KEY, "Three-channel", 116.0),
            (SPECTRAL_SPECTRAL_KEY, "Spectral", 88.0),
        ] {
            spectral_row = spectral_row.child(button(key, label, width));
            bindings.push((key.to_owned(), UiTrigger::Activate));
        }
        root = root.child(spectral_row);
        // Per-resource layered transport costs. Rows are rendered only from
        // observations the compile report actually produced; a missing
        // observation is reported as unavailable instead of as a fake zero.
        for line in layered_cost_lines(
            &view.preview.costs,
            &view.preview.budgets,
            view.preview
                .source_blocker
                .as_ref()
                .map(|blocker| format!("source blocker {:?}: {}", blocker.code, blocker.reason)),
            view.preview.blocking_reason.clone(),
            view.preview.is_blocked(),
        ) {
            root = root.child(Element::text(line));
        }
        root = root.child(Element::text(self.validation_summary()));
        if let Some(error) = &self.validation_error {
            root = root.child(Element::text(format!("validation error: {error}")));
        }

        // Built-in AAA presets: one action key per catalogue entry. A load
        // replaces the whole authored stack, so it is grouped with the other
        // whole-document actions at the end of the panel body instead of
        // shifting the layer rows the author is working in.
        let mut preset_row = Element::box_()
            .style(StyleProp::FlexDirection, StyleValue::keyword(Keyword::Row))
            .style(StyleProp::AlignItems, StyleValue::keyword(Keyword::Center))
            .style(StyleProp::ColumnGap, StyleValue::px(6.0))
            .child(Element::text(format!(
                "preset: {}",
                preset_catalogue_line()
            )));
        for preset in MaterialPreset::ALL {
            let key = preset_key(preset);
            preset_row = preset_row.child(button(&key, preset.name(), 132.0));
            bindings.push((key, UiTrigger::Activate));
        }
        root = root.child(preset_row);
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
            Publish(Option<PathBuf>),
            Report,
            OpenPackage(Option<PathBuf>),
            InsertRelative {
                id: String,
                below: bool,
            },
            Copy(String),
            ListPresets,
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
            ExteriorDeclare,
            ExteriorClear,
            ExteriorIorUp,
            ExteriorIorDown,
            ExteriorThicknessUp,
            ExteriorThicknessDown,
            ExteriorAbsorption {
                channel: usize,
                delta: f32,
            },
            ExteriorField(&'static str),
            SpectralToggle,
            Spectral(FilmSpectrum),
            Preset(MaterialPreset),
            StateTimeUp,
            StateTimeDown,
            StateTime,
            StateAdd,
            StateClear,
            View(MaterialPanelView),
            PickLayer(String),
            GraphUp,
            GraphDown,
    GraphDelete,
            MediumScatteringUp,
            MediumScatteringDown,
            MediumAbsorptionUp,
            MediumAbsorptionDown,
            MediumThicknessUp,
            MediumThicknessDown,
        }
        let action = match target {
            INSERT_TOP_KEY => Action::InsertTop,
            INSERT_BOTTOM_KEY => Action::InsertBottom,
            UNDO_KEY => Action::Undo,
            REDO_KEY => Action::Redo,
            SAVE_KEY => Action::Save,
            SAVE_XML_KEY => Action::SaveXml,
            VALIDATE_KEY => Action::Validate,
            PUBLISH_KEY => Action::Publish(None),
            REPORT_KEY => Action::Report,
            OPEN_PACKAGE_KEY => Action::OpenPackage(None),
            PRESETS_KEY => Action::ListPresets,
            VIEW_LAYERS_KEY => Action::View(MaterialPanelView::Layers),
            VIEW_GRAPH_KEY => Action::View(MaterialPanelView::Graph),
            VIEW_MEDIUM_KEY => Action::View(MaterialPanelView::Medium),
            SUBSTRATE_SCHEMA_KEY => Action::SubstrateSchema,
            SUBSTRATE_HASH_KEY => Action::SubstrateHash,
            SPECTRAL_TOGGLE_KEY => Action::SpectralToggle,
            SPECTRAL_THREE_CHANNEL_KEY => Action::Spectral(FilmSpectrum::ThreeChannel),
            SPECTRAL_SPECTRAL_KEY => Action::Spectral(FilmSpectrum::Spectral),
            STATE_TIME_UP_KEY => Action::StateTimeUp,
            STATE_TIME_DOWN_KEY => Action::StateTimeDown,
            STATE_TIME_KEY => Action::StateTime,
            STATE_BINDING_ADD_KEY => Action::StateAdd,
            STATE_BINDING_CLEAR_KEY => Action::StateClear,
            GRAPH_UP_KEY => Action::GraphUp,
            GRAPH_DOWN_KEY => Action::GraphDown,
            GRAPH_DELETE_KEY => Action::GraphDelete,
            MEDIUM_DELETE_KEY => Action::GraphDelete,
            MEDIUM_UP_KEY => Action::GraphUp,
            MEDIUM_DOWN_KEY => Action::GraphDown,
            MEDIUM_SCATTERING_UP_KEY => Action::MediumScatteringUp,
            MEDIUM_SCATTERING_DOWN_KEY => Action::MediumScatteringDown,
            MEDIUM_ABSORPTION_UP_KEY => Action::MediumAbsorptionUp,
            MEDIUM_ABSORPTION_DOWN_KEY => Action::MediumAbsorptionDown,
            MEDIUM_THICKNESS_UP_KEY => Action::MediumThicknessUp,
            MEDIUM_THICKNESS_DOWN_KEY => Action::MediumThicknessDown,
            _ => {
                if let Some(id) = target
                    .strip_prefix(GRAPH_SELECT_PREFIX)
                    .or_else(|| target.strip_prefix(MEDIUM_SELECT_PREFIX))
                {
                    if id.is_empty() {
                        return Err(format!("unknown material panel target: {target}"));
                    }
                    Action::PickLayer(id.to_owned())
                } else if let Some(rest) = target.strip_prefix(PUBLISH_DIR_PREFIX) {
                    if rest.is_empty() {
                        return Err(format!("unknown material panel target: {target}"));
                    }
                    Action::Publish(Some(PathBuf::from(rest)))
                } else if let Some(rest) = target.strip_prefix(PACKAGE_OPEN_PREFIX) {
                    if rest.is_empty() {
                        return Err(format!("unknown material panel target: {target}"));
                    }
                    Action::OpenPackage(Some(PathBuf::from(rest)))
                } else if let Some(tag) = target.strip_prefix(PRESET_PREFIX) {
                    match preset_by_tag(tag) {
                        Some(preset) => Action::Preset(preset),
                        None => return Err(format!("unknown material panel target: {target}")),
                    }
                } else if let Some(rest) = target.strip_prefix("material:exterior:") {
                    match rest {
                        "declare" => Action::ExteriorDeclare,
                        "clear" => Action::ExteriorClear,
                        "ior" => Action::ExteriorField("ior"),
                        "absorption" => Action::ExteriorField("absorption"),
                        "thickness" => Action::ExteriorField("thickness"),
                        "ior-up" => Action::ExteriorIorUp,
                        "ior-down" => Action::ExteriorIorDown,
                        "thickness-up" => Action::ExteriorThicknessUp,
                        "thickness-down" => Action::ExteriorThicknessDown,
                        _ => {
                            let Some((channel, direction)) = rest
                                .strip_prefix("absorption:")
                                .and_then(|rest| rest.split_once(':'))
                            else {
                                return Err(format!("unknown material panel target: {target}"));
                            };
                            let channel = match channel {
                                "r" => 0,
                                "g" => 1,
                                "b" => 2,
                                _ => {
                                    return Err(format!(
                                        "unknown material panel target: {target}"
                                    ))
                                }
                            };
                            let delta = match direction {
                                "up" => EXTERIOR_ABSORPTION_STEP,
                                "down" => -EXTERIOR_ABSORPTION_STEP,
                                _ => {
                                    return Err(format!(
                                        "unknown material panel target: {target}"
                                    ))
                                }
                            };
                            Action::ExteriorAbsorption { channel, delta }
                        }
                    }
                } else if let Some(rest) = target.strip_prefix("material:layer:") {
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
                            "insert-above" => Action::InsertRelative {
                                id: id.to_owned(),
                                below: false,
                            },
                            "insert-below" => Action::InsertRelative {
                                id: id.to_owned(),
                                below: true,
                            },
                            "copy" => Action::Copy(id.to_owned()),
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
            Action::ExteriorField(field) => {
                let UiEvent::Commit { value } = event else {
                    self.status = format!("ignored event for {target}: expected Commit");
                    return Ok(());
                };
                if let Err(error) = self.commit_exterior(field, value) {
                    self.fail(error);
                }
                return Ok(());
            }
            Action::StateTime => {
                let UiEvent::Commit { value } = event else {
                    self.status = format!("ignored event for {target}: expected Commit");
                    return Ok(());
                };
                if let Err(error) = parse_unsigned(value).and_then(|time| self.set_state_time(time))
                {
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
            Action::Publish(dir) => {
                if dir.is_some() {
                    self.set_publish_dir(dir);
                }
                let _ = self.publish();
                Ok(())
            }
            Action::Select(id) => self.select(&id),
            Action::MoveUp(id) => self.move_layer(&id, true),
            Action::MoveDown(id) => self.move_layer(&id, false),
            Action::RoughnessDown(id) => self.adjust_roughness(&id, -ROUGHNESS_STEP),
            Action::RoughnessUp(id) => self.adjust_roughness(&id, ROUGHNESS_STEP),
            Action::Report => self.report(),
            Action::OpenPackage(dir) => {
                if dir.is_some() {
                    self.set_publish_dir(dir);
                }
                let Some(dir) = self.publish_dir.clone() else {
                    return Err(
                        "no publish directory configured (see set_publish_dir)".to_owned()
                    );
                };
                self.open_package(&dir).map(|_| ())
            }
            Action::InsertRelative { id, below } => self.insert_relative(&id, below),
            Action::Copy(id) => self.copy_layer(&id),
            Action::ListPresets => self.list_presets(),
            Action::Remove(id) => self.remove(&id),
            Action::ExteriorDeclare => self.declare_exterior(),
            Action::ExteriorClear => self.clear_exterior(),
            Action::ExteriorIorUp => self.step_exterior_ior(EXTERIOR_IOR_STEP),
            Action::ExteriorIorDown => self.step_exterior_ior(-EXTERIOR_IOR_STEP),
            Action::ExteriorThicknessUp => self.step_exterior_thickness(EXTERIOR_THICKNESS_STEP),
            Action::ExteriorThicknessDown => {
                self.step_exterior_thickness(-EXTERIOR_THICKNESS_STEP)
            }
            Action::ExteriorAbsorption { channel, delta } => {
                self.step_exterior_absorption(channel, delta)
            }
            Action::SpectralToggle => self.toggle_film_spectrum(),
            Action::Spectral(spectrum) => self.set_film_spectrum(spectrum),
            Action::Preset(preset) => self.load_preset(preset),
            Action::StateTimeUp => self.step_state_time(STATE_TIME_STEP_MS as i64),
            Action::StateTimeDown => self.step_state_time(-(STATE_TIME_STEP_MS as i64)),
            Action::StateAdd => self.add_state_binding(),
            Action::StateClear => {
                self.clear_state_bindings();
                Ok(())
            }
            // A view switch is presentation state: it never touches the
            // workbench, so it cannot enter undo history or bump the revision.
            // The status line is left alone, which is also what lets the
            // layers view come back byte for byte.
            Action::View(view) => {
                self.view = view;
                Ok(())
            }
            Action::PickLayer(id) => self.select(&id),
            Action::GraphUp => self.graph_move(true),
            Action::GraphDown => self.graph_move(false),
            Action::GraphDelete => self.graph_delete(),
            Action::MediumScatteringUp => self.step_medium_scattering(MEDIUM_STEP),
            Action::MediumScatteringDown => self.step_medium_scattering(-MEDIUM_STEP),
            Action::MediumAbsorptionUp => self.step_medium_absorption(MEDIUM_STEP),
            Action::MediumAbsorptionDown => self.step_medium_absorption(-MEDIUM_STEP),
            Action::MediumThicknessUp => self.step_medium_thickness(MEDIUM_STEP),
            Action::MediumThicknessDown => self.step_medium_thickness(-MEDIUM_STEP),
            Action::Parameter { .. } | Action::SubstrateSchema | Action::SubstrateHash => Ok(()),
            Action::ExteriorField(_) => Ok(()),
            Action::StateTime => Ok(()),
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

/// Action key that loads one built-in preset.
fn preset_key(preset: MaterialPreset) -> String {
    format!("{PRESET_PREFIX}{}", preset.name())
}

/// Resolves a preset tag back to its catalogue entry.
fn preset_by_tag(tag: &str) -> Option<MaterialPreset> {
    MaterialPreset::ALL
        .into_iter()
        .find(|preset| preset.name() == tag)
}

/// The preset legend rendered in the panel's preset row.
fn preset_catalogue_line() -> String {
    MaterialPreset::ALL
        .iter()
        .map(|preset| preset.name())
        .collect::<Vec<_>>()
        .join(" | ")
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

/// Author-facing spelling of a film evaluation mode.
///
/// The document tag uses an underscore; the panel row uses the hyphenated
/// spelling the author sees in the design language.
/// Stable name of the medium capability tier, as written into the publish
/// manifest.
///
/// It lives here rather than on `MediumModel` so the manifest string stays a
/// manifest concern: changing the wire name must not change the material crate.
fn medium_model_name(model: prism_render_material::optical::MediumModel) -> &'static str {
    match model {
        prism_render_material::optical::MediumModel::AbsorptionOnly => "absorption_only",
        prism_render_material::optical::MediumModel::SingleScatter => "single_scatter",
    }
}

fn film_spectrum_label(spectrum: FilmSpectrum) -> &'static str {
    match spectrum {
        FilmSpectrum::ThreeChannel => "three-channel",
        FilmSpectrum::Spectral => "spectral",
    }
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
        "film_ior" => "film_n",
        "film_thickness" => "film_d",
        "glint_density" => "glint_d",
        "glint_scale" => "glint_s",
        "sheen_weight" => "sheen_w",
        "sheen_roughness" => "sheen_r",
        "medium_anisotropy" => "medium_g",
        other => other,
    }
}

/// Stable lowercase spelling of a state kind, matching the MaterialX binding
/// vocabulary the authoring crate writes.
fn state_kind_name(kind: MaterialStateKind) -> &'static str {
    match kind {
        MaterialStateKind::Wetness => "wetness",
        MaterialStateKind::Snow => "snow",
        MaterialStateKind::Ice => "ice",
        MaterialStateKind::Oxidation => "oxidation",
        MaterialStateKind::Contamination => "contamination",
        MaterialStateKind::Temperature => "temperature",
        MaterialStateKind::Scratches => "scratches",
        MaterialStateKind::Wear => "wear",
        MaterialStateKind::Damage => "damage",
    }
}

/// The built-in demo timeline: dry at `t=0`, fully wet at
/// [`STATE_DEMO_WETNESS_MS`], holding afterwards.
///
/// The graph starts from the all-zero pose, so a rejected key would leave a
/// flat dry timeline rather than panicking a panel constructor; the constants
/// below are valid by inspection.
fn default_state_graph() -> MaterialStateGraph {
    let mut graph = MaterialStateGraph::new("state").expect("non-empty state graph name");
    for (time_ms, wetness) in [(0_u64, 0.0_f32), (STATE_DEMO_WETNESS_MS, 1.0)] {
        if let Ok(key) = MaterialStateKey::from_sparse(
            time_ms,
            &[MaterialStateValue::new(MaterialStateKind::Wetness, wetness)],
        ) {
            let _ = graph.push_key(key);
        }
    }
    graph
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
        | LayerParameter::InterfaceAnisotropy
        | LayerParameter::InterfaceRotation
        | LayerParameter::NormalVariance
        | LayerParameter::MediumThickness
        | LayerParameter::FilmIor
        | LayerParameter::FilmThickness
        | LayerParameter::GlintDensity
        | LayerParameter::GlintScale
        | LayerParameter::SheenWeight
        | LayerParameter::SheenRoughness
        | LayerParameter::MediumAnisotropy => {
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

/// Implicit-vacuum exterior a first declaration starts from.
///
/// The IOR follows the topmost layer interface so the declared medium keeps
/// the IOR chain continuous; absorption and thickness start exactly lossless.
fn default_exterior(stack: &LayerStack) -> ExteriorMedium {
    let ior = stack
        .layers()
        .first()
        .map(|layer| layer.interface().0)
        .filter(|ior| ior.is_finite() && *ior > 0.0)
        .map_or(EXTERIOR_IOR_MIN, |ior| ior.max(EXTERIOR_IOR_MIN));
    ExteriorMedium::new(ior, [0.0; 3], 0.0).unwrap_or(ExteriorMedium::VACUUM)
}

/// Rounds a stepped exterior value so repeated clicks stay exact.
fn round_exterior_step(value: f32) -> f32 {
    (value * EXTERIOR_STEP_SCALE).round() / EXTERIOR_STEP_SCALE
}

/// Counts the topology roles the graph summary reports.
///
/// Returns `(nodes, terminals, interfaces, media, layer-nodes)` over one
/// optical node stream, so the summary counts exactly the program the preview
/// admitted (or the compile report that stands in for it).
fn topology_counts<'a>(
    ops: impl Iterator<Item = &'a OpticalOp>,
) -> (usize, usize, usize, usize, usize) {
    let mut nodes = 0;
    let mut terminals = 0;
    let mut interfaces = 0;
    let mut media = 0;
    let mut layer_nodes = 0;
    for op in ops {
        nodes += 1;
        match op {
            OpticalOp::SurfaceClosure { .. } => terminals += 1,
            OpticalOp::Interface { .. } => interfaces += 1,
            OpticalOp::Medium { .. } => media += 1,
            OpticalOp::Layer { .. } => layer_nodes += 1,
            _ => {}
        }
    }
    (nodes, terminals, interfaces, media, layer_nodes)
}

fn layered_cost_budget(
    budgets: &[CompileBudgetDecision],
    resource: CompileResource,
) -> Option<&CompileBudgetDecision> {
    budgets
        .iter()
        .find(|decision| decision.resource == resource)
}

/// Renders the five layered transport cost rows from real report observations.
///
/// A resource the report never observed is skipped; when nothing was observed
/// at all the panel states why the costs are unavailable instead of inventing
/// numbers. Budget status is attached when the preview evaluated that resource
/// and marked `!` when it exceeded its limit.
fn layered_cost_lines(
    costs: &BTreeMap<CompileResource, CompileObservation<u64>>,
    budgets: &[CompileBudgetDecision],
    source_blocker: Option<String>,
    blocking_reason: Option<String>,
    blocked: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    for (label, resource) in LAYERED_COST_RESOURCES {
        let Some(observation) = costs.get(&resource) else {
            continue;
        };
        let budget = layered_cost_budget(budgets, resource);
        let exceeded = budget.is_some_and(|budget| budget.status == CompileBudgetStatus::Exceeded);
        let budget_text = match budget {
            Some(budget) => format!("budget={:?} limit={}", budget.status, budget.limit),
            None => "budget=not_reported".to_owned(),
        };
        lines.push(format!(
            "{}layered cost {label}: {} {budget_text}",
            if exceeded { "! " } else { "" },
            format_cost_value(observation),
        ));
    }
    if lines.is_empty() {
        let reason = source_blocker.or(blocking_reason).unwrap_or_else(|| {
            if blocked {
                "preview blocked before layered transport was measured".to_owned()
            } else {
                "no layered transport accounted for this preview".to_owned()
            }
        });
        lines.push(format!("layered costs: unavailable ({reason})"));
    }
    lines
}

/// Compact layered cost value: numbers for known/estimated, `unknown` else.
fn format_cost_value(observation: &CompileObservation<u64>) -> String {
    match observation {
        CompileObservation::Known(value) => value.to_string(),
        CompileObservation::Estimated(value) => format!("est {value}"),
        CompileObservation::Unknown(_) => "unknown".to_owned(),
    }
}

/// Comma-joined rejection codes of a validation report, `none` when empty.
fn issue_codes(issues: &[LayerStackValidationIssue]) -> String {
    if issues.is_empty() {
        "none".to_owned()
    } else {
        issues
            .iter()
            .map(|issue| issue.code)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Status text for a gate rejection, carrying the revision and its codes.
fn refusal_status(rejection: LayerStackPublishRejection, revision: u64, codes: &str) -> String {
    match rejection {
        LayerStackPublishRejection::ValidationMissing => PUBLISH_MISSING_STATUS.to_owned(),
        LayerStackPublishRejection::ValidationStale => PUBLISH_STALE_STATUS.to_owned(),
        LayerStackPublishRejection::ValidationFailed => format!(
            "publish blocked: validation FAILED rev {revision} - rejection={} - codes: {codes}",
            rejection.as_str()
        ),
        LayerStackPublishRejection::ValidationIncomplete => format!(
            "publish blocked: validation INCOMPLETE rev {revision} - rejection={} - codes: {codes}",
            rejection.as_str()
        ),
        LayerStackPublishRejection::PreviewBlocked => format!(
            "publish blocked: preview blocked rev {revision} - rejection={} - codes: {codes}",
            rejection.as_str()
        ),
    }
}

/// Status text for a publish-gate error.
fn publish_error_status(revision: u64, error: &LayerStackPublishError) -> String {
    match error {
        LayerStackPublishError::Refused(refusal) => {
            refusal_status(refusal.rejection, revision, &issue_codes(&refusal.issues))
        }
        LayerStackPublishError::Stack(_) => format!("publish failed: {error}"),
    }
}

/// Single-segment file stem derived from the material name.
///
/// Characters that cannot appear in a portable file name are replaced, so a
/// stack name never escapes the publish directory or breaks the manifest path.
fn publish_file_stem(name: &str) -> String {
    let mut stem = String::with_capacity(name.len());
    for character in name.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
            stem.push(character);
        } else {
            stem.push('-');
        }
    }
    if stem.is_empty() || stem.starts_with('.') {
        stem.insert_str(0, "material");
    }
    stem
}

/// Escapes one JSON string literal.
fn json_string(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len() + 2);
    encoded.push('"');
    for character in value.chars() {
        match character {
            '"' => encoded.push_str("\\\""),
            '\\' => encoded.push_str("\\\\"),
            '\n' => encoded.push_str("\\n"),
            '\r' => encoded.push_str("\\r"),
            '\t' => encoded.push_str("\\t"),
            control if control < ' ' => {
                encoded.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => encoded.push(other),
        }
    }
    encoded.push('"');
    encoded
}

/// Stable manifest spelling of a compile decision.
fn decision_name(decision: CompileDecision) -> &'static str {
    match decision {
        CompileDecision::Admitted => "admitted",
        CompileDecision::Incomplete => "incomplete",
        CompileDecision::Rejected => "rejected",
    }
}

/// Stable manifest spelling of a budget status.
fn budget_status_name(status: CompileBudgetStatus) -> &'static str {
    match status {
        CompileBudgetStatus::WithinLimit => "within_limit",
        CompileBudgetStatus::Exceeded => "exceeded",
        CompileBudgetStatus::Unverified => "unverified",
    }
}

/// One layered transport cost as a JSON object with its budget decision.
fn layered_cost_json(report: &CompileReport, resource: CompileResource) -> String {
    let (kind, value) = match report.costs.get(&resource) {
        Some(CompileObservation::Known(value)) => ("known", Some(*value)),
        Some(CompileObservation::Estimated(value)) => ("estimated", Some(*value)),
        Some(CompileObservation::Unknown(_)) | None => ("unknown", None),
    };
    let value = match value {
        Some(value) => value.to_string(),
        None => "null".to_owned(),
    };
    let budget = match layered_cost_budget(&report.budgets, resource) {
        Some(budget) => format!(
            "\"{}\", \"limit\": {}",
            budget_status_name(budget.status),
            budget.limit
        ),
        None => "\"not_reported\", \"limit\": null".to_owned(),
    };
    format!("{{\"observation\": \"{kind}\", \"value\": {value}, \"budget\": {budget}}}")
}

/// Publish manifest: the evidence a published XML export belongs to.
/// Manifest summary of a package written by [`MaterialLayerStackPanel::publish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialPublishedPackage {
    /// Material name recorded at publish time.
    pub material: String,
    /// Stack revision that was validated and admitted.
    pub revision: u64,
    /// Validation verdict recorded by the gate.
    pub validation_status: String,
    /// Film integration mode the admitted program used.
    pub film_spectrum: String,
    /// Medium model tier the admitted program used.
    pub medium_model: String,
    /// Compile-report decision of the admitted preview.
    pub decision: String,
    /// Program hash recorded at publish time, absent when nothing was admitted.
    pub program_hash: Option<u64>,
    /// Byte length the manifest claims for `stack.xml`.
    pub xml_bytes: usize,
    /// `layered_costs` members, in manifest order, as `(label, raw JSON)`.
    ///
    /// Each value is the manifest's own text for that resource: the writer emits
    /// an object per cost (`observation`, `value`, `budget`, `limit`), so this
    /// keeps the raw fragment instead of flattening it. The point is to tell a
    /// reader *which* resources the package charged without re-deriving them;
    /// the numbers themselves are still the manifest's claim, not a measurement.
    pub recorded_costs: Vec<(String, String)>,
}

/// Reads `<dir>/publish.json` and cross-checks it against `<dir>/stack.xml`.
///
/// Only the byte length is cross-checked here; the program hash needs a
/// recompile, so [`MaterialLayerStackPanel::open_package`] compares it after the
/// stack is open. Every field is parsed as text: a published package can be
/// copied from anywhere, so a malformed manifest is an error rather than a
/// partially trusted summary.
pub fn read_published_package(dir: &Path) -> Result<MaterialPublishedPackage, String> {
    let manifest_path = dir.join(PUBLISH_MANIFEST_FILE);
    let manifest = std::fs::read_to_string(&manifest_path)
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    let fields = parse_manifest_fields(&manifest)
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    let field = |key: &str| -> Result<&str, String> {
        let mut values: Vec<&str> = fields
            .iter()
            .filter(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
            .collect();
        match values.len() {
            0 => Err(format!(
                "{} is missing the \"{key}\" field",
                manifest_path.display()
            )),
            1 => Ok(values.remove(0)),
            _ => Err(format!(
                "{} names the \"{key}\" field more than once",
                manifest_path.display()
            )),
        }
    };
    let version: u32 = field("version")?
        .parse()
        .map_err(|_| format!("{} has a non-numeric version", manifest_path.display()))?;
    if version != PUBLISH_MANIFEST_VERSION {
        return Err(format!(
            "unsupported publish manifest version {version} (expected {PUBLISH_MANIFEST_VERSION})"
        ));
    }
    let xml_file = field("xml_file")?;
    if xml_file != PUBLISH_XML_FILE {
        return Err(format!(
            "{} names \"{xml_file}\" but a package holds only \"{PUBLISH_XML_FILE}\"",
            manifest_path.display()
        ));
    }
    let xml_path = dir.join(xml_file);
    let xml = std::fs::read_to_string(&xml_path)
        .map_err(|error| format!("{}: {error}", xml_path.display()))?;
    let declared_bytes: usize = field("xml_bytes")?
        .parse()
        .map_err(|_| format!("{} has a non-numeric xml_bytes", manifest_path.display()))?;
    if declared_bytes != xml.len() {
        return Err(format!(
            "{} holds {} bytes but publish.json declares {declared_bytes}",
            xml_path.display(),
            xml.len()
        ));
    }
    let program_hash = match field("program_hash")? {
        "null" => None,
        text => Some(
            text.parse::<u64>()
                .map_err(|_| format!("{} has a non-numeric program_hash", manifest_path.display()))?,
        ),
    };
    let revision: u64 = field("revision")?
        .parse()
        .map_err(|_| format!("{} has a non-numeric revision", manifest_path.display()))?;
    Ok(MaterialPublishedPackage {
        material: field("material")?.to_owned(),
        revision,
        validation_status: field("validation_status")?.to_owned(),
        film_spectrum: field("film_spectrum")?.to_owned(),
        medium_model: field("medium_model")?.to_owned(),
        decision: field("decision")?.to_owned(),
        program_hash,
        xml_bytes: declared_bytes,
        recorded_costs: fields
            .iter()
            .filter_map(|(name, value)| {
                name.strip_prefix(LAYERED_COSTS_FIELD)
                    .and_then(|rest| rest.strip_prefix('.'))
                    .map(|label| (label.to_owned(), value.clone()))
            })
            .collect(),
    })
}

/// Scalar fields of a publish manifest, in file order.
///
/// The crate has no JSON dependency, so this is a deliberately small reader for
/// the one shape a manifest has: a top-level object whose values are strings,
/// numbers, `null`, or nested objects/arrays whose contents are ignored. It
/// tracks nesting instead of scanning lines, because a package can be copied
/// from anywhere and a manifest re-serialised onto one line must still parse.
///
/// Nested members are skipped rather than flattened: `layered_costs` carries
/// per-resource keys, and a cost label that happened to match a top-level field
/// name must never shadow the real field.
fn parse_manifest_fields(text: &str) -> Result<Vec<(String, String)>, String> {
    let bytes = text.as_bytes();
    let mut index = 0usize;
    let mut fields: Vec<(String, String)> = Vec::new();
    skip_json_space(bytes, &mut index);
    expect_json_byte(bytes, &mut index, b'{', "a JSON object")?;
    loop {
        skip_json_space(bytes, &mut index);
        match bytes.get(index) {
            Some(b'}') => {
                index += 1;
                break;
            }
            Some(b',') => {
                index += 1;
                continue;
            }
            Some(b'"') => {}
            Some(other) => {
                return Err(format!(
                    "expected a field name at byte {index}, found '{}'",
                    *other as char
                ));
            }
            None => return Err("the object is not closed".to_owned()),
        }
        let key = read_json_string(bytes, &mut index)?;
        skip_json_space(bytes, &mut index);
        expect_json_byte(bytes, &mut index, b':', "a field separator")?;
        skip_json_space(bytes, &mut index);
        match bytes.get(index) {
            Some(b'{') if key == LAYERED_COSTS_FIELD => {
                skip_json_space(bytes, &mut index);
                expect_json_byte(bytes, &mut index, b'{', "the cost object")?;
                loop {
                    skip_json_space(bytes, &mut index);
                    match bytes.get(index) {
                        Some(b'}') => {
                            index += 1;
                            break;
                        }
                        Some(b',') => {
                            index += 1;
                            continue;
                        }
                        Some(b'"') => {
                            let label = read_json_string(bytes, &mut index)?;
                            skip_json_space(bytes, &mut index);
                            expect_json_byte(bytes, &mut index, b':', "a field separator")?;
                            skip_json_space(bytes, &mut index);
                            match bytes.get(index) {
                                Some(b'{') => {
                                    let start = index;
                                    skip_json_nested(bytes, &mut index, b'{', b'}')?;
                                    fields.push((
                                        format!("{LAYERED_COSTS_FIELD}.{label}"),
                                        text[start..index].to_owned(),
                                    ));
                                }
                                Some(b'[') => {
                                    let start = index;
                                    skip_json_nested(bytes, &mut index, b'[', b']')?;
                                    fields.push((
                                        format!("{LAYERED_COSTS_FIELD}.{label}"),
                                        text[start..index].to_owned(),
                                    ));
                                }
                                Some(b'"') => {
                                    let value = read_json_string(bytes, &mut index)?;
                                    fields.push((format!("{LAYERED_COSTS_FIELD}.{label}"), value));
                                }
                                Some(_) => {
                                    let start = index;
                                    while let Some(byte) = bytes.get(index) {
                                        if matches!(byte, b',' | b'}' | b' ' | b'\t' | b'\n' | b'\r')
                                        {
                                            break;
                                        }
                                        index += 1;
                                    }
                                    fields
                                        .push((format!("{LAYERED_COSTS_FIELD}.{label}"), text[start..index].to_owned()));
                                }
                                None => return Err("a cost value is missing".to_owned()),
                            }
                        }
                        Some(other) => {
                            return Err(format!(
                                "expected a cost label at byte {index}, found '{}'",
                                *other as char
                            ));
                        }
                        None => return Err("the cost object is not closed".to_owned()),
                    }
                }
            }
            Some(b'{') => skip_json_nested(bytes, &mut index, b'{', b'}')?,
            Some(b'[') => skip_json_nested(bytes, &mut index, b'[', b']')?,
            Some(b'"') => {
                let value = read_json_string(bytes, &mut index)?;
                fields.push((key, value));
            }
            Some(_) => {
                let start = index;
                while let Some(byte) = bytes.get(index) {
                    if matches!(byte, b',' | b'}' | b' ' | b'\t' | b'\n' | b'\r') {
                        break;
                    }
                    index += 1;
                }
                fields.push((key, text[start..index].to_owned()));
            }
            None => return Err("a field value is missing".to_owned()),
        }
    }
    skip_json_space(bytes, &mut index);
    if index != bytes.len() {
        return Err(format!("trailing content after the object at byte {index}"));
    }
    Ok(fields)
}

fn skip_json_space(bytes: &[u8], index: &mut usize) {
    while matches!(bytes.get(*index), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        *index += 1;
    }
}

fn expect_json_byte(
    bytes: &[u8],
    index: &mut usize,
    expected: u8,
    what: &str,
) -> Result<(), String> {
    match bytes.get(*index) {
        Some(byte) if *byte == expected => {
            *index += 1;
            Ok(())
        }
        Some(byte) => Err(format!(
            "expected {what} at byte {index}, found '{}'",
            *byte as char
        )),
        None => Err(format!("expected {what} at the end of the manifest")),
    }
}

/// Reads a JSON string, resolving the escapes the writer emits (`\\`, `\"`,
/// `\n`, `\r`, `\t`). Other escapes are refused rather than guessed.
fn read_json_string(bytes: &[u8], index: &mut usize) -> Result<String, String> {
    expect_json_byte(bytes, index, b'"', "a string")?;
    let mut out = String::new();
    loop {
        match bytes.get(*index) {
            Some(b'"') => {
                *index += 1;
                return Ok(out);
            }
            Some(b'\\') => {
                *index += 1;
                match bytes.get(*index) {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(other) => {
                        return Err(format!(
                            "unsupported escape '\\{}' at byte {index}",
                            *other as char
                        ));
                    }
                    None => return Err("an escape ends the manifest".to_owned()),
                }
                *index += 1;
            }
            Some(byte) => {
                out.push(*byte as char);
                *index += 1;
            }
            None => return Err("an unterminated string ends the manifest".to_owned()),
        }
    }
}

fn skip_json_nested(
    bytes: &[u8],
    index: &mut usize,
    open: u8,
    close: u8,
) -> Result<(), String> {
    let mut depth = 0usize;
    loop {
        match bytes.get(*index) {
            Some(byte) if *byte == b'"' => {
                let _ = read_json_string(bytes, index)?;
            }
            Some(byte) if *byte == open => {
                depth += 1;
                *index += 1;
            }
            Some(byte) if *byte == close => {
                depth = depth.saturating_sub(1);
                *index += 1;
                if depth == 0 {
                    return Ok(());
                }
            }
            Some(_) => *index += 1,
            None => return Err("a nested value is not closed".to_owned()),
        }
    }
}

fn publish_manifest(
    name: &str,
    revision: u64,
    report: &LayerStackValidationReport,
    preview: &LayerStackPreview,
    xml_name: &str,
    xml_bytes: usize,
    manifest_name: &str,
) -> String {
    let mut manifest = String::new();
    manifest.push_str("{\n");
    manifest.push_str(&format!("  \"version\": {PUBLISH_MANIFEST_VERSION},\n"));
    manifest.push_str(&format!("  \"material\": {},\n", json_string(name)));
    manifest.push_str(&format!("  \"revision\": {revision},\n"));
    manifest.push_str(&format!(
        "  \"validation_status\": {},\n",
        json_string(report.status.as_str())
    ));
    manifest.push_str("  \"publish_verdict\": \"published\",\n");
    manifest.push_str(&format!(
        "  \"film_spectrum\": {},\n",
        json_string(preview.film_spectrum.as_str())
    ));
    manifest.push_str(&format!(
        "  \"medium_model\": {},\n",
        json_string(medium_model_name(preview.medium_model))
    ));
    manifest.push_str(&format!(
        "  \"decision\": {},\n",
        json_string(decision_name(preview.report.decision))
    ));
    manifest.push_str("  \"program_hash\": ");
    match preview.program.as_ref() {
        Some(program) => manifest.push_str(&json_string(&program.hash().get().to_string())),
        None => manifest.push_str("null"),
    }
    manifest.push_str(",\n");
    manifest.push_str("  \"layered_costs\": {\n");
    let count = LAYERED_COST_RESOURCES.len();
    for (index, (label, resource)) in LAYERED_COST_RESOURCES.iter().enumerate() {
        manifest.push_str(&format!(
            "    {}: {}",
            json_string(label),
            layered_cost_json(&preview.report, *resource)
        ));
        manifest.push_str(if index + 1 == count { "\n" } else { ",\n" });
    }
    manifest.push_str("  },\n");
    manifest.push_str(&format!("  \"xml_file\": {},\n", json_string(xml_name)));
    manifest.push_str(&format!("  \"xml_bytes\": {xml_bytes},\n"));
    manifest.push_str(&format!(
        "  \"manifest_file\": {}\n",
        json_string(manifest_name)
    ));
    manifest.push_str("}\n");
    manifest
}

/// Publishes the `(xml, manifest)` pair as close to atomically as a plain
/// directory allows.
///
/// Both payloads are staged and flushed first, so a failure before the renames
/// leaves the directory untouched. `rename` is the only atomic primitive here
/// and it covers one file, so the second rename can still fail after the first
/// succeeded: when it does, the previous pair is restored instead of leaving a
/// manifest next to an unrelated `xml`. Directory `fsync` is best effort —
/// failing it must not turn a published pair into a failure.
fn write_publish_package(
    dir: &Path,
    stem: &str,
    xml: &[u8],
    manifest: &[u8],
) -> std::io::Result<PathBuf> {
    let package = dir.join(stem);
    let staging = dir.join(format!(".{stem}.staging"));
    let trash = dir.join(format!(".{stem}.trash"));

    // 1. Stage a complete package next to its final name.
    remove_dir_if_present(&staging);
    fs::create_dir(&staging)?;
    let staged = write_synced(&staging.join(PUBLISH_XML_FILE), xml)
        .and_then(|()| write_synced(&staging.join(PUBLISH_MANIFEST_FILE), manifest))
        .map(|()| sync_dir(&staging));
    if let Err(error) = staged {
        remove_dir_if_present(&staging);
        return Err(error);
    }

    // 2. Move the previous package aside, then swap the staged one in. Both
    //    renames are directory renames on one filesystem, so a reader sees the
    //    old package or the new one, never a mix.
    remove_dir_if_present(&trash);
    let had_previous = if package.exists() {
        fs::rename(&package, &trash)?;
        true
    } else {
        false
    };
    if let Err(error) = fs::rename(&staging, &package) {
        if had_previous {
            let _ = fs::rename(&trash, &package);
        }
        remove_dir_if_present(&staging);
        return Err(error);
    }
    remove_dir_if_present(&trash);
    sync_dir(dir);
    Ok(package)
}

fn remove_dir_if_present(path: &Path) {
    match fs::remove_dir_all(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => {}
    }
}

fn sync_dir(path: &Path) {
    if let Ok(handle) = fs::File::open(path) {
        let _ = handle.sync_all();
    }
}

fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(test)]
mod exterior_and_cost_tests {
    use super::*;
    use prism_render_architecture::reference_pt::{bsdf::Bsdf, Vec3};
    use prism_render_material::{
        directional_parameters::DirectionalParameterBlock, ClosureSchemaId, OpticalBudget,
        OpticalNodeId, OpticalProgram,
    };
    use prism_render_material_authoring::compile_report::CompileCapability;
    use prism_render_material_authoring::{LayerStack, SurfaceIdentity};
    use prism_render_shading::{
        layered::{LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal},
        SurfaceSample,
    };

    fn surface(schema: u64, hash: u64) -> SurfaceIdentity {
        SurfaceIdentity::new(ClosureSchemaId::new(schema), hash).expect("valid surface identity")
    }

    fn layer(
        id: &str,
        schema: u64,
        hash: u64,
        eta_a: f32,
        eta_b: f32,
        absorption: [f32; 3],
        thickness: f32,
    ) -> LayerSpec {
        LayerSpec::new(
            id,
            surface(schema, hash),
            eta_a,
            eta_b,
            absorption,
            thickness,
        )
        .expect("valid layer spec")
    }

    /// Single lossless layer whose top interface IOR is 1.5.
    fn single_layer_stack() -> LayerStack {
        let mut stack = LayerStack::new("stack", "material", surface(4, 10)).expect("valid stack");
        stack
            .add_top_layer(layer("base", 4, 12, 1.5, 1.0, [0.0; 3], 0.0))
            .expect("add base");
        stack
    }

    /// Smooth single layer used by explicit validation runs.
    fn smooth_stack() -> LayerStack {
        let mut stack = LayerStack::new("smooth", "material", surface(4, 2)).expect("valid stack");
        stack
            .add_bottom_layer(layer("coat", 4, 1, 1.0, 1.5, [0.0; 3], 0.05))
            .expect("add coat");
        stack
    }

    fn template() -> LayerSpec {
        layer("template", 4, 20, 1.5, 1.0, [0.0; 3], 0.0)
    }

    fn profile(capabilities: &[CompileCapability]) -> CompileReportProfile {
        let mut profile = CompileReportProfile::new("target/test", OpticalBudget::default());
        profile.capabilities = capabilities.iter().copied().collect();
        profile.schemas = [ClosureSchemaId::new(4)].into_iter().collect();
        profile
    }

    fn capable_profile() -> CompileReportProfile {
        profile(&[
            CompileCapability::StaticOpticalProgram,
            CompileCapability::OrderedLayer,
            CompileCapability::RuntimeOpticalParameters,
        ])
    }

    fn panel_with_options(
        stack: LayerStack,
        profile: CompileReportProfile,
    ) -> MaterialLayerStackPanel {
        MaterialLayerStackPanel::new(
            LayerStackWorkbench::from_layer_stack(stack).expect("workbench"),
            profile,
            template(),
        )
    }

    fn panel() -> MaterialLayerStackPanel {
        panel_with_options(single_layer_stack(), capable_profile())
    }

    fn activate(panel: &mut MaterialLayerStackPanel, key: &str) {
        panel
            .event(key, &UiEvent::Activate)
            .unwrap_or_else(|error| panic!("activate {key}: {error}"));
    }

    fn commit(panel: &mut MaterialLayerStackPanel, key: &str, value: ActionValue) {
        panel
            .event(key, &UiEvent::Commit { value })
            .unwrap_or_else(|error| panic!("commit {key}: {error}"));
    }

    fn collect_text(element: &Element, output: &mut String) {
        if let Some(text) = element.text_content() {
            output.push_str(text);
            output.push('\n');
        }
        for child in element.child_elements() {
            collect_text(child, output);
        }
    }

    fn view_text(panel: &mut MaterialLayerStackPanel) -> String {
        let view = panel.build().expect("panel builds");
        let mut output = String::new();
        collect_text(&view.element, &mut output);
        output
    }

    fn exterior(panel: &MaterialLayerStackPanel) -> Option<ExteriorMedium> {
        panel.layer_stack().expect("stack").exterior_medium()
    }

    fn exterior_ior(panel: &MaterialLayerStackPanel) -> Option<f32> {
        exterior(panel).map(|exterior| exterior.ior())
    }

    fn transparent_terminal() -> LayeredTerminal {
        LayeredTerminal {
            surface: SurfaceSample {
                base_weight: 0.0,
                specular_weight: 0.0,
                metallic: 0.0,
                ..SurfaceSample::default()
            },
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance: [1.0; 3],
        }
    }

    fn white_terminal() -> LayeredTerminal {
        LayeredTerminal {
            surface: SurfaceSample {
                base_color: [1.0; 3],
                base_weight: 1.0,
                metallic: 0.0,
                specular_weight: 0.0,
                diffuse_roughness: 0.0,
                ..SurfaceSample::default()
            },
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance: [1.0; 3],
        }
    }

    struct WhiteProvider {
        top: LayeredTerminal,
        bottom: LayeredTerminal,
    }

    impl LayeredSurfaceProvider for WhiteProvider {
        fn terminal(
            &self,
            _: ClosureSchemaId,
            hash: u64,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            match hash {
                1 => Some(self.top),
                2 => Some(self.bottom),
                _ => None,
            }
        }

        fn parameter_blend(
            &self,
            _: &OpticalProgram,
            _: OpticalNodeId,
            _: Option<&DirectionalParameterBlock>,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            None
        }
    }

    fn smooth_panel() -> MaterialLayerStackPanel {
        let mut panel = panel_with_options(smooth_stack(), capable_profile());
        panel.set_provider(Some(Box::new(WhiteProvider {
            top: transparent_terminal(),
            bottom: white_terminal(),
        })));
        let mut options = LayerStackValidationOptions::bounded();
        options.reference_substrate = Bsdf::Lambert { albedo: Vec3::ONE };
        panel.set_validation_options(options);
        panel
    }

    #[test]
    fn exterior_declare_shows_values_and_steps_apply() {
        let mut panel = panel();
        assert!(exterior(&panel).is_none());
        let initial = view_text(&mut panel);
        assert!(initial.contains("exterior medium: undeclared"), "{initial}");
        assert!(
            initial.contains("ior=1.5000"),
            "implicit vacuum basis follows the top interface: {initial}"
        );

        activate(&mut panel, EXTERIOR_DECLARE_KEY);
        let declared = exterior(&panel).expect("declared exterior");
        assert!((declared.ior() - 1.5).abs() < 1e-6);
        assert_eq!(declared.absorption(), [0.0; 3]);
        assert_eq!(declared.thickness(), 0.0);
        let rendered = view_text(&mut panel);
        assert!(
            rendered.contains(
                "exterior medium: declared ior=1.5000 absorption=[0.0000,0.0000,0.0000] thickness=0.0000"
            ),
            "{rendered}"
        );

        activate(&mut panel, EXTERIOR_IOR_UP_KEY);
        activate(&mut panel, EXTERIOR_IOR_UP_KEY);
        assert!((exterior_ior(&panel).expect("declared") - 1.52).abs() < 1e-6);
        activate(&mut panel, EXTERIOR_IOR_DOWN_KEY);
        assert!((exterior_ior(&panel).expect("declared") - 1.51).abs() < 1e-6);

        activate(&mut panel, "material:exterior:absorption:r:up");
        activate(&mut panel, "material:exterior:absorption:r:up");
        activate(&mut panel, "material:exterior:absorption:b:up");
        let medium = exterior(&panel).expect("declared");
        assert!((medium.absorption()[0] - 0.10).abs() < 1e-6);
        assert!((medium.absorption()[2] - 0.05).abs() < 1e-6);
        assert_eq!(medium.absorption()[1], 0.0);

        activate(&mut panel, EXTERIOR_THICKNESS_UP_KEY);
        activate(&mut panel, EXTERIOR_THICKNESS_UP_KEY);
        assert!((exterior(&panel).expect("declared").thickness() - 0.02).abs() < 1e-6);

        let rendered = view_text(&mut panel);
        assert!(
            rendered.contains(
                "exterior medium: declared ior=1.5100 absorption=[0.1000,0.0000,0.0500] thickness=0.0200"
            ),
            "{rendered}"
        );
    }

    #[test]
    fn exterior_steps_clamp_at_physical_limits() {
        let mut panel = panel();
        activate(&mut panel, EXTERIOR_DECLARE_KEY);
        for _ in 0..200 {
            activate(&mut panel, EXTERIOR_IOR_DOWN_KEY);
        }
        assert!((exterior_ior(&panel).expect("declared") - EXTERIOR_IOR_MIN).abs() < 1e-6);
        assert!(
            panel.status().contains("already"),
            "status reports the clamp: {}",
            panel.status()
        );

        for _ in 0..200 {
            activate(&mut panel, "material:exterior:absorption:g:down");
        }
        assert_eq!(exterior(&panel).expect("declared").absorption()[1], 0.0);

        for _ in 0..200 {
            activate(&mut panel, EXTERIOR_THICKNESS_DOWN_KEY);
        }
        assert_eq!(exterior(&panel).expect("declared").thickness(), 0.0);
    }

    #[test]
    fn exterior_clear_restores_undeclared() {
        let mut panel = panel();
        activate(&mut panel, EXTERIOR_DECLARE_KEY);
        activate(&mut panel, EXTERIOR_THICKNESS_UP_KEY);
        assert!(exterior(&panel).is_some());

        activate(&mut panel, EXTERIOR_CLEAR_KEY);
        assert!(exterior(&panel).is_none());
        assert!(panel.layer_stack().expect("stack").exterior_medium().is_none());
        assert_eq!(
            panel.status(),
            "cleared exterior medium (implicit vacuum)"
        );
        let rendered = view_text(&mut panel);
        assert!(rendered.contains("exterior medium: undeclared"), "{rendered}");
    }

    #[test]
    fn exterior_rejects_invalid_commits_without_editing() {
        let mut panel = panel();
        commit(&mut panel, EXTERIOR_IOR_KEY, ActionValue::float(f64::NAN));
        assert!(panel.status().starts_with("error:"), "{}", panel.status());
        assert!(exterior(&panel).is_none());
        assert_eq!(panel.workbench().revision(), 0);

        commit(
            &mut panel,
            EXTERIOR_ABSORPTION_KEY,
            ActionValue::text("-0.5,0,0").expect("text"),
        );
        assert!(panel.status().starts_with("error:"), "{}", panel.status());
        assert!(exterior(&panel).is_none());
        assert_eq!(panel.workbench().revision(), 0);

        commit(&mut panel, EXTERIOR_THICKNESS_KEY, ActionValue::float(-1.0));
        assert!(panel.status().starts_with("error:"), "{}", panel.status());
        assert!(exterior(&panel).is_none());
        assert_eq!(panel.workbench().revision(), 0);

        commit(&mut panel, EXTERIOR_IOR_KEY, ActionValue::float(0.0));
        assert!(panel.status().starts_with("error:"), "{}", panel.status());
        assert!(exterior(&panel).is_none());

        commit(&mut panel, EXTERIOR_IOR_KEY, ActionValue::float(2.0));
        assert_eq!(exterior_ior(&panel), Some(2.0));
        assert_eq!(panel.workbench().revision(), 1);
    }

    #[test]
    fn exterior_edits_are_undoable() {
        let mut panel = panel();
        activate(&mut panel, EXTERIOR_DECLARE_KEY);
        activate(&mut panel, EXTERIOR_IOR_UP_KEY);
        assert!((exterior_ior(&panel).expect("declared") - 1.51).abs() < 1e-6);
        assert_eq!(panel.workbench().revision(), 2);

        activate(&mut panel, UNDO_KEY);
        assert!((exterior_ior(&panel).expect("declared") - 1.5).abs() < 1e-6);
        assert!(exterior(&panel).is_some(), "undo keeps the declaration");
        activate(&mut panel, UNDO_KEY);
        assert!(exterior(&panel).is_none(), "undo removes the declaration");
        let rendered = view_text(&mut panel);
        assert!(rendered.contains("exterior medium: undeclared"), "{rendered}");
    }

    #[test]
    fn layered_costs_are_rendered_from_real_observations() {
        let mut panel = panel();
        let rendered = view_text(&mut panel);
        for (label, _) in LAYERED_COST_RESOURCES {
            assert!(
                rendered.contains(&format!("layered cost {label}: ")),
                "missing {label} row: {rendered}"
            );
        }
        assert!(!rendered.contains("layered costs: unavailable"), "{rendered}");
    }

    #[test]
    fn layered_cost_exceeded_row_is_marked() {
        let mut limited = capable_profile();
        limited.limits.insert(CompileResource::LayeredTransportNodes, 0);
        let mut panel = panel_with_options(single_layer_stack(), limited);
        let rendered = view_text(&mut panel);
        assert!(
            rendered.contains("! layered cost nodes: 17 budget=Exceeded limit=0"),
            "{rendered}"
        );
        // Within-limit rows stay unprefixed.
        assert!(
            rendered.contains("\nlayered cost operations: 3 "),
            "{rendered}"
        );
    }

    #[test]
    fn validation_summary_reports_passed_failed_and_stale() {
        let mut panel = smooth_panel();
        panel.validate().expect("validation runs");
        let rendered = view_text(&mut panel);
        assert!(
            rendered.contains("validation summary: passed (rev 0)"),
            "{rendered}"
        );

        activate(&mut panel, EXTERIOR_DECLARE_KEY);
        assert!(
            panel.validation_is_stale(),
            "an exterior edit stales the stored report"
        );
        let rendered = view_text(&mut panel);
        assert!(
            rendered.contains("validation summary: stale (last passed at rev 0, current rev 1)"),
            "{rendered}"
        );

        let mut failed = smooth_panel();
        let mut options = failed.validation_options().clone();
        options.exterior_ior = 5.0;
        failed.set_validation_options(options);
        failed.validate().expect("validation runs");
        let rendered = view_text(&mut failed);
        assert!(
            rendered.contains("validation summary: FAILED (rev 0) - codes: ior_mismatch"),
            "{rendered}"
        );

        let mut fresh = smooth_panel();
        let rendered = view_text(&mut fresh);
        assert!(
            rendered.contains("validation summary: not run"),
            "{rendered}"
        );
    }

    #[test]
    fn layered_cost_rows_carry_budget_status() {
        let mut panel = panel();
        let rendered = view_text(&mut panel);
        assert!(
            rendered.contains("layered cost operations: 3 budget=not_reported"),
            "{rendered}"
        );
        assert!(
            rendered.contains("layered cost nodes: 17 budget=not_reported"),
            "{rendered}"
        );

        let mut limited = capable_profile();
        for resource in [
            CompileResource::LayeredTransportOperations,
            CompileResource::LayeredTransportNodes,
        ] {
            limited.limits.insert(resource, 1_024);
        }
        let mut bounded = panel_with_options(single_layer_stack(), limited);
        let rendered = view_text(&mut bounded);
        assert!(
            rendered.contains("layered cost operations: 3 budget=WithinLimit limit=1024"),
            "{rendered}"
        );
        assert!(
            rendered.contains("layered cost nodes: 17 budget=WithinLimit limit=1024"),
            "{rendered}"
        );
    }

    #[test]
    fn layered_costs_are_unavailable_when_the_preview_has_none() {
        let mut wide = LayerStack::new("wide", "material", surface(4, 99)).expect("valid stack");
        for index in 0..16 {
            wide.add_bottom_layer(layer(
                &format!("layer{index}"),
                4,
                100 + index as u64,
                1.5,
                1.0,
                [0.0; 3],
                0.0,
            ))
            .expect("add wide layer");
        }
        let mut panel = panel_with_options(wide, capable_profile());
        let rendered = view_text(&mut panel);
        assert!(rendered.contains("admitted=false"), "{rendered}");
        assert!(
            rendered.contains("source blocker: version=1 stage=ResponseBody code=SourceTooLarge"),
            "{rendered}"
        );
        // Unobserved costs are labelled, never fabricated as numbers.
        assert!(
            rendered.contains("layered cost operations: unknown budget=not_reported"),
            "{rendered}"
        );

        // A constrained but unmeasured resource reports Unverified, not a number.
        let mut with_limits = capable_profile();
        for (_, resource) in LAYERED_COST_RESOURCES {
            with_limits.limits.insert(resource, 1_024);
        }
        let mut wide = LayerStack::new("wide", "material", surface(4, 99)).expect("valid stack");
        for index in 0..16 {
            wide.add_bottom_layer(layer(
                &format!("layer{index}"),
                4,
                100 + index as u64,
                1.5,
                1.0,
                [0.0; 3],
                0.0,
            ))
            .expect("add wide layer");
        }
        let mut measured = panel_with_options(wide, with_limits);
        let rendered = view_text(&mut measured);
        assert!(
            rendered.contains("layered cost nodes: unknown budget=Unverified limit=1024"),
            "{rendered}"
        );

        let lines = layered_cost_lines(
            &BTreeMap::new(),
            &[],
            Some("source blocker SourceTooLarge: wide".to_owned()),
            None,
            true,
        );
        assert_eq!(
            lines,
            vec!["layered costs: unavailable (source blocker SourceTooLarge: wide)"]
        );
        let lines = layered_cost_lines(
            &BTreeMap::new(),
            &[],
            None,
            Some("MissingCapability: target lacks OrderedLayer".to_owned()),
            true,
        );
        assert_eq!(
            lines,
            vec![
                "layered costs: unavailable (MissingCapability: target lacks OrderedLayer)"
            ]
        );
        let lines = layered_cost_lines(&BTreeMap::new(), &[], None, None, false);
        assert_eq!(
            lines,
            vec!["layered costs: unavailable (no layered transport accounted for this preview)"]
        );
    }

    #[test]
    fn spectral_action_keys_switch_the_film_mode_through_undo_and_redo() {
        let mut panel = panel();
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::ThreeChannel
        );
        let before = view_text(&mut panel);
        assert!(
            before.contains("spectral film: three-channel"),
            "the panel must expose the current mode:\n{before}"
        );

        // The toggle is a real stack edit: it bumps the revision and shows up
        // in the status line and the rendered row.
        let revision = panel.draft_revision();
        activate(&mut panel, "material:spectral:toggle");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::Spectral
        );
        assert!(panel.draft_revision() > revision);
        assert!(
            panel.status().contains("spectral film: spectral"),
            "{}",
            panel.status()
        );
        let toggled = view_text(&mut panel);
        assert!(toggled.contains("spectral film: spectral"), "{toggled}");
        assert_ne!(before, toggled);

        // The explicit keys select a mode directly and stay idempotent.
        activate(&mut panel, "material:spectral:three-channel");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::ThreeChannel
        );
        assert!(view_text(&mut panel).contains("spectral film: three-channel"));
        activate(&mut panel, "material:spectral:spectral");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::Spectral
        );

        // Both edits live in the workbench history.
        activate(&mut panel, "material:undo");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::ThreeChannel
        );
        activate(&mut panel, "material:undo");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::Spectral
        );
        assert!(view_text(&mut panel).contains("spectral film: spectral"));
        activate(&mut panel, "material:redo");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::ThreeChannel
        );
        activate(&mut panel, "material:redo");
        assert_eq!(
            panel.layer_stack().expect("stack").film_spectrum(),
            FilmSpectrum::Spectral
        );
    }

    #[test]
    fn preset_row_lists_the_whole_catalogue() {
        let mut panel = panel();
        let text = view_text(&mut panel);
        assert!(
            text.contains("preset: automotive_paint | brushed_metal | frosted_glass | car_paint_flakes | skin_like | snow"),
            "preset row text: {text}"
        );
        let view = panel.build().expect("panel builds");
        for preset in MaterialPreset::ALL {
            let key = preset_key(preset);
            assert!(
                view.bindings
                    .iter()
                    .any(|(bound, trigger)| *bound == key && *trigger == UiTrigger::Activate),
                "{key} must be an Activate binding"
            );
        }
    }

    #[test]
    fn activating_a_preset_replaces_the_stack_in_one_undoable_edit() {
        let mut panel = panel();
        let before = panel.layer_stack().expect("stack");
        assert_eq!(before.layer_count(), 1);
        let revision = panel.workbench.revision();

        activate(&mut panel, "material:preset:brushed_metal");

        let loaded = panel.layer_stack().expect("stack");
        assert_eq!(loaded.name(), "brushed_metal");
        assert_eq!(loaded.layer_count(), 4);
        assert!(
            panel.workbench.is_dirty(),
            "a preset load marks the panel dirty"
        );
        assert_eq!(panel.workbench.revision(), revision + 1);
        assert!(
            panel.status.contains("loaded preset brushed_metal"),
            "status: {}",
            panel.status
        );
        assert!(panel.status.contains("4 layers"), "status: {}", panel.status);

        activate(&mut panel, UNDO_KEY);
        let restored = panel.layer_stack().expect("stack");
        assert_eq!(restored.layer_count(), 1, "undo restores the single layer");
        assert_eq!(restored.name(), before.name());
    }

    #[test]
    fn activating_a_preset_keeps_the_declared_exterior_and_film_mode() {
        let mut panel = panel();
        activate(&mut panel, "material:preset:frosted_glass");
        let stack = panel.layer_stack().expect("stack");
        assert!(stack.exterior_medium().is_some(), "glass declares exterior");
        assert_eq!(stack.film_spectrum(), FilmSpectrum::ThreeChannel);
        assert!(panel.status.contains("film three-channel"));

        activate(&mut panel, "material:preset:automotive_paint");
        let stack = panel.layer_stack().expect("stack");
        assert_eq!(stack.film_spectrum(), FilmSpectrum::Spectral);
        assert!(stack.exterior_medium().is_none(), "paint keeps vacuum");
    }

    #[test]
    fn unknown_preset_target_is_rejected_without_panicking() {
        let mut panel = panel();
        let before = panel.layer_stack().expect("stack").clone();
        let error = panel
            .event("material:preset:not_a_preset", &UiEvent::Activate)
            .expect_err("an unknown preset tag is not a target");
        assert!(error.contains("unknown material panel target"), "{error}");
        assert_eq!(panel.layer_stack().expect("stack"), before);
        let error = panel
            .event("material:preset:", &UiEvent::Activate)
            .expect_err("an empty preset tag is not a target");
        assert!(error.contains("unknown material panel target"), "{error}");
    }

    #[test]
    fn preset_target_reports_a_wrong_event_in_the_status_line() {
        let mut panel = panel();
        let before = panel.layer_stack().expect("stack").clone();
        panel
            .event("material:preset:snow", &UiEvent::Commit {
                value: ActionValue::text("x").expect("valid text value"),
            })
            .expect("a wrong event is reported, not raised");
        assert!(
            panel.status.contains("expected Activate"),
            "status: {}",
            panel.status
        );
        assert_eq!(panel.layer_stack().expect("stack"), before);
    }
}
