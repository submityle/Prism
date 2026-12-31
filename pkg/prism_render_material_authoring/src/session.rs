//! Transactional editor-facing authoring loop for MaterialX documents.

use std::fmt;

use prism_render_material::optical::MediumScattering;
use prism_render_material::spectral::FilmSpectrum;

use crate::{
    export_materialx, parse_materialx, validate_document, AuthoringError, Connection, Document,
    ExteriorMedium, Input, LayerParameter, LayerParameterValue, LayerSpec, LayerStack,
    LayerStackError, MaterialPreset, SurfaceIdentity, TypedValue,
};

/// One validated layer-stack mutation an editor can apply to an authored document.
///
/// The session document must contain exactly one `prism_layer_stack` element.
/// Layer order is top-to-bottom: index `0` is the topmost layer and
/// `index == stack.layer_count()` appends a new bottommost layer.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerStackEdit {
    /// Replace the static substrate surface identity below the bottom layer.
    SetSubstrate {
        /// New substrate surface identity.
        substrate: SurfaceIdentity,
    },
    /// Insert a layer at a top-to-bottom index.
    InsertLayer {
        /// Top-to-bottom insertion index; `0` is topmost and
        /// `layer_count()` appends at the bottom.
        index: usize,
        /// Complete validated layer specification.
        layer: LayerSpec,
    },
    /// Remove the layer with the given stable identity.
    RemoveLayer {
        /// Stable layer identity.
        id: String,
    },
    /// Swap two layer positions.
    SwapLayers {
        /// First top-to-bottom layer index.
        first: usize,
        /// Second top-to-bottom layer index.
        second: usize,
    },
    /// Move the layer at `from` so it ends up at index `to`.
    MoveLayer {
        /// Current top-to-bottom layer index.
        from: usize,
        /// Destination top-to-bottom layer index.
        to: usize,
    },
    /// Declare, replace or clear the exterior medium of the whole stack.
    ///
    /// `None` restores the legacy implicit vacuum (no exterior constant, no
    /// interface-ratio change, unchanged lowered program hash).
    SetExteriorMedium {
        /// Validated exterior medium, or `None` to clear the declaration.
        exterior: Option<ExteriorMedium>,
    },
    /// Select the film evaluation mode of the whole stack.
    ///
    /// This is an authoring/code-generation choice, not an IR change: it
    /// participates in undo/redo and dirty tracking but leaves the lowered
    /// optical program and its hash unchanged.
    SetFilmSpectrum {
        /// Film evaluation mode to apply.
        spectrum: FilmSpectrum,
    },
    /// Replace the whole layer stack with a built-in AAA preset.
    ///
    /// This is the only edit that rewrites every layer, the substrate, the
    /// exterior medium and the film mode at once. It still goes through the
    /// shared validating path — the preset stack is built through the public
    /// authoring API and re-validated before it replaces the document — so a
    /// preset load is a single undoable step that can never leave a partially
    /// applied stack behind.
    ApplyPreset {
        /// Preset to load.
        preset: MaterialPreset,
    },
    /// Set one validated parameter on a layer.
    SetParameter {
        /// Stable layer identity.
        layer: String,
        /// Parameter to assign.
        parameter: LayerParameter,
        /// Complete typed parameter value.
        value: LayerParameterValue,
    },
    /// Set or clear the isotropic single-scatter strength of a layer medium.
    ///
    /// Scattering is deliberately not a [`LayerParameter`]: the authored
    /// parameter set is frozen for document compatibility, so the value is
    /// carried by the optional `medium_scattering` layer input instead. A
    /// `Some` value with `sigma_s == 0` normalizes to `None`, which removes the
    /// input and restores the bit-identical absorption-only program hash.
    SetMediumScattering {
        /// Stable layer identity.
        layer: String,
        /// Isotropic scattering strength, or `None` to clear it.
        scattering: Option<MediumScattering>,
    },
}

impl LayerStackEdit {
    /// Convenience constructor for inserting a new topmost layer (index `0`).
    #[must_use]
    pub const fn insert_top(layer: LayerSpec) -> Self {
        Self::InsertLayer { index: 0, layer }
    }

    /// Convenience constructor for removing a layer by stable identity.
    #[must_use]
    pub fn remove(id: impl Into<String>) -> Self {
        Self::RemoveLayer { id: id.into() }
    }

    /// Convenience constructor for loading a built-in preset.
    #[must_use]
    pub const fn preset(preset: MaterialPreset) -> Self {
        Self::ApplyPreset { preset }
    }
}

/// One validated mutation an editor can apply to an authored document.
#[derive(Clone, Debug, PartialEq)]
pub enum AuthoringEdit {
    /// Set or create a node input literal.
    SetInputValue {
        /// Owning nodegraph.
        graph: String,
        /// Node name within the graph.
        node: String,
        /// Input name.
        input: String,
        /// Complete typed value.
        value: TypedValue,
    },
    /// Replace a node input with a graph connection.
    SetInputConnection {
        /// Owning nodegraph.
        graph: String,
        /// Node name within the graph.
        node: String,
        /// Input name.
        input: String,
        /// New connection.
        connection: Connection,
    },
    /// Remove a literal, default, or connection from a node input.
    ClearInput {
        /// Owning nodegraph.
        graph: String,
        /// Node name within the graph.
        node: String,
        /// Input name.
        input: String,
    },
    /// Change one non-structural node attribute.
    SetNodeAttribute {
        /// Owning nodegraph.
        graph: String,
        /// Node name within the graph.
        node: String,
        /// Attribute key.
        key: String,
        /// Attribute value.
        value: String,
    },
    /// Rename a node and update every local connection that targets it.
    RenameNode {
        /// Owning nodegraph.
        graph: String,
        /// Existing node name.
        from: String,
        /// New node name.
        to: String,
    },
    /// Edit the document's single layer stack atomically.
    LayerStack {
        /// Layer-stack mutation to apply.
        edit: LayerStackEdit,
    },
}

impl AuthoringEdit {
    /// Wraps one layer-stack edit as an [`AuthoringEdit`].
    #[must_use]
    pub const fn layer_stack(edit: LayerStackEdit) -> Self {
        Self::LayerStack { edit }
    }
}

/// A failed editor mutation.
#[derive(Clone, Debug, PartialEq)]
pub enum AuthoringEditError {
    /// The edit would produce an invalid MaterialX document.
    Authoring(AuthoringError),
    /// The requested graph, node, input, or attribute target does not exist.
    InvalidTarget(String),
    /// The monotonic document revision cannot be represented.
    RevisionOverflow(u64),
    /// The edit was rejected by the layer-stack contract.
    LayerStack(LayerStackError),
}

impl fmt::Display for AuthoringEditError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Authoring(error) => error.fmt(formatter),
            Self::InvalidTarget(target) => write!(formatter, "invalid authoring target '{target}'"),
            Self::RevisionOverflow(revision) => {
                write!(
                    formatter,
                    "authoring revision {revision} cannot be incremented"
                )
            }
            Self::LayerStack(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for AuthoringEditError {}

impl From<AuthoringError> for AuthoringEditError {
    fn from(error: AuthoringError) -> Self {
        Self::Authoring(error)
    }
}

impl From<LayerStackError> for AuthoringEditError {
    fn from(error: LayerStackError) -> Self {
        Self::LayerStack(error)
    }
}

/// Validated, undoable MaterialX authoring state.
#[derive(Clone, Debug)]
pub struct AuthoringSession {
    document: Document,
    revision: u64,
    undo: Vec<Document>,
    redo: Vec<Document>,
}

impl AuthoringSession {
    /// Open and validate a MaterialX source document.
    pub fn open(source: &str) -> Result<Self, AuthoringError> {
        Self::from_document(parse_materialx(source)?)
    }

    /// Adopt an already parsed document after validating its contracts.
    pub fn from_document(document: Document) -> Result<Self, AuthoringError> {
        validate_document(&document)?;
        Ok(Self {
            document,
            revision: 0,
            undo: Vec::new(),
            redo: Vec::new(),
        })
    }

    /// Borrow the current validated document.
    #[must_use]
    pub fn document(&self) -> &Document {
        &self.document
    }

    /// Return the monotonic authoring revision.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Export the current state in deterministic MaterialX XML form.
    #[must_use]
    pub fn export(&self) -> String {
        export_materialx(&self.document)
    }

    /// Extract the document's single layer stack, if it has exactly one.
    ///
    /// Fails with [`LayerStackError::MissingStack`] or
    /// [`LayerStackError::MultipleStacks`] when the document does not contain
    /// exactly one `prism_layer_stack` element.
    pub fn layer_stack(&self) -> Result<LayerStack, LayerStackError> {
        LayerStack::from_document(&self.document)
    }

    /// Apply one layer-stack edit atomically through the same revision and
    /// undo/redo history as [`Self::apply`].
    pub fn apply_layer_stack(&mut self, edit: LayerStackEdit) -> Result<u64, AuthoringEditError> {
        self.apply(AuthoringEdit::layer_stack(edit))
    }

    /// Apply one edit atomically. Failed edits leave the session unchanged.
    pub fn apply(&mut self, edit: AuthoringEdit) -> Result<u64, AuthoringEditError> {
        let mut next = self.document.clone();
        apply_edit(&mut next, edit)?;
        validate_document(&next)?;
        if next == self.document {
            return Ok(self.revision);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(AuthoringEditError::RevisionOverflow(self.revision))?;
        self.undo.push(self.document.clone());
        self.redo.clear();
        self.document = next;
        self.revision = revision;
        Ok(revision)
    }

    /// Undo the last successful edit.
    pub fn undo(&mut self) -> Result<bool, AuthoringEditError> {
        let Some(previous) = self.undo.pop() else {
            return Ok(false);
        };
        let current = std::mem::replace(&mut self.document, previous);
        validate_document(&self.document)?;
        self.redo.push(current);
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or(AuthoringEditError::RevisionOverflow(self.revision))?;
        Ok(true)
    }

    /// Redo the last undone edit.
    pub fn redo(&mut self) -> Result<bool, AuthoringEditError> {
        let Some(next) = self.redo.pop() else {
            return Ok(false);
        };
        let current = std::mem::replace(&mut self.document, next);
        validate_document(&self.document)?;
        self.undo.push(current);
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or(AuthoringEditError::RevisionOverflow(self.revision))?;
        Ok(true)
    }
}

fn apply_edit(document: &mut Document, edit: AuthoringEdit) -> Result<(), AuthoringEditError> {
    match edit {
        AuthoringEdit::LayerStack { edit } => apply_layer_stack_edit(document, edit)?,
        AuthoringEdit::SetInputValue {
            graph,
            node,
            input,
            value,
        } => {
            let target = node_mut(document, &graph, &node)?;
            let slot_index = target
                .inputs
                .iter()
                .position(|candidate| candidate.name == input);
            let slot_index = slot_index.unwrap_or_else(|| {
                target.inputs.push(Input {
                    name: input.clone(),
                    type_name: Some(value.type_name.clone()),
                    value: None,
                    connection: None,
                    attributes: Default::default(),
                });
                target.inputs.len() - 1
            });
            let slot = &mut target.inputs[slot_index];
            if let Some(expected) = slot.type_name.as_deref()
                && expected != value.type_name
            {
                return Err(AuthoringEditError::InvalidTarget(format!(
                    "input '{graph}::{node}.{input}' expects type '{expected}'"
                )));
            }
            slot.type_name = Some(value.type_name.clone());
            slot.value = Some(value);
            slot.connection = None;
            slot.attributes.remove("default");
        }
        AuthoringEdit::SetInputConnection {
            graph,
            node,
            input,
            connection,
        } => {
            let target = node_mut(document, &graph, &node)?;
            let slot = target
                .inputs
                .iter_mut()
                .find(|candidate| candidate.name == input)
                .ok_or_else(|| {
                    AuthoringEditError::InvalidTarget(format!(
                        "input '{graph}::{node}.{input}' does not exist"
                    ))
                })?;
            slot.value = None;
            slot.connection = Some(connection);
            slot.attributes.remove("default");
        }
        AuthoringEdit::ClearInput { graph, node, input } => {
            let target = node_mut(document, &graph, &node)?;
            let slot = target
                .inputs
                .iter_mut()
                .find(|candidate| candidate.name == input)
                .ok_or_else(|| {
                    AuthoringEditError::InvalidTarget(format!(
                        "input '{graph}::{node}.{input}' does not exist"
                    ))
                })?;
            slot.value = None;
            slot.connection = None;
            slot.attributes.remove("default");
        }
        AuthoringEdit::SetNodeAttribute {
            graph,
            node,
            key,
            value,
        } => {
            if key.is_empty()
                || matches!(
                    key.as_str(),
                    "name" | "type" | "value" | "nodename" | "nodegraph" | "output"
                )
            {
                return Err(AuthoringEditError::InvalidTarget(format!(
                    "attribute '{key}' is structural"
                )));
            }
            node_mut(document, &graph, &node)?
                .attributes
                .insert(key, value);
        }
        AuthoringEdit::RenameNode { graph, from, to } => {
            if to.is_empty() {
                return Err(AuthoringEditError::InvalidTarget(
                    "node name cannot be empty".to_owned(),
                ));
            }
            let target = document
                .nodegraphs
                .iter_mut()
                .find(|candidate| candidate.name == graph)
                .ok_or_else(|| invalid_graph(&graph))?;
            if target.nodes.iter().any(|candidate| candidate.name == to) {
                return Err(AuthoringEditError::InvalidTarget(format!(
                    "node '{graph}::{to}' already exists"
                )));
            }
            let node = target
                .nodes
                .iter_mut()
                .find(|candidate| candidate.name == from)
                .ok_or_else(|| invalid_node(&graph, &from))?;
            node.name = to.clone();
            for candidate in &mut target.nodes {
                for input in &mut candidate.inputs {
                    if let Some(connection) = &mut input.connection
                        && connection.nodegraph.is_none()
                        && connection.node.as_deref() == Some(from.as_str())
                    {
                        connection.node = Some(to.clone());
                    }
                }
            }
            for output in &mut target.outputs {
                if let Some(connection) = &mut output.connection
                    && connection.nodegraph.is_none()
                    && connection.node.as_deref() == Some(from.as_str())
                {
                    connection.node = Some(to.clone());
                }
            }
        }
    }
    Ok(())
}

fn apply_layer_stack_edit(
    document: &mut Document,
    edit: LayerStackEdit,
) -> Result<(), AuthoringEditError> {
    // Everything below mutates only the staged copy; any error leaves both the
    // document and the caller's session untouched.
    let mut stack = LayerStack::from_document(document)?;
    match edit {
        LayerStackEdit::SetSubstrate { substrate } => stack.set_substrate(substrate)?,
        LayerStackEdit::InsertLayer { index, layer } => stack.insert_layer(index, layer)?,
        LayerStackEdit::RemoveLayer { id } => {
            stack.remove_layer(&id)?;
        }
        LayerStackEdit::SwapLayers { first, second } => stack.swap_layers(first, second)?,
        LayerStackEdit::MoveLayer { from, to } => stack.move_layer(from, to)?,
        LayerStackEdit::SetExteriorMedium { exterior } => match exterior {
            Some(exterior) => stack.set_exterior_medium(exterior)?,
            None => stack.clear_exterior_medium(),
        },
        LayerStackEdit::SetFilmSpectrum { spectrum } => stack.set_film_spectrum(spectrum),
        LayerStackEdit::ApplyPreset { preset } => stack = preset.build()?,
        LayerStackEdit::SetParameter {
            layer,
            parameter,
            value,
        } => stack.set_parameter(&layer, parameter, value)?,
        LayerStackEdit::SetMediumScattering { layer, scattering } => {
            stack.set_medium_scattering(&layer, scattering)?;
        }
    }
    stack.validate()?;
    stack.apply_to_document(document)?;
    Ok(())
}

fn node_mut<'a>(
    document: &'a mut Document,
    graph: &str,
    node: &str,
) -> Result<&'a mut crate::Node, AuthoringEditError> {
    let graph = document
        .nodegraphs
        .iter_mut()
        .find(|candidate| candidate.name == graph)
        .ok_or_else(|| invalid_graph(graph))?;
    graph
        .nodes
        .iter_mut()
        .find(|candidate| candidate.name == node)
        .ok_or_else(|| invalid_node(&graph.name, node))
}

fn invalid_graph(graph: &str) -> AuthoringEditError {
    AuthoringEditError::InvalidTarget(format!("nodegraph '{graph}' does not exist"))
}

fn invalid_node(graph: &str, node: &str) -> AuthoringEditError {
    AuthoringEditError::InvalidTarget(format!("node '{graph}::{node}' does not exist"))
}
