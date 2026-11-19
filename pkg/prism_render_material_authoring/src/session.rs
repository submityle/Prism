//! Transactional editor-facing authoring loop for MaterialX documents.

use std::fmt;

use crate::{
    export_materialx, parse_materialx, validate_document, AuthoringError, Connection, Document,
    Input, TypedValue,
};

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
}

impl fmt::Display for AuthoringEditError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Authoring(error) => error.fmt(formatter),
            Self::InvalidTarget(target) => write!(formatter, "invalid authoring target '{target}'"),
            Self::RevisionOverflow(revision) => {
                write!(formatter, "authoring revision {revision} cannot be incremented")
            }
        }
    }
}

impl std::error::Error for AuthoringEditError {}

impl From<AuthoringError> for AuthoringEditError {
    fn from(error: AuthoringError) -> Self {
        Self::Authoring(error)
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
        AuthoringEdit::SetInputValue {
            graph,
            node,
            input,
            value,
        } => {
            let target = node_mut(document, &graph, &node)?;
            let slot_index = target.inputs.iter().position(|candidate| candidate.name == input);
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
