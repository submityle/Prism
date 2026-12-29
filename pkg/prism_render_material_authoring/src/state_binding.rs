//! State-driven layer parameter bindings.
//!
//! [`MaterialStateGraph`] already replays a material state (wetness, snow,
//! temperature, …) as a sampled value block. This module is the missing edge
//! between that block and the authoring IR: a [`StateBinding`] names one scalar
//! [`LayerParameter`] of one [`LayerStack`] layer and the value range it should
//! travel over, and [`StateBindingSet::apply`] turns a sampled state into a
//! *derived* layer stack.
//!
//! # Why a binding is a static range, not an expression
//!
//! A binding is `(kind, layer, parameter, range)` — deliberately data, not a
//! node graph. It is persisted in the material document, hashed by
//! [`StateBindingSet::content_hash`], and resolved by one documented formula, so
//! an authoring tool can show exactly what a state edit will do without
//! re-implementing the mapping. Anything richer (curves, per-channel splines)
//! would need its own evaluation contract and is out of scope.
//!
//! # Mapping
//!
//! A state value is first normalized to the *kind's* own accepted range
//! ([`MaterialStateKind::range`]: `0..=1` for every normalized kind,
//! `-273.15..=10000` °C for [`MaterialStateKind::Temperature`]), then that
//! fraction is mapped linearly onto the binding's `range.0..=range.1`:
//!
//! ```text
//! clamped  = value.clamp(kind_min, kind_max)
//! fraction = (clamped - kind_min) / (kind_max - kind_min)
//! resolved = range.0 + (range.1 - range.0) * fraction
//! ```
//!
//! The kind range is the *only* clamp. The authoring state block cannot hold an
//! out-of-range value (`MaterialStateValues` validates every component on
//! construction), so the clamp is a defensive invariant rather than a silent
//! correction; [`StateBinding::resolve`] is public precisely so that the
//! saturated behaviour is testable with a raw value.
//!
//! `range.0 == range.1` is allowed and yields that constant: it is how an author
//! pins a parameter to a fixed value that still participates in the state
//! contract (and therefore in the content hash).
//!
//! # Rejected parameters
//!
//! Two parameter classes are refused at construction instead of being accepted
//! and then quietly ignored:
//!
//! * **non-scalar** parameters ([`LayerParameter::SurfaceSchema`],
//!   [`LayerParameter::SurfaceContentHash`], [`LayerParameter::MediumAbsorption`])
//!   have no single `f32` to drive;
//! * **dynamic** parameters ([`LayerParameter::is_dynamic`], for example
//!   [`LayerParameter::InterfaceRoughness`]) are runtime-overridden after
//!   publication, so a baked binding would be silently shadowed. A binding set
//!   that cannot be honoured is an authoring error, not a no-op.
//!
//! That leaves the static scalars — anisotropy, rotation, film IOR and film
//! thickness — which is exactly the set whose change rebuilds the emitted
//! program, i.e. the set a state graph can drive without contradicting the
//! runtime override catalogue.
//!
//! # XML shape
//!
//! ```xml
//! <prism_state_bindings version="1">
//!   <prism_state_binding kind="wetness" layer="0" parameter="film_thickness" min="0" max="200" />
//! </prism_state_bindings>
//! ```
//!
//! [`StateBindingSet::from_xml`] treats the document as untrusted: the UTF-8
//! byte length is bounded by [`MAX_STATE_BINDINGS_XML_BYTES`] before anything is
//! parsed, unknown kinds and parameters are rejected *by name*, and duplicate
//! `(layer, parameter)` targets, missing/duplicate set elements and
//! out-of-descriptor ranges are all typed errors.

use std::collections::BTreeMap;
use std::fmt;

use prism_render_material::state_graph::{
    MaterialStateGraph, MaterialStateKind, MaterialStateValues,
};

use crate::layer_stack::{LayerParameter, LayerParameterValue, LayerStack};
use crate::{export_materialx, parse_materialx, Document, DocumentElement};

/// Maximum number of bindings in one [`StateBindingSet`].
///
/// The bound is enforced by [`StateBindingSet::push`] and by the parser before
/// any child is decoded, so a document cannot make the set grow past it. A
/// realistic material binds a handful of parameters; `64` leaves room for a
/// full state catalog over several layers while keeping the linear
/// [`StateBindingSet::apply`] walk and the XML payload bounded.
pub const MAX_STATE_BINDINGS: usize = 64;

/// MaterialX category of the binding-set extension element.
pub const STATE_BINDINGS_CATEGORY: &str = "prism_state_bindings";

/// MaterialX category of one binding child.
pub const STATE_BINDING_CATEGORY: &str = "prism_state_binding";

/// Version of the MaterialX state-binding extension schema.
pub const STATE_BINDINGS_VERSION: u32 = 1;

/// Maximum UTF-8 byte length of a document accepted by
/// [`StateBindingSet::from_xml`].
///
/// Same spirit as `MAX_LAYER_STACK_XML_BYTES`: the check reads only the borrowed
/// length, so an untrusted payload is rejected in constant time before the
/// parser copies it into a document tree. Sixty-four bindings are well under a
/// kilobyte, so one mebibyte is generous headroom for hand-written formatting.
pub const MAX_STATE_BINDINGS_XML_BYTES: usize = 1_048_576;

/// Version byte mixed into [`StateBindingSet::content_hash`].
const HASH_SCHEMA_VERSION: u8 = 1;

/// One binding: drive `parameter` of layer `layer` over `range` from `kind`.
///
/// Two bindings with the same `(layer, parameter)` target the same scalar and
/// are therefore rejected by [`StateBindingSet::push`]; everything else about a
/// binding is independent, so the same kind may drive several parameters and
/// several layers, and the same parameter of different layers may be driven by
/// different kinds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StateBinding {
    kind: MaterialStateKind,
    layer: usize,
    parameter: LayerParameter,
    range: (f32, f32),
}

impl StateBinding {
    /// Creates a binding, rejecting targets a baked binding cannot honour.
    ///
    /// # Errors
    ///
    /// * [`StateBindingError::NonScalarParameter`] when `parameter` is not a
    ///   `float` parameter of the layer interface;
    /// * [`StateBindingError::DynamicParameter`] when the parameter belongs to
    ///   the runtime override catalogue;
    /// * [`StateBindingError::InvalidRange`] when either bound is not finite or
    ///   `range.0 > range.1`;
    /// * [`StateBindingError::RangeOutsideDescriptor`] when the range is not
    ///   contained in the parameter's declared descriptor range.
    ///
    /// The non-scalar check runs before the dynamic check because a colour
    /// parameter such as [`LayerParameter::MediumAbsorption`] is both, and the
    /// missing scalar is the more fundamental defect.
    ///
    /// `layer` is only an index into [`LayerStack::layers`] and is *not* checked
    /// here: a binding set is authored against a stack it may be reused with,
    /// and a stale index is reported by [`StateBindingSet::apply`], the point
    /// where the stack is actually known.
    pub fn new(
        kind: MaterialStateKind,
        layer: usize,
        parameter: LayerParameter,
        range: (f32, f32),
    ) -> Result<Self, StateBindingError> {
        let descriptor = parameter.descriptor();
        if descriptor.materialx_type != "float" {
            return Err(StateBindingError::NonScalarParameter { parameter });
        }
        if descriptor.dynamic {
            return Err(StateBindingError::DynamicParameter { parameter });
        }
        if !range.0.is_finite() || !range.1.is_finite() || range.0 > range.1 {
            return Err(StateBindingError::InvalidRange {
                kind,
                layer,
                parameter,
                min: range.0,
                max: range.1,
            });
        }
        if let Some(allowed) = descriptor.range
            && (range.0 < allowed.min || range.1 > allowed.max)
        {
            return Err(StateBindingError::RangeOutsideDescriptor {
                parameter,
                min: range.0,
                max: range.1,
            });
        }
        Ok(Self {
            kind,
            layer,
            parameter,
            range,
        })
    }

    /// State kind driving this binding.
    #[must_use]
    pub const fn kind(&self) -> MaterialStateKind {
        self.kind
    }

    /// Index of the driven layer in [`LayerStack::layers`] (`0` = top).
    #[must_use]
    pub const fn layer(&self) -> usize {
        self.layer
    }

    /// Scalar parameter driven by this binding.
    #[must_use]
    pub const fn parameter(&self) -> LayerParameter {
        self.parameter
    }

    /// Inclusive value range the bound parameter travels over.
    #[must_use]
    pub const fn range(&self) -> (f32, f32) {
        self.range
    }

    /// Resolves one raw state value into the bound parameter's value.
    ///
    /// This is the whole mapping documented on the module: clamp to the kind's
    /// range, normalize to a fraction, then map onto [`Self::range`]. It is
    /// public so the saturated ends are testable without constructing an
    /// out-of-range state block, which [`MaterialStateValues`] never produces.
    ///
    /// A non-finite input cannot occur in a validated state block; it resolves
    /// to the low end of the range instead of propagating a `NaN` into the
    /// parameter.
    #[must_use]
    pub fn resolve(&self, value: f32) -> f32 {
        let (kind_min, kind_max) = self.kind.range();
        let clamped = if value.is_finite() {
            value.clamp(kind_min, kind_max)
        } else {
            kind_min
        };
        // `MaterialStateKind::range` is never empty (`0..1` and
        // `-273.15..10000`), so the span is always positive.
        let fraction = (clamped - kind_min) / (kind_max - kind_min);
        self.range.0 + (self.range.1 - self.range.0) * fraction
    }
}

/// Ordered collection of [`StateBinding`]s with at most one binding per target.
///
/// Insertion order is preserved for iteration and for [`Self::to_xml`], but the
/// set's identity is [`Self::content_hash`], which hashes the bindings in
/// canonical `(layer, parameter)` order and is therefore independent of the
/// order they were pushed in. [`PartialEq`] follows that identity: two sets are
/// equal when they hold the same bindings, even if they were built in a
/// different order.
#[derive(Clone, Debug, Default)]
pub struct StateBindingSet {
    bindings: Vec<StateBinding>,
}

impl PartialEq for StateBindingSet {
    fn eq(&self, other: &Self) -> bool {
        self.bindings.len() == other.bindings.len()
            && self
                .bindings
                .iter()
                .all(|binding| other.bindings.contains(binding))
    }
}

impl StateBindingSet {
    /// Creates an empty set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bindings: Vec::new(),
        }
    }

    /// Appends one binding.
    ///
    /// # Errors
    ///
    /// * [`StateBindingError::DuplicateBinding`] when the same
    ///   `(layer, parameter)` is already bound;
    /// * [`StateBindingError::TooManyBindings`] when the set already holds
    ///   [`MAX_STATE_BINDINGS`] entries.
    pub fn push(&mut self, binding: StateBinding) -> Result<(), StateBindingError> {
        if self
            .bindings
            .iter()
            .any(|existing| existing.layer == binding.layer && existing.parameter == binding.parameter)
        {
            return Err(StateBindingError::DuplicateBinding {
                layer: binding.layer,
                parameter: binding.parameter,
            });
        }
        if self.bindings.len() >= MAX_STATE_BINDINGS {
            return Err(StateBindingError::TooManyBindings {
                count: self.bindings.len() + 1,
                max: MAX_STATE_BINDINGS,
            });
        }
        self.bindings.push(binding);
        Ok(())
    }

    /// Removes and returns the binding for `(layer, parameter)`.
    pub fn remove(&mut self, layer: usize, parameter: LayerParameter) -> Option<StateBinding> {
        let index = self
            .bindings
            .iter()
            .position(|binding| binding.layer == layer && binding.parameter == parameter)?;
        Some(self.bindings.remove(index))
    }

    /// Iterates the bindings in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &StateBinding> {
        self.bindings.iter()
    }

    /// Number of bindings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    /// Returns `true` when no binding is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// FNV-1a content hash over a canonical encoding of the set.
    ///
    /// The encoding hashes the schema version byte, the binding count, and then
    /// every binding in `(layer, parameter)` order as `(kind tag, layer,
    /// parameter name, range start bits, range end bits)`. Consequences:
    ///
    /// * two sets with the same bindings hash equally regardless of `push`
    ///   order;
    /// * changing a kind, a target layer, a target parameter or either range
    ///   bound changes the hash (floats are hashed by bit pattern, so `1.0` and
    ///   `1.0 + 1e-7` differ);
    /// * the hash is fixed forever: no randomized seed, no native endianness.
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut ordered: Vec<&StateBinding> = self.bindings.iter().collect();
        ordered.sort_by_key(|binding| (binding.layer, binding.parameter));
        let mut hasher = Fnv1a::new();
        hasher.byte(HASH_SCHEMA_VERSION);
        hasher.usize(self.bindings.len());
        for binding in ordered {
            hasher.byte(binding.kind.tag());
            hasher.usize(binding.layer);
            hasher.text(binding.parameter.name());
            hasher.f32(binding.range.0);
            hasher.f32(binding.range.1);
        }
        hasher.finish()
    }

    /// Resolves every binding against `values`.
    ///
    /// The result is sorted by `(layer, parameter)` so the order does not depend
    /// on how the set was authored, and it is unique per target because
    /// [`Self::push`] rejects duplicates.
    #[must_use]
    pub fn values_for(
        &self,
        values: &MaterialStateValues,
    ) -> Vec<((usize, LayerParameter), f32)> {
        let mut resolved: Vec<((usize, LayerParameter), f32)> = self
            .bindings
            .iter()
            .map(|binding| {
                (
                    (binding.layer, binding.parameter),
                    binding.resolve(values.get(binding.kind)),
                )
            })
            .collect();
        resolved.sort_by_key(|(target, _)| *target);
        resolved
    }

    /// Returns a copy of `stack` with every bound parameter driven by `values`.
    ///
    /// Pure: the argument is cloned and never mutated, so a failed apply leaves
    /// the caller's stack untouched. Every resolved value is committed through
    /// [`LayerStack::set_parameter`], which re-validates it against the
    /// parameter's descriptor; the binding range is already inside that
    /// descriptor range, so a rejection here means the stack and the binding set
    /// disagree and is surfaced rather than skipped.
    ///
    /// # Errors
    ///
    /// * [`StateBindingError::MissingLayer`] when a binding indexes a layer the
    ///   stack no longer has (the stack was edited after the set was authored);
    /// * [`StateBindingError::RejectedValue`] when the stack rejects a resolved
    ///   value.
    pub fn apply(
        &self,
        stack: &LayerStack,
        values: &MaterialStateValues,
    ) -> Result<LayerStack, StateBindingError> {
        let mut driven = stack.clone();
        for ((layer, parameter), value) in self.values_for(values) {
            let count = driven.layers().len();
            if layer >= count {
                return Err(StateBindingError::MissingLayer { layer, count });
            }
            let layer_id = driven.layers()[layer].id().to_owned();
            driven
                .set_parameter(&layer_id, parameter, LayerParameterValue::Scalar(value))
                .map_err(|error| StateBindingError::RejectedValue {
                    layer,
                    parameter,
                    reason: error.to_string(),
                })?;
        }
        Ok(driven)
    }

    /// Serializes the set as a MaterialX document holding one
    /// [`STATE_BINDINGS_CATEGORY`] element.
    ///
    /// The output is deterministic: `export_materialx` writes attributes in
    /// `BTreeMap` order, so a binding renders as `<prism_state_binding
    /// kind="…" layer="…" max="…" min="…" parameter="…" />` and round-trips
    /// through [`Self::from_xml`].
    ///
    /// # Errors
    ///
    /// Returns [`StateBindingError::TooManyBindings`] if the set was grown past
    /// [`MAX_STATE_BINDINGS`] (unreachable through the public `push`, which
    /// bounds the set).
    pub fn to_xml(&self) -> Result<String, StateBindingError> {
        let element = self.to_document_element()?;
        let mut document = Document::default();
        document.elements.push(element);
        Ok(export_materialx(&document))
    }

    /// Parses a MaterialX document and extracts its single binding set.
    ///
    /// The argument is untrusted: its byte length is bounded by
    /// [`MAX_STATE_BINDINGS_XML_BYTES`] before the parser runs, and the element
    /// shape, attribute names, kind/parameter names, layer indices and ranges
    /// are all validated.
    ///
    /// # Errors
    ///
    /// * [`StateBindingError::ByteLimit`] for an oversized document;
    /// * [`StateBindingError::MalformedDocument`] for unparsable XML, an
    ///   unexpected element shape or an unknown attribute;
    /// * [`StateBindingError::MissingBindings`] /
    ///   [`StateBindingError::MultipleBindings`] for the wrong element count;
    /// * [`StateBindingError::UnknownKind`] / [`StateBindingError::UnknownParameter`]
    ///   for a name outside the catalogues;
    /// * [`StateBindingError::DuplicateBinding`] /
    ///   [`StateBindingError::TooManyBindings`] for the set invariants;
    /// * the [`StateBinding::new`] range and parameter-class errors.
    pub fn from_xml(xml: &str) -> Result<Self, StateBindingError> {
        if xml.len() > MAX_STATE_BINDINGS_XML_BYTES {
            return Err(StateBindingError::ByteLimit {
                observed: xml.len(),
                maximum: MAX_STATE_BINDINGS_XML_BYTES,
            });
        }
        let document = parse_materialx(xml).map_err(|error| StateBindingError::MalformedDocument {
            reason: error.to_string(),
        })?;
        Self::from_document(&document)
    }

    /// Extracts the single binding set from an already parsed document.
    ///
    /// # Errors
    ///
    /// See [`Self::from_xml`]; parsing failures are excluded because the
    /// document is already a tree.
    pub fn from_document(document: &Document) -> Result<Self, StateBindingError> {
        let mut found: Option<&DocumentElement> = None;
        let mut count = 0usize;
        for element in &document.elements {
            if element.category == STATE_BINDINGS_CATEGORY {
                count += 1;
                if found.is_none() {
                    found = Some(element);
                }
            }
        }
        match found {
            Some(element) if count == 1 => Self::from_document_element(element),
            Some(_) => Err(StateBindingError::MultipleBindings { count }),
            None => Err(StateBindingError::MissingBindings),
        }
    }

    /// Parses and strictly validates one [`STATE_BINDINGS_CATEGORY`] element.
    ///
    /// # Errors
    ///
    /// See [`Self::from_xml`].
    pub fn from_document_element(
        element: &DocumentElement,
    ) -> Result<Self, StateBindingError> {
        if element.category != STATE_BINDINGS_CATEGORY {
            return Err(StateBindingError::MalformedDocument {
                reason: format!(
                    "expected <{STATE_BINDINGS_CATEGORY}>, found <{}>",
                    element.category
                ),
            });
        }
        if element.name.is_some()
            || element.value.is_some()
            || element.text.is_some()
            || !element.inputs.is_empty()
            || !element.outputs.is_empty()
        {
            return Err(StateBindingError::MalformedDocument {
                reason: "state bindings element must not carry a name, value, text, inputs or \
                         outputs"
                    .to_owned(),
            });
        }
        for key in element.attributes.keys() {
            if key != "version" {
                return Err(StateBindingError::MalformedDocument {
                    reason: format!("unknown state bindings attribute '{key}'"),
                });
            }
        }
        let version = element
            .attributes
            .get("version")
            .ok_or_else(|| StateBindingError::MalformedDocument {
                reason: "state bindings element requires a version attribute".to_owned(),
            })?;
        let version = version
            .parse::<u32>()
            .map_err(|_| StateBindingError::MalformedDocument {
                reason: format!("invalid state bindings version '{version}'"),
            })?;
        if version != STATE_BINDINGS_VERSION {
            return Err(StateBindingError::MalformedDocument {
                reason: format!(
                    "unsupported state bindings version {version}; expected \
                     {STATE_BINDINGS_VERSION}"
                ),
            });
        }
        // Bound the child count before decoding any child, so an untrusted
        // document cannot make the set allocate proportionally to its size.
        if element.children.len() > MAX_STATE_BINDINGS {
            return Err(StateBindingError::TooManyBindings {
                count: element.children.len(),
                max: MAX_STATE_BINDINGS,
            });
        }
        let mut set = Self::new();
        for child in &element.children {
            set.push(decode_binding(child)?)?;
        }
        Ok(set)
    }

    /// Builds the [`STATE_BINDINGS_CATEGORY`] element for embedding in a
    /// material document.
    ///
    /// [`Self::to_xml`] is this element wrapped in a fresh root document; a
    /// caller that already owns a [`Document`] uses this instead so the binding
    /// set travels inside the material document rather than as a side file.
    ///
    /// # Errors
    ///
    /// Returns [`StateBindingError::TooManyBindings`] if the set was grown past
    /// [`MAX_STATE_BINDINGS`] (unreachable through the public `push`, which
    /// bounds the set).
    pub fn to_document_element(&self) -> Result<DocumentElement, StateBindingError> {
        if self.bindings.len() > MAX_STATE_BINDINGS {
            return Err(StateBindingError::TooManyBindings {
                count: self.bindings.len(),
                max: MAX_STATE_BINDINGS,
            });
        }
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "version".to_owned(),
            STATE_BINDINGS_VERSION.to_string(),
        );
        let mut children = Vec::with_capacity(self.bindings.len());
        for binding in &self.bindings {
            let mut attributes = BTreeMap::new();
            attributes.insert("kind".to_owned(), binding.kind.name().to_owned());
            attributes.insert("layer".to_owned(), binding.layer.to_string());
            attributes.insert(
                "parameter".to_owned(),
                binding.parameter.name().to_owned(),
            );
            attributes.insert("min".to_owned(), binding.range.0.to_string());
            attributes.insert("max".to_owned(), binding.range.1.to_string());
            children.push(DocumentElement {
                category: STATE_BINDING_CATEGORY.to_owned(),
                name: None,
                value: None,
                attributes,
                inputs: Vec::new(),
                outputs: Vec::new(),
                children: Vec::new(),
                text: None,
            });
        }
        Ok(DocumentElement {
            category: STATE_BINDINGS_CATEGORY.to_owned(),
            name: None,
            value: None,
            attributes,
            inputs: Vec::new(),
            outputs: Vec::new(),
            children,
            text: None,
        })
    }
}

/// Samples `graph` at `time_ms` and applies `bindings` to a copy of `stack`.
///
/// # Errors
///
/// The errors of [`StateBindingSet::apply`]; sampling itself cannot fail.
pub fn sample_and_apply(
    stack: &LayerStack,
    graph: &MaterialStateGraph,
    bindings: &StateBindingSet,
    time_ms: u64,
) -> Result<LayerStack, StateBindingError> {
    bindings.apply(stack, &graph.sample_at(time_ms))
}

/// Decodes one `prism_state_binding` child.
fn decode_binding(element: &DocumentElement) -> Result<StateBinding, StateBindingError> {
    if element.category != STATE_BINDING_CATEGORY {
        return Err(StateBindingError::MalformedDocument {
            reason: format!(
                "unexpected child element <{}> in state bindings",
                element.category
            ),
        });
    }
    if element.name.is_some()
        || element.value.is_some()
        || element.text.is_some()
        || !element.inputs.is_empty()
        || !element.outputs.is_empty()
        || !element.children.is_empty()
    {
        return Err(StateBindingError::MalformedDocument {
            reason: "binding element must not carry a name, value, text, inputs, outputs or \
                     children"
                .to_owned(),
        });
    }
    for key in element.attributes.keys() {
        if !matches!(key.as_str(), "kind" | "layer" | "parameter" | "min" | "max") {
            return Err(StateBindingError::MalformedDocument {
                reason: format!("unknown binding attribute '{key}'"),
            });
        }
    }
    let kind_name = attribute(&element.attributes, "kind")?;
    let kind = state_kind_from_name(kind_name)
        .ok_or_else(|| StateBindingError::UnknownKind(kind_name.to_owned()))?;
    let parameter_name = attribute(&element.attributes, "parameter")?;
    let parameter = parameter_from_name(parameter_name)
        .ok_or_else(|| StateBindingError::UnknownParameter(parameter_name.to_owned()))?;
    let layer = attribute(&element.attributes, "layer")?
        .parse::<usize>()
        .map_err(|_| StateBindingError::MalformedDocument {
            reason: format!(
                "binding attribute 'layer' must be a decimal unsigned integer, got '{}'",
                attribute(&element.attributes, "layer").unwrap_or("")
            ),
        })?;
    let min = read_bound(&element.attributes, "min")?;
    let max = read_bound(&element.attributes, "max")?;
    StateBinding::new(kind, layer, parameter, (min, max))
}

/// Reads a required attribute or reports the expected shape.
fn attribute<'a>(
    attributes: &'a BTreeMap<String, String>,
    name: &str,
) -> Result<&'a str, StateBindingError> {
    attributes
        .get(name)
        .map(String::as_str)
        .ok_or_else(|| StateBindingError::MalformedDocument {
            reason: format!("binding element requires a '{name}' attribute"),
        })
}

/// Reads one range bound as a finite `f32`.
fn read_bound(
    attributes: &BTreeMap<String, String>,
    name: &str,
) -> Result<f32, StateBindingError> {
    let raw = attribute(attributes, name)?;
    raw.parse::<f32>()
        .map_err(|_| StateBindingError::MalformedDocument {
            reason: format!("binding attribute '{name}' must be a float, got '{raw}'"),
        })
}

/// Decodes a [`MaterialStateKind`] from its stable name.
fn state_kind_from_name(name: &str) -> Option<MaterialStateKind> {
    MaterialStateKind::ALL
        .into_iter()
        .find(|kind| kind.name() == name)
}

/// Decodes a [`LayerParameter`] from its stable name.
fn parameter_from_name(name: &str) -> Option<LayerParameter> {
    LayerParameter::ALL
        .into_iter()
        .find(|parameter| parameter.name() == name)
}

/// Stable little-endian FNV-1a content hasher.
///
/// The same construction the state graph uses: no randomized seed, no native
/// endianness, no `std` hasher, so a digest is fixed forever.
struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn byte(&mut self, value: u8) {
        self.0 = (self.0 ^ u64::from(value)).wrapping_mul(Self::PRIME);
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.byte(*byte);
        }
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn usize(&mut self, value: usize) {
        self.u64(u64::try_from(value).unwrap_or(u64::MAX));
    }

    fn f32(&mut self, value: f32) {
        self.bytes(&value.to_bits().to_le_bytes());
    }

    fn text(&mut self, value: &str) {
        self.usize(value.len());
        self.bytes(value.as_bytes());
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

/// Why a state binding or binding set was rejected.
///
/// Every variant is deterministic for its input and carries the offending
/// values, so tests and editors can match on the variant instead of parsing
/// messages.
#[derive(Clone, Debug, PartialEq)]
pub enum StateBindingError {
    /// The parameter is not a scalar `float` layer parameter.
    NonScalarParameter {
        /// Rejected parameter.
        parameter: LayerParameter,
    },
    /// The parameter is a runtime-overridable (dynamic) parameter.
    DynamicParameter {
        /// Rejected parameter.
        parameter: LayerParameter,
    },
    /// A range bound is not finite, or the range is reversed.
    InvalidRange {
        /// State kind of the rejected binding.
        kind: MaterialStateKind,
        /// Target layer index.
        layer: usize,
        /// Target parameter.
        parameter: LayerParameter,
        /// Supplied low bound.
        min: f32,
        /// Supplied high bound.
        max: f32,
    },
    /// The range is finite and ordered but not inside the descriptor range.
    RangeOutsideDescriptor {
        /// Rejected parameter.
        parameter: LayerParameter,
        /// Supplied low bound.
        min: f32,
        /// Supplied high bound.
        max: f32,
    },
    /// Two bindings target the same `(layer, parameter)`.
    DuplicateBinding {
        /// Target layer index.
        layer: usize,
        /// Target parameter.
        parameter: LayerParameter,
    },
    /// The set would exceed [`MAX_STATE_BINDINGS`].
    TooManyBindings {
        /// Observed binding count.
        count: usize,
        /// Permitted maximum.
        max: usize,
    },
    /// A binding indexes a layer the stack no longer has.
    MissingLayer {
        /// Requested layer index.
        layer: usize,
        /// Current layer count.
        count: usize,
    },
    /// The layer stack rejected a resolved parameter value.
    RejectedValue {
        /// Target layer index.
        layer: usize,
        /// Target parameter.
        parameter: LayerParameter,
        /// Rejection reported by the layer stack.
        reason: String,
    },
    /// The extension element is structurally or semantically malformed.
    MalformedDocument {
        /// Specific reason.
        reason: String,
    },
    /// The document contains no `prism_state_bindings` element.
    MissingBindings,
    /// The document contains more than one `prism_state_bindings` element.
    MultipleBindings {
        /// Number of set elements found.
        count: usize,
    },
    /// The document exceeds [`MAX_STATE_BINDINGS_XML_BYTES`].
    ByteLimit {
        /// Observed UTF-8 byte length.
        observed: usize,
        /// Permitted maximum.
        maximum: usize,
    },
    /// A `kind` attribute names no [`MaterialStateKind`].
    UnknownKind(String),
    /// A `parameter` attribute names no [`LayerParameter`].
    UnknownParameter(String),
}

impl StateBindingError {
    /// Stable lowercase identifier, suitable for logs, diagnostics and tests.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::NonScalarParameter { .. } => "non_scalar_parameter",
            Self::DynamicParameter { .. } => "dynamic_parameter",
            Self::InvalidRange { .. } => "invalid_range",
            Self::RangeOutsideDescriptor { .. } => "range_outside_descriptor",
            Self::DuplicateBinding { .. } => "duplicate_binding",
            Self::TooManyBindings { .. } => "too_many_bindings",
            Self::MissingLayer { .. } => "missing_layer",
            Self::RejectedValue { .. } => "rejected_value",
            Self::MalformedDocument { .. } => "malformed_document",
            Self::MissingBindings => "missing_bindings",
            Self::MultipleBindings { .. } => "multiple_bindings",
            Self::ByteLimit { .. } => "byte_limit",
            Self::UnknownKind(_) => "unknown_kind",
            Self::UnknownParameter(_) => "unknown_parameter",
        }
    }
}

impl fmt::Display for StateBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonScalarParameter { parameter } => write!(
                formatter,
                "parameter {} is not a scalar parameter and cannot be state-driven",
                parameter.name()
            ),
            Self::DynamicParameter { parameter } => write!(
                formatter,
                "parameter {} is a dynamic runtime override and cannot be baked into a state \
                 binding",
                parameter.name()
            ),
            Self::InvalidRange {
                kind,
                layer,
                parameter,
                min,
                max,
            } => write!(
                formatter,
                "invalid range [{min}, {max}] for {} on layer {layer} driven by {}: bounds must be \
                 finite with min <= max",
                parameter.name(),
                kind.name()
            ),
            Self::RangeOutsideDescriptor {
                parameter,
                min,
                max,
            } => match parameter.descriptor().range {
                Some(allowed) => write!(
                    formatter,
                    "range [{min}, {max}] for {} is outside its descriptor range [{}, {}]",
                    parameter.name(),
                    allowed.min,
                    allowed.max
                ),
                None => write!(
                    formatter,
                    "range [{min}, {max}] for {} has no declared descriptor range",
                    parameter.name()
                ),
            },
            Self::DuplicateBinding { layer, parameter } => write!(
                formatter,
                "layer {layer} parameter {} is bound twice",
                parameter.name()
            ),
            Self::TooManyBindings { count, max } => {
                write!(formatter, "state binding limit exceeded: {count} > {max}")
            }
            Self::MissingLayer { layer, count } => write!(
                formatter,
                "binding layer index {layer} does not exist in a stack with {count} layers"
            ),
            Self::RejectedValue {
                layer,
                parameter,
                reason,
            } => write!(
                formatter,
                "layer {layer} rejected the resolved {} value: {reason}",
                parameter.name()
            ),
            Self::MalformedDocument { reason } => {
                write!(formatter, "malformed state bindings: {reason}")
            }
            Self::MissingBindings => {
                write!(formatter, "document contains no state bindings")
            }
            Self::MultipleBindings { count } => {
                write!(formatter, "document contains {count} state bindings; expected one")
            }
            Self::ByteLimit { observed, maximum } => write!(
                formatter,
                "state bindings document is {observed} bytes; maximum is {maximum}"
            ),
            Self::UnknownKind(name) => {
                write!(formatter, "unknown material state kind '{name}'")
            }
            Self::UnknownParameter(name) => {
                write!(formatter, "unknown layer parameter '{name}'")
            }
        }
    }
}

impl std::error::Error for StateBindingError {}
