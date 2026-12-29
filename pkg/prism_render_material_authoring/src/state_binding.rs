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
//! # Rejected parameters and precedence
//!
//! Non-scalar parameters ([`LayerParameter::SurfaceSchema`],
//! [`LayerParameter::SurfaceContentHash`], [`LayerParameter::MediumAbsorption`])
//! are refused at construction: they have no single `f32` to drive.
//!
//! **Dynamic** parameters ([`LayerParameter::is_dynamic`], for example
//! [`LayerParameter::InterfaceRoughness`]) are the interesting case, because
//! they are runtime-overridden after publication and a baked value would be
//! shadowed without the author noticing. [`StateBindingPrecedence`] makes that
//! an explicit choice instead of a silent rejection:
//!
//! * [`StateBindingPrecedence::BakeOnly`] (the default, and everything
//!   [`StateBinding::new`] produces) refuses a dynamic parameter with
//!   [`StateBindingError::DynamicParameter`];
//! * [`StateBindingPrecedence::RuntimeOverrideWins`] accepts it: the binding
//!   still writes the authored value into the stack, but a runtime override
//!   published for that slot wins at draw time.
//!
//! With [`StateBindingPrecedence::BakeOnly`] that leaves the static scalars —
//! anisotropy, rotation, film IOR and film thickness — which is exactly the set
//! whose change rebuilds the emitted program.
//!
//! # XML shape
//!
//! ```xml
//! <prism_state_bindings version="2">
//!   <prism_state_binding kind="wetness" layer="2" parameter="film_thickness" min="0" max="200" />
//!   <prism_state_binding kind="wetness" layer="1" parameter="interface_roughness" min="0" max="1" precedence="runtime_override_wins" />
//! </prism_state_bindings>
//! ```
//!
//! # What `layer` names
//!
//! `layer` is a [`LayerIdentity`], not an index into [`LayerStack::layers`]:
//! it survives [`LayerStack::swap_layers`] and [`LayerStack::move_layer`], and
//! [`StateBindingSet::apply`] reports
//! [`StateBindingError::MissingLayer`] once the layer is removed instead of
//! driving whichever layer slid into the old position. Document version `2`
//! means identities; version `1` shipped index addressing, so
//! [`StateBindingSet::from_xml`] rejects it with a diagnostic pointing at
//! [`StateBindingSet::from_xml_with_legacy_indices`], the explicit migration
//! entry that resolves the old indices against a supplied stack. Nothing is
//! interpreted as an index implicitly.
//!
//! The optional `precedence` attribute is written only for
//! [`StateBindingPrecedence::RuntimeOverrideWins`], so a
//! [`StateBindingPrecedence::BakeOnly`] binding keeps the original byte
//! spelling. A missing attribute decodes as `BakeOnly`; a present but unknown
//! value is a malformed document rather than a silent fallback.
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

use crate::layer_stack::{LayerIdentity, LayerParameter, LayerParameterValue, LayerStack};
use std::str::FromStr;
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
///
/// `2` addresses layers by [`LayerIdentity`]. `1` is the retired index
/// addressing scheme: it is still *readable*, but only through
/// [`StateBindingSet::from_xml_with_legacy_indices`], which needs the stack the
/// indices pointed into. Version `2` is what [`StateBindingSet::to_xml`] writes.
pub const STATE_BINDINGS_VERSION: u32 = 2;

/// Retired schema version that addresses layers by index.
///
/// A version `1` document cannot be decoded without its stack, so the strict
/// [`StateBindingSet::from_xml`] rejects it instead of guessing.
pub const STATE_BINDINGS_LEGACY_INDEX_VERSION: u32 = 1;

/// Maximum UTF-8 byte length of a document accepted by
/// [`StateBindingSet::from_xml`].
///
/// Same spirit as `MAX_LAYER_STACK_XML_BYTES`: the check reads only the borrowed
/// length, so an untrusted payload is rejected in constant time before the
/// parser copies it into a document tree. Sixty-four bindings are well under a
/// kilobyte, so one mebibyte is generous headroom for hand-written formatting.
pub const MAX_STATE_BINDINGS_XML_BYTES: usize = 1_048_576;

/// Version byte mixed into [`StateBindingSet::content_hash`].
///
/// History: `1` was the original layout, `2` added the precedence tag, and `3`
/// encodes the target layer as a [`LayerIdentity`] instead of a position. The
/// per-binding encoding is now `(kind tag, layer identity, parameter name,
/// precedence tag, range start bits, range end bits)`. Every bump is required:
/// without it a digest from the older layout would be indistinguishable from a
/// digest of the newer one.
const HASH_SCHEMA_VERSION: u8 = 3;

/// Who wins when a binding targets a parameter a runtime override can publish.
///
/// [`LayerParameter::is_dynamic`] splits the catalogue in two: a dynamic
/// parameter is delivered through a runtime override slot, so a published
/// override shadows the value the binding baked in. [`Self::BakeOnly`] therefore
/// rejects such a target instead of letting it be shadowed by surprise, while
/// [`Self::RuntimeOverrideWins`] is the explicit choice to accept it: the
/// binding still writes the authored value into the stack, but the override
/// takes precedence at draw time and
/// [`StateBindingSet::runtime_override_targets`] reports the relationship so a
/// caller can surface it.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum StateBindingPrecedence {
    /// The authored value is the only value: binding a dynamic parameter is
    /// rejected with [`StateBindingError::DynamicParameter`].
    #[default]
    BakeOnly,
    /// The binding writes the authored value, but a runtime override published
    /// for that slot takes precedence at draw time.
    RuntimeOverrideWins,
}

impl StateBindingPrecedence {
    /// Every precedence, in declaration order.
    pub const ALL: [Self; 2] = [Self::BakeOnly, Self::RuntimeOverrideWins];

    /// Stable lowercase spelling used by the MaterialX extension.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BakeOnly => "bake_only",
            Self::RuntimeOverrideWins => "runtime_override_wins",
        }
    }

    /// Stable byte mixed into [`StateBindingSet::content_hash`].
    const fn tag(self) -> u8 {
        match self {
            Self::BakeOnly => 0,
            Self::RuntimeOverrideWins => 1,
        }
    }

    /// Decodes the stable spelling; `None` for anything else.
    ///
    /// An absent attribute means [`Self::BakeOnly`], but the empty string is not
    /// a spelling: a present-but-empty attribute is a malformed document rather
    /// than an unstated precedence.
    #[must_use]
    pub fn from_xml_value(text: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|precedence| precedence.as_str() == text)
    }
}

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
    layer: LayerIdentity,
    parameter: LayerParameter,
    range: (f32, f32),
    precedence: StateBindingPrecedence,
}

impl StateBinding {
    /// Creates a [`StateBindingPrecedence::BakeOnly`] binding, rejecting targets
    /// a baked binding cannot honour.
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
    /// `layer` is a [`LayerIdentity`] and is *not* resolved here: a binding set
    /// is authored against a stack it may be reused with, and a retired
    /// identity is reported by [`StateBindingSet::apply`], the point where the
    /// stack is actually known.
    pub fn new(
        kind: MaterialStateKind,
        layer: LayerIdentity,
        parameter: LayerParameter,
        range: (f32, f32),
    ) -> Result<Self, StateBindingError> {
        Self::new_with_precedence(
            kind,
            layer,
            parameter,
            range,
            StateBindingPrecedence::BakeOnly,
        )
    }

    /// Creates a binding with an explicit precedence.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::new`], except that
    /// [`StateBindingPrecedence::RuntimeOverrideWins`] accepts a dynamic
    /// parameter instead of rejecting it. The non-scalar, range and descriptor
    /// checks are identical for both precisions: precedence only decides whether
    /// a runtime override may shadow the baked value, never whether the
    /// parameter can carry a scalar at all.
    pub fn new_with_precedence(
        kind: MaterialStateKind,
        layer: LayerIdentity,
        parameter: LayerParameter,
        range: (f32, f32),
        precedence: StateBindingPrecedence,
    ) -> Result<Self, StateBindingError> {
        let descriptor = parameter.descriptor();
        if descriptor.materialx_type != "float" {
            return Err(StateBindingError::NonScalarParameter { parameter });
        }
        if descriptor.dynamic && precedence == StateBindingPrecedence::BakeOnly {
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
            precedence,
        })
    }

    /// State kind driving this binding.
    #[must_use]
    pub const fn kind(&self) -> MaterialStateKind {
        self.kind
    }

    /// Identity of the driven layer.
    ///
    /// Stable across [`LayerStack::swap_layers`] and
    /// [`LayerStack::move_layer`]: those only change the position, never the
    /// identity, so the binding keeps naming the same physical layer.
    #[must_use]
    pub const fn layer(&self) -> LayerIdentity {
        self.layer
    }

    /// Current top-to-bottom index of the driven layer in `stack`.
    ///
    /// `None` means the identity is retired (the layer was removed) or belongs
    /// to another stack. It is a *lookup*, never a fallback: a caller that
    /// needs the position for rendering gets `None` instead of the position of
    /// whichever layer slid into the old slot.
    #[must_use]
    pub fn layer_index(&self, stack: &LayerStack) -> Option<usize> {
        stack.layer_index_of_identity(self.layer)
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

    /// Precedence this binding declares against a runtime override.
    #[must_use]
    pub const fn precedence(&self) -> StateBindingPrecedence {
        self.precedence
    }

    /// Returns `true` when a published runtime override for this slot takes
    /// precedence over the baked value at draw time.
    ///
    /// This needs both [`StateBindingPrecedence::RuntimeOverrideWins`] and a
    /// dynamic parameter: a static parameter has no runtime override slot, so
    /// declaring the override as the winner for it is vacuous rather than
    /// shadowable.
    #[must_use]
    pub const fn is_shadowable(&self) -> bool {
        matches!(
            self.precedence,
            StateBindingPrecedence::RuntimeOverrideWins
        ) && self.parameter.is_dynamic()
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
    pub fn remove(
        &mut self,
        layer: LayerIdentity,
        parameter: LayerParameter,
    ) -> Option<StateBinding> {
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
    /// parameter name, precedence tag, range start bits, range end bits)`.
    /// Consequences:
    ///
    /// * two sets with the same bindings hash equally regardless of `push`
    ///   order;
    /// * changing a kind, a target layer, a target parameter, the precedence or
    ///   either range bound changes the hash (floats are hashed by bit pattern,
    ///   so `1.0` and `1.0 + 1e-7` differ);
    /// * the hash is fixed forever: no randomized seed, no native endianness.
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut ordered: Vec<&StateBinding> = self.bindings.iter().collect();
        ordered.sort_by_key(|binding| (binding.layer.get(), binding.parameter));
        let mut hasher = Fnv1a::new();
        hasher.byte(HASH_SCHEMA_VERSION);
        hasher.usize(self.bindings.len());
        for binding in ordered {
            hasher.byte(binding.kind.tag());
            hasher.u64(binding.layer.get());
            hasher.text(binding.parameter.name());
            hasher.byte(binding.precedence.tag());
            hasher.f32(binding.range.0);
            hasher.f32(binding.range.1);
        }
        hasher.finish()
    }

    /// `(layer, parameter)` pairs whose baked value a runtime override can
    /// shadow at draw time, sorted by target.
    ///
    /// A pair is reported only when its binding declared
    /// [`StateBindingPrecedence::RuntimeOverrideWins`] *and* the parameter is
    /// dynamic: a static parameter has no runtime override slot, so the
    /// declaration is vacuous there rather than shadowable. The order is the
    /// canonical `(layer, parameter)` order used by [`Self::values_for`], so a
    /// caller can render a stable list instead of one that follows `push` order.
    #[must_use]
    pub fn runtime_override_targets(&self) -> Vec<(LayerIdentity, LayerParameter)> {
        let mut targets: Vec<(LayerIdentity, LayerParameter)> = self
            .bindings
            .iter()
            .filter(|binding| binding.is_shadowable())
            .map(|binding| (binding.layer, binding.parameter))
            .collect();
        targets.sort_unstable();
        targets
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
    ) -> Vec<((LayerIdentity, LayerParameter), f32)> {
        let mut resolved: Vec<((LayerIdentity, LayerParameter), f32)> = self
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
            // Identity is resolved against the live copy for each binding, so a
            // value can only ever land on the layer the binding names. A
            // retired identity stops the whole apply: skipping it would hide the
            // drift, and using its old position would write to a neighbour.
            let Some(index) = driven.layer_index_of_identity(layer) else {
                return Err(StateBindingError::MissingLayer {
                    layer,
                    count: driven.layers().len(),
                });
            };
            let layer_id = driven.layers()[index].id().to_owned();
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
    /// through [`Self::from_xml`]. A
    /// [`StateBindingPrecedence::RuntimeOverrideWins`] binding adds exactly one
    /// attribute, `precedence="runtime_override_wins"`, which sorts after
    /// `parameter`; [`StateBindingPrecedence::BakeOnly`] stays byte-identical to
    /// the pre-precedence form, so existing documents and their pin tests are
    /// untouched.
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
    ///   unexpected element shape, an unknown attribute or an unknown
    ///   `precedence` value;
    /// * [`StateBindingError::MissingBindings`] /
    ///   [`StateBindingError::MultipleBindings`] for the wrong element count;
    /// * [`StateBindingError::UnknownKind`] / [`StateBindingError::UnknownParameter`]
    ///   for a name outside the catalogues;
    /// * [`StateBindingError::DuplicateBinding`] /
    ///   [`StateBindingError::TooManyBindings`] for the set invariants;
    /// * the [`StateBinding::new_with_precedence`] range and parameter-class
    ///   errors.
    pub fn from_xml(xml: &str) -> Result<Self, StateBindingError> {
        Self::from_xml_with_addressing(xml, None)
    }

    /// Parses a version `1` document, resolving its `layer` indices against
    /// `stack`.
    ///
    /// This is the migration entry point for documents authored before layers
    /// had identities. The `layer` attribute of a version `1` document is an
    /// index into `stack.layers()`, so the stack is required: an index is
    /// converted to the identity of the layer currently at that position, which
    /// makes the result independent of later reordering. An index outside the
    /// stack is [`StateBindingError::LegacyIndexOutsideStack`].
    ///
    /// A version `2` document passed here is decoded exactly as
    /// [`Self::from_xml`] would (identities, no stack needed), so a caller can
    /// accept both generations without sniffing the version itself.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::from_xml`], plus
    /// [`StateBindingError::LegacyIndexOutsideStack`] for an index the stack
    /// does not have.
    pub fn from_xml_with_legacy_indices(
        stack: &LayerStack,
        xml: &str,
    ) -> Result<Self, StateBindingError> {
        Self::from_xml_with_addressing(xml, Some(stack))
    }

    fn from_xml_with_addressing(
        xml: &str,
        legacy_stack: Option<&LayerStack>,
    ) -> Result<Self, StateBindingError> {
        if xml.len() > MAX_STATE_BINDINGS_XML_BYTES {
            return Err(StateBindingError::ByteLimit {
                observed: xml.len(),
                maximum: MAX_STATE_BINDINGS_XML_BYTES,
            });
        }
        let document = parse_materialx(xml).map_err(|error| StateBindingError::MalformedDocument {
            reason: error.to_string(),
        })?;
        Self::from_document_with_addressing(&document, legacy_stack)
    }

    /// Extracts the single binding set from an already parsed document.
    ///
    /// # Errors
    ///
    /// See [`Self::from_xml`]; parsing failures are excluded because the
    /// document is already a tree.
    pub fn from_document(document: &Document) -> Result<Self, StateBindingError> {
        Self::from_document_with_addressing(document, None)
    }

    /// Extracts a version `1` binding set from an already parsed document,
    /// resolving its layer indices against `stack`.
    ///
    /// The parsed-document form of [`Self::from_xml_with_legacy_indices`].
    ///
    /// # Errors
    ///
    /// See [`Self::from_xml_with_legacy_indices`].
    pub fn from_document_with_legacy_indices(
        stack: &LayerStack,
        document: &Document,
    ) -> Result<Self, StateBindingError> {
        Self::from_document_with_addressing(document, Some(stack))
    }

    fn from_document_with_addressing(
        document: &Document,
        legacy_stack: Option<&LayerStack>,
    ) -> Result<Self, StateBindingError> {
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
            Some(element) if count == 1 => {
                Self::from_document_element_with_addressing(element, legacy_stack)
            }
            Some(_) => Err(StateBindingError::MultipleBindings { count }),
            None => Err(StateBindingError::MissingBindings),
        }
    }

    /// Parses and strictly validates one [`STATE_BINDINGS_CATEGORY`] element.
    ///
    /// The element must be version `2`; a version `1` element is rejected with
    /// a diagnostic naming the migration entry point.
    ///
    /// # Errors
    ///
    /// See [`Self::from_xml`].
    pub fn from_document_element(
        element: &DocumentElement,
    ) -> Result<Self, StateBindingError> {
        Self::from_document_element_with_addressing(element, None)
    }

    /// Parses one version `1` element, resolving its layer indices against
    /// `stack`.
    ///
    /// The element form of [`Self::from_xml_with_legacy_indices`].
    ///
    /// # Errors
    ///
    /// See [`Self::from_xml_with_legacy_indices`].
    pub fn from_document_element_with_legacy_indices(
        stack: &LayerStack,
        element: &DocumentElement,
    ) -> Result<Self, StateBindingError> {
        Self::from_document_element_with_addressing(element, Some(stack))
    }

    fn from_document_element_with_addressing(
        element: &DocumentElement,
        legacy_stack: Option<&LayerStack>,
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
        // Version 1 is index addressing and cannot be decoded without the stack
        // those indices pointed into, so only the migration entry supplies it.
        // Everything else would be a guess about which layer an integer means.
        let legacy_stack = match version {
            STATE_BINDINGS_VERSION => None,
            STATE_BINDINGS_LEGACY_INDEX_VERSION => Some(legacy_stack.ok_or_else(|| {
                StateBindingError::MalformedDocument {
                    reason: format!(
                        "state bindings version {STATE_BINDINGS_LEGACY_INDEX_VERSION} addresses \
                         layers by index; read it with from_xml_with_legacy_indices (or \
                         from_document_with_legacy_indices) and the stack it belongs to"
                    ),
                }
            })?),
            other => {
                return Err(StateBindingError::MalformedDocument {
                    reason: format!(
                        "unsupported state bindings version {other}; expected \
                         {STATE_BINDINGS_VERSION} (or {STATE_BINDINGS_LEGACY_INDEX_VERSION} through \
                         from_xml_with_legacy_indices)"
                    ),
                });
            }
        };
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
            set.push(decode_binding(child, legacy_stack)?)?;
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
            attributes.insert("layer".to_owned(), binding.layer.get().to_string());
            attributes.insert(
                "parameter".to_owned(),
                binding.parameter.name().to_owned(),
            );
            attributes.insert("min".to_owned(), binding.range.0.to_string());
            attributes.insert("max".to_owned(), binding.range.1.to_string());
            // Written only for the non-default precedence: a document authored
            // before precedence existed decodes as `BakeOnly`, so spelling that
            // default out would churn every existing payload for no gain.
            if binding.precedence != StateBindingPrecedence::BakeOnly {
                attributes.insert(
                    "precedence".to_owned(),
                    binding.precedence.as_str().to_owned(),
                );
            }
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
///
/// `legacy_stack` is `Some` only for a version `1` document, whose `layer`
/// attribute is an index into that stack; every other document names an
/// identity directly.
fn decode_binding(
    element: &DocumentElement,
    legacy_stack: Option<&LayerStack>,
) -> Result<StateBinding, StateBindingError> {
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
        if !matches!(
            key.as_str(),
            "kind" | "layer" | "parameter" | "min" | "max" | "precedence"
        ) {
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
    let layer = decode_layer_identity(&element.attributes, legacy_stack)?;
    let min = read_bound(&element.attributes, "min")?;
    let max = read_bound(&element.attributes, "max")?;
    // Absent means `BakeOnly`, which is also what every document authored
    // before precedence existed says implicitly.
    let precedence = match element.attributes.get("precedence") {
        None => StateBindingPrecedence::BakeOnly,
        Some(text) => StateBindingPrecedence::from_xml_value(text).ok_or_else(|| {
            // Deliberately strict: silently decoding a typo as `BakeOnly` would
            // reintroduce the surprise this field exists to remove.
            StateBindingError::MalformedDocument {
                reason: format!(
                    "binding attribute 'precedence' must be one of {}, got '{text}'",
                    StateBindingPrecedence::ALL
                        .map(StateBindingPrecedence::as_str)
                        .join(" or "),
                ),
            }
        })?,
    };
    StateBinding::new_with_precedence(kind, layer, parameter, (min, max), precedence)
}

/// Decodes the `layer` attribute into a [`LayerIdentity`].
///
/// In the current schema the attribute *is* an identity: a nonzero decimal
/// integer. A version `1` document (only reachable through the migration entry,
/// which supplies the stack) carries an index instead, so it is resolved to the
/// identity of the layer at that position — never to a position that the
/// binding would keep using.
fn decode_layer_identity(
    attributes: &BTreeMap<String, String>,
    legacy_stack: Option<&LayerStack>,
) -> Result<LayerIdentity, StateBindingError> {
    let raw = attribute(attributes, "layer")?;
    let Some(stack) = legacy_stack else {
        return LayerIdentity::from_str(raw).map_err(|_| StateBindingError::MalformedDocument {
            reason: format!(
                "binding attribute 'layer' must be a nonzero decimal layer identity, got '{raw}'"
            ),
        });
    };
    let index = raw
        .parse::<usize>()
        .map_err(|_| StateBindingError::MalformedDocument {
            reason: format!(
                "binding attribute 'layer' must be a decimal layer index, got '{raw}'"
            ),
        })?;
    stack
        .layers()
        .get(index)
        .map(|layer| layer.identity())
        .ok_or(StateBindingError::LegacyIndexOutsideStack {
            index,
            count: stack.layers().len(),
        })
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
        /// Target layer identity.
        layer: LayerIdentity,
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
        /// Target layer identity.
        layer: LayerIdentity,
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
    /// A binding names a [`LayerIdentity`] the stack does not hold.
    ///
    /// With identity addressing this means exactly one thing: the layer was
    /// removed after the set was authored (identities are never reused), or the
    /// set belongs to a different stack.
    MissingLayer {
        /// Retired or foreign identity.
        layer: LayerIdentity,
        /// Current layer count.
        count: usize,
    },
    /// A version `1` binding names an index the migration stack does not have.
    ///
    /// Only [`StateBindingSet::from_xml_with_legacy_indices`] can report this:
    /// the index has to be resolved against a concrete stack before it becomes
    /// an identity.
    LegacyIndexOutsideStack {
        /// Authored index.
        index: usize,
        /// Layer count of the stack it was resolved against.
        count: usize,
    },
    /// The layer stack rejected a resolved parameter value.
    RejectedValue {
        /// Target layer identity.
        layer: LayerIdentity,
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
            Self::LegacyIndexOutsideStack { .. } => "legacy_index_outside_stack",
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
                "binding layer {layer} does not exist in a stack with {count} layers"
            ),
            Self::LegacyIndexOutsideStack { index, count } => write!(
                formatter,
                "legacy binding layer index {index} does not exist in a stack with {count} layers"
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
