//! Canonical byte encodings for component values, registered per component type.
//!
//! A component value is, by default, an opaque Rust allocation: the registry
//! knows its layout and its drop glue, but not how a *value* of it should be
//! spelled as bytes. That is enough to move columns of values around inside one
//! process, and it is not enough to write a value into a record that another
//! world (or a later run) has to reconstruct — which is exactly what
//! `prism_scene`'s edit log needs when it replays a recorded component write
//! onto a live [`World`].
//!
//! This module closes that gap with an explicitly **opt-in** codec:
//!
//! 1. [`Component::encode_canonical`](crate::component::Component::encode_canonical)
//!    is a trait method whose default returns `None`, meaning "this value has
//!    no declared encoding". Existing component types keep compiling and keep
//!    their previous behavior; nothing starts encoding unless a type says so
//!    (directly, or through the reflection bridge below).
//! 2. [`Components::register_canonical_codec`] pairs that encoder with a
//!    decoder, producing a [`ComponentCodec`]: a type-erased
//!    encode/decode/verify/apply/remove handle bound to one
//!    [`ComponentId`].
//! 3. Every decode path enforces the *unique encoding* invariant: the decoded
//!    value is re-encoded and compared byte for byte with the input, and any
//!    difference is [`CanonicalCodecError::NonCanonical`]. A non-canonical
//!    spelling is rejected rather than normalized, so a record either names the
//!    one byte string for a value or is refused.
//!
//! # Why the hook defaults to `None`
//!
//! Encoding is a *source-compatibility* decision for the type author, and a
//! *determinism* decision for the engine. A type without a declared encoding
//! must not silently acquire one derived from its memory layout: padding bytes,
//! pointer identity and hash-map iteration order would leak into the record and
//! make two equal values spell differently. Defaulting to `None` keeps every
//! existing component type exactly as reproducible (or not) as it was.
//!
//! # Relationship to the template column codec
//!
//! The two encodings are the *same* wire format, not two formats that happen to
//! agree: `prism_scene`'s template columns write the payload of
//! `prism_reflect::to_binary`, and the reflected codec installed by
//! [`World::register_reflect_component`](crate::world::World::register_reflect_component)
//! writes `prism_reflect::to_canonical_binary`. Both are PRB1 (`MAGIC`,
//! version, root stable id, then the node tree) and both are read back by the
//! same `prism_reflect::from_binary` parser, so for a value whose field order is
//! already fixed by its schema the two spellings are byte-for-byte identical.
//! The canonical writer is additionally strict where the template writer is
//! permissive: it sorts map keys and set elements, folds `-0.0` to `+0.0` and
//! rejects non-finite floats. On those values the canonical encoding is the
//! only one accepted here, which is why an edit record cannot be a byte-permuted
//! template row for a component holding an unordered container.
//!
//! Registering a manual codec after a reflected one replaces it: the more
//! specific declaration wins, and a manual codec is the only way to make
//! [`Component::encode_canonical`](crate::component::Component::encode_canonical)
//! authoritative for a reflected type.
//!
//! # Boundaries
//!
//! - Codes are keyed by [`ComponentId`], which is dense per world and *not*
//!   stable across runs; a record that stores component ids is only replayable
//!   into a world whose registry was built in the same order.
//! - The decoder is a plain `fn` pointer: no allocation, no I/O, no thread-local
//!   state. A codec cannot consult the world while decoding, so a value whose
//!   meaning depends on other entities cannot use this path.
//! - Entity-valued fields (`prism_scene`'s remapped columns) are out of scope;
//!   a decoded `Entity` is whatever the bytes say, not a remapped handle.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::fmt;

use crate::component::{Component, ComponentId, Components};
use crate::entity::Entity;
use crate::world::World;

/// Why a component value could not be encoded, or why bytes were rejected as
/// the encoding of one.
///
/// The variants are ordered from "no codec" (a registration/plumbing problem)
/// to "the bytes are wrong" (a caller or record problem), so a caller that
/// only distinguishes the two groups can compare the discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalCodecError {
    /// No codec is registered for this component id.
    Unregistered {
        /// The component id that has no codec.
        component: ComponentId,
    },
    /// The value has no declared canonical encoding.
    ///
    /// Either [`Component::encode_canonical`] returned `None`, or the reflected
    /// writer refused the value (non-finite float, duplicate map key, resource
    /// limit). Both mean the same thing to a caller: this value cannot be
    /// written to a record.
    NotEncodable {
        /// The component id whose value has no encoding.
        component: ComponentId,
    },
    /// The type-erased value passed to [`ComponentCodec::encode_value`] is not
    /// this codec's component type.
    TypeMismatch {
        /// The component id the codec is registered for.
        component: ComponentId,
    },
    /// The bytes are not a well-formed encoding for this component.
    Malformed {
        /// The component id whose decoder rejected the bytes.
        component: ComponentId,
    },
    /// The bytes decode to a value whose canonical encoding is different.
    ///
    /// `offset` is the first byte position where the two spellings differ (or
    /// the length of the shorter one when one is a prefix of the other). The
    /// bytes were *not* normalized.
    NonCanonical {
        /// The component id whose canonical encoding the bytes violate.
        component: ComponentId,
        /// First differing byte offset.
        offset: usize,
    },
    /// The target entity is not live, so there is nothing to write.
    DeadEntity {
        /// The entity the codec was asked to write.
        entity: Entity,
    },
}

impl fmt::Display for CanonicalCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unregistered { component } => {
                write!(f, "no canonical codec for component {}", component.index())
            }
            Self::NotEncodable { component } => {
                write!(
                    f,
                    "component {} has no canonical encoding",
                    component.index()
                )
            }
            Self::TypeMismatch { component } => {
                write!(
                    f,
                    "value is not the component type registered under {}",
                    component.index()
                )
            }
            Self::Malformed { component } => {
                write!(
                    f,
                    "malformed canonical bytes for component {}",
                    component.index()
                )
            }
            Self::NonCanonical { component, offset } => write!(
                f,
                "non-canonical bytes for component {} at offset {offset}",
                component.index()
            ),
            Self::DeadEntity { entity } => write!(f, "entity {entity:?} is not live"),
        }
    }
}

impl core::error::Error for CanonicalCodecError {}

/// Why a decoder refused a byte slice.
///
/// A decoder does not know which component id it was registered under, so the
/// codec stamps the id when it converts this into a
/// [`CanonicalCodecError`]. Keeping the two-level shape means a type author
/// writes a decoder without any registry knowledge, and a caller still gets an
/// error that names the component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalDecodeError {
    /// The bytes are not a well-formed encoding of the type.
    Malformed,
    /// The bytes are well formed but name a value that has no encoding (so the
    /// round-trip check could never succeed for them).
    NotEncodable,
}

impl fmt::Display for CanonicalDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed => f.write_str("malformed canonical bytes"),
            Self::NotEncodable => f.write_str("decoded value has no canonical encoding"),
        }
    }
}

impl core::error::Error for CanonicalDecodeError {}

/// A decoder for one component type: bytes in, value out, no world access.
///
/// The decoder must be a plain function so a codec can be cloned into a record
/// replayer without capturing the world. It is called only through
/// [`ComponentCodec`], which re-encodes and compares the result before the
/// value is accepted.
pub type CanonicalDecodeFn<T> = fn(&[u8]) -> Result<T, CanonicalDecodeError>;

/// The registered canonical codec of one component type.
///
/// A codec is `Clone` (it holds shared, immutable closures), so a caller can
/// copy it out of [`Components`] and keep writing to the world while holding
/// it. Every method is safe and total: the only failure modes are the ones in
/// [`CanonicalCodecError`].
#[derive(Clone)]
pub struct ComponentCodec {
    component: ComponentId,
    encode_value: Arc<dyn Fn(&dyn Any) -> Result<Vec<u8>, CanonicalCodecError> + Send + Sync>,
    encode_entity:
        Arc<dyn Fn(&World, Entity) -> Result<Option<Vec<u8>>, CanonicalCodecError> + Send + Sync>,
    verify: Arc<dyn Fn(&[u8]) -> Result<(), CanonicalCodecError> + Send + Sync>,
    apply: Arc<dyn Fn(&mut World, Entity, &[u8]) -> Result<(), CanonicalCodecError> + Send + Sync>,
    remove: Arc<dyn Fn(&mut World, Entity) -> bool + Send + Sync>,
}

impl ComponentCodec {
    /// The component id this codec encodes.
    #[must_use]
    #[inline]
    pub fn component(&self) -> ComponentId {
        self.component
    }

    /// Encodes a value that is not (or not yet) stored on an entity.
    ///
    /// # Errors
    /// Returns [`CanonicalCodecError::TypeMismatch`] when `value` is not this
    /// codec's component type, and [`CanonicalCodecError::NotEncodable`] when
    /// the value has no canonical encoding.
    pub fn encode_value(&self, value: &dyn Any) -> Result<Vec<u8>, CanonicalCodecError> {
        (self.encode_value)(value)
    }

    /// Encodes the value `entity` currently carries, if any.
    ///
    /// `Ok(None)` means the entity exists but does not carry this component;
    /// that is a fact about the entity, not an error.
    ///
    /// # Errors
    /// Returns [`CanonicalCodecError::NotEncodable`] when the value has no
    /// canonical encoding.
    pub fn encode_entity(
        &self,
        world: &World,
        entity: Entity,
    ) -> Result<Option<Vec<u8>>, CanonicalCodecError> {
        (self.encode_entity)(world, entity)
    }

    /// Decodes and re-encodes the bytes, accepting them only if they are the
    /// canonical spelling of the value they decode to.
    ///
    /// This is the uniqueness check without a world: a record replayer uses it
    /// to validate a whole plan before the first write.
    ///
    /// # Errors
    /// Returns [`CanonicalCodecError::Malformed`] when the bytes do not decode,
    /// [`CanonicalCodecError::NotEncodable`] when the decoded value cannot be
    /// re-encoded, and [`CanonicalCodecError::NonCanonical`] when it re-encodes
    /// to different bytes.
    pub fn verify(&self, bytes: &[u8]) -> Result<(), CanonicalCodecError> {
        (self.verify)(bytes)
    }

    /// Decodes `bytes` and writes the value onto `entity`.
    ///
    /// The write happens only after the bytes have passed
    /// [`verify`](Self::verify), so a rejected input leaves the world
    /// untouched.
    ///
    /// # Errors
    /// Returns the same errors as [`verify`](Self::verify), plus
    /// [`CanonicalCodecError::DeadEntity`] when `entity` is not live.
    pub fn apply(
        &self,
        world: &mut World,
        entity: Entity,
        bytes: &[u8],
    ) -> Result<(), CanonicalCodecError> {
        (self.apply)(world, entity, bytes)
    }

    /// Removes this component from `entity`, returning whether it was present.
    #[must_use]
    pub fn remove(&self, world: &mut World, entity: Entity) -> bool {
        (self.remove)(world, entity)
    }
}

impl fmt::Debug for ComponentCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComponentCodec")
            .field("component", &self.component)
            .finish_non_exhaustive()
    }
}

/// The first byte at which two spellings differ.
///
/// Returns the length of the shorter slice when one is a prefix of the other,
/// which is the position a caller would have to fix first.
#[must_use]
pub fn first_difference(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b.iter())
        .position(|(left, right)| left != right)
        .unwrap_or_else(|| a.len().min(b.len()))
}

/// Encodes one value through the type's declared hook.
fn canonical_of<T: Component>(
    component: ComponentId,
    value: &T,
) -> Result<Vec<u8>, CanonicalCodecError> {
    value
        .encode_canonical()
        .ok_or(CanonicalCodecError::NotEncodable { component })
}

/// Decodes one value and enforces the unique-encoding invariant.
fn decode_checked<T: Component>(
    component: ComponentId,
    decode: CanonicalDecodeFn<T>,
    bytes: &[u8],
) -> Result<T, CanonicalCodecError> {
    let value = decode(bytes).map_err(|error| match error {
        CanonicalDecodeError::Malformed => CanonicalCodecError::Malformed { component },
        CanonicalDecodeError::NotEncodable => CanonicalCodecError::NotEncodable { component },
    })?;
    let re_encoded = canonical_of(component, &value)?;
    if re_encoded == bytes {
        Ok(value)
    } else {
        Err(CanonicalCodecError::NonCanonical {
            component,
            offset: first_difference(&re_encoded, bytes),
        })
    }
}

impl Components {
    /// Registers a canonical codec for `T` and returns its component id.
    ///
    /// The encoder is `T`'s
    /// [`encode_canonical`](Component::encode_canonical) hook; the decoder is
    /// the `decode` argument. Registering again replaces the previous codec, so
    /// the last declaration of a type wins.
    ///
    /// A type that leaves the hook at its default registers a codec that fails
    /// every encode with [`CanonicalCodecError::NotEncodable`]; that is a legal
    /// (if useless) state and is not reported as an error, because only the
    /// type author can decide whether a value is encodable at the value level.
    ///
    /// # Errors
    /// Currently never fails; the `Result` exists so a future decoder
    /// validation can be added without a breaking change.
    pub fn register_canonical_codec<T: Component>(
        &mut self,
        decode: CanonicalDecodeFn<T>,
    ) -> Result<ComponentId, CanonicalCodecError> {
        let component = self.register::<T>();
        let codec = ComponentCodec {
            component,
            encode_value: Arc::new(move |value: &dyn Any| {
                let value = value
                    .downcast_ref::<T>()
                    .ok_or(CanonicalCodecError::TypeMismatch { component })?;
                canonical_of(component, value)
            }),
            encode_entity: Arc::new(move |world: &World, entity: Entity| {
                match world.get::<T>(entity) {
                    Some(value) => canonical_of(component, value).map(Some),
                    None => Ok(None),
                }
            }),
            verify: Arc::new(move |bytes: &[u8]| {
                decode_checked::<T>(component, decode, bytes).map(|_| ())
            }),
            apply: Arc::new(move |world: &mut World, entity: Entity, bytes: &[u8]| {
                let value = decode_checked::<T>(component, decode, bytes)?;
                if world.insert(entity, value) {
                    Ok(())
                } else {
                    Err(CanonicalCodecError::DeadEntity { entity })
                }
            }),
            remove: Arc::new(move |world: &mut World, entity: Entity| world.remove::<T>(entity)),
        };
        self.set_canonical_codec(codec);
        Ok(component)
    }

    /// The canonical codec registered for `component`, if any.
    #[must_use]
    pub fn canonical_codec(&self, component: ComponentId) -> Option<&ComponentCodec> {
        self.codecs
            .binary_search_by_key(&component, |(id, _)| *id)
            .ok()
            .map(|index| &self.codecs[index].1)
    }

    /// Every registered codec, in ascending component id order.
    ///
    /// The order is the component registry's dense order, which makes a diff
    /// report generated from this iterator deterministic.
    pub fn canonical_codecs(&self) -> impl Iterator<Item = &ComponentCodec> + '_ {
        self.codecs.iter().map(|(_, codec)| codec)
    }

    /// Number of registered canonical codecs.
    #[must_use]
    #[inline]
    pub fn canonical_codec_count(&self) -> usize {
        self.codecs.len()
    }

    /// Installs `codec`, replacing one for the same component id.
    ///
    /// Kept crate-visible because the reflected codec installation in
    /// `reflect_bridge` is the only other writer.
    pub(crate) fn set_canonical_codec(&mut self, codec: ComponentCodec) {
        match self
            .codecs
            .binary_search_by_key(&codec.component, |(id, _)| *id)
        {
            Ok(index) => self.codecs[index].1 = codec,
            Err(index) => self.codecs.insert(index, (codec.component, codec)),
        }
    }
}

/// Installs the reflection-derived codec for `T`, unless one is already there.
///
/// The encoding is `prism_reflect::to_canonical_binary` and the decoder is
/// `prism_reflect::from_binary` against a registry built here, so the codec
/// owns everything it needs and never touches the world's reflection state.
/// Returns whether a codec was installed.
#[cfg(feature = "reflect")]
fn reflect_encode<T: prism_reflect::Reflect>(
    component: ComponentId,
    value: &T,
) -> Result<Vec<u8>, CanonicalCodecError> {
    prism_reflect::to_canonical_binary(
        value as &dyn prism_reflect::Reflect,
        prism_reflect::CanonicalLimits::default(),
    )
    .map_err(|_| CanonicalCodecError::NotEncodable { component })
}

/// Decodes reflected bytes and enforces the unique-encoding invariant.
#[cfg(feature = "reflect")]
fn reflect_checked<T>(
    component: ComponentId,
    registry: &prism_reflect::TypeRegistry,
    type_info: &'static prism_reflect::TypeInfo,
    bytes: &[u8],
) -> Result<T, CanonicalCodecError>
where
    T: Component + prism_reflect::Reflect + prism_reflect::FromReflect,
{
    let decoded = prism_reflect::from_binary(bytes, registry, type_info)
        .map_err(|_| CanonicalCodecError::Malformed { component })?;
    let value = T::from_reflect(&*decoded).ok_or(CanonicalCodecError::Malformed { component })?;
    let re_encoded = reflect_encode(component, &value)?;
    if re_encoded == bytes {
        Ok(value)
    } else {
        Err(CanonicalCodecError::NonCanonical {
            component,
            offset: first_difference(&re_encoded, bytes),
        })
    }
}

/// Installs the reflection-derived codec for `T`, unless one is already there.
///
/// The encoding is `prism_reflect::to_canonical_binary` and the decoder is
/// `prism_reflect::from_binary` against a registry built here, so the codec
/// owns everything it needs and never touches the world's reflection state.
/// Returns whether a codec was installed.
#[cfg(feature = "reflect")]
pub(crate) fn install_reflect_codec<T>(components: &mut Components, component: ComponentId) -> bool
where
    T: Component
        + prism_reflect::Reflect
        + prism_reflect::FromReflect
        + prism_reflect::GetTypeRegistration,
{
    if components.canonical_codec(component).is_some() {
        return false;
    }
    let mut registry = prism_reflect::TypeRegistry::new();
    registry.register::<T>();
    let registry = Arc::new(registry);
    let type_info = <T as prism_reflect::GetTypeRegistration>::get_type_registration().type_info();
    let verify_registry = Arc::clone(&registry);
    let apply_registry = Arc::clone(&registry);
    let codec = ComponentCodec {
        component,
        encode_value: Arc::new(move |value: &dyn Any| {
            let value = value
                .downcast_ref::<T>()
                .ok_or(CanonicalCodecError::TypeMismatch { component })?;
            reflect_encode(component, value)
        }),
        encode_entity: Arc::new(move |world: &World, entity: Entity| {
            match world.get::<T>(entity) {
                Some(value) => reflect_encode(component, value).map(Some),
                None => Ok(None),
            }
        }),
        verify: Arc::new(move |bytes: &[u8]| {
            reflect_checked::<T>(component, &verify_registry, type_info, bytes)
                .map(|_decoded: T| ())
        }),
        apply: Arc::new(move |world: &mut World, entity: Entity, bytes: &[u8]| {
            let value = reflect_checked::<T>(component, &apply_registry, type_info, bytes)?;
            if world.insert(entity, value) {
                Ok(())
            } else {
                Err(CanonicalCodecError::DeadEntity { entity })
            }
        }),
        remove: Arc::new(move |world: &mut World, entity: Entity| world.remove::<T>(entity)),
    };
    components.set_canonical_codec(codec);
    true
}

#[cfg(test)]
#[path = "../text/unit/component_codec.rs"]
mod tests;
