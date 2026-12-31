//! Behavioural tests for canonical component codecs.
//!
//! Mounted from `src/component_codec.rs` through `#[path]`, so `src/` stays free
//! of `#[cfg(test)]` modules (CODE_RULES §8).

use alloc::vec::Vec;

use crate::component::{Component, ComponentId};
use crate::component_codec::{
    first_difference, CanonicalCodecError, CanonicalDecodeError, ComponentCodec,
};
use crate::entity::Entity;
use crate::world::World;

/// A component with a hand-written canonical encoding.
///
/// `u32::MAX` deliberately has no encoding, modelling a value that must not be
/// written to a record (a non-finite float, a value over a resource limit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counter(u32);

impl Component for Counter {
    fn encode_canonical(&self) -> Option<Vec<u8>> {
        if self.0 == u32::MAX {
            None
        } else {
            Some(self.0.to_le_bytes().to_vec())
        }
    }
}

/// A second manual component, to prove codecs are per type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tint(u8);

impl Component for Tint {
    fn encode_canonical(&self) -> Option<Vec<u8>> {
        Some(Vec::from([self.0]))
    }
}

/// A component that keeps the default hook: it declares no encoding at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bare(i32);

impl Component for Bare {}

/// A tolerant decoder: reads four little-endian bytes and ignores padding.
///
/// Real decoders are tolerant in exactly this way (LEB128 has redundant short
/// forms, container encodings have many orders), which is why the codec
/// re-encodes instead of trusting the decoder to be strict.
fn decode_counter(bytes: &[u8]) -> Result<Counter, CanonicalDecodeError> {
    let head = bytes.get(..4).ok_or(CanonicalDecodeError::Malformed)?;
    let mut raw = [0u8; 4];
    raw.copy_from_slice(head);
    Ok(Counter(u32::from_le_bytes(raw)))
}

/// A strict decoder, used to prove a later registration replaces an earlier one.
fn decode_counter_strict(bytes: &[u8]) -> Result<Counter, CanonicalDecodeError> {
    if bytes.len() != 4 {
        return Err(CanonicalDecodeError::Malformed);
    }
    decode_counter(bytes)
}

fn decode_tint(bytes: &[u8]) -> Result<Tint, CanonicalDecodeError> {
    match bytes {
        [value] => Ok(Tint(*value)),
        _ => Err(CanonicalDecodeError::Malformed),
    }
}

/// A registry with both manual codecs installed, plus the ids they landed on.
fn registry() -> (crate::component::Components, ComponentId, ComponentId) {
    let mut components = crate::component::Components::new();
    let counter = components
        .register_canonical_codec(decode_counter)
        .expect("registration succeeds");
    let tint = components
        .register_canonical_codec(decode_tint)
        .expect("registration succeeds");
    (components, counter, tint)
}

/// A world whose own registry has both manual codecs installed.
fn world_with_codecs() -> (World, ComponentId, ComponentId) {
    let mut world = World::new();
    let counter = world
        .components_mut()
        .register_canonical_codec(decode_counter)
        .expect("registration succeeds");
    let tint = world
        .components_mut()
        .register_canonical_codec(decode_tint)
        .expect("registration succeeds");
    (world, counter, tint)
}

fn codec(world: &World, id: ComponentId) -> ComponentCodec {
    world
        .components()
        .canonical_codec(id)
        .expect("codec is registered")
        .clone()
}

#[test]
fn unregistered_component_has_no_codec() {
    let mut components = crate::component::Components::new();
    let id = components.register::<Counter>();
    assert!(components.canonical_codec(id).is_none());
    assert_eq!(components.canonical_codec_count(), 0);
    assert!(components.canonical_codecs().next().is_none());
}

#[test]
fn default_hook_declares_no_encoding() {
    assert_eq!(Bare(7).encode_canonical(), None);
    let mut components = crate::component::Components::new();
    let id = components
        .register_canonical_codec::<Bare>(|_bytes| Err(CanonicalDecodeError::Malformed))
        .expect("registration succeeds");
    let codec = components.canonical_codec(id).expect("codec is registered");
    assert_eq!(
        codec.encode_value(&Bare(7)),
        Err(CanonicalCodecError::NotEncodable { component: id })
    );
}

#[test]
fn same_value_encodes_to_same_bytes() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    let first = codec.encode_value(&Counter(9)).expect("encodable");
    let second = codec.encode_value(&Counter(9)).expect("encodable");
    assert_eq!(first, second);
    assert_eq!(first, 9u32.to_le_bytes().to_vec());
}

#[test]
fn different_values_encode_to_different_bytes() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    let low = codec.encode_value(&Counter(9)).expect("encodable");
    let high = codec.encode_value(&Counter(10)).expect("encodable");
    assert_ne!(low, high);
}

#[test]
fn encode_value_rejects_a_foreign_type() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    assert_eq!(
        codec.encode_value(&Tint(1)),
        Err(CanonicalCodecError::TypeMismatch { component: counter })
    );
}

#[test]
fn canonical_bytes_verify() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    let bytes = codec.encode_value(&Counter(3)).expect("encodable");
    assert_eq!(codec.verify(&bytes), Ok(()));
}

#[test]
fn padded_input_is_rejected_as_non_canonical() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    let mut padded = codec.encode_value(&Counter(3)).expect("encodable");
    padded.extend_from_slice(&[0, 0]);
    assert_eq!(
        codec.verify(&padded),
        Err(CanonicalCodecError::NonCanonical {
            component: counter,
            offset: 4,
        })
    );
}

#[test]
fn malformed_input_is_rejected() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    assert_eq!(
        codec.verify(&[1, 2]),
        Err(CanonicalCodecError::Malformed { component: counter })
    );
}

#[test]
fn unencodable_value_is_an_error_not_a_short_encoding() {
    let (components, counter, _tint) = registry();
    let codec = components.canonical_codec(counter).expect("codec");
    assert_eq!(
        codec.encode_value(&Counter(u32::MAX)),
        Err(CanonicalCodecError::NotEncodable { component: counter })
    );
    // The same input cannot be verified either: with no canonical spelling to
    // compare against, the input is refused rather than accepted.
    assert_eq!(
        codec.verify(&u32::MAX.to_le_bytes()),
        Err(CanonicalCodecError::NotEncodable { component: counter })
    );
}

#[test]
fn encode_entity_distinguishes_absent_from_uncodable() {
    let (mut world, counter, _tint) = world_with_codecs();
    let codec = codec(&world, counter);
    let present = world.spawn(Counter(5));
    let unencodable = world.spawn(Counter(u32::MAX));
    let absent = world.spawn(());

    assert_eq!(
        codec.encode_entity(&world, present),
        Ok(Some(5u32.to_le_bytes().to_vec()))
    );
    assert_eq!(
        codec.encode_entity(&world, unencodable),
        Err(CanonicalCodecError::NotEncodable { component: counter })
    );
    assert_eq!(codec.encode_entity(&world, absent), Ok(None));
}

#[test]
fn apply_writes_the_decoded_value() {
    let (mut world, counter, _tint) = world_with_codecs();
    let codec = codec(&world, counter);
    let entity = world.spawn(());
    codec
        .apply(&mut world, entity, &7u32.to_le_bytes())
        .expect("canonical bytes apply");
    assert_eq!(world.get::<Counter>(entity), Some(&Counter(7)));
}

#[test]
fn rejected_apply_leaves_the_world_untouched() {
    let (mut world, counter, _tint) = world_with_codecs();
    let codec = codec(&world, counter);
    let entity = world.spawn(Counter(1));
    let before = world.entity_count();
    let mut padded = 8u32.to_le_bytes().to_vec();
    padded.push(0);
    assert_eq!(
        codec.apply(&mut world, entity, &padded),
        Err(CanonicalCodecError::NonCanonical {
            component: counter,
            offset: 4,
        })
    );
    assert_eq!(world.get::<Counter>(entity), Some(&Counter(1)));
    assert_eq!(world.entity_count(), before);
}

#[test]
fn apply_reports_a_dead_entity() {
    let (mut world, counter, _tint) = world_with_codecs();
    let codec = codec(&world, counter);
    let entity = world.spawn(());
    let before = world.entity_count();
    assert!(world.despawn(entity));
    assert_eq!(
        codec.apply(&mut world, entity, &1u32.to_le_bytes()),
        Err(CanonicalCodecError::DeadEntity { entity })
    );
    // A refused apply must not spawn resurrection state: the world keeps the
    // entity count it had before the failed write.
    assert_eq!(world.entity_count(), before - 1);
}

#[test]
fn remove_clears_the_component() {
    let (mut world, counter, _tint) = world_with_codecs();
    let codec = codec(&world, counter);
    let entity: Entity = world.spawn(Counter(2));
    assert!(codec.remove(&mut world, entity));
    assert!(world.get::<Counter>(entity).is_none());
    assert!(!codec.remove(&mut world, entity));
}

#[test]
fn codecs_iterate_in_component_id_order() {
    let (components, counter, tint) = registry();
    assert_eq!(components.canonical_codec_count(), 2);
    let ids: Vec<ComponentId> = components
        .canonical_codecs()
        .map(|c| c.component())
        .collect();
    assert_eq!(ids, Vec::from([counter, tint]));
    assert!(counter < tint);
}

#[test]
fn a_later_registration_replaces_the_earlier_one() {
    let mut components = crate::component::Components::new();
    let id = components
        .register_canonical_codec(decode_counter)
        .expect("registration succeeds");
    let mut padded = 3u32.to_le_bytes().to_vec();
    padded.push(0);
    assert!(
        components
            .canonical_codec(id)
            .expect("codec")
            .verify(&padded)
            .is_err(),
        "the tolerant decoder accepts padding, but the encoder proves it non-canonical"
    );
    let id_again = components
        .register_canonical_codec(decode_counter_strict)
        .expect("registration succeeds");
    assert_eq!(id, id_again, "re-registration reuses the component id");
    assert_eq!(
        components
            .canonical_codec(id)
            .expect("codec")
            .verify(&padded),
        Err(CanonicalCodecError::Malformed { component: id }),
        "the strict decoder now rejects the padded input at decode time"
    );
    assert_eq!(components.canonical_codec_count(), 1);
}

#[test]
fn first_difference_points_at_the_first_mismatch() {
    assert_eq!(first_difference(b"abc", b"abd"), 2);
    assert_eq!(
        first_difference(b"ab", b"abc"),
        2,
        "a prefix differs at its end"
    );
    assert_eq!(first_difference(b"abc", b"abc"), 3);
}

/// Tests for components that get a codec from the reflect registry instead of a
/// hand-written hook.
#[cfg(feature = "reflect")]
mod reflect_derived {
    use super::*;
    use prism_reflect::{
        to_binary, to_canonical_binary, CanonicalLimits, FromReflect, GetTypeRegistration, Reflect,
    };

    /// A reflected component with no hand-written hook at all.
    #[derive(Reflect, Clone, Copy, Debug, PartialEq)]
    struct Pos {
        x: f32,
        y: f32,
    }

    impl Component for Pos {}

    /// A reflected component that also has a manual hook, to prove the manual
    /// encoding wins over the derived one.
    #[derive(Reflect, Clone, Copy, Debug, PartialEq)]
    struct Tagged {
        weight: f32,
    }

    impl Component for Tagged {
        fn encode_canonical(&self) -> Option<Vec<u8>> {
            Some(Vec::from([self.weight.to_bits() as u8]))
        }
    }

    fn decode_tagged(bytes: &[u8]) -> Result<Tagged, CanonicalDecodeError> {
        match bytes {
            [low] => Ok(Tagged {
                weight: f32::from_bits(u32::from(*low)),
            }),
            _ => Err(CanonicalDecodeError::Malformed),
        }
    }

    /// Registers the reflected component and returns its component id.
    fn reflect_registry<T>(world: &mut World) -> ComponentId
    where
        T: Component + Reflect + FromReflect + GetTypeRegistration + Clone,
    {
        world.register_reflect_component::<T>();
        world
            .components()
            .id_of::<T>()
            .expect("the component is registered")
    }

    #[test]
    fn reflect_registration_derives_a_codec() {
        let mut world = World::new();
        let id = reflect_registry::<Pos>(&mut world);
        let codec = codec(&world, id);
        assert_eq!(
            Pos { x: 1.0, y: 2.0 }.encode_canonical(),
            None,
            "the type itself still declares no hand-written encoding"
        );

        let value = Pos { x: 1.0, y: -3.5 };
        let encoded = codec
            .encode_value(&value)
            .expect("the derived codec encodes");
        assert_eq!(
            encoded,
            to_binary(&value).expect("the value serializes"),
            "the canonical encoding is the template row payload, byte for byte"
        );
        assert_eq!(
            encoded,
            to_canonical_binary(&value, CanonicalLimits::default()).expect("canonical"),
            "and it is the canonical spelling of that payload"
        );
        assert_eq!(codec.verify(&encoded), Ok(()));
    }

    #[test]
    fn derived_codec_round_trips_across_worlds() {
        let value = Pos { x: 0.5, y: 12.25 };
        let mut source = World::new();
        let source_id = reflect_registry::<Pos>(&mut source);
        let source_codec = codec(&source, source_id);
        let source_entity = source.spawn(value);
        let bytes = source_codec
            .encode_entity(&source, source_entity)
            .expect("encodable")
            .expect("the component is present");

        let mut target = World::new();
        reflect_registry::<Pos>(&mut target);
        let target_entity = target.spawn(());
        source_codec
            .apply(&mut target, target_entity, &bytes)
            .expect("the bytes apply to the other world");
        assert_eq!(target.get::<Pos>(target_entity), Some(&value));
    }

    #[test]
    fn negative_zero_has_one_spelling() {
        let mut world = World::new();
        let id = reflect_registry::<Pos>(&mut world);
        let codec = codec(&world, id);
        let negative = Pos { x: -0.0, y: 1.0 };
        let positive = Pos { x: 0.0, y: 1.0 };
        assert_eq!(
            codec.encode_value(&negative).expect("encodable"),
            codec.encode_value(&positive).expect("encodable"),
            "canonical encoding folds negative zero onto positive zero"
        );
        let raw = to_binary(&negative).expect("serializes");
        assert!(
            matches!(
                codec.verify(&raw),
                Err(CanonicalCodecError::NonCanonical { component, .. }) if component == id
            ),
            "the raw to_binary spelling of -0.0 must be refused as non-canonical"
        );
    }

    #[test]
    fn manual_hook_wins_over_the_derived_codec() {
        let mut world = World::new();
        world
            .components_mut()
            .register_canonical_codec(decode_tagged)
            .expect("manual registration succeeds");
        let id = reflect_registry::<Tagged>(&mut world);
        let codec = codec(&world, id);
        let value = Tagged { weight: 2.5 };
        assert_eq!(
            codec.encode_value(&value).expect("encodable"),
            value.encode_canonical().expect("the manual hook encodes"),
            "a hand-written codec is not replaced by the reflected one"
        );
        assert_ne!(
            codec.encode_value(&value).expect("encodable"),
            to_binary(&value).expect("serializes")
        );
    }
}
