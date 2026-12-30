//! Exact-type property override application for reflected live components.

use alloc::string::String;

use crate::overrides::{OverrideValue, PropertyOverride};
use prism_ecs::entity::Entity;
use prism_ecs::world::World;
use prism_reflect::{reflect_path_mut, ParsedPath, Reflect, StableTypeId};

/// Failure while applying one property override to a live entity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PropertyApplyError {
    /// The entity or reflected component is not present in the world.
    MissingComponent,
    /// The scene field path could not be represented by the reflect path parser.
    InvalidPath,
    /// Aggregate bytes and other opaque values require a typed materializer.
    UnsupportedValue,
    /// The override scalar has a different concrete type from the reflected slot.
    TypeMismatch,
    /// The reflected path rejected the write.
    WriteRejected,
    /// One atomic batch targeted more than one reflected component type.
    MixedComponent,
}

/// Applies one exact-type scalar/string property override to a live reflected component.
///
/// The component is marked changed through `World::get_reflect_mut`. Numeric
/// coercion, schema metadata clamping, and aggregate `Bytes` values are not
/// silently guessed; callers receive a structured error instead.
pub fn apply_property_override(
    world: &mut World,
    entity: Entity,
    property: &PropertyOverride,
) -> Result<(), PropertyApplyError> {
    let type_id = StableTypeId::from_raw(property.component.raw());
    let component = world
        .get_reflect_mut(entity, type_id)
        .ok_or(PropertyApplyError::MissingComponent)?;
    apply_property_to_reflect_for_replay(component, property)
}

/// Applies several properties atomically to one reflected component.
///
/// Every property is first applied to a reflected clone. The live ECS column
/// is written exactly once only after all properties succeed, so a later path
/// or type failure cannot leave an earlier override partially committed.
pub fn apply_property_overrides(
    world: &mut World,
    entity: Entity,
    properties: &[PropertyOverride],
) -> Result<(), PropertyApplyError> {
    let Some(first) = properties.first() else {
        return Ok(());
    };
    if properties
        .iter()
        .any(|property| property.component != first.component)
    {
        return Err(PropertyApplyError::MixedComponent);
    }
    let type_id = StableTypeId::from_raw(first.component.raw());
    let current = world
        .get_reflect(entity, type_id)
        .ok_or(PropertyApplyError::MissingComponent)?;
    let mut staged = current.reflect_clone();
    for property in properties {
        apply_property_to_reflect_for_replay(&mut *staged, property)?;
    }
    if world.insert_reflect(entity, &*staged) {
        Ok(())
    } else {
        Err(PropertyApplyError::WriteRejected)
    }
}

pub(crate) fn apply_property_to_reflect_for_replay(
    component: &mut dyn Reflect,
    property: &PropertyOverride,
) -> Result<(), PropertyApplyError> {
    let path = reflect_path_text(&property.path);
    let parsed = ParsedPath::parse(&path).map_err(|_| PropertyApplyError::InvalidPath)?;
    let slot = reflect_path_mut(component, &parsed).ok_or(PropertyApplyError::InvalidPath)?;

    match &property.value {
        OverrideValue::Bool(value) => apply(slot, value),
        OverrideValue::I64(value) => apply(slot, value),
        OverrideValue::U64(value) => apply(slot, value),
        OverrideValue::F32(value) => apply(slot, value),
        OverrideValue::F64(value) => apply(slot, value),
        OverrideValue::Str(value) => apply(slot, value),
        OverrideValue::Bytes(_) => Err(PropertyApplyError::UnsupportedValue),
    }
}

fn apply(target: &mut dyn Reflect, value: &dyn Reflect) -> Result<(), PropertyApplyError> {
    target
        .apply(value)
        .map_err(|_| PropertyApplyError::TypeMismatch)
}

fn reflect_path_text(path: &crate::path::FieldPath) -> String {
    let mut text = String::new();
    for (index, segment) in path.segments().iter().enumerate() {
        match segment {
            crate::path::FieldSegment::Name(name) => {
                if index != 0 {
                    text.push('.');
                }
                text.push_str(name);
            }
            crate::path::FieldSegment::Index(value) => {
                text.push('[');
                text.push_str(&value.to_string());
                text.push(']');
            }
        }
    }
    text
}
