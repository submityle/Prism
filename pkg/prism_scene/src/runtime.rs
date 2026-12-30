//! High-level scene runtime entry points.
//!
//! `spawn_typed_plan` is intentionally low-level: it only owns reservation and
//! typed materialization. This module adds the public scene transaction that
//! callers need in production. Template validation, override validation,
//! anchor installation, override replay, and rollback are one operation, so a
//! failed scene load cannot leave a partially visible instance in the world.

use crate::instantiate::{
    despawn_instance, spawn_typed_plan, InstantiateError, SceneAttachError, SceneSpawn,
    TypedSpawnPlan,
};
use crate::override_replay::{
    replay_overrides_with_registry, OverrideReplayError, StructuralDecoderRegistry,
};
use crate::overrides::{OverrideError, OverrideSet};
use crate::residency::ResidencyTier;
use crate::template::{SceneTemplate, TemplateError};
use alloc::boxed::Box;
use prism_ecs::world::World;

/// Failure while loading a complete scene instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneSpawnError {
    /// The template is not internally consistent.
    Template(TemplateError),
    /// The sparse override set does not match the template plan.
    Overrides(OverrideError),
    /// Reservation or typed materialization failed.
    Instantiate(InstantiateError),
    /// The root anchor could not be installed.
    Attach(SceneAttachError),
    /// The override transaction failed after the entities were materialized.
    Replay(OverrideReplayError),
}

/// Spawns a complete scene transaction.
///
/// The typed plan is the safe bridge from serialized scene data to concrete
/// ECS components. `overrides` is validated against the same template plan
/// before any entity is reserved. If anchor installation or override replay
/// fails, every entity owned by this call is despawned before the error is
/// returned. On success, the root anchor retains a clone of the sparse delta.
pub fn spawn_scene(
    world: &mut World,
    template: &SceneTemplate,
    typed: TypedSpawnPlan,
    overrides: Option<&OverrideSet>,
    tier: ResidencyTier,
) -> Result<SceneSpawn, SceneSpawnError> {
    template.validate().map_err(SceneSpawnError::Template)?;
    if let Some(overrides) = overrides {
        overrides
            .validate_for_plan(&template.plan)
            .map_err(SceneSpawnError::Overrides)?;
    }

    let spawn =
        spawn_typed_plan(world, &template.plan, typed).map_err(SceneSpawnError::Instantiate)?;
    if let Err(error) = spawn.attach_instance(world, template.guid, tier) {
        despawn_instance(world, &spawn);
        return Err(SceneSpawnError::Attach(error));
    }

    if let Some(overrides) = overrides.filter(|value| !value.is_empty()) {
        if let Err(error) = crate::override_replay::replay_overrides(world, &spawn, overrides) {
            despawn_instance(world, &spawn);
            return Err(SceneSpawnError::Replay(error));
        }
        if let Some(root) = spawn.root
            && let Some(mut instance) = world.get_mut::<crate::SceneInstance>(root)
        {
            instance.overrides = Some(Box::new(overrides.clone()));
        }
    }
    Ok(spawn)
}

/// Spawns a scene and replays structural overrides through a typed decoder
/// registry. This is the complete runtime entry point for `AddEntity`,
/// `RemoveEntity`, `AddComponent`, and `RemoveComponent` in addition to
/// property overrides.
pub fn spawn_scene_with_registry(
    world: &mut World,
    template: &SceneTemplate,
    typed: TypedSpawnPlan,
    overrides: Option<&OverrideSet>,
    registry: &StructuralDecoderRegistry,
    tier: ResidencyTier,
) -> Result<SceneSpawn, SceneSpawnError> {
    template.validate().map_err(SceneSpawnError::Template)?;
    if let Some(overrides) = overrides {
        overrides
            .validate_for_plan(&template.plan)
            .map_err(SceneSpawnError::Overrides)?;
    }

    let mut spawn =
        spawn_typed_plan(world, &template.plan, typed).map_err(SceneSpawnError::Instantiate)?;
    if let Err(error) = spawn.attach_instance(world, template.guid, tier) {
        despawn_instance(world, &spawn);
        return Err(SceneSpawnError::Attach(error));
    }

    if let Some(overrides) = overrides.filter(|value| !value.is_empty()) {
        if let Err(error) = replay_overrides_with_registry(world, &mut spawn, overrides, registry) {
            despawn_instance(world, &spawn);
            return Err(SceneSpawnError::Replay(error));
        }
        if let Some(root) = spawn.root {
            let mut instance = spawn.scene_instance(template.guid, tier);
            instance.overrides = Some(Box::new(overrides.clone()));
            if !world.insert(root, instance) {
                despawn_instance(world, &spawn);
                return Err(SceneSpawnError::Attach(SceneAttachError::InsertRejected(
                    root,
                )));
            }
        }
    }
    Ok(spawn)
}
