//! M13 asset conversion through the ECS bridge.

use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::joint::ragdoll::skeleton::RagdollAsset;
use prism_physics_ecs::ragdoll::{spawn_skeleton_standing, EcsRagdollBindings};
use prism_physics_ecs::*;

fn app() -> App {
    let mut app = App::new();
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .gravity = Vec3::ZERO;
    app
}

#[test]
fn a_skeleton_becomes_one_entity_per_bone_with_a_bound_ragdoll() {
    let mut app = app();
    let skeleton = RagdollAsset::humanoid().validate().expect("humanoid validates");
    let (owner, parts) = {
        let world = app.world_mut();
        spawn_skeleton_standing(world, &skeleton, 0.0)
    };
    assert_eq!(parts.len(), 16, "one entity per bone");

    app.update();
    app.update();

    let world = app.world();
    let bindings = world.resource::<EcsRagdollBindings>();
    let binding = bindings.ragdoll(owner).expect("the ragdoll is bound");
    assert_eq!(binding.definition().parts.len(), 16);
    for (part, entity) in &parts {
        assert!(
            world.get::<RigidBody>(*entity).is_some(),
            "part {part:?} lost its rigid body"
        );
        assert!(
            binding.body(*part).is_some(),
            "part {part:?} has no generational body"
        );
    }
}
