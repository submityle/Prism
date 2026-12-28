//! M12 scene-model acceptance: typed validation, atomic refusal, deterministic
//! compilation, and installation into a live world.

use glam::Vec3;
use prism_physics_core::aero::{
    AeroBodyConfig, AeroInstallReport, AeroScene, AeroSceneError, AeroSurface, FlowField,
    FlowJet, FluidProperties, Gust, GroundEffect, MediumChoice, MediumProperty, MediumSlot,
    SceneBody, SpatialWind, Turbulence, WakeEmitter, WakeSource, WaterBody, WindField, WindShear,
    MAX_GUST_AMPLITUDE, MAX_WAKE_SPEED,
};
use prism_physics_core::snapshot::world_hash::hash_world;
use prism_physics_core::{BodyDesc, MassProperties, PhysicsWorld, WorldConfig};

const EPS: f32 = 1.0e-5;

fn dynamic_world() -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig::with_gravity(Vec3::new(0.0, -9.81, 0.0)))
}

fn spawn(world: &mut PhysicsWorld, position: Vec3) -> prism_physics_core::BodyHandle {
    world.spawn(
        BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
            inv_mass: 1.0,
            inv_inertia: Vec3::ONE,
        }),
    )
}

fn wing() -> AeroSurface {
    AeroSurface::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, Vec3::X, 1.5)
}

fn populated_scene(world: &mut PhysicsWorld) -> AeroScene {
    let glider = spawn(world, Vec3::new(0.0, 10.0, 0.0));
    let boat = spawn(world, Vec3::new(3.0, 0.0, 0.0));
    AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
        .with_air(FluidProperties::AIR_SEA_LEVEL)
        .with_water(WaterBody::new(0.0, 20.0, FluidProperties::WATER_FRESH))
        .with_wind(
            SpatialWind::new(Vec3::new(6.0, 0.0, 0.0))
                .with_shear(WindShear::new(5.0, Vec3::new(0.0, 0.15, 0.0)))
                .with_gust(Gust::new(
                    Vec3::new(2.0, 10.0, 0.0),
                    Vec3::X,
                    4.0,
                    8.0,
                ))
                .with_turbulence(Turbulence {
                    amplitude: Vec3::new(0.8, 0.4, 0.6),
                    cell_size: 6.0,
                    temporal_frequency: 0.3,
                    seed: 0x5EED_1234,
                }),
        )
        .with_ground_effect(GroundEffect {
            plane_point: Vec3::ZERO,
            plane_normal: Vec3::Y,
            influence_height: 4.0,
            lift_gain: 0.35,
            drag_gain: -0.1,
        })
        .with_wake(WakeSource::Fixed(FlowJet::new(
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::X,
            1.0,
            6.0,
            8.0,
        )))
        .with_wake(WakeSource::Trailing(WakeEmitter::new(glider, 0.6, 8.0)))
        .with_body(SceneBody::new(
            glider,
            AeroBodyConfig::default().with_surface(wing()),
        ))
        .with_body(
            SceneBody::new(boat, AeroBodyConfig::default().with_surface(wing()))
                .with_medium(MediumChoice::Water(0)),
        )
}

#[test]
fn valid_scene_compiles_to_one_composed_field() {
    let mut world = dynamic_world();
    let scene = populated_scene(&mut world);
    scene.validate().expect("populated scene is valid");

    let flow: WindField = scene.flow();
    assert_eq!(flow.base_velocity, Vec3::new(6.0, 0.0, 0.0));
    assert!((flow.shear.gradient.y - 0.15).abs() < EPS);
    assert_eq!(flow.gusts.len(), 1);
    assert_eq!(flow.slipstreams.len(), 1, "fixed wake compiles into the field");
    assert!(flow.downwash.is_empty());
    assert!((flow.ground_effect.influence_height - 4.0).abs() < EPS);
    // Trailing wakes are per-step and never compiled into the static field.
    assert_eq!(scene.wakes.len(), 2);

    // Compilation is a pure function of authored data.
    assert_eq!(flow, scene.flow());

    let report: AeroInstallReport = scene.install(&mut world).expect("live bodies install");
    assert_eq!(report.bodies, 2);
    assert_eq!(report.panels, 2);
    assert_eq!(report.water_regions, 1);
    assert_eq!(report.fixed_wakes, 1);
    assert_eq!(report.trailing_wakes, 1);
    assert_eq!(world.aero_bodies.len(), 2);
    assert_eq!(world.aero_field(), &flow);
    assert_eq!(world.config.gravity, Vec3::new(0.0, -9.81, 0.0));
    assert_eq!(report, scene.report());
}

#[test]
fn install_is_idempotent_and_replaces_previous_registrations() {
    let mut world = dynamic_world();
    let scene = populated_scene(&mut world);
    scene.install(&mut world).expect("first install");
    let first: Vec<_> = world
        .aero_bodies
        .iter()
        .map(|registration| registration.body)
        .collect();
    scene.install(&mut world).expect("second install");
    let second: Vec<_> = world
        .aero_bodies
        .iter()
        .map(|registration| registration.body)
        .collect();
    assert_eq!(first, second, "reinstall preserves registration order");
    assert_eq!(world.aero_bodies.len(), 2);
}

#[test]
fn media_select_body_fluid_constants() {
    let mut world = dynamic_world();
    let body = spawn(&mut world, Vec3::new(0.0, 0.0, 0.0));
    let scene = AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
        .with_air(FluidProperties::new(1.2, 1.5e-5))
        .with_water(WaterBody::new(-1.5, 12.0, FluidProperties::new(1025.0, 1.05e-6)))
        .with_body(
            SceneBody::new(body, AeroBodyConfig::default().with_surface(wing()))
                .with_medium(MediumChoice::Water(0)),
        );
    let config = scene.config_for(0);
    assert!((config.model.air_density - 1.2).abs() < EPS);
    assert!((config.model.water_density - 1025.0).abs() < EPS);
    let plane = config.model.water_plane.expect("water medium sets a plane");
    assert!((plane.point.y + 1.5).abs() < EPS);
    assert!((plane.density - 1025.0).abs() < EPS);
    assert_eq!(config.surfaces.len(), 1);
}

#[test]
fn zero_gravity_and_air_only_scene_installs() {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(Vec3::ZERO));
    let body = spawn(&mut world, Vec3::ZERO);
    let scene = AeroScene::new(Vec3::ZERO).with_config(body, AeroBodyConfig::default());
    assert!(scene.install(&mut world).is_ok());
    assert_eq!(world.aero_bodies.len(), 1);
    assert_eq!(world.config.gravity, Vec3::ZERO);
}

fn refused(scene: &AeroScene, expected: AeroSceneError) {
    let mut world = dynamic_world();
    let body = spawn(&mut world, Vec3::ZERO);
    let scene = scene.clone().with_config(body, AeroBodyConfig::default());
    let before = hash_world(&world).expect("hashable world");
    let result = scene.install(&mut world);
    assert_eq!(result, Err(expected), "scene must be refused with a typed error");
    assert_eq!(
        hash_world(&world).expect("hashable world"),
        before,
        "a refused install must not mutate the world"
    );
    assert!(world.aero_bodies.is_empty());
    assert_eq!(world.aero_field(), &WindField::default());
}

#[test]
fn non_finite_field_is_refused() {
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(SpatialWind::new(Vec3::new(f32::NAN, 0.0, 0.0))),
        AeroSceneError::NonFiniteField {
            field: "base wind velocity",
        },
    );
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_air(FluidProperties::new(f32::INFINITY, 1.5e-5)),
        AeroSceneError::MissingMediumProperty {
            medium: MediumSlot::Air,
            property: MediumProperty::Density,
        },
    );
}

#[test]
fn medium_without_density_or_viscosity_is_refused() {
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0)).with_air(FluidProperties::new(0.0, 1.5e-5)),
        AeroSceneError::MissingMediumProperty {
            medium: MediumSlot::Air,
            property: MediumProperty::Density,
        },
    );
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0)).with_air(FluidProperties::new(1.2, 0.0)),
        AeroSceneError::MissingMediumProperty {
            medium: MediumSlot::Air,
            property: MediumProperty::Viscosity,
        },
    );
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_water(WaterBody::new(0.0, 0.0, FluidProperties::WATER_FRESH)),
        AeroSceneError::MissingMediumProperty {
            medium: MediumSlot::Water(0),
            property: MediumProperty::Depth,
        },
    );
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_water(WaterBody::new(0.0, 5.0, FluidProperties::new(0.0, 1.0e-6))),
        AeroSceneError::MissingMediumProperty {
            medium: MediumSlot::Water(0),
            property: MediumProperty::Density,
        },
    );
}

#[test]
fn overlapping_media_with_conflicting_density_is_refused() {
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_water(WaterBody::new(0.0, 10.0, FluidProperties::WATER_FRESH))
            .with_water(WaterBody::new(-2.0, 10.0, FluidProperties::new(1025.0, 1.05e-6))),
        AeroSceneError::ConflictingMedia {
            first: 0,
            second: 1,
            density_first: 998.2,
            density_second: 1025.0,
        },
    );
}

#[test]
fn unbounded_gust_amplitude_is_refused() {
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0)).with_wind(
            SpatialWind::new(Vec3::ZERO)
                .with_gust(Gust::new(Vec3::ZERO, Vec3::X, MAX_GUST_AMPLITUDE * 2.0, 5.0)),
        ),
        AeroSceneError::UnboundedGustAmplitude {
            index: 0,
            amplitude: MAX_GUST_AMPLITUDE * 2.0,
            maximum: MAX_GUST_AMPLITUDE,
        },
    );
}

#[test]
fn zero_length_wake_axis_is_refused() {
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_wake(WakeSource::Fixed(FlowJet::new(Vec3::ZERO, Vec3::ZERO, 1.0, 4.0, 5.0))),
        AeroSceneError::ZeroLengthWakeAxis { source: 0 },
    );
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_wake(WakeSource::Fixed(FlowJet::new(
                Vec3::ZERO,
                Vec3::X,
                1.0,
                4.0,
                MAX_WAKE_SPEED * 2.0,
            ))),
        AeroSceneError::DegenerateWake {
            source: 0,
            reason: "wake speed exceeds the authored bound",
        },
    );
}

#[test]
fn unbounded_shear_is_refused() {
    refused(
        &AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
            .with_wind(SpatialWind::new(Vec3::ZERO).with_shear(WindShear::new(0.0, Vec3::Y * 1.0e3))),
        AeroSceneError::UnboundedShear {
            gradient: 1.0e3,
            maximum: 20.0,
        },
    );
}

#[test]
fn missing_and_duplicate_bodies_are_refused_before_mutation() {
    let mut world = dynamic_world();
    let body = spawn(&mut world, Vec3::ZERO);
    let before = hash_world(&world).expect("hashable world");
    let missing = AeroScene::new(Vec3::ZERO)
        .with_config(prism_physics_core::BodyHandle::INVALID, AeroBodyConfig::default());
    assert_eq!(
        missing.install(&mut world),
        Err(AeroSceneError::MissingBody { body: 0 })
    );
    assert_eq!(hash_world(&world).expect("hashable world"), before);

    let duplicate = AeroScene::new(Vec3::ZERO)
        .with_config(body, AeroBodyConfig::default())
        .with_config(body, AeroBodyConfig::default());
    assert_eq!(
        duplicate.install(&mut world),
        Err(AeroSceneError::DuplicateBody { body: 1 })
    );
    assert_eq!(hash_world(&world).expect("hashable world"), before);
    assert!(world.aero_bodies.is_empty());
}

#[test]
fn unknown_water_region_is_refused() {
    let mut world = dynamic_world();
    let body = spawn(&mut world, Vec3::ZERO);
    let scene = AeroScene::new(Vec3::ZERO).with_body(
        SceneBody::new(body, AeroBodyConfig::default()).with_medium(MediumChoice::Water(2)),
    );
    let before = hash_world(&world).expect("hashable world");
    assert_eq!(
        scene.install(&mut world),
        Err(AeroSceneError::UnknownWaterBody { body: 0, water: 2 })
    );
    assert_eq!(hash_world(&world).expect("hashable world"), before);
}

#[test]
fn composed_field_serves_the_cpu_sampler_with_shear_and_wake() {
    let mut world = dynamic_world();
    let glider = spawn(&mut world, Vec3::new(0.0, 10.0, 0.0));
    let scene = AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
        .with_wind(
            SpatialWind::new(Vec3::new(6.0, 0.0, 0.0))
                .with_shear(WindShear::new(5.0, Vec3::new(0.0, 0.15, 0.0))),
        )
        .with_ground_effect(GroundEffect {
            plane_point: Vec3::ZERO,
            plane_normal: Vec3::Y,
            influence_height: 4.0,
            lift_gain: 0.35,
            drag_gain: -0.1,
        })
        .with_wake(WakeSource::Fixed(FlowJet::new(
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::X,
            1.5,
            10.0,
            4.0,
        )))
        .with_config(glider, AeroBodyConfig::default().with_surface(wing()));
    let flow = scene.flow();
    let point = Vec3::new(0.0, 12.0, 0.0);
    let sample = flow.sample(point, 0.25);
    // Base + shear (height 12 above reference 5) + the fixed wake on its axis.
    assert!((sample.velocity.x - (6.0 + 4.0)).abs() < 1.0e-4);
    assert!((sample.velocity.y - 0.15 * 7.0).abs() < 1.0e-4);
    assert!(sample.velocity.is_finite() && sample.acceleration.is_finite());

    let ground = flow.ground_effect(Vec3::new(2.0, 1.0, 0.0));
    assert!(ground.lift > 1.0 && ground.lift < 1.35);
    assert!(ground.drag < 1.0);
}

#[test]
fn trailing_wake_appears_only_while_the_emitter_moves() {
    let mut world = dynamic_world();
    let glider = spawn(&mut world, Vec3::new(0.0, 10.0, 0.0));
    let scene = AeroScene::new(Vec3::new(0.0, -9.81, 0.0))
        .with_wake(WakeSource::Trailing(WakeEmitter::new(glider, 0.6, 8.0)))
        .with_config(glider, AeroBodyConfig::default());
    scene.install(&mut world).expect("install");
    let wakes = scene.trailing_wakes(&world);
    assert!(wakes.is_empty(), "no motion means no trailing wake");

    assert!(world
        .bodies
        .set_linear_velocity(glider, Vec3::new(12.0, 0.0, 0.0)));
    let wakes = scene.trailing_wakes(&world);
    assert_eq!(wakes.len(), 1);
    let jet = wakes[0].0;
    assert!(jet.direction.x < -0.99, "wake points opposite the motion");
    assert!(jet.length > 0.0 && jet.length <= 8.0);
}
