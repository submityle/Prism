//! M12 determinism and snapshot acceptance: two identical aero runs must
//! produce a bit-identical world hash, and a snapshot restored mid-flight must
//! continue bit-identically.
//!
//! The scene exercises every field contributor (steady shear, gust, seeded
//! turbulence, a fixed wake, a trailing wake, ground effect) and every aero
//! force path (panels, thrusters with reaction torque, buoyancy, added mass,
//! Magnus), so a hidden ordering or RNG dependence cannot slip through.

use glam::Vec3;
use prism_physics_core::aero::{
    AeroBodyConfig, AeroScene, AeroSurface, CpuFlowBatch, FlowJet, FluidKind, FluidPlane,
    FluidProperties, Gust, MagnusParams, MediumChoice, SceneBody, SpatialWind, Thruster,
    Turbulence, WakeEmitter, WakeSource, WaterBody, WindShear, AddedMass,
};
use prism_physics_core::snapshot::world::FullStateSnapshot;
use prism_physics_core::snapshot::world_hash::hash_world;
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::state::handle::BodyHandle;
use prism_physics_core::{PhysicsWorld, WorldConfig};

const DT: f32 = 1.0 / 120.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const BODIES: usize = 12;
const STEPS: usize = 120;

fn panel(position: Vec3, area: f32) -> AeroSurface {
    let mut surface = AeroSurface::new(position, Vec3::Y, Vec3::NEG_X, area);
    surface.local_span = Vec3::Z;
    surface
}

/// A deterministic populated aero world: the same call sequence yields the same
/// authored scene every time.
fn populated() -> (PhysicsWorld, AeroScene, Vec<BodyHandle>, BodyHandle) {
    let mut world = PhysicsWorld::new(WorldConfig::with_gravity(GRAVITY));
    let mut scene = AeroScene::new(GRAVITY)
        .with_air(FluidProperties::AIR_SEA_LEVEL)
        .with_water(WaterBody::new(-2.0, 40.0, FluidProperties::WATER_FRESH))
        .with_wind(
            SpatialWind::new(Vec3::new(5.0, 0.0, 1.0))
                .with_shear(WindShear::new(4.0, Vec3::new(0.0, 0.18, 0.06)))
                .with_gust(Gust::new(
                    Vec3::new(0.0, 12.0, 0.0),
                    Vec3::X,
                    5.0,
                    9.0,
                ))
                .with_turbulence(Turbulence {
                    amplitude: Vec3::new(0.7, 0.5, 0.4),
                    cell_size: 5.0,
                    temporal_frequency: 0.35,
                    seed: 0x51ED_2024,
                }),
        )
        .with_wake(WakeSource::Fixed(FlowJet::new(
            Vec3::new(-6.0, 14.0, 0.0),
            Vec3::X,
            2.0,
            18.0,
            9.0,
        )));
    let mut bodies = Vec::new();
    for index in 0..BODIES {
        let position = Vec3::new(index as f32 * 0.9 - 5.0, 14.0 + (index % 3) as f32, 0.0);
        let body = world.spawn(
            BodyDesc::dynamic_at(position).with_mass_properties(MassProperties {
                inv_mass: 0.6,
                inv_inertia: Vec3::new(0.3, 0.5, 0.9),
            }),
        );
        world
            .bodies
            .set_linear_velocity(body, Vec3::new(9.0, -0.4, 0.3));
        world
            .bodies
            .set_angular_velocity(body, Vec3::new(0.1, 0.2, -0.05));
        let mut config = AeroBodyConfig::default()
            .with_surface(panel(Vec3::new(0.1, 0.0, 0.5), 0.4))
            .with_surface(panel(Vec3::new(0.1, 0.0, -0.5), 0.4))
            .with_thruster(
                Thruster::new(Vec3::new(0.0, 0.0, -0.6), Vec3::Z, 12.0)
                    .with_reaction(0.2, 1.0)
                    .with_slipstream(FlowJet::new(Vec3::ZERO, Vec3::NEG_Z, 0.5, 4.0, 6.0)),
            );
        config.model.magnus = Some(MagnusParams {
            fluid: FluidKind::Air,
            coefficient: 0.15,
            reference_area: 0.5,
            effective_radius: 0.2,
        });
        if index % 4 == 0 {
            config.model.added_mass = Some(AddedMass {
                fluid: FluidKind::Air,
                volume: 0.4,
                linear_coefficients: Vec3::new(0.5, 0.5, 0.5),
                angular_coefficients: Vec3::new(0.1, 0.1, 0.1),
                reference_radius: 0.25,
            });
        }
        if index % 6 == 0 {
            // One floating member so buoyancy and the water plane are live too.
            scene = scene.with_body(
                SceneBody::new(body, config).with_medium(MediumChoice::Water(0)),
            );
            world
                .bodies
                .set_position(body, Vec3::new(position.x, -2.5, position.z));
        } else {
            scene = scene.with_config(body, config);
        }
        bodies.push(body);
    }
    let emitter = bodies[3];
    scene = scene.with_wake(WakeSource::Trailing(WakeEmitter::new(emitter, 0.8, 12.0)));
    (world, scene, bodies, emitter)
}

fn run(world: &mut PhysicsWorld, scene: &AeroScene, steps: usize) {
    let mut sampler = CpuFlowBatch::default();
    let mut solver = XpbdSolver::new();
    for _ in 0..steps {
        world
            .prepare_aero_batch_substep(DT, &scene.wakes, &mut sampler)
            .expect("the authored scene steps");
        solver.step(world, DT, 1);
    }
}

fn positions(world: &PhysicsWorld, bodies: &[BodyHandle]) -> Vec<u32> {
    bodies
        .iter()
        .flat_map(|body| {
            let position = world.bodies.position(*body).expect("live body");
            [
                position.x.to_bits(),
                position.y.to_bits(),
                position.z.to_bits(),
            ]
        })
        .collect()
}

#[test]
fn two_identical_aero_runs_hash_identically() {
    let mut hashes = Vec::new();
    for _ in 0..2 {
        let (mut world, scene, _, _) = populated();
        run(&mut world, &scene, STEPS);
        hashes.push(hash_world(&world).expect("an aero world hashes"));
    }
    assert_eq!(hashes[0], hashes[1], "identical runs must hash identically");
}

#[test]
fn snapshot_round_trip_continues_bit_identically() {
    let (mut world, scene, bodies, _) = populated();
    run(&mut world, &scene, STEPS);
    let snapshot = FullStateSnapshot::capture(1, &world);
    let snapshot_hash = hash_world(&world).expect("pre-snapshot hash");

    run(&mut world, &scene, STEPS);
    let continued = hash_world(&world).expect("hash after continuation");
    let continued_positions = positions(&world, &bodies);

    let mut restored = PhysicsWorld::new(WorldConfig::default());
    snapshot.restore_into(&mut restored);
    assert_eq!(
        hash_world(&restored).expect("restored hash"),
        snapshot_hash,
        "the snapshot must restore the exact world"
    );
    run(&mut restored, &scene, STEPS);
    let restored_hash = hash_world(&restored).expect("hash after restore continuation");
    let restored_positions = positions(&restored, &bodies);
    assert_eq!(
        continued_positions, restored_positions,
        "positions must be bit-identical after the round trip"
    );
    assert_eq!(continued, restored_hash, "the world hash must continue identically");
}
