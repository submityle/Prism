//! M12 headless aero demos: a trimmed glider, a floating balloon, and a
//! watercraft at the surface.
//!
//! Every demo runs through the public world + XPBD path: the typed scene model
//! installs one composed flow field, each fixed step batches the field sample
//! through [`CpuFlowBatch`], and the assertions pin measured numbers (glide
//! ratio, trim angle, equilibrium draft, settling time) instead of "it ran".

use glam::{Quat, Vec3};
use prism_physics_core::aero::{
    AeroBatchReport, AeroBodyConfig, AeroScene, AeroSurface, BuoyancyVolume, CpuFlowBatch,
    FluidKind, FluidProperties, LiftCurve, MediumChoice, SceneBody, SpatialWind, WaterBody,
};
use prism_physics_core::solver::{Solver, XpbdSolver};
use prism_physics_core::state::body::{BodyDesc, MassProperties};
use prism_physics_core::state::handle::BodyHandle;
use prism_physics_core::{PhysicsWorld, WorldConfig};

const DT: f32 = 1.0 / 240.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

/// One fixed-step rig: a world, its installed scene, a CPU batch sampler, and a
/// stock XPBD solver.
struct Rig {
    world: PhysicsWorld,
    scene: AeroScene,
    sampler: CpuFlowBatch,
    solver: XpbdSolver,
}

impl Rig {
    fn new(world: PhysicsWorld, scene: AeroScene) -> Self {
        Self {
            world,
            scene,
            sampler: CpuFlowBatch::default(),
            solver: XpbdSolver::new(),
        }
    }

    fn spawn(&mut self, position: Vec3, mass: MassProperties, velocity: Vec3) -> BodyHandle {
        let body = self
            .world
            .spawn(BodyDesc::dynamic_at(position).with_mass_properties(mass));
        self.world.bodies.set_linear_velocity(body, velocity);
        body
    }

    fn install(mut self) -> Self {
        self.scene
            .install(&mut self.world)
            .expect("the authored demo scene installs");
        self
    }

    fn step(&mut self) -> AeroBatchReport {
        let report = self
            .world
            .prepare_aero_batch_substep(DT, &self.scene.wakes, &mut self.sampler)
            .expect("the batched aero step accepts the authored scene");
        self.solver.step(&mut self.world, DT, 1);
        report
    }

    fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            let _ = self.step();
        }
    }

    fn position(&self, body: BodyHandle) -> Vec3 {
        self.world.bodies.position(body).expect("live body")
    }

    fn velocity(&self, body: BodyHandle) -> Vec3 {
        self.world.bodies.linear_velocity(body).expect("live body")
    }

    fn orientation(&self, body: BodyHandle) -> Quat {
        self.world.bodies.orientation(body).expect("live body")
    }

    fn angular_velocity(&self, body: BodyHandle) -> Vec3 {
        self.world.bodies.angular_velocity(body).expect("live body")
    }
}

/// A lifting panel: chord along `-X` (the model's flow-aligned chord), normal
/// along `+Y`, span along `Z`, rotated nose-up by `incidence` about `Z`.
fn panel(local_position: Vec3, area: f32, incidence: f32, chord_length: f32) -> AeroSurface {
    let (sin, cos) = incidence.sin_cos();
    let mut surface = AeroSurface::new(
        local_position,
        Vec3::new(-sin, cos, 0.0),
        Vec3::new(-cos, -sin, 0.0),
        area,
    );
    surface.local_span = Vec3::Z;
    surface.lift_curve = LiftCurve::default();
    surface.chord_length = chord_length;
    surface
}

fn pitch_of(orientation: Quat) -> f32 {
    let forward = orientation * Vec3::X;
    forward.y.atan2(forward.x)
}

fn path_angle(velocity: Vec3) -> f32 {
    velocity.y.atan2(velocity.x)
}

fn attack_angle(orientation: Quat, velocity: Vec3) -> f32 {
    pitch_of(orientation) - path_angle(velocity)
}

fn horizontal(velocity: Vec3) -> f32 {
    Vec3::new(velocity.x, 0.0, velocity.z).length()
}

/// The trimmed glider: a two-panel wing `wing_arm` ahead of the CG and a tail
/// panel 1.0 m behind it, rigged with `tail_incidence` of decalage.
fn glider(wing_arm: f32) -> (Rig, BodyHandle) {
    let mut rig = Rig::new(
        PhysicsWorld::new(WorldConfig::with_gravity(GRAVITY)),
        AeroScene::new(GRAVITY),
    );
    let body = rig.spawn(
        Vec3::new(0.0, 90.0, 0.0),
        MassProperties {
            inv_mass: 0.5,
            inv_inertia: Vec3::new(2.5, 1.0, 2.5),
        },
        Vec3::new(7.4, -0.3, 0.0),
    );
    // Negative decalage: the tail carries less lift than the wing, so the
    // airframe trims at a positive angle of attack and is stable.
    let incidence = -2.0f32.to_radians();
    let config = AeroBodyConfig::default()
        .with_surface(panel(Vec3::new(wing_arm, 0.0, 0.45), 0.35, 0.0, 0.5))
        .with_surface(panel(Vec3::new(wing_arm, 0.0, -0.45), 0.35, 0.0, 0.5))
        .with_surface(panel(Vec3::new(-1.0, 0.0, 0.0), 0.1, incidence, 0.3));
    rig.scene = AeroScene::new(GRAVITY)
        .with_wind(SpatialWind::new(Vec3::ZERO))
        .with_config(body, config);
    (rig.install(), body)
}

#[test]
fn glider_trims_and_holds_a_steady_glide() {
    let (mut rig, body) = glider(0.10);
    // Release from a shallow dive; the airframe must find its own trim.
    rig.run(240 * 3);
    let start = rig.position(body);
    let settle = (0..240 * 4)
        .map(|_| {
            rig.step();
            attack_angle(rig.orientation(body), rig.velocity(body))
        })
        .collect::<Vec<_>>();
    let end = rig.position(body);
    let velocity = rig.velocity(body);
    let glide_ratio = horizontal(end - start) / (start.y - end.y);
    let trim = settle[settle.len() - 240..].iter().sum::<f32>() / 240.0;
    let swing = settle[settle.len() - 240..]
        .iter()
        .fold(0.0f32, |acc, alpha| acc.max((alpha - trim).abs()));
    eprintln!(
        "glider: glide_ratio={glide_ratio:.3} trim_deg={:.3} swing_deg={:.3} pitch_rate={:.4} speed={:.3} sink={:.3}",
        trim.to_degrees(),
        swing.to_degrees(),
        rig.angular_velocity(body).z,
        horizontal(velocity),
        -velocity.y
    );
    assert!(
        glide_ratio > 8.0,
        "a trimmed airframe must glide far: measured {glide_ratio:.2}"
    );
    assert!(
        (trim.to_degrees() - 7.2).abs() < 1.0,
        "the airframe trims near +7.2 deg: measured {:.3}",
        trim.to_degrees()
    );
    assert!(
        swing < 1.0f32.to_radians(),
        "the trimmed attitude must hold: measured swing {:.3} deg",
        swing.to_degrees()
    );
    assert!(velocity.y.abs() < 1.0, "the glide sink rate must stay bounded");
}

#[test]
fn glider_diverges_when_the_center_of_gravity_moves_aft() {
    let (mut stable, stable_body) = glider(0.10);
    // The neutral-stability station is arm = A_tail*d_tail / A_wing = 0.143 m;
    // 0.40 m is far past it.
    let (mut unstable, unstable_body) = glider(0.40);
    // Both airframes are traced from release, so the divergence is measured in
    // the same window rather than after it already happened.
    let mut stable = AttitudeTrace::new(&mut stable, stable_body);
    let mut unstable = AttitudeTrace::new(&mut unstable, unstable_body);
    for _ in 0..240 * 4 {
        stable.step();
        unstable.step();
    }
    let stable_rotation = stable.rotation.to_degrees();
    let unstable_rotation = unstable.rotation.to_degrees();
    eprintln!(
        "aft-CG: stable_rotation_deg={stable_rotation:.3} unstable_rotation_deg={unstable_rotation:.3} unstable_final_pitch_deg={:.3}",
        unstable.final_pitch.to_degrees()
    );
    assert!(
        stable_rotation < 20.0,
        "the stable airframe holds its attitude: measured {stable_rotation:.3} deg"
    );
    assert!(
        unstable_rotation > 90.0,
        "an aft CG past the margin must diverge: measured {unstable_rotation:.3} deg"
    );

}

fn floating_scene(water_depth: f32, body_config: AeroBodyConfig) -> AeroScene {
    let _ = body_config;
    AeroScene::new(GRAVITY).with_water(WaterBody::new(
        0.0,
        water_depth,
        FluidProperties::WATER_FRESH,
    ))
}

#[test]
fn balloon_reaches_the_predicted_neutral_buoyancy_draft() {
    // A 1 m cube of mean density 0.4 displaces 0.4 m^3 of water at equilibrium:
    // 0.4 m of draft, so its centre floats 0.1 m above the surface.
    let mut rig = Rig::new(
        PhysicsWorld::new(WorldConfig::with_gravity(GRAVITY)),
        AeroScene::new(GRAVITY),
    );
    let mass = 0.4 * 998.2;
    let body = rig.spawn(
        Vec3::new(0.0, 1.4, 0.0),
        MassProperties {
            inv_mass: 1.0 / mass,
            inv_inertia: Vec3::splat(1.0 / (mass * 0.166_666_67)),
        },
        Vec3::ZERO,
    );
    let mut config = AeroBodyConfig::default().with_buoyancy(
        BuoyancyVolume::box_volume(Vec3::ZERO, Vec3::splat(0.5), FluidKind::Water)
            .with_volume(1.0)
            .with_samples(8),
    );
    let mut damper = panel(Vec3::new(0.0, -0.5, 0.0), 1.0, 0.0, 1.0);
    damper.fluid = FluidKind::Water;
    damper.immersion_depth = 0.5;
    damper.drag_normal = 1.2;
    config = config.with_surface(damper);
    rig.scene = floating_scene(40.0, config.clone())
        .with_body(SceneBody::new(body, config).with_medium(MediumChoice::Water(0)));
    let mut rig = rig.install();
    // Release it above its floating position and watch it find neutral
    // buoyancy: a 1 m cube of mean density 0.4 must settle with a 0.4 m draft.
    let release = rig.position(body).y;
    let mut trace = Vec::new();
    for _ in 0..240 * 8 {
        rig.step();
        trace.push(rig.position(body).y);
    }
    let tail = &trace[trace.len() - 240 * 2..];
    let mean = tail.iter().sum::<f32>() / tail.len() as f32;
    let amplitude = (tail.iter().fold(f32::MIN, |a, v| a.max(*v))
        - tail.iter().fold(f32::MAX, |a, v| a.min(*v)))
        / 2.0;
    let early = &trace[240 * 2..240 * 3];
    let early_amplitude = (early.iter().fold(f32::MIN, |a, v| a.max(*v))
        - early.iter().fold(f32::MAX, |a, v| a.min(*v)))
        / 2.0;
    let draft = 0.5 - mean;
    eprintln!(
        "balloon: analytic_draft=0.400 measured_draft={draft:.4} center_y={mean:.4} analytic_center=0.1000 release_y={release:.3} amplitude={amplitude:.4} early_amplitude={early_amplitude:.4}"
    );
    assert!(
        (draft - 0.4).abs() < 0.02,
        "the draft must match the displaced mass: measured {draft:.4}"
    );
    assert!(
        amplitude < 0.6 * early_amplitude,
        "the bobbing must decay: {amplitude:.4} vs {early_amplitude:.4}"
    );
}

#[test]
fn watercraft_holds_its_draft_and_settles_heave_and_pitch() {
    // A 4x0.6x1 m hull with a 4 m^2 waterplane massing 1197.84 kg floats with a
    // 0.3 m draft.
    let mut rig = Rig::new(
        PhysicsWorld::new(WorldConfig::with_gravity(GRAVITY)),
        AeroScene::new(GRAVITY),
    );
    let mass = 998.2 * 4.0 * 0.3;
    let body = rig.spawn(
        Vec3::new(0.0, 0.3 + 0.4, 0.0),
        MassProperties {
            inv_mass: 1.0 / mass,
            inv_inertia: Vec3::new(1.0 / (mass * 0.6), 1.0 / (mass * 0.9), 1.0 / (mass * 1.3)),
        },
        Vec3::ZERO,
    );
    rig.world
        .bodies
        .set_orientation(body, Quat::from_rotation_z(6.0f32.to_radians()));
    let mut config = AeroBodyConfig::default().with_buoyancy(
        BuoyancyVolume::box_volume(Vec3::ZERO, Vec3::new(2.0, 0.3, 0.5), FluidKind::Water)
            .with_volume(2.4)
            .with_samples(8),
    );
    for x in [-1.8f32, 1.8] {
        for z in [-0.4f32, 0.4] {
            let mut damper = panel(Vec3::new(x, -0.3, z), 0.5, 0.0, 0.6);
            damper.fluid = FluidKind::Water;
            damper.immersion_depth = 0.3;
            damper.drag_normal = 1.2;
            config = config.with_surface(damper);
        }
    }
    rig.scene = floating_scene(40.0, config.clone())
        .with_body(SceneBody::new(body, config).with_medium(MediumChoice::Water(0)));
    let mut rig = rig.install();
    // Release 0.4 m high with 6 deg of pitch and let it find its waterline.
    let mut heave_trace = Vec::new();
    let mut pitch_trace = Vec::new();
    for _ in 0..240 * 12 {
        rig.step();
        heave_trace.push(rig.position(body).y);
        pitch_trace.push(pitch_of(rig.orientation(body)));
    }
    // Settled once heave is within 2% of the hull height and pitch within
    // 0.5 deg, and stays inside that band for the remaining 0.5 s.
    let heave_tolerance = 0.02 * 0.6;
    let pitch_tolerance = 0.5f32.to_radians();
    let analytic_heave = 0.0;
    let mut settled_at = None;
    for index in 0..heave_trace.len() - 120 {
        let band = heave_trace[index..index + 120]
            .iter()
            .all(|y| (y - analytic_heave).abs() < heave_tolerance)
            && pitch_trace[index..index + 120]
                .iter()
                .all(|p| p.abs() < pitch_tolerance);
        if band {
            settled_at = Some(index as f32 * DT);
            break;
        }
    }
    let settling = settled_at.expect("the hull must settle inside the simulated window");
    let tail = &heave_trace[heave_trace.len() - 240..];
    let heave = tail.iter().sum::<f32>() / tail.len() as f32;
    let pitch = pitch_trace[pitch_trace.len() - 240..]
        .iter()
        .sum::<f32>()
        / 240.0;
    let overshoot = heave_trace
        .iter()
        .fold(0.0f32, |acc, y| acc.min(*y))
        .min(0.0);
    // Waterline at y = 0 and a 0.3 m half-height: draft = 0.3 - centre_height.
    let draft = 0.3 - heave;
    eprintln!(
        "watercraft: draft={draft:.4} analytic_draft=0.3000 pitch_deg={:.4} settling_s={settling:.3} overshoot={overshoot:.4} heave_spread={:.5}",
        pitch.to_degrees(),
        tail.iter().fold(f32::MIN, |a, v| a.max(*v))
            - tail.iter().fold(f32::MAX, |a, v| a.min(*v))
    );
    assert!(
        (draft - 0.3).abs() < 0.01,
        "the hull must float at its authored draft: measured {draft:.4}"
    );
    assert!(
        settling < 8.0,
        "heave and pitch must settle inside 8 s: measured {settling:.3}"
    );
    assert!(pitch.abs() < 0.5f32.to_radians());
}

/// Accumulates the un-wrapped attitude rotation of one body while stepping the
/// rig, so a tumble cannot hide inside an `atan2` wrap.
struct AttitudeTrace<'a> {
    rig: &'a mut Rig,
    body: BodyHandle,
    previous: Vec3,
    rotation: f32,
    final_pitch: f32,
}

impl<'a> AttitudeTrace<'a> {
    fn new(rig: &'a mut Rig, body: BodyHandle) -> Self {
        let previous = rig.orientation(body) * Vec3::X;
        Self {
            rig,
            body,
            previous,
            rotation: 0.0,
            final_pitch: 0.0,
        }
    }

    fn step(&mut self) {
        self.rig.step();
        let forward = self.rig.orientation(self.body) * Vec3::X;
        self.rotation += self.previous.angle_between(forward);
        self.previous = forward;
        self.final_pitch = pitch_of(self.rig.orientation(self.body));
    }
}
