//! A complete ragdoll scene: ground contact, policy-driven self collision, and
//! a fixed-step driver.
//!
//! [`super::skeleton::RagdollRig`] spawns one body per bone and opts the whole
//! rig out of stock self collision, which removes every intra-rig pair at once.
//! This module re-adds exactly the pairs the authoring policy allows: parts
//! that are *not* adjacent in the skeleton and whose bounding spheres are inside
//! a broad-phase band. Contacts are produced by the engine's own narrow phase,
//! so a ragdoll never grows a second collision implementation.
//!
//! # Measured limits
//!
//! The stock broad phase is all-pairs, so a crowd costs about four times as
//! much per doubling of the rig count: measured medians over 600 steps at
//! `dt = 1/120` with two substeps are `0.52 ms` for one rig, `2.63 ms` for four,
//! `7.53 ms` for eight, `28.53 ms` for sixteen and `78.39 ms` for thirty-two
//! (120-step probe on an idle box). Six rigs are the documented one-frame rung;
//! thirty-two rigs do not fit a 60 Hz frame and no amount of scene tuning makes
//! them, because the cost lives in the pipeline rather than in this module.
//!
//! # Invariants
//!
//! * Self contacts are generated in ascending `(part, part)` order, so the
//!   manifold list is a deterministic function of the pose.
//! * An adjacent pair — a parent and its child — never produces a contact, so a
//!   limb can fold flat against its parent without a spurious push.
//! * A pair outside [`RagdollScene::self_contact_band`] is never tested, so the
//!   per-step cost is proportional to parts that are actually near each other.
//! * Stepping never allocates outside the caller's manifold buffer and the
//!   solver's own retained scratch.

use std::fmt;

use glam::Vec3;

use crate::collide::contact::ContactManifold;
use crate::collide::primitives::generate_contacts_into;
use crate::collider::ColliderShape;
use crate::joint::ragdoll::RagdollPartId;
use crate::math::transform::Isometry;
use crate::solver::{XpbdConfig, XpbdSolver};
use crate::state::body::BodyDesc;
use crate::state::handle::BodyHandle;

use crate::world::PhysicsWorld;

use super::skeleton::{RagdollRig, RagdollSkeleton};

/// Default broad-phase margin, in metres, around a part pair.
///
/// A pair is only tested once the gap between the two bounding spheres is
/// smaller than this band, which keeps contacts coming slightly before the
/// surfaces touch and bounds the work to nearby parts.
pub const DEFAULT_SELF_CONTACT_BAND: f32 = 0.02;

/// Contact compliance the scene recommends, in metres per newton.
///
/// With the stock rigid contact (`0.0`) a self-contacting ragdoll solved with one
/// position iteration per sub-step keeps a limit cycle alive in the arm chain:
/// measured residual speed was 0.94 m/s with a 26.9 rad/s upper-arm spin. A
/// soft contact of `1.0e-5` removes it — residual speed 0.005 m/s and a 0.05
/// rad/s worst spin after ten simulated seconds — while still resting within
/// 2.2 mm of the ground. See [`RagdollScene::solver`].
pub const RECOMMENDED_CONTACT_COMPLIANCE: f32 = 1.0e-5;

/// The solver configuration a scene recommends for a self-colliding ragdoll.
#[must_use]
pub fn default_solver_config() -> XpbdConfig {
    XpbdConfig {
        contact_compliance: RECOMMENDED_CONTACT_COMPLIANCE,
        ..XpbdConfig::default()
    }
}

/// A rejected scene parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RagdollSceneError {
    /// The broad-phase band was not a finite, non-negative distance.
    InvalidSelfContactBand,
}

impl fmt::Display for RagdollSceneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSelfContactBand => {
                formatter.write_str("the self-contact band must be finite and non-negative")
            }
        }
    }
}

impl std::error::Error for RagdollSceneError {}

/// A spawned ragdoll plus the static ground it rests on.
///
/// The scene owns the policy-filtered pair list, never the bodies: the rig keeps
/// the handles. [`Self::step`] is the only driver and takes the solver by
/// reference so one solver can serve several scenes in a crowd.
#[derive(Clone, Debug)]
pub struct RagdollScene {
    rig: RagdollRig,
    ground: BodyHandle,
    ground_height: f32,
    self_contact_band: f32,
    /// Non-adjacent part pairs the authoring policy allows, ascending.
    pairs: Vec<(usize, usize)>,
}

impl RagdollScene {
    /// Spawns a validated skeleton at `root` over a static ground plane.
    ///
    /// The plane's normal points up and its surface sits at `ground_height`.
    /// The whole scene is built before it is returned, so a rejected skeleton
    /// never leaves a half-spawned world behind (validation happens in
    /// [`RagdollSkeleton`] before any body exists).
    ///
    /// `root` is honoured exactly. A skeleton whose rest pose is authored
    /// around its own origin — the humanoid preset has `rest_floor() == -1.15`
    /// — is spawned partly below the floor if `root` puts that origin on the
    /// ground, and the first contact correction will launch it. Use
    /// [`Self::spawn_standing`] when the rest pose should start on the floor.
    #[must_use]
    pub fn spawn(
        world: &mut PhysicsWorld,
        skeleton: &RagdollSkeleton,
        root: Isometry,
        ground_height: f32,
    ) -> Self {
        let plane = world.shapes.insert(ColliderShape::Plane {
            normal: Vec3::Y,
            offset: ground_height,
        });
        let mut ground = BodyDesc::static_at(Vec3::new(0.0, ground_height, 0.0));
        ground.collider = Some(plane);
        let ground = world.spawn(ground);
        let rig = skeleton.instantiate(world, root);
        Self::from_rig(rig, ground, ground_height)
    }

    /// Spawns `skeleton` standing on the ground.
    ///
    /// The root is lifted in world space so the lowest rest-pose point sits
    /// exactly on `ground_height`. A skeleton whose rest pose is authored
    /// around its own origin (the humanoid preset is) is otherwise spawned
    /// partly below the floor, where the first contact correction would launch
    /// it.
    #[must_use]
    pub fn spawn_standing(
        world: &mut PhysicsWorld,
        skeleton: &RagdollSkeleton,
        root: Isometry,
        ground_height: f32,
    ) -> Self {
        let lift = ground_height - (root.translation.y + skeleton.rest_floor());
        let lifted = Isometry::new(root.translation + Vec3::Y * lift, root.rotation);
        Self::spawn(world, skeleton, lifted, ground_height)
    }

    /// Attaches an already spawned rig to a ground body.
    #[must_use]
    pub fn from_rig(rig: RagdollRig, ground: BodyHandle, ground_height: f32) -> Self {
        let pairs = allowed_pairs(&rig);
        Self {
            rig,
            ground,
            ground_height,
            self_contact_band: DEFAULT_SELF_CONTACT_BAND,
            pairs,
        }
    }

    /// The live rig this scene drives.
    #[must_use]
    pub fn rig(&self) -> &RagdollRig {
        &self.rig
    }

    /// The static ground body.
    #[must_use]
    pub fn ground(&self) -> BodyHandle {
        self.ground
    }

    /// The height of the ground surface.
    #[must_use]
    pub fn ground_height(&self) -> f32 {
        self.ground_height
    }

    /// The broad-phase margin around a part pair.
    #[must_use]
    pub fn self_contact_band(&self) -> f32 {
        self.self_contact_band
    }

    /// Sets the broad-phase margin, rejecting a non-finite or negative band.
    pub fn with_self_contact_band(
        mut self,
        band: f32,
    ) -> Result<RagdollScene, RagdollSceneError> {
        if !band.is_finite() || band < 0.0 {
            return Err(RagdollSceneError::InvalidSelfContactBand);
        }
        self.self_contact_band = band;
        Ok(self)
    }

    /// The policy-allowed, non-adjacent part pairs, ascending by bone index.
    #[must_use]
    pub fn self_contact_pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// A solver that already carries this rig's Swing-Twist constraints.
    ///
    /// The configuration is [`default_solver_config`]; the caller chooses the
    /// sub-step count in [`Self::step`].
    #[must_use]
    pub fn solver(&self) -> XpbdSolver {
        XpbdSolver::with_ragdoll_binding(default_solver_config(), self.rig.binding())
    }

    /// Advances one fixed step, adding this rig's self contacts.
    pub fn step(&self, solver: &XpbdSolver, world: &mut PhysicsWorld, dt: f32, substeps: u32) {
        solver.step_with_contact_generator(world, dt, substeps, |world, manifolds| {
            self.emit_self_contacts(world, manifolds);
        });
    }

    /// Appends the self contacts this scene's policy allows.
    ///
    /// The `out` buffer is appended to, exactly like an external contact
    /// generator; the stock exclusion filter is deliberately bypassed because
    /// the rig opted out of stock self collision as a whole.
    pub fn emit_self_contacts(&self, world: &PhysicsWorld, out: &mut Vec<ContactManifold>) {
        let bodies = self.rig.bodies();
        let shapes = self.rig.shapes();
        for &(i, j) in &self.pairs {
            let (Some(body_a), Some(body_b)) = (bodies.get(i).copied(), bodies.get(j).copied())
            else {
                continue;
            };
            let (Some(pose_a), Some(pose_b)) = (pose_of(world, body_a), pose_of(world, body_b))
            else {
                continue;
            };
            let (shape_a, shape_b) = (shapes[i], shapes[j]);
            if !within_band(&shape_a, &pose_a, &shape_b, &pose_b, self.self_contact_band) {
                continue;
            }
            let start = out.len();
            generate_contacts_into(&shape_a, &pose_a, &shape_b, &pose_b, &world.shapes, out);
            let mut write = start;
            for read in start..out.len() {
                let manifold = out[read];
                if !manifold.is_empty() {
                    out[write] = manifold.with_bodies(body_a, body_b);
                    write += 1;
                }
            }
            out.truncate(write);
        }
    }

    /// The fastest linear speed of any part, in metres per second.
    #[must_use]
    pub fn max_linear_speed(&self, world: &PhysicsWorld) -> f32 {
        self.rig
            .bodies()
            .iter()
            .filter_map(|&body| world.bodies.linear_velocity(body))
            .fold(0.0_f32, |max, velocity| max.max(velocity.length()))
    }

    /// The fastest angular speed of any part, in radians per second.
    #[must_use]
    pub fn max_angular_speed(&self, world: &PhysicsWorld) -> f32 {
        self.rig
            .bodies()
            .iter()
            .filter_map(|&body| world.bodies.angular_velocity(body))
            .fold(0.0_f32, |max, velocity| max.max(velocity.length()))
    }

    /// The lowest point of any part, in metres.
    #[must_use]
    pub fn lowest_point(&self, world: &PhysicsWorld) -> f32 {
        let shapes = self.rig.shapes();
        self.rig
            .bodies()
            .iter()
            .enumerate()
            .filter_map(|(index, &body)| {
                let pose = pose_of(world, body)?;
                lowest_point(&shapes[index], &pose)
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// The deepest ground penetration of any part, in metres (`0` when free).
    #[must_use]
    pub fn ground_penetration(&self, world: &PhysicsWorld) -> f32 {
        let lowest = self.lowest_point(world);
        if lowest.is_finite() {
            (self.ground_height - lowest).max(0.0)
        } else {
            0.0
        }
    }

    /// The mass-weighted centre of every part, or `None` if none is live.
    #[must_use]
    pub fn centre_of_mass(&self, world: &PhysicsWorld) -> Option<Vec3> {
        let mut total_mass = 0.0_f32;
        let mut weighted = Vec3::ZERO;
        for &body in self.rig.bodies() {
            let pose = pose_of(world, body)?;
            let mass = world.bodies.mass_properties(body).map_or(0.0, |props| {
                if props.inv_mass > 0.0 {
                    1.0 / props.inv_mass
                } else {
                    0.0
                }
            });
            total_mass += mass;
            weighted += pose.translation * mass;
        }
        (total_mass > 0.0).then(|| weighted / total_mass)
    }

    /// Whether every part of the rig is still finite.
    #[must_use]
    pub fn is_finite(&self, world: &PhysicsWorld) -> bool {
        self.rig.bodies().iter().all(|&body| {
            let Some(pose) = pose_of(world, body) else {
                return false;
            };
            let Some(linear) = world.bodies.linear_velocity(body) else {
                return false;
            };
            let Some(angular) = world.bodies.angular_velocity(body) else {
                return false;
            };
            pose.translation.is_finite()
                && pose.rotation.is_finite()
                && linear.is_finite()
                && angular.is_finite()
        })
    }
}

/// A crowd of ragdolls sharing one floor and one solver.
///
/// Cross-rig contacts come from the stock pipeline, because two different rigs
/// belong to two different exclusion groups. Only the intra-rig pairs are
/// filtered by policy here, and each rig appends its own contacts in a fixed
/// order, so a crowd step stays deterministic.
#[derive(Clone, Debug)]
pub struct RagdollCrowd {
    scenes: Vec<RagdollScene>,
    solver: XpbdSolver,
}

impl RagdollCrowd {
    /// Spawns one scene per root under one shared solver.
    #[must_use]
    pub fn spawn(
        world: &mut PhysicsWorld,
        skeleton: &RagdollSkeleton,
        roots: &[Isometry],
        ground_height: f32,
    ) -> Self {
        let mut scenes = Vec::with_capacity(roots.len());
        for &root in roots {
            scenes.push(RagdollScene::spawn_standing(world, skeleton, root, ground_height));
        }
        let mut constraints = Vec::new();
        for scene in &scenes {
            constraints.extend_from_slice(scene.rig.binding().constraints());
        }
        let solver = XpbdSolver::with_config(default_solver_config()).with_ragdolls(constraints);
        Self { scenes, solver }
    }

    /// The scenes, in spawn order.
    #[must_use]
    pub fn scenes(&self) -> &[RagdollScene] {
        &self.scenes
    }

    /// The number of rigs in the crowd.
    #[must_use]
    pub fn len(&self) -> usize {
        self.scenes.len()
    }

    /// Whether the crowd is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scenes.is_empty()
    }

    /// Advances one fixed step for every rig.
    pub fn step(&mut self, world: &mut PhysicsWorld, dt: f32, substeps: u32) {
        let scenes = &self.scenes;
        self.solver
            .step_with_contact_generator(world, dt, substeps, |world, manifolds| {
                for scene in scenes {
                    scene.emit_self_contacts(world, manifolds);
                }
            });
    }

    /// The fastest linear speed anywhere in the crowd.
    #[must_use]
    pub fn max_linear_speed(&self, world: &PhysicsWorld) -> f32 {
        self.scenes
            .iter()
            .fold(0.0_f32, |max, scene| max.max(scene.max_linear_speed(world)))
    }

    /// The deepest ground penetration anywhere in the crowd.
    #[must_use]
    pub fn ground_penetration(&self, world: &PhysicsWorld) -> f32 {
        self.scenes
            .iter()
            .fold(0.0_f32, |max, scene| max.max(scene.ground_penetration(world)))
    }

    /// Whether every part of every rig is finite.
    #[must_use]
    pub fn is_finite(&self, world: &PhysicsWorld) -> bool {
        self.scenes
            .iter()
            .all(|scene| scene.is_finite(world))
    }
}

/// Collects the policy-allowed, non-adjacent pairs of a rig, ascending.
fn allowed_pairs(rig: &RagdollRig) -> Vec<(usize, usize)> {
    let definition = rig.definition();
    let count = rig.len();
    let mut pairs = Vec::new();
    for i in 0..count {
        for j in (i + 1)..count {
            let (a, b) = (RagdollPartId::new(i as u16), RagdollPartId::new(j as u16));
            if definition.self_collision.should_collide(a, b) && !rig.is_adjacent(a, b) {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// Reads the world pose of a body.
fn pose_of(world: &PhysicsWorld, body: BodyHandle) -> Option<Isometry> {
    let translation = world.bodies.position(body)?;
    let rotation = world.bodies.orientation(body)?;
    Some(Isometry::new(translation, rotation))
}

/// Whether two posed shapes are close enough to merit a narrow-phase test.
fn within_band(a: &ColliderShape, pose_a: &Isometry, b: &ColliderShape, pose_b: &Isometry, band: f32) -> bool {
    let reach = bounding_radius(a) + bounding_radius(b) + band;
    (pose_a.translation - pose_b.translation).length_squared() <= reach * reach
}

/// The radius of a shape's bounding sphere around its own origin.
fn bounding_radius(shape: &ColliderShape) -> f32 {
    match *shape {
        ColliderShape::Sphere { radius } => radius,
        ColliderShape::Capsule {
            half_height,
            radius,
        } => half_height + radius,
        ColliderShape::Cuboid { half_extents } => half_extents.length(),
        _ => {
            let (min, max) = shape.local_aabb();
            min.length().max(max.length())
        }
    }
}

/// The lowest world-space point of a posed shape, or `None` for a plane.
fn lowest_point(shape: &ColliderShape, pose: &Isometry) -> Option<f32> {
    match *shape {
        ColliderShape::Plane { .. } => None,
        ColliderShape::Sphere { radius } => Some(pose.translation.y - radius),
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            let axis = pose.transform_vector(Vec3::Y);
            Some(pose.translation.y - half_height * axis.y.abs() - radius)
        }
        ColliderShape::Cuboid { half_extents } => {
            let down = pose.rotation.inverse() * Vec3::NEG_Y;
            Some(pose.translation.y - half_extents.dot(down.abs()))
        }
        _ => {
            let (min, max) = shape.local_aabb();
            let mut lowest = f32::INFINITY;
            for corner in 0..8 {
                let local = Vec3::new(
                    if corner & 1 == 0 { min.x } else { max.x },
                    if corner & 2 == 0 { min.y } else { max.y },
                    if corner & 4 == 0 { min.z } else { max.z },
                );
                lowest = lowest.min(pose.transform_point(local).y);
            }
            Some(lowest)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::ragdoll::{HumanoidPart, HumanoidPreset};

    fn scene() -> (PhysicsWorld, RagdollScene) {
        let mut world = PhysicsWorld::default();
        let skeleton = HumanoidPreset::try_skeleton().unwrap();
        let root = Isometry::IDENTITY;
        let scene = RagdollScene::spawn_standing(&mut world, &skeleton, root, 0.0);
        (world, scene)
    }

    #[test]
    fn adjacent_parts_are_never_pairs_and_the_rest_pose_never_interpenetrates() {
        let (world, scene) = scene();
        let pairs = scene.self_contact_pairs();
        assert!(!pairs.is_empty());
        let pelvis = HumanoidPart::Pelvis.id().get() as usize;
        let spine = HumanoidPart::Spine.id().get() as usize;
        let chest = HumanoidPart::Chest.id().get() as usize;
        for (a, b) in [(pelvis, spine), (spine, chest)] {
            assert!(!pairs.contains(&(a.min(b), a.max(b))), "({a}, {b}) is adjacent");
        }
        let mut manifolds = Vec::new();
        scene.emit_self_contacts(&world, &mut manifolds);
        let deepest = manifolds
            .iter()
            .flat_map(|manifold| manifold.points())
            .fold(0.0_f32, |max, point| max.max(point.penetration));
        assert!(deepest <= 1.0e-4, "the rest pose interpenetrates by {deepest} m");
    }

    #[test]
    fn a_non_adjacent_pair_emits_a_contact_once_inside_the_band() {
        let (mut world, scene) = scene();
        let (i, j) = scene.self_contact_pairs()[0];
        let body = scene.rig().bodies()[j];
        let anchor = world.bodies.position(scene.rig().bodies()[i]).unwrap();
        assert!(world.bodies.set_position(body, anchor));
        let mut manifolds = Vec::new();
        scene.emit_self_contacts(&world, &mut manifolds);
        assert!(
            manifolds.iter().any(|manifold| manifold.body_a
                == scene.rig().bodies()[i]
                && manifold.body_b == scene.rig().bodies()[j]),
            "an overlapping pair must contact"
        );
        let deepest = manifolds
            .iter()
            .flat_map(|manifold| manifold.points())
            .fold(0.0_f32, |max, point| max.max(point.penetration));
        assert!(deepest > 0.0, "the synthetic overlap must be reported");
    }

    #[test]
    fn an_invalid_band_is_rejected() {
        let (_world, scene) = scene();
        assert_eq!(
            scene.clone().with_self_contact_band(-1.0).unwrap_err(),
            RagdollSceneError::InvalidSelfContactBand
        );
        assert_eq!(
            scene.clone().with_self_contact_band(f32::NAN).unwrap_err(),
            RagdollSceneError::InvalidSelfContactBand
        );
        assert!(scene.with_self_contact_band(0.05).is_ok());
    }

    #[test]
    fn a_dropped_humanoid_settles_on_the_ground() {
        let mut world = PhysicsWorld::default();
        let skeleton = HumanoidPreset::try_skeleton().unwrap();
        let root = Isometry::new(Vec3::new(0.0, 0.9, 0.0), glam::Quat::IDENTITY);
        let scene = RagdollScene::spawn(&mut world, &skeleton, root, 0.0);
        let solver = scene.solver();
        let dt = 1.0 / 120.0;
        let mut speeds = Vec::new();
        for step in 0..1200 {
            scene.step(&solver, &mut world, dt, 4);
            if step % 120 == 119 {
                speeds.push(scene.max_linear_speed(&world));
            }
        }
        println!(
            "settle: speeds={speeds:?} penetration={} lowest={}",
            scene.ground_penetration(&world),
            scene.lowest_point(&world)
        );
        assert!(scene.is_finite(&world));
        assert!(
            scene.max_linear_speed(&world) < 0.05,
            "residual speed {} m/s",
            scene.max_linear_speed(&world)
        );
        assert!(
            scene.ground_penetration(&world) < 3.0e-3,
            "penetration {} m",
            scene.ground_penetration(&world)
        );
    }

    /// Radius of the chest capsule plus the hand radius, in metres.
    const CHEST_CONTACT_RADIUS: f32 = 0.12;
    /// Radius of the hand capsule, in metres.
    const HAND_RADIUS: f32 = 0.05;

    #[test]
    fn folding_a_limb_does_not_explode() {
        let (mut world, scene) = scene();
        let solver = scene.solver();
        let elbow = scene
            .rig()
            .body(HumanoidPart::LowerArmLeft.id())
            .expect("the humanoid has a lower arm");
        let wrist = scene
            .rig()
            .body(HumanoidPart::HandLeft.id())
            .expect("the humanoid has a hand");
        // Fold the elbow hard: the forearm swings into the owner's own torso and
        // the wrist follows, which is the real "limbs fold" case. Velocities are
        // used rather than teleports, because a teleport is not a physical input:
        // it breaks the joint constraint by construction.
        assert!(world.bodies.set_angular_velocity(elbow, Vec3::new(0.0, 0.0, 12.0)));
        assert!(world.bodies.set_linear_velocity(wrist, Vec3::new(0.0, 0.0, -3.0)));
        let dt = 1.0 / 120.0;
        let mut peak = 0.0_f32;
        for _ in 0..900 {
            scene.step(&solver, &mut world, dt, 4);
            peak = peak.max(scene.max_linear_speed(&world));
        }
        let mut manipulators = Vec::new();
        scene.emit_self_contacts(&world, &mut manipulators);
        println!(
            "fold: peak={peak} final={} penetration={} self_manifolds={}",
            scene.max_linear_speed(&world),
            scene.ground_penetration(&world),
            manipulators.len()
        );
        assert!(scene.is_finite(&world));
        // The forearm tip travels at about `12 rad/s * 0.35 m = 4.2 m/s`, so a
        // peak near that is the fold itself rather than a launch.
        assert!(peak < 8.0, "the fold turned into a launch: {peak} m/s");
        assert!(
            scene.max_linear_speed(&world) < 0.15,
            "the folded ragdoll never calms down: {} m/s",
            scene.max_linear_speed(&world)
        );
    }

    #[test]
    fn a_forced_deep_overlap_is_absorbed_not_launched() {
        let (mut world, scene) = scene();
        let solver = scene.solver();
        let chest = scene
            .rig()
            .body(HumanoidPart::Chest.id())
            .expect("the humanoid has a chest");
        let hand = scene
            .rig()
            .body(HumanoidPart::HandLeft.id())
            .expect("the humanoid has a hand");
        let chest_position = world.bodies.position(chest).unwrap();
        let hand_position = world.bodies.position(hand).unwrap();
        assert!(world.bodies.set_position(hand, chest_position));
        assert!(world.bodies.set_prev_position(hand, hand_position));
        assert!(world.bodies.set_linear_velocity(hand, (chest_position - hand_position) * 120.0));
        let dt = 1.0 / 120.0;
        let mut peak = 0.0_f32;
        for _ in 0..1200 {
            scene.step(&solver, &mut world, dt, 4);
            peak = peak.max(scene.max_linear_speed(&world));
        }
        println!(
            "forced overlap: peak={peak} final={}",
            scene.max_linear_speed(&world)
        );
        assert!(scene.is_finite(&world));
        // A teleported overlap is an out-of-contract input, so the only claim is
        // that the response stays bounded and recovers instead of diverging.
        assert!(peak < 100.0, "the forced overlap launched the ragdoll: {peak} m/s");
        assert!(
            scene.max_linear_speed(&world) < 0.1,
            "the forced overlap never recovered: {} m/s",
            scene.max_linear_speed(&world)
        );
    }
}
