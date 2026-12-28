//! Renderer/input-independent compliant grabbing and live anchor alignment.
use prism_physics_core::dynamics::assembly::{solve_snap, GrabDrive, Pose};
use prism_physics_core::math::transform::Isometry;

use crate::*;

/// Where the driven entity's authored frame should move. No goal teleports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GrabGoal {
    /// World-space pose of the driven entity, not necessarily its proxy's COM.
    Pose(Pose),
    /// Align two anchors using the receiving entity's live simulated frame.
    Snap {
        /// Receiver must resolve through ordinary rigid-body ownership.
        receiver: Entity,
        /// Anchor in the driven entity's local authored frame.
        local_position: Vec3,
        /// Nonzero local normal, aligned opposite the receiver's normal.
        local_normal: Vec3,
        /// Anchor in the receiver entity's local authored frame.
        receiver_position: Vec3,
        /// Nonzero normal in the receiver's local authored frame.
        receiver_normal: Vec3,
    },
}

/// Persistent force-based drive. The source entity need not itself have a body.
/// Targets use full Entity generations and are resolved anew every fixed tick.
/// Compliance is finite/nonnegative; caps allow zero and positive infinity.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct EcsGrabDrive {
    /// Ordinary dynamic body or a member of an ordinary-body assembly.
    pub target: Entity,
    /// World pose or live entity-to-entity alignment.
    pub goal: GrabGoal,
    /// Translational compliance.
    pub linear_compliance: f32,
    /// Rotational compliance.
    pub angular_compliance: f32,
    /// Maximum world force magnitude in newtons.
    pub max_force: f32,
    /// Maximum world torque magnitude in newton-metres.
    pub max_torque: f32,
    /// Maximum commanded linear speed in metres per second.
    pub max_linear_speed: f32,
    /// Maximum commanded angular speed in radians per second.
    pub max_angular_speed: f32,
}

impl EcsGrabDrive {
    /// The core soft-drive defaults, without retaining a raw body handle.
    pub fn soft(target: Entity, goal: GrabGoal) -> Self {
        Self {
            target,
            goal,
            linear_compliance: 1e-3,
            angular_compliance: 1e-3,
            max_force: 1e4,
            max_torque: 1e4,
            max_linear_speed: 50.0,
            max_angular_speed: 30.0,
        }
    }
}

/// A drive was not applied; no fallback pose or replacement target is invented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrabIssue {
    /// Missing, inactive, stale, nonordinary, or pending-release target.
    MissingTarget,
    /// Driven body must be dynamic.
    NonDynamicTarget,
    /// Snap receiver is unavailable or shares the driven compound body.
    InvalidReceiver,
    /// Malformed pose, anchor, configuration, or nonrepresentable wrench.
    InvalidDrive,
}

/// One rejection, reported once per source and reason on the latest fixed tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrabDiagnostic {
    /// Entity carrying the drive.
    pub source: Entity,
    /// Rejection reason.
    pub issue: GrabIssue,
}

/// Latest fixed tick diagnostics; capacity is reused across ticks.
#[derive(Resource, Default)]
pub struct GrabDiagnostics {
    /// Fixed physics tick of this report.
    pub tick: u64,
    /// Rejected sources, in deterministic source order.
    pub issues: Vec<GrabDiagnostic>,
}

#[derive(Clone, Copy)]
struct Frame {
    body: BodyHandle,
    local: Isometry,
}

impl Frame {
    fn pose(self, physics: &PhysicsWorldResource) -> Option<Pose> {
        let q = physics.bodies.orientation(self.body)?;
        Some(Pose {
            position: physics.bodies.position(self.body)? + q * self.local.translation,
            orientation: (q * self.local.rotation).normalize(),
        })
    }
}

struct Prepared {
    source: Entity,
    input: EcsGrabDrive,
    target: Frame,
    receiver: Option<Frame>,
    rejected: bool,
}

#[derive(Resource, Default)]
pub(crate) struct GrabRuntime(Vec<Prepared>);

fn resolve(world: &World, bindings: &PhysicsBindings, entity: Entity) -> Option<Frame> {
    let binding = bindings.bodies.get(&entity)?;
    if !binding.active || assembly::rigid::blocks_writeback(world, entity) {
        return None;
    }
    Some(Frame {
        body: binding.handle,
        local: assembly::rigid::local_frame(world, entity).unwrap_or(Isometry::IDENTITY),
    })
}

fn issue(diagnostics: &mut GrabDiagnostics, source: Entity, issue: GrabIssue) {
    diagnostics.issues.push(GrabDiagnostic { source, issue });
}

pub(crate) fn prepare(
    world: &mut World,
    physics: &PhysicsWorldResource,
    bindings: &PhysicsBindings,
    runtime: &mut GrabRuntime,
    diagnostics: &mut GrabDiagnostics,
    tick: u64,
) {
    runtime.0.clear();
    diagnostics.tick = tick;
    diagnostics.issues.clear();
    let query = world.query::<(Entity, &EcsGrabDrive)>();
    for (source, input) in query.iter(world) {
        let Some(target) = resolve(world, bindings, input.target)
            .filter(|frame| physics.bodies.contains(frame.body))
        else {
            issue(diagnostics, source, GrabIssue::MissingTarget);
            continue;
        };
        if physics.bodies.kind(target.body) != Some(BodyKind::Dynamic) {
            issue(diagnostics, source, GrabIssue::NonDynamicTarget);
            continue;
        }
        let receiver = match input.goal {
            GrabGoal::Pose(_) => None,
            GrabGoal::Snap { receiver, .. } => {
                let Some(receiver) = resolve(world, bindings, receiver).filter(|frame| {
                    physics.bodies.contains(frame.body) && frame.body != target.body
                }) else {
                    issue(diagnostics, source, GrabIssue::InvalidReceiver);
                    continue;
                };
                Some(receiver)
            }
        };
        runtime.0.push(Prepared {
            source,
            input: *input,
            target,
            receiver,
            rejected: false,
        });
    }
    runtime.0.sort_unstable_by_key(|prepared| prepared.source);
}

impl GrabRuntime {
    /// Target handles participate in the same failed-substep wake checkpoint
    /// as persistent forces. Receivers are read-only and never need rollback.
    pub(crate) fn targets(&self) -> impl Iterator<Item = BodyHandle> + '_ {
        self.0.iter().map(|prepared| prepared.target.body)
    }

    pub(crate) fn apply(
        &mut self,
        physics: &mut PhysicsWorldResource,
        diagnostics: &mut GrabDiagnostics,
        dt: f32,
    ) {
        for prepared in &mut self.0 {
            if prepared.rejected {
                continue;
            }
            let goal = match prepared.input.goal {
                GrabGoal::Pose(pose) => Some(pose),
                GrabGoal::Snap {
                    local_position,
                    local_normal,
                    receiver_position,
                    receiver_normal,
                    ..
                } => {
                    prepared
                        .receiver
                        .and_then(|receiver| receiver.pose(physics))
                        .and_then(|receiver| {
                            // Check authored normals before transformation: zero and
                            // invalid data must not acquire meaning via normalization.
                            if !receiver_position.is_finite()
                                || !receiver_normal.is_finite()
                                || receiver_normal == Vec3::ZERO
                            {
                                return None;
                            }
                            solve_snap(
                                prepared.target.pose(physics)?,
                                local_position,
                                local_normal,
                                receiver.position + receiver.orientation * receiver_position,
                                receiver.orientation * receiver_normal,
                            )
                            .map(|result| result.pose)
                        })
                }
            };
            let accepted = goal.is_some_and(|goal| {
                // Validate the authored frame before normalizing/composing it.
                if !goal.position.is_finite()
                    || !goal.orientation.is_finite()
                    || !goal.orientation.is_normalized()
                {
                    return false;
                }
                let orientation =
                    (goal.orientation * prepared.target.local.rotation.conjugate()).normalize();
                let drive = GrabDrive {
                    target: prepared.target.body,
                    target_pose: Pose {
                        position: goal.position - orientation * prepared.target.local.translation,
                        orientation,
                    },
                    linear_compliance: prepared.input.linear_compliance,
                    angular_compliance: prepared.input.angular_compliance,
                    max_force: prepared.input.max_force,
                    max_torque: prepared.input.max_torque,
                    max_linear_speed: prepared.input.max_linear_speed,
                    max_angular_speed: prepared.input.max_angular_speed,
                };
                physics.apply_grab_drive(&drive, dt)
            });
            if !accepted {
                issue(diagnostics, prepared.source, GrabIssue::InvalidDrive);
                prepared.rejected = true;
            }
        }
    }
}

pub(crate) fn finish(diagnostics: &mut GrabDiagnostics) {
    diagnostics
        .issues
        .sort_unstable_by_key(|diagnostic| diagnostic.source);
}
