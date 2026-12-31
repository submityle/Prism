//! Byte layouts shared with `shaders/resident_rigid_step.wgsl`.
//!
//! Every struct here is `#[repr(C)]` and `Pod`, and each is a literal
//! transcription of a WGSL struct in the shader: the field order, the `vec4`
//! padding, and therefore the byte offsets must stay identical or the device
//! reads a different meaning than the host wrote. The size assertions in the
//! module tests are the contract; they fail loudly if either side is edited
//! without the other.

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};

/// Largest number of contact points one manifold carries, matching
/// `MAX_POINTS` in the shader and `MAX_MANIFOLD_POINTS` in
/// [`narrowphase`](crate::narrowphase).
pub(crate) const MAX_POINTS: usize = 4;

/// Simulation parameters, mirroring `Params` in the shader (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuParams {
    /// `xyz` gravity, `w` frame time step.
    pub gravity: [f32; 4],
    /// `x` linear velocity scale, `y` angular velocity scale, `z` substep
    /// duration, `w` its reciprocal.
    pub damping: [f32; 4],
    /// `x` bias rate, `y` mass scale, `z` impulse scale, `w` slop.
    pub soft: [f32; 4],
    /// `x` body count, `y` body capacity, `z` pair capacity, `w` leaf count.
    pub counts: [u32; 4],
    /// `x` internal node count, `y` root node, `z` substeps, `w` relax
    /// iterations.
    pub tree: [u32; 4],
    /// `x` restitution threshold, `y` sleep linear velocity squared, `z` sleep
    /// angular velocity squared, `w` sleep time.
    pub misc: [f32; 4],
    /// `x` incidence capacity, `yzw` reserved.
    pub limits: [u32; 4],
}

/// One resident body (176 bytes), mirroring `Body` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuBody {
    /// `xyz` position, `w` quiet timer in seconds.
    pub pos: [f32; 4],
    /// Orientation quaternion, `xyzw`.
    pub rot: [f32; 4],
    /// `xyz` linear velocity.
    pub lin: [f32; 4],
    /// `xyz` angular velocity.
    pub ang: [f32; 4],
    /// Body-frame diagonal inverse inertia, `xyz`.
    pub inv_inertia: [f32; 4],
    /// Sphere: `(radius, 0, 0, 0)`. Box: half extents `xyz`. Capsule: first
    /// body-frame segment endpoint `xyz` and radius in `w`. Halfspace: unit
    /// world plane normal `xyz` and plane offset in `w`.
    pub shape: [f32; 4],
    /// Capsule only: second body-frame segment endpoint `xyz`. Zero for every
    /// other shape.
    pub shape_ext: [f32; 4],
    /// Frame-start position.
    pub pos0: [f32; 4],
    /// Frame-start orientation.
    pub rot0: [f32; 4],
    /// `x` inverse mass, `y` friction, `z` restitution.
    pub material: [f32; 4],
    /// `x` flags, `y` shape kind.
    pub flags: [u32; 4],
}

/// One contact point of a manifold (64 bytes), mirroring `ManifoldPoint`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuManifoldPoint {
    /// Contact anchor in body a's frame.
    pub local_a: [f32; 4],
    /// Contact anchor in body b's frame.
    pub local_b: [f32; 4],
    /// `x` normal impulse accumulator, `y` first tangent, `z` second tangent.
    pub impulse: [f32; 4],
    /// `x` base separation at frame start, `y` live separation, `z`
    /// penetration.
    pub sep: [f32; 4],
}

/// One contact manifold (304 bytes), mirroring `Manifold`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuManifold {
    /// `x` body a, `y` body b, `z` point count, `w` reserved flags.
    pub ab: [u32; 4],
    /// Unit contact normal pointing from body b toward body a.
    pub normal: [f32; 4],
    /// `x` friction, `y` restitution, `z` approach speed at frame start.
    pub material: [f32; 4],
    /// The manifold's contact points; only the first `ab.z` are meaningful.
    pub points: [GpuManifoldPoint; MAX_POINTS],
}

/// One applied contact impulse (48 bytes), mirroring `Impulse`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuImpulse {
    /// World impulse applied to body a; body b receives its negation.
    pub p: [f32; 4],
    /// Contact arm on body a crossed with the impulse.
    pub torque_a: [f32; 4],
    /// Contact arm on body b crossed with the impulse.
    pub torque_b: [f32; 4],
}

/// Device-written counters read back as metrics (16 bytes), mirroring the
/// shader's `counters` lanes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct GpuCounters {
    /// Candidate pairs emitted this frame.
    pub pairs: u32,
    /// Bit set of the capacity overflows observed this frame.
    pub overflow: u32,
    /// Non-zero when a pair had no supported analytic manifold.
    pub unsupported: u32,
    /// Contact points resolved this frame.
    pub points: u32,
}

/// Size of the counter block in bytes; the overflow bits and the warm-start
/// count live past the plain struct.
pub(crate) const COUNTER_ARRAY_LEN: usize = 8;

/// Joint kind tag: a ball joint, three rotational degrees of freedom free.
pub(crate) const JOINT_KIND_BALL: u32 = 0;
/// Joint kind tag: a revolute joint, one rotational degree of freedom free.
pub(crate) const JOINT_KIND_REVOLUTE: u32 = 1;
/// Joint kind tag: the slot holds no joint.
///
/// A runtime [removal](super::GpuResidentRigidWorld::remove_joint) retires a slot
/// by stamping this tag into it. Every joint kernel skips a retired slot before
/// it touches a counter, so a hole in the table costs a dispatch lane and nothing
/// else: in particular it never contributes to `joint_fanout`, which would
/// otherwise change the relaxation factor of the live joints that share a body
/// with the hole.
pub(crate) const JOINT_KIND_DEAD: u32 = 2;
/// Joint flag: the joint carries an angular limit.
pub(crate) const JOINT_FLAG_LIMIT: u32 = 1;
/// Joint flag: the joint carries a motor drive.
pub(crate) const JOINT_FLAG_MOTOR: u32 = 2;

/// One joint (144 bytes), mirroring `Joint` in `resident_rigid_joint.wgsl`.
///
/// The table is a slot table of `joint_capacity` entries. A slot is either live
/// (tagged [`JOINT_KIND_BALL`] or [`JOINT_KIND_REVOLUTE`], carrying a joint) or
/// retired (tagged [`JOINT_KIND_DEAD`]). The device only ever *reads* it: the
/// host writes one slot at a time between frames when a joint is added or
/// removed, which is why the whole table can be uploaded once at construction.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuJoint {
    /// `x` body a, `y` body b, `z` kind tag, `w` feature flags.
    pub ab: [u32; 4],
    /// Anchor in body a's frame, `xyz`.
    pub anchor_a: [f32; 4],
    /// Anchor in body b's frame, `xyz`.
    pub anchor_b: [f32; 4],
    /// Unit hinge axis in body a's frame, `xyz`. Zero for a ball joint.
    pub axis_a: [f32; 4],
    /// The same world hinge axis in body b's frame, `xyz`. Zero for a ball
    /// joint.
    pub axis_b: [f32; 4],
    /// Body a's construction orientation, the reference the limits measure
    /// from.
    pub rest_a: [f32; 4],
    /// Body b's construction orientation.
    pub rest_b: [f32; 4],
    /// `x` revolute lower stop in radians, `y` revolute upper stop, `z` ball
    /// cone half-angle in radians, `w` the passive damping coefficient in
    /// `N*m*s/rad` (`0` = undamped).
    pub limit: [f32; 4],
    /// `x` motor target relative angular velocity, `y` motor maximum effort,
    /// `zw` reserved.
    pub motor: [f32; 4],
}

/// One joint's accumulated impulse (32 bytes), mirroring `JointImpulse` in
/// `resident_rigid_joint.wgsl`.
///
/// Warm starting reuses these across substeps and frames exactly as the contact
/// solver reuses its per-point accumulators, keyed by the stable joint slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuJointImpulse {
    /// `xyz` accumulated linear impulse applied to body a, `w` reserved.
    pub linear: [f32; 4],
    /// `x`, `y` accumulated angular impulse in the hinge basis, `z` accumulated
    /// motor impulse, `w` reserved.
    pub angular: [f32; 4],
}

impl GpuBody {
    /// Packs a body for upload.
    pub(crate) fn new(
        position: Vec3,
        orientation: Quat,
        linear_velocity: Vec3,
        angular_velocity: Vec3,
        inverse_mass: f32,
        inverse_inertia: Vec3,
        shape: [f32; 4],
        shape_ext: [f32; 4],
        shape_kind: u32,
        friction: f32,
        restitution: f32,
    ) -> GpuBody {
        let movable = inverse_mass > 0.0;
        let flags = u32::from(movable) * crate::rigid::resident::FLAG_DYNAMIC;
        GpuBody {
            pos: [position.x, position.y, position.z, 0.0],
            rot: [orientation.x, orientation.y, orientation.z, orientation.w],
            lin: [linear_velocity.x, linear_velocity.y, linear_velocity.z, 0.0],
            ang: [
                angular_velocity.x,
                angular_velocity.y,
                angular_velocity.z,
                0.0,
            ],
            inv_inertia: [inverse_inertia.x, inverse_inertia.y, inverse_inertia.z, 0.0],
            shape,
            shape_ext,
            pos0: [position.x, position.y, position.z, 0.0],
            rot0: [orientation.x, orientation.y, orientation.z, orientation.w],
            material: [inverse_mass, friction, restitution, 0.0],
            flags: [flags, shape_kind, 0, 0],
        }
    }

    /// The body's current position.
    pub(crate) fn position(self) -> Vec3 {
        Vec3::new(self.pos[0], self.pos[1], self.pos[2])
    }

    /// The body's current orientation.
    pub(crate) fn orientation(self) -> Quat {
        Quat::from_xyzw(self.rot[0], self.rot[1], self.rot[2], self.rot[3])
    }

    /// The body's current linear velocity.
    pub(crate) fn linear_velocity(self) -> Vec3 {
        Vec3::new(self.lin[0], self.lin[1], self.lin[2])
    }

    /// The body's current angular velocity.
    pub(crate) fn angular_velocity(self) -> Vec3 {
        Vec3::new(self.ang[0], self.ang[1], self.ang[2])
    }

    /// Whether the body was asleep when it was read back.
    pub(crate) fn is_asleep(self) -> bool {
        (self.flags[0] & crate::rigid::resident::FLAG_ASLEEP) != 0
    }

    /// The lane a retired body slot holds.
    ///
    /// A retired lane keeps its place in every per-body array — the buffers and
    /// the bind groups are fixed at construction, so slots are reused rather than
    /// reclaimed — and the retired shape kind is what every pass keys on to skip
    /// it: no dynamic flag (so it is never integrated, never woken, and counts as
    /// immovable in a joint row), no contacts (the broad phase refuses a retired
    /// partner and `update_aabb` gives it an inverted box, which overlaps nothing
    /// and contributes nothing to the refit), and no published instance row.
    ///
    /// Every other field is zero, so a retired lane that some pass does read — the
    /// body positions `read_bodies` reports, for instance — reads a body at rest at
    /// the origin with zero velocities rather than a stale pose.
    pub(crate) fn retired() -> GpuBody {
        GpuBody {
            flags: [0, crate::rigid::resident::SHAPE_RETIRED, 0, 0],
            ..GpuBody::default()
        }
    }

    /// Whether this lane is a retired slot.
    pub(crate) fn is_retired(self) -> bool {
        self.flags[1] == crate::rigid::resident::SHAPE_RETIRED
    }

    /// The shape kind this lane carries.
    pub(crate) fn shape_kind(self) -> u32 {
        self.flags[1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_shader() {
        assert_eq!(size_of::<GpuParams>(), 112);
        assert_eq!(size_of::<GpuBody>(), 176);
        assert_eq!(size_of::<GpuManifoldPoint>(), 64);
        assert_eq!(size_of::<GpuManifold>(), 304);
        assert_eq!(size_of::<GpuImpulse>(), 48);
        assert_eq!(size_of::<GpuCounters>(), 16);
        assert_eq!(size_of::<GpuJoint>(), 144);
        assert_eq!(size_of::<GpuJointImpulse>(), 32);
        assert_eq!(align_of::<GpuBody>(), 4);
    }

    #[test]
    fn body_packing_round_trips() {
        let body = GpuBody::new(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::IDENTITY,
            Vec3::new(0.5, 0.0, -0.25),
            Vec3::new(0.0, 1.0, 0.0),
            0.25,
            Vec3::new(1.0, 1.0, 2.0),
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            0,
            0.6,
            0.1,
        );
        assert_eq!(body.position(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(body.orientation(), Quat::IDENTITY);
        assert_eq!(body.linear_velocity(), Vec3::new(0.5, 0.0, -0.25));
        assert_eq!(body.flags[0], crate::rigid::resident::FLAG_DYNAMIC);
        assert!(!body.is_asleep());
    }
}
