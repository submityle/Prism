//! Host-side description of a resident rigid world: body shapes, body state,
//! and the stepper configuration.
//!
//! These types are the *only* host-side description of the simulation. Once
//! [`GpuResidentRigidWorld::new`](super::GpuResidentRigidWorld::new) has packed
//! them, the device owns the state and the host cannot edit a body: advancing
//! the world is [`step`](super::GpuResidentRigidWorld::step), and inspecting it
//! requires the explicit, counted
//! [`read_bodies`](super::GpuResidentRigidWorld::read_bodies) round-trip. That
//! separation is deliberate — a per-frame host write of simulation state would
//! reintroduce the upload the resident path exists to avoid.
//!
//! # Supported shapes
//!
//! Spheres, boxes, capsules, and halfspaces, because those are the pairs the
//! resident narrow-phase kernels model analytically: sphere/sphere,
//! sphere/halfspace, box/halfspace, sphere/box, box/box, capsule/sphere,
//! capsule/halfspace, capsule/box, and capsule/capsule. A box pair builds a
//! feature-clipped manifold (SAT face/edge selection followed by
//! Sutherland-Hodgman clipping of the incident face against the reference face,
//! capped at four corners); a capsule pair promotes the closest-feature contact
//! to an up-to-two-point manifold when the two segments are near-parallel, and a
//! capsule/plane pair reports one point per penetrating segment end. Every
//! supported pair keeps a stable, deepest-first point order inside its slot so
//! the warm-start identity `(pair, point, side)` survives from frame to frame.
//!
//! A capsule carries its segment as two body-frame endpoints plus a radius, and
//! [`ResidentShape::Capsule`] documents the one restriction that shape imposes:
//! the segment is centred on the body origin, because the resident body position
//! *is* the centre of mass and every contact arm is measured from it. Halfspaces
//! are immovable and carry an infinite extent; the hierarchy keeps them as leaves
//! with a degenerate box and they own their candidate pairs.

use glam::{Quat, Vec3};

use super::error::ResidentRigidError;
use super::joint::ResidentJointDamping;

/// A collision shape the resident narrow phase models exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResidentShape {
    /// A sphere of the given radius.
    Sphere {
        /// Sphere radius, strictly positive and finite.
        radius: f32,
    },
    /// An oriented box with the given half extents.
    Box {
        /// Half extents along the box's local axes, each strictly positive.
        half_extents: Vec3,
    },
    /// A capsule: every point within `radius` of the segment `a`-`b`.
    ///
    /// Both endpoints are in the body's local frame. The segment must be centred
    /// on the body origin (`a == -b`, enforced by
    /// [`ResidentBody::validated`]), because the resident body position is the
    /// centre of mass and the solver measures every contact arm from it. The
    /// segment may be degenerate (`a == b`): that is a sphere of radius `radius`,
    /// which the kernels treat as a single-point feature.
    Capsule {
        /// First body-frame segment endpoint.
        a: Vec3,
        /// Second body-frame segment endpoint.
        b: Vec3,
        /// Capsule radius, strictly positive and finite.
        radius: f32,
    },
    /// A halfspace: the solid is `dot(x, normal) <= offset`.
    ///
    /// The normal points *out* of the solid, i.e. toward the free space, so a
    /// body above a ground plane at `y = 0` is described by
    /// `normal = +Y, offset = 0`.
    Halfspace {
        /// Outward unit normal of the boundary plane.
        normal: Vec3,
        /// Plane offset along `normal`.
        offset: f32,
    },
}

impl ResidentShape {
    /// The shape kind this maps to in the shader's `flags.y` lane.
    #[must_use]
    pub(crate) fn kind(self) -> u32 {
        match self {
            ResidentShape::Sphere { .. } => super::SHAPE_SPHERE,
            ResidentShape::Box { .. } => super::SHAPE_BOX,
            ResidentShape::Capsule { .. } => super::SHAPE_CAPSULE,
            ResidentShape::Halfspace { .. } => super::SHAPE_HALFSPACE,
        }
    }

    /// A short static name, for diagnostics.
    #[must_use]
    pub(crate) fn name(self) -> &'static str {
        match self {
            ResidentShape::Sphere { .. } => "sphere",
            ResidentShape::Box { .. } => "box",
            ResidentShape::Capsule { .. } => "capsule",
            ResidentShape::Halfspace { .. } => "halfspace",
        }
    }

    /// Whether the shape is immovable by construction.
    #[must_use]
    pub(crate) fn is_immovable(self) -> bool {
        matches!(self, ResidentShape::Halfspace { .. })
    }

    /// Packs the shape into the shader's `(shape, shape_ext)` lanes.
    ///
    /// The encoding is documented in `layout.rs`: a sphere stores its radius in
    /// `shape.x`, a box its half extents in `shape.xyz`, a halfspace its unit
    /// normal in `shape.xyz` and the plane offset in `shape.w`. A capsule needs
    /// seven numbers, so it spans both lanes: the first endpoint and the radius
    /// in `shape`, the second endpoint in `shape_ext.xyz`. Every other shape
    /// leaves `shape_ext` zeroed.
    #[must_use]
    pub(crate) fn packed(self) -> ([f32; 4], [f32; 4]) {
        match self {
            ResidentShape::Sphere { radius } => ([radius, 0.0, 0.0, 0.0], [0.0; 4]),
            ResidentShape::Box { half_extents } => (
                [half_extents.x, half_extents.y, half_extents.z, 0.0],
                [0.0; 4],
            ),
            ResidentShape::Capsule { a, b, radius } => {
                ([a.x, a.y, a.z, radius], [b.x, b.y, b.z, 0.0])
            }
            ResidentShape::Halfspace { normal, offset } => {
                ([normal.x, normal.y, normal.z, offset], [0.0; 4])
            }
        }
    }

    /// Validates the shape's own domain (finite, strictly positive sizes, unit
    /// normal).
    fn validate(self) -> Result<ResidentShape, ResidentRigidError> {
        match self {
            ResidentShape::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "sphere radius",
                        reason: "must be finite and strictly positive",
                    });
                }
                Ok(self)
            }
            ResidentShape::Box { half_extents } => {
                let valid = half_extents.is_finite()
                    && half_extents.x > 0.0
                    && half_extents.y > 0.0
                    && half_extents.z > 0.0;
                if !valid {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "box half extents",
                        reason: "must be finite and strictly positive on every axis",
                    });
                }
                Ok(self)
            }
            ResidentShape::Capsule { a, b, radius } => {
                if !a.is_finite() || !b.is_finite() {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "capsule segment",
                        reason: "both endpoints must be finite",
                    });
                }
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "capsule radius",
                        reason: "must be finite and strictly positive",
                    });
                }
                // The body position is the centre of mass, so an off-centre
                // segment would simulate mass located somewhere the stepper never
                // integrates. The tolerance is relative to the shape's own size.
                let scale = 1.0 + (b - a).length() + radius;
                if (a + b).length() > CAPSULE_CENTRE_TOLERANCE * scale {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "capsule segment",
                        reason: "must be centred on the body origin, because the body position is \
                                 the centre of mass",
                    });
                }
                Ok(self)
            }
            ResidentShape::Halfspace { normal, offset } => {
                let len = normal.length();
                if !len.is_finite() || len <= 1e-6 {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "halfspace normal",
                        reason: "must be finite and non-degenerate",
                    });
                }
                if !offset.is_finite() {
                    return Err(ResidentRigidError::InvalidInput {
                        what: "halfspace offset",
                        reason: "must be finite",
                    });
                }
                // The kernels assume a unit normal: `depth = dot(x, n) - d`.
                Ok(ResidentShape::Halfspace {
                    normal: normal / len,
                    offset,
                })
            }
        }
    }
}

/// One body of a resident world.
///
/// The inverse mass and inverse inertia are given directly (zero means
/// immovable), which is the same convention the device stores: the stepper never
/// needs a mass matrix, only its inverse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentBody {
    /// World-space centre of mass at the first step.
    pub position: Vec3,
    /// World-space orientation at the first step.
    pub orientation: Quat,
    /// Initial linear velocity.
    pub linear_velocity: Vec3,
    /// Initial angular velocity, in world space.
    pub angular_velocity: Vec3,
    /// Inverse mass; `0.0` makes the body immovable.
    pub inverse_mass: f32,
    /// Body-frame diagonal inverse inertia; all-zero makes rotation immovable.
    pub inverse_inertia: Vec3,
    /// Collision shape.
    pub shape: ResidentShape,
    /// Coulomb friction coefficient, combined as the pair mean.
    pub friction: f32,
    /// Restitution coefficient, combined as the pair maximum.
    pub restitution: f32,
}

impl ResidentBody {
    /// A dynamic sphere with the given inverse mass and isotropic inverse
    /// inertia.
    #[must_use]
    pub fn sphere(
        position: Vec3,
        radius: f32,
        inverse_mass: f32,
        inverse_inertia: f32,
    ) -> ResidentBody {
        ResidentBody {
            position,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            inverse_mass,
            inverse_inertia: Vec3::splat(inverse_inertia),
            shape: ResidentShape::Sphere { radius },
            friction: DEFAULT_FRICTION,
            restitution: 0.0,
        }
    }

    /// A dynamic box with the given inverse mass and body-frame inverse inertia.
    #[must_use]
    pub fn boxed(
        position: Vec3,
        orientation: Quat,
        half_extents: Vec3,
        inverse_mass: f32,
        inverse_inertia: Vec3,
    ) -> ResidentBody {
        ResidentBody {
            position,
            orientation,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            inverse_mass,
            inverse_inertia,
            shape: ResidentShape::Box { half_extents },
            friction: DEFAULT_FRICTION,
            restitution: 0.0,
        }
    }

    /// A sphere whose mass and inertia follow a uniform solid density.
    ///
    /// `inverse_mass = 1 / (4/3 pi r^3 rho)` and `inverse_inertia = 1 / (2/5 m r^2)`.
    #[must_use]
    pub fn solid_sphere(position: Vec3, radius: f32, density: f32) -> ResidentBody {
        let volume = 4.0 / 3.0 * std::f64::consts::PI * f64::from(radius).powi(3);
        let mass = volume * f64::from(density);
        let inertia = 0.4 * mass * f64::from(radius).powi(2);
        let inv_mass = (1.0 / mass) as f32;
        let inv_inertia = (1.0 / inertia) as f32;
        ResidentBody::sphere(position, radius, inv_mass, inv_inertia)
    }

    /// A box whose mass and inertia follow a uniform solid density.
    ///
    /// The half extents are `h`, so the full extents are `2h`; the inertia
    /// diagonal is `m/3 * (h_i^2 + h_j^2)` for the two axes perpendicular to `i`.
    #[must_use]
    pub fn solid_box(
        position: Vec3,
        orientation: Quat,
        half_extents: Vec3,
        density: f32,
    ) -> ResidentBody {
        let h = half_extents.as_dvec3();
        let volume = 8.0 * h.x * h.y * h.z;
        let mass = volume * f64::from(density);
        let inv_mass = (1.0 / mass) as f32;
        let i_x = mass / 3.0 * (h.y * h.y + h.z * h.z);
        let i_y = mass / 3.0 * (h.z * h.z + h.x * h.x);
        let i_z = mass / 3.0 * (h.x * h.x + h.y * h.y);
        let inverse_inertia = Vec3::new((1.0 / i_x) as f32, (1.0 / i_y) as f32, (1.0 / i_z) as f32);
        ResidentBody::boxed(
            position,
            orientation,
            half_extents,
            inv_mass,
            inverse_inertia,
        )
    }

    /// An immovable sphere (a static collider).
    #[must_use]
    pub fn static_sphere(position: Vec3, radius: f32) -> ResidentBody {
        ResidentBody::sphere(position, radius, 0.0, 0.0)
    }

    /// An immovable box (a static collider).
    #[must_use]
    pub fn static_box(position: Vec3, orientation: Quat, half_extents: Vec3) -> ResidentBody {
        ResidentBody::boxed(position, orientation, half_extents, 0.0, Vec3::ZERO)
    }

    /// A capsule with the given inverse mass and body-frame inverse inertia.
    ///
    /// The segment runs from the body-frame `a` to `b`, so a capsule standing
    /// along the local `Y` axis is `a = (0, -h, 0)`, `b = (0, +h, 0)`. The
    /// segment must be centred on the body origin, which validation enforces;
    /// [`capsule_mass_properties`] derives the diagonal inertia of a uniform
    /// solid.
    #[must_use]
    pub fn capsule(
        position: Vec3,
        orientation: Quat,
        a: Vec3,
        b: Vec3,
        radius: f32,
        inverse_mass: f32,
        inverse_inertia: Vec3,
    ) -> ResidentBody {
        ResidentBody {
            position,
            orientation,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            inverse_mass,
            inverse_inertia,
            shape: ResidentShape::Capsule { a, b, radius },
            friction: DEFAULT_FRICTION,
            restitution: 0.0,
        }
    }

    /// A capsule whose mass and inertia follow a uniform solid density.
    ///
    /// The segment lies along the local `Y` axis from `-half_height` to
    /// `+half_height`, so the body's orientation is what tilts it. Mass and
    /// diagonal inertia are [`capsule_mass_properties`] evaluated at `axis =
    /// +Y`, which gives `(I_perp, I_axis, I_perp)`.
    #[must_use]
    pub fn solid_capsule(
        position: Vec3,
        orientation: Quat,
        half_height: f32,
        radius: f32,
        density: f32,
    ) -> ResidentBody {
        let half_height = half_height.abs();
        let (mass, inertia) = capsule_mass_properties(Vec3::Y, half_height, radius, density);
        ResidentBody::capsule(
            position,
            orientation,
            Vec3::new(0.0, -half_height, 0.0),
            Vec3::new(0.0, half_height, 0.0),
            radius,
            1.0 / mass,
            Vec3::new(1.0 / inertia.x, 1.0 / inertia.y, 1.0 / inertia.z),
        )
    }

    /// An immovable capsule (a static collider).
    #[must_use]
    pub fn static_capsule(
        position: Vec3,
        orientation: Quat,
        half_height: f32,
        radius: f32,
    ) -> ResidentBody {
        let half_height = half_height.abs();
        ResidentBody::capsule(
            position,
            orientation,
            Vec3::new(0.0, -half_height, 0.0),
            Vec3::new(0.0, half_height, 0.0),
            radius,
            0.0,
            Vec3::ZERO,
        )
    }

    /// An immovable halfspace, the usual ground plane.
    ///
    /// `normal` points out of the solid, so `+Y` with offset `0` is a ground
    /// plane whose solid is everything below it.
    #[must_use]
    pub fn halfspace(normal: Vec3, offset: f32) -> ResidentBody {
        ResidentBody {
            position: normal.normalize_or_zero() * offset,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            inverse_mass: 0.0,
            inverse_inertia: Vec3::ZERO,
            shape: ResidentShape::Halfspace { normal, offset },
            friction: DEFAULT_FRICTION,
            restitution: 0.0,
        }
    }

    /// Moves the body to `position` with `orientation`.
    ///
    /// The constructors already take both, so this exists for the tests that
    /// place a body per frame before handing it to the CPU twin.
    #[must_use]
    pub fn with_pose(mut self, position: Vec3, orientation: Quat) -> ResidentBody {
        self.position = position;
        self.orientation = orientation;
        self
    }

    /// Sets the initial linear and angular velocity.
    #[must_use]
    pub fn with_velocities(mut self, linear: Vec3, angular: Vec3) -> ResidentBody {
        self.linear_velocity = linear;
        self.angular_velocity = angular;
        self
    }

    /// Sets the friction coefficient.
    #[must_use]
    pub fn with_friction(mut self, friction: f32) -> ResidentBody {
        self.friction = friction;
        self
    }

    /// Sets the restitution coefficient.
    #[must_use]
    pub fn with_restitution(mut self, restitution: f32) -> ResidentBody {
        self.restitution = restitution;
        self
    }

    /// The body's construction orientation.
    pub(crate) fn orientation(&self) -> Quat {
        self.orientation
    }

    /// Whether the body is immovable, i.e. has zero inverse mass.
    ///
    /// A joint between two of these has nothing to solve and is rejected.
    pub(crate) fn is_static(&self) -> bool {
        self.inverse_mass == 0.0
    }

    /// Validates and normalises this body.
    pub(crate) fn validated(self) -> Result<ResidentBody, ResidentRigidError> {
        let shape = self.shape.validate()?;
        for (what, value) in [
            ("body position", self.position),
            ("body linear velocity", self.linear_velocity),
            ("body angular velocity", self.angular_velocity),
            ("body inverse inertia", self.inverse_inertia),
        ] {
            if !value.is_finite() {
                return Err(ResidentRigidError::InvalidInput {
                    what,
                    reason: "must be finite",
                });
            }
        }
        if !self.orientation.is_finite() || self.orientation.length_squared() <= 1e-12 {
            return Err(ResidentRigidError::InvalidInput {
                what: "body orientation",
                reason: "must be a finite, non-degenerate quaternion",
            });
        }
        if !self.inverse_mass.is_finite() || self.inverse_mass < 0.0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "body inverse mass",
                reason: "must be finite and non-negative",
            });
        }
        if self.inverse_inertia.min_element() < 0.0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "body inverse inertia",
                reason: "every body-frame component must be non-negative",
            });
        }
        if !self.friction.is_finite() || self.friction < 0.0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "body friction",
                reason: "must be finite and non-negative",
            });
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(ResidentRigidError::InvalidInput {
                what: "body restitution",
                reason: "must be finite and within [0, 1]",
            });
        }
        if shape.is_immovable() && (self.inverse_mass > 0.0 || self.inverse_inertia != Vec3::ZERO) {
            return Err(ResidentRigidError::InvalidInput {
                what: "halfspace body",
                reason: "a halfspace is immovable, so its inverse mass and inertia must be zero",
            });
        }
        Ok(ResidentBody {
            orientation: self.orientation.normalize(),
            shape,
            ..self
        })
    }
}

/// The stepper's tunables.
///
/// Every field is fixed at construction. The device-side parameter block is
/// written once, so a per-step change would be a host upload; callers that need
/// to retune rebuild the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentWorldConfig {
    /// Frame time step in seconds, the interval one [`step`] advances.
    pub time_step: f32,
    /// Number of equal substeps within the frame step.
    pub substeps: u32,
    /// Velocity iterations per substep of the substepped contact solve.
    pub velocity_iterations: u32,
    /// Relaxation iterations per substep (bias-free projection).
    pub relax_iterations: u32,
    /// Uniform gravitational acceleration.
    pub gravity: Vec3,
    /// Linear velocity damping per second.
    pub linear_damping: f32,
    /// Angular velocity damping per second.
    pub angular_damping: f32,
    /// Contact stiffness, as a natural frequency in hertz.
    pub contact_hertz: f32,
    /// Contact damping ratio.
    pub contact_damping_ratio: f32,
    /// Penetration slop the bias term ignores, in metres.
    pub slop: f32,
    /// Approach speed above which restitution applies, in metres per second.
    pub restitution_threshold: f32,
    /// Restitution sweeps per frame, at least one.
    ///
    /// Restitution is a velocity pass that runs after the substeps, against the
    /// approach speed the narrow phase measured before the solve. One sweep makes
    /// every contact point bounce in the order the contact table happens to list
    /// them, so a body touching the ground through several points — or a stack
    /// whose lower box is still absorbing the impact — keeps whatever normal
    /// velocity the first sweep left behind. Each extra sweep re-reads the
    /// velocities the previous one produced and drives the residual down, at the
    /// cost of one solve plus one gather dispatch per sweep.
    ///
    /// The default is `1`, which is exactly the behaviour of a world built before
    /// this knob existed; raising it is a per-scene trade, not a free win.
    pub restitution_iterations: u32,
    /// Linear speed below which a body counts as quiet, in metres per second.
    pub sleep_linear_velocity: f32,
    /// Angular speed below which a body counts as quiet, in radians per second.
    pub sleep_angular_velocity: f32,
    /// How long a body must stay quiet before it sleeps, in seconds.
    pub sleep_time: f32,
    /// Body slots the world reserves, or `None` — the default — for exactly as
    /// many slots as the authored scene has bodies.
    ///
    /// Slot capacity is what makes
    /// [`add_body`](super::GpuResidentRigidWorld::add_body) possible: the arrays
    /// the bind groups are built around are allocated once, at construction, so a
    /// body added later must land in a lane that already exists.
    ///
    /// One spare slot costs **484 bytes of device memory**: the 176-byte body
    /// record, its 176-byte readback lane, 96 bytes of per-body scratch (wake
    /// flags, incidence counts and tails, joint row counts, tails and fanout, body
    /// to joint offsets, island membership and offsets, the instance row table)
    /// and 36 bytes for its hierarchy leaf (two `vec4` bounds and a parent link).
    /// The pair and incidence capacities follow the slot count unless they are set
    /// explicitly, so filling the capacity cannot overflow them.
    ///
    /// Capacity is fixed after construction, and the reason it cannot grow is the
    /// same reason the world has one: every bind group, the hierarchy's leaf set
    /// and the three scan pyramids are bound to buffers sized from it, so a
    /// reallocation would rebuild all of them and drop the warm-start state the
    /// world exists to keep. Growing the world is therefore a rebuild — the one
    /// operation [`add_body`](super::GpuResidentRigidWorld::add_body) exists to
    /// avoid — and reserving capacity up front is how a caller avoids it.
    ///
    /// `None` (the default) reserves exactly the authored count, which leaves an
    /// existing scene byte-identical — same allocations, same trajectories — and
    /// makes adding a body to such a world
    /// [`BodyCapacityExceeded`](super::ResidentRigidError::BodyCapacityExceeded)
    /// rather than a silent reallocation.
    pub body_capacity: Option<u32>,
    /// Candidate pair slots allocated per frame, or `None` for the default
    /// sizing heuristic.
    pub pair_capacity: Option<u32>,
    /// Joint slots the world reserves, with `0` — the default — meaning the
    /// world has no joint stage at all.
    ///
    /// Joints are authored, not discovered, so this is headroom: a scene must
    /// supply at least as many slots as it authors joints, and a world that adds
    /// joints at runtime needs at least as many slots as it will ever hold at
    /// once. Leaving it at zero costs nothing beyond one placeholder slot in each
    /// joint buffer, and records no joint dispatch.
    pub joint_capacity: u32,
    /// Passive damping every authored joint starts with, in `N*m*s/rad`.
    ///
    /// This is the value a joint is packed with, not a global multiplier: a joint
    /// can be given its own coefficient at runtime through
    /// [`GpuResidentRigidWorld::set_joint_damping`], and the two do not compose.
    /// The default is [`ResidentJointDamping::ZERO`], which makes the damping row
    /// identically zero and therefore leaves every existing scene bit-identical.
    pub joint_damping: ResidentJointDamping,
    /// Scene rows the world publishes instance transforms into, with `0` — the
    /// default — meaning the world has no publish pass at all.
    ///
    /// A non-zero value gives the world a table of `instance_capacity` rows of
    /// [`INSTANCE_ROW_BYTES`](super::INSTANCE_ROW_BYTES) bytes each, laid out
    /// exactly like the renderer's instance transform table, plus one device pass
    /// per frame that writes the mapped rows. Nothing inside the simulation reads
    /// it, so the capacity cannot change a body's trajectory; it only costs the
    /// table itself, plus a read-back staging buffer that the first
    /// [`read_instances`](super::GpuResidentRigidWorld::read_instances) allocates
    /// and a frame never touches.
    ///
    /// Publishing requires a map from bodies to rows, authored with
    /// [`author_instance_rows`](super::GpuResidentRigidWorld::author_instance_rows).
    /// A world with capacity but no map allocates the table and records no
    /// dispatch, so it is a stricter form of "off" that still reserves the rows.
    pub instance_capacity: u32,
}

/// The default per-body Coulomb friction coefficient.
pub const DEFAULT_FRICTION: f32 = 0.6;

/// Relative tolerance on how far a capsule's segment midpoint may sit from the
/// body origin.
///
/// The segment must be centred because the resident body position is the centre
/// of mass, and the shape cannot describe a centre-of-mass offset.
const CAPSULE_CENTRE_TOLERANCE: f32 = 1.0e-4;

/// The mass and body-frame diagonal inertia of a uniform solid capsule.
///
/// A capsule is a cylinder of half height `half_height` and radius `radius`
/// capped by two hemispheres. With `rho` the density, `h = half_height`,
/// `k = 2h` the cylinder length, `m_c = pi r^2 k rho` and `m_s = 4/3 pi r^3 rho`:
///
/// * `mass = m_c + m_s`
/// * `I_axis = m_c r^2 / 2 + 2 m_s r^2 / 5` about the segment,
/// * `I_perp = m_c (k^2 / 12 + r^2 / 4) + 2 m_s r^2 / 5 + m_s h^2` about any axis
///   through the centre of mass perpendicular to the segment.
///
/// Those two numbers are the `ColliderShape::Capsule` mass properties of the CPU
/// core (`prism_physics_core::collider`), reproduced here rather than
/// re-derived. `axis` is the body-frame segment direction and the returned
/// diagonal is the exact diagonal of the axisymmetric tensor,
/// `I_i = I_perp + (I_axis - I_perp) axis_i^2`; its off-diagonal products are
/// omitted, the same documented approximation the core makes for capsules. An
/// axis of `+Y` therefore yields exactly `(I_perp, I_axis, I_perp)`.
///
/// `axis` need not be normalised and may be zero, which returns the isotropic
/// sphere-like diagonal of a degenerate (zero length) capsule.
#[must_use]
pub fn capsule_mass_properties(
    axis: Vec3,
    half_height: f32,
    radius: f32,
    density: f32,
) -> (f32, Vec3) {
    let h = f64::from(half_height.abs());
    let r = f64::from(radius);
    let cylinder_height = 2.0 * h;
    let cylinder_mass = std::f64::consts::PI * r * r * cylinder_height * f64::from(density);
    let cap_mass = 4.0 / 3.0 * std::f64::consts::PI * r * r * r * f64::from(density);
    let mass = cylinder_mass + cap_mass;
    let axial = 0.5 * cylinder_mass * r * r + 0.4 * cap_mass * r * r;
    let perpendicular = cylinder_mass * (cylinder_height * cylinder_height / 12.0 + r * r / 4.0)
        + 0.4 * cap_mass * r * r
        + cap_mass * h * h;
    let direction = axis.normalize_or_zero().as_dvec3();
    let moment = |component: f64| perpendicular + (axial - perpendicular) * component * component;
    (
        mass as f32,
        Vec3::new(
            moment(direction.x) as f32,
            moment(direction.y) as f32,
            moment(direction.z) as f32,
        ),
    )
}

impl Default for ResidentWorldConfig {
    fn default() -> ResidentWorldConfig {
        ResidentWorldConfig {
            time_step: 1.0 / 60.0,
            substeps: 4,
            velocity_iterations: 4,
            relax_iterations: 1,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            linear_damping: 0.0,
            angular_damping: 0.0,
            contact_hertz: 30.0,
            contact_damping_ratio: 10.0,
            slop: 0.005,
            restitution_threshold: 0.5,
            restitution_iterations: 1,
            sleep_linear_velocity: 0.05,
            sleep_angular_velocity: 0.05,
            sleep_time: 0.5,
            body_capacity: None,
            pair_capacity: None,
            joint_capacity: 0,
            joint_damping: ResidentJointDamping::ZERO,
            instance_capacity: 0,
        }
    }
}

impl ResidentWorldConfig {
    /// Validates the tunables against their supported domains.
    pub(crate) fn validated(self) -> Result<ResidentWorldConfig, ResidentRigidError> {
        if !self.time_step.is_finite() || self.time_step <= 0.0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "time step",
                reason: "must be finite and strictly positive",
            });
        }
        if self.substeps == 0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "substeps",
                reason: "must be at least one",
            });
        }
        if self.velocity_iterations == 0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "velocity iterations",
                reason: "must be at least one",
            });
        }
        if self.restitution_iterations == 0 {
            // Zero sweeps is not "no restitution" — the coefficient would be
            // silently ignored, which is a different scene, not a cheaper one.
            return Err(ResidentRigidError::InvalidInput {
                what: "restitution iterations",
                reason: "must be at least one; zero would silently ignore restitution",
            });
        }
        if !self.gravity.is_finite() {
            return Err(ResidentRigidError::InvalidInput {
                what: "gravity",
                reason: "must be finite",
            });
        }
        for (what, value) in [
            ("linear damping", self.linear_damping),
            ("angular damping", self.angular_damping),
            ("contact hertz", self.contact_hertz),
            ("contact damping ratio", self.contact_damping_ratio),
            ("slop", self.slop),
            ("restitution threshold", self.restitution_threshold),
            ("sleep linear velocity", self.sleep_linear_velocity),
            ("sleep angular velocity", self.sleep_angular_velocity),
            ("sleep time", self.sleep_time),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ResidentRigidError::InvalidInput {
                    what,
                    reason: "must be finite and non-negative",
                });
            }
        }
        if self.sleep_linear_velocity == 0.0 && self.sleep_angular_velocity == 0.0 {
            // A zero threshold would never sleep anything: the comparison is
            // `<=`, so this is legal, just useless. Warn by rejecting, because
            // a caller asking for zero quiet speed almost certainly meant "do
            // not sleep", which this slice has no switch for.
            return Err(ResidentRigidError::InvalidInput {
                what: "sleep thresholds",
                reason: "both thresholds are zero, which would never sleep a body",
            });
        }
        if let Some(capacity) = self.pair_capacity {
            if capacity == 0 {
                return Err(ResidentRigidError::InvalidInput {
                    what: "pair capacity",
                    reason: "must be at least one pair",
                });
            }
            if capacity > super::MAX_PAIR_CAPACITY {
                return Err(ResidentRigidError::InvalidInput {
                    what: "pair capacity",
                    reason: "exceeds the largest indirect dispatch the device can express",
                });
            }
        }
        if let Some(capacity) = self.body_capacity {
            if capacity == 0 {
                return Err(ResidentRigidError::InvalidInput {
                    what: "body capacity",
                    reason: "must be at least one body slot",
                });
            }
            if capacity > super::MAX_BODY_CAPACITY {
                return Err(ResidentRigidError::InvalidInput {
                    what: "body capacity",
                    reason: "exceeds the largest indirect dispatch the device can express",
                });
            }
        }
        if self.joint_capacity > super::MAX_JOINT_CAPACITY {
            return Err(ResidentRigidError::InvalidInput {
                what: "joint capacity",
                reason: "exceeds the largest indirect dispatch the device can express",
            });
        }
        let h = self.substep();
        if self.contact_hertz > 0.0 && self.contact_hertz * h > 0.5 {
            return Err(ResidentRigidError::InvalidInput {
                what: "contact hertz",
                reason: "must satisfy hertz * substep <= 0.5 for a stable soft constraint",
            });
        }
        Ok(self)
    }

    /// The substep interval, the unit the contact softness is defined in.
    #[must_use]
    pub(crate) fn substep(self) -> f32 {
        self.time_step / self.substeps as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_pack_into_their_shader_lane() {
        assert_eq!(
            ResidentShape::Sphere { radius: 0.5 }.packed(),
            ([0.5, 0.0, 0.0, 0.0], [0.0; 4])
        );
        assert_eq!(
            ResidentShape::Box {
                half_extents: Vec3::new(1.0, 2.0, 3.0)
            }
            .packed(),
            ([1.0, 2.0, 3.0, 0.0], [0.0; 4])
        );
        assert_eq!(
            ResidentShape::Halfspace {
                normal: Vec3::Y,
                offset: 0.25
            }
            .packed(),
            ([0.0, 1.0, 0.0, 0.25], [0.0; 4])
        );
        assert_eq!(
            ResidentShape::Capsule {
                a: Vec3::new(0.0, -0.5, 0.0),
                b: Vec3::new(0.0, 0.5, 0.0),
                radius: 0.25,
            }
            .packed(),
            ([0.0, -0.5, 0.0, 0.25], [0.0, 0.5, 0.0, 0.0])
        );
    }

    #[test]
    fn halfspace_normal_is_normalised_on_validation() {
        let body = ResidentBody::halfspace(Vec3::new(0.0, 2.0, 0.0), 0.0)
            .validated()
            .expect("valid halfspace");
        assert_eq!(
            body.shape,
            ResidentShape::Halfspace {
                normal: Vec3::Y,
                offset: 0.0
            }
        );
    }

    #[test]
    fn solid_sphere_inverse_mass_matches_the_closed_form() {
        let radius = 0.5;
        let density = 1000.0;
        let body = ResidentBody::solid_sphere(Vec3::ZERO, radius, density);
        let volume = 4.0 / 3.0 * std::f32::consts::PI * radius * radius * radius;
        let mass = volume * density;
        assert!((body.inverse_mass - 1.0 / mass).abs() < 1e-6);
        assert!((body.inverse_inertia.x - 1.0 / (0.4 * mass * radius * radius)).abs() < 1e-4);
    }

    #[test]
    fn solid_box_inverse_inertia_matches_the_closed_form() {
        let half = Vec3::new(0.5, 1.0, 2.0);
        let density = 500.0;
        let body = ResidentBody::solid_box(Vec3::ZERO, Quat::IDENTITY, half, density);
        let mass = 8.0 * half.x * half.y * half.z * density;
        assert!((body.inverse_mass - 1.0 / mass).abs() < 1e-6);
        let i_x = mass / 3.0 * (half.y * half.y + half.z * half.z);
        assert!((body.inverse_inertia.x - 1.0 / i_x).abs() < 1e-3);
    }

    #[test]
    fn solid_capsule_matches_the_core_closed_form() {
        // The same closed form `ColliderShape::Capsule::mass_properties` uses
        // (`pkg/prism_physics_core/src/collider/mod.rs`): a cylinder of height
        // `2 * half_height` plus one full sphere of the same radius, the sphere's
        // own moment parallel-axis shifted out by `half_height`.
        let half_height = 0.75_f32;
        let radius = 0.25_f32;
        let density = 1000.0_f32;
        let body =
            ResidentBody::solid_capsule(Vec3::ZERO, Quat::IDENTITY, half_height, radius, density);

        let cylinder_height = 2.0 * half_height;
        let cylinder_mass = density * std::f32::consts::PI * radius * radius * cylinder_height;
        let sphere_mass = density * (4.0 / 3.0) * std::f32::consts::PI * radius * radius * radius;
        let mass = cylinder_mass + sphere_mass;
        let axial = 0.5 * cylinder_mass * radius * radius + 0.4 * sphere_mass * radius * radius;
        let perpendicular = cylinder_mass
            * (cylinder_height * cylinder_height / 12.0 + radius * radius / 4.0)
            + 0.4 * sphere_mass * radius * radius
            + sphere_mass * half_height * half_height;

        assert!((body.inverse_mass - 1.0 / mass).abs() < 1e-6);
        // The segment lies along local `Y`, so `Y` carries the axial moment and
        // the two radial lanes carry the perpendicular one.
        assert!((body.inverse_inertia.y - 1.0 / axial).abs() < 1e-4);
        assert!((body.inverse_inertia.x - 1.0 / perpendicular).abs() < 1e-4);
        assert!((body.inverse_inertia.z - 1.0 / perpendicular).abs() < 1e-4);
    }

    #[test]
    fn a_capsule_diagonal_follows_the_segment_direction() {
        // The resident body stores a diagonal tensor, so an off-axis segment
        // gets the exact diagonal of the axisymmetric tensor with the
        // product-of-inertia terms dropped -- the same approximation the core
        // documents in `pkg/prism_physics_core/src/collider/inertia.rs`.
        let half_height = 0.75_f32;
        let radius = 0.25_f32;
        let density = 1000.0_f32;
        let (_, along_y) = capsule_mass_properties(Vec3::Y, half_height, radius, density);
        let (_, along_x) = capsule_mass_properties(Vec3::X, half_height, radius, density);
        // A quarter turn about `Z` moves the axial lane from `Y` to `X`.
        assert!((along_x.x - along_y.y).abs() < 1e-4);
        assert!((along_x.y - along_y.x).abs() < 1e-4);
        assert!((along_x.z - along_y.z).abs() < 1e-4);

        // A 45-degree segment sits halfway between the two extreme moments.
        let diagonal = Vec3::new(1.0, 1.0, 0.0).normalize();
        let (_, tilted) = capsule_mass_properties(diagonal, half_height, radius, density);
        let half = 0.5 * (along_y.y + along_y.x);
        assert!((tilted.x - half).abs() < 1e-4);
        assert!((tilted.y - half).abs() < 1e-4);
        assert!((tilted.z - along_y.z).abs() < 1e-4);
    }

    #[test]
    fn a_capsule_segment_off_the_body_origin_is_rejected() {
        let body = ResidentBody::capsule(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 1.5, 0.0),
            0.25,
            1.0,
            Vec3::splat(1.0),
        );
        assert!(matches!(
            body.validated(),
            Err(ResidentRigidError::InvalidInput {
                what: "capsule segment",
                ..
            })
        ));
    }

    #[test]
    fn a_capsule_without_a_positive_radius_is_rejected() {
        let body = ResidentBody::capsule(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::NEG_Y,
            Vec3::Y,
            0.0,
            1.0,
            Vec3::splat(1.0),
        );
        assert!(matches!(
            body.validated(),
            Err(ResidentRigidError::InvalidInput {
                what: "capsule radius",
                ..
            })
        ));
    }

    #[test]
    fn movable_halfspace_is_rejected() {
        let mut body = ResidentBody::halfspace(Vec3::Y, 0.0);
        body.inverse_mass = 1.0;
        assert!(matches!(
            body.validated(),
            Err(ResidentRigidError::InvalidInput { .. })
        ));
    }

    #[test]
    fn zero_time_step_is_rejected() {
        let config = ResidentWorldConfig {
            time_step: 0.0,
            ..ResidentWorldConfig::default()
        };
        assert!(matches!(
            config.validated(),
            Err(ResidentRigidError::InvalidInput { .. })
        ));
    }

    #[test]
    fn contact_hertz_above_the_substep_limit_is_rejected() {
        let config = ResidentWorldConfig {
            time_step: 1.0 / 60.0,
            substeps: 1,
            contact_hertz: 40.0,
            ..ResidentWorldConfig::default()
        };
        assert!(matches!(
            config.validated(),
            Err(ResidentRigidError::InvalidInput { .. })
        ));
    }
}
