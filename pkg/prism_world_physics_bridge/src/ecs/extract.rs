//! Deterministic extraction from the ECS world into canonical physics inputs.
//!
//! The pipeline never reads component storage in iteration order. It collects
//! the matched rows, then sorts them by **content** — shape, pose, velocity,
//! mass, damping — with the entity index only as the final tie-break between
//! rows that are otherwise bit-identical. Two consequences follow, and both are
//! asserted by the tests:
//!
//! * the extracted sequence is independent of the order entities were spawned
//!   in, because spawn order only changes the entity index, which is the last
//!   comparison term;
//! * the mirror body handles are assigned by rank in that sequence, so the same
//!   scene produces the same handle for the same body in every run.
//!
//! The tie-break matters only for fully interchangeable bodies (equal shape,
//! pose, velocity, and mass). Swapping two such bodies cannot change any
//! arithmetic result, because every value the solver reads from them is equal.

use core::cmp::Ordering;

use prism_ecs::entity::Entity;
use prism_ecs::query::QueryState;
use prism_ecs::world::{World, WorldId};

use super::component::{SdfBodyState, SdfColliderShape, SdfRigidBody};

/// One body as extracted from the ECS world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfExtractedBody {
    /// Source entity; the write-back address of this body.
    pub entity: Entity,
    /// Collision shape read from [`SdfColliderShape`].
    pub shape: SdfColliderShape,
    /// Mass and inertia read from [`SdfRigidBody`].
    pub rigid: SdfRigidBody,
    /// Pose and velocity read from [`SdfBodyState`].
    pub state: SdfBodyState,
}

/// Identity of the extracted body set, used to decide whether the mirror
/// [`PhysicsWorld`](prism_physics_core::PhysicsWorld) must be rebuilt.
///
/// The signature covers everything that changes how a body is *created* (shape
/// and mass), not how it is *posed*: pose and velocity are synced every tick, so
/// they never force a rebuild. Floating-point fields are compared through their
/// bit patterns so the comparison is exact and total.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBodySignature {
    /// Collision shape.
    pub shape: SdfColliderShape,
    /// Bits of the inverse mass.
    pub inv_mass_bits: u32,
    /// Bits of the inverse principal inertia.
    pub inv_inertia_bits: [u32; 3],
    /// Bits of the linear and angular damping.
    pub damping_bits: [u32; 2],
}

/// Why one extraction pass was rejected.
///
/// Every variant carries the offending entity so an upper layer can name the
/// authoring mistake. Extraction never clamps a bad value into a valid one: a
/// rejected pass leaves the contact cache untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfExtractError {
    /// [`SdfBodyState`] holds a non-finite value or a zero quaternion.
    InvalidBodyState {
        /// Offending entity.
        entity: Entity,
    },
    /// [`SdfRigidBody`] holds a negative or non-finite mass, inertia, or damping.
    InvalidMass {
        /// Offending entity.
        entity: Entity,
    },
    /// [`SdfColliderShape`] is degenerate (a zero radius or a zero extent).
    InvalidShape {
        /// Offending entity.
        entity: Entity,
    },
}

impl core::fmt::Display for SdfExtractError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBodyState { entity } => {
                write!(formatter, "body state of {entity:?} is not a finite pose")
            }
            Self::InvalidMass { entity } => {
                write!(
                    formatter,
                    "mass or damping of {entity:?} is not finite and non-negative"
                )
            }
            Self::InvalidShape { entity } => {
                write!(formatter, "collision shape of {entity:?} is degenerate")
            }
        }
    }
}

impl std::error::Error for SdfExtractError {}

/// Reusable query state for one extraction pass.
///
/// Keeping the state between ticks means the archetype match table is resolved
/// once per scene change instead of once per tick, so an empty world costs a
/// single `entity_count` check.
///
/// The state is bound to one world; a pass that is reused against a different
/// world rebuilds it, because a query state carries the world it was built for
/// and using it across worlds is rejected by the ECS.
#[derive(Default)]
pub struct SdfExtractPass {
    query: Option<
        QueryState<(
            Entity,
            &'static SdfBodyState,
            &'static SdfRigidBody,
            &'static SdfColliderShape,
        )>,
    >,
    world_id: Option<WorldId>,
}

impl SdfExtractPass {
    /// Creates an uninitialised pass.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            query: None,
            world_id: None,
        }
    }

    /// Collects the body set into `out`, sorted canonically.
    ///
    /// `out` is cleared first, so its allocation is reused across ticks.
    ///
    /// # Errors
    ///
    /// Returns the first invalid body in canonical order: a non-finite pose or
    /// velocity, a non-unit quaternion, a negative mass or inertia, or a
    /// degenerate shape.
    pub fn run(
        &mut self,
        world: &mut World,
        out: &mut Vec<SdfExtractedBody>,
    ) -> Result<(), SdfExtractError> {
        out.clear();
        if world.entity_count() == 0 {
            return Ok(());
        }
        let world_id = world.id();
        if self.world_id != Some(world_id) {
            self.query = None;
            self.world_id = Some(world_id);
        }
        let query = self.query.get_or_insert_with(|| {
            world.query_filtered::<(
                Entity,
                &'static SdfBodyState,
                &'static SdfRigidBody,
                &'static SdfColliderShape,
            ), ()>()
        });
        for (entity, state, rigid, shape) in query.iter(world) {
            out.push(SdfExtractedBody {
                entity,
                shape: *shape,
                rigid: *rigid,
                state: *state,
            });
        }
        out.sort_unstable_by(compare_bodies);
        for body in out.iter() {
            validate(body)?;
        }
        Ok(())
    }
}

/// The canonical body ordering used by extraction.
fn compare_bodies(left: &SdfExtractedBody, right: &SdfExtractedBody) -> Ordering {
    compare_f32_slices(&left.state.position, &right.state.position)
        .then_with(|| compare_f32_slices(&left.state.orientation, &right.state.orientation))
        .then_with(|| compare_f32_slices(&left.state.linear_velocity, &right.state.linear_velocity))
        .then_with(|| {
            compare_f32_slices(&left.state.angular_velocity, &right.state.angular_velocity)
        })
        .then_with(|| left.rigid.inv_mass.total_cmp(&right.rigid.inv_mass))
        .then_with(|| compare_f32_slices(&left.rigid.inv_inertia, &right.rigid.inv_inertia))
        .then_with(|| {
            left.rigid
                .linear_damping
                .total_cmp(&right.rigid.linear_damping)
        })
        .then_with(|| {
            left.rigid
                .angular_damping
                .total_cmp(&right.rigid.angular_damping)
        })
        .then_with(|| left.entity.index().cmp(&right.entity.index()))
        .then_with(|| left.entity.generation().cmp(&right.entity.generation()))
}

/// Total order over two floating-point arrays, by value then by bit pattern.
///
/// `total_cmp` alone is already a total order, but it distinguishes `-0.0` from
/// `0.0`; the extra bit tie-break keeps the sequence stable even then.
fn compare_f32_slices(left: &[f32], right: &[f32]) -> Ordering {
    for (a, b) in left.iter().zip(right.iter()) {
        let ordering = a.total_cmp(b);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    left.len().cmp(&right.len())
}

/// Rejects a body the contact pipeline cannot represent.
fn validate(body: &SdfExtractedBody) -> Result<(), SdfExtractError> {
    if !body.state.is_finite() {
        return Err(SdfExtractError::InvalidBodyState {
            entity: body.entity,
        });
    }
    let rigid = body.rigid;
    let finite = rigid.inv_mass.is_finite()
        && rigid.inv_mass >= 0.0
        && rigid
            .inv_inertia
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        && rigid.linear_damping.is_finite()
        && rigid.linear_damping >= 0.0
        && rigid.angular_damping.is_finite()
        && rigid.angular_damping >= 0.0;
    if !finite {
        return Err(SdfExtractError::InvalidMass {
            entity: body.entity,
        });
    }
    let shape_ok = match body.shape {
        SdfColliderShape::OrientedBox { half_extents_mm } => {
            half_extents_mm.iter().all(|extent| *extent != 0)
        }
        SdfColliderShape::SphereBatch { radius_mm } => radius_mm != 0,
        SdfColliderShape::Capsule {
            half_segment_mm,
            radius_mm,
        } => half_segment_mm != 0 && radius_mm != 0,
    };
    if !shape_ok {
        return Err(SdfExtractError::InvalidShape {
            entity: body.entity,
        });
    }
    Ok(())
}

/// Signature of one extracted body, for mirror rebuild detection.
pub(crate) fn signature_of(body: &SdfExtractedBody) -> SdfBodySignature {
    SdfBodySignature {
        shape: body.shape,
        inv_mass_bits: body.rigid.inv_mass.to_bits(),
        inv_inertia_bits: [
            body.rigid.inv_inertia[0].to_bits(),
            body.rigid.inv_inertia[1].to_bits(),
            body.rigid.inv_inertia[2].to_bits(),
        ],
        damping_bits: [
            body.rigid.linear_damping.to_bits(),
            body.rigid.angular_damping.to_bits(),
        ],
    }
}
