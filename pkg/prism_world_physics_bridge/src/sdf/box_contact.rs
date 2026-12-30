//! Oriented-box narrow phase against a resident world SDF snapshot.
//!
//! The sphere path emits one point per sphere. A box resting on terrain needs
//! the *support face*: the corners of the face that points at the ground,
//! because a single point cannot resist a tipping torque. This module generates
//! up to four points per box from that face and leaves them in one manifold.
//!
//! # Algorithm
//!
//! 1. Quantize the live body orientation into a [`SdfFixedBasis`] and build a
//!    [`SdfOrientedBox`]; a zero extent or a non-unit orientation is rejected
//!    before any query.
//! 2. Query the SDF at the box centre to obtain a reference outward normal.
//! 3. Pick the box face whose fixed-point axis is most aligned with that
//!    normal ([`SdfOrientedBox::support_face`]).
//! 4. Query the SDF at the face's four corners, in the fixed corner order of
//!    [`SdfOrientedBox::support_face_corners_mm`]. A corner that penetrates
//!    becomes one contact point, projected onto the surface along its own
//!    gradient exactly like the sphere path: `point_a - point_b =
//!    penetration * normal`.
//! 5. The manifold normal is the gradient of the deepest corner, so a flat
//!    face on a plane produces four points that share one normal. Each point
//!    keeps its own penetration.
//!
//! Every query is a deterministic function of the pose, and the corner order is
//! fixed rather than derived from the depths, so replaying one pose emits the
//! same manifolds in the same order with the same values. Sampling the whole
//! face rather than only the deepest corner is what gives the solver a real
//! anti-tipping moment.
//!
//! # Failure
//!
//! [`SdfBoxBatchError`] is independent of the contact cache error. It wraps
//! [`SdfShapeError`] with `From`, so shape authoring never forces a new variant
//! into [`super::SdfContactCacheError`]. A batch validates every descriptor and
//! reserves its scratch before generation, and generation fills a private
//! scratch list before touching the caller's output, so a rejected call leaves
//! both the batch and the output unchanged.

use core::mem::size_of;

use glam::Vec3;
use prism_physics_core::{
    BodyHandle, ContactManifold, ContactPoint, PhysicsWorld, MAX_MANIFOLD_POINTS,
};
use prism_world_residency::SdfQueryResult;

use super::contact_cache::position_to_world_mm;
use super::oriented_shape::{SdfFixedBasis, SdfOrientedBox, SdfShapeError};
use super::SdfPhysicsSnapshot;

/// SDF queries one box performs per generation: one at the centre plus four
/// face corners.
pub const SDF_BOX_QUERIES_PER_BOX: usize = 5;

/// One live body described by an axis-aligned local box.
///
/// The orientation is *not* stored: it is read from the live body each
/// generation, so the descriptor stays immutable while the body rotates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBoxBody {
    /// Rigid-body whose origin is the box centre.
    pub body: BodyHandle,
    /// The three half extents in the body frame, in millimetres.
    pub half_extents_mm: [u32; 3],
}

/// Hard limits for one immutable box batch and its reusable scratch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SdfBoxBatchLimits {
    /// Maximum number of canonical box descriptors.
    pub max_boxes: usize,
    /// Maximum contact points one box may emit, in `1..=4`.
    ///
    /// `1` is the single-point control group; `4` keeps the whole support face.
    pub max_points_per_box: usize,
    /// Maximum SDF queries one generation call may perform.
    pub max_work: usize,
    /// Maximum logical bytes reserved for reusable manifold scratch.
    pub max_scratch_bytes: usize,
}

impl SdfBoxBatchLimits {
    /// Creates explicit limits; they are validated when the batch is built.
    #[must_use]
    pub const fn new(
        max_boxes: usize,
        max_points_per_box: usize,
        max_work: usize,
        max_scratch_bytes: usize,
    ) -> Self {
        Self {
            max_boxes,
            max_points_per_box,
            max_work,
            max_scratch_bytes,
        }
    }
}

/// Construction or generation failure for [`SdfBoxContactBatch`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdfBoxBatchError {
    /// A descriptor names the sentinel handle.
    InvalidBoxHandle,
    /// The same body handle appears twice.
    DuplicateBoxHandle(BodyHandle),
    /// A descriptor names the SDF world body.
    BoxIsWorldBody(BodyHandle),
    /// The SDF body is not live.
    InvalidWorldBody,
    /// The SDF body is movable.
    WorldBodyMovable,
    /// A box shape or orientation is invalid.
    Shape(SdfShapeError),
    /// The descriptor count exceeds its configured maximum.
    BoxLimitExceeded {
        /// Configured boxes.
        required: usize,
        /// Maximum accepted boxes.
        limit: usize,
    },
    /// `max_points_per_box` is not in `1..=4`.
    InvalidPointLimit {
        /// Offending value.
        value: usize,
    },
    /// The worst-case query count exceeds the work budget.
    WorkLimitExceeded {
        /// Queries implied by the descriptor set.
        required: usize,
        /// Maximum accepted queries.
        limit: usize,
    },
    /// Reusable scratch exceeds its byte budget.
    ScratchBudgetExceeded {
        /// Logical bytes required.
        required: usize,
        /// Maximum logical bytes.
        limit: usize,
    },
    /// Checked arithmetic overflowed.
    ArithmeticOverflow,
    /// A bounded allocation failed.
    AllocationFailed,
    /// A box body is missing from the world.
    InvalidBoxBody(BodyHandle),
    /// A box position or orientation is not finite.
    NonFiniteBoxState(BodyHandle),
    /// A position could not be mapped to global millimetres.
    PositionOutOfRange(BodyHandle),
    /// The SDF field had no usable gradient.
    InvalidFieldGradient(BodyHandle),
    /// A manifold point was not finite.
    NonFiniteContact(BodyHandle),
    /// An SDF query failed.
    Query(super::SdfBridgeError),
}

impl core::fmt::Display for SdfBoxBatchError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "SDF box batch error: {self:?}")
    }
}

impl std::error::Error for SdfBoxBatchError {}

impl From<SdfShapeError> for SdfBoxBatchError {
    fn from(error: SdfShapeError) -> Self {
        Self::Shape(error)
    }
}

/// Counts from one successfully published box batch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SdfBoxBatchReport {
    /// Boxes supplied by the batch.
    pub boxes: usize,
    /// SDF queries performed.
    pub queries: usize,
    /// Queries that returned an uncovered lattice bracket.
    pub unknown: usize,
    /// Queries outside the grid.
    pub misses: usize,
    /// Contact points emitted.
    pub contacts: usize,
    /// Boxes that emitted at least one contact.
    pub boxes_with_contacts: usize,
    /// Deepest penetration emitted, in metres.
    pub max_penetration_m: f32,
}

/// Immutable box descriptor set plus reusable narrow-phase scratch.
#[derive(Debug)]
pub struct SdfBoxContactBatch {
    boxes: Vec<SdfBoxBody>,
    world_body: BodyHandle,
    physics_origin_mm: [i64; 3],
    mip: u8,
    limits: SdfBoxBatchLimits,
    required_scratch_bytes: usize,
    scratch: Vec<ContactManifold>,
}

impl SdfBoxContactBatch {
    /// Builds a canonical descriptor set and reserves its bounded scratch.
    ///
    /// Every shape is validated here, before any scratch is reserved, so a bad
    /// half extent or an invalid point limit never reaches a tick.
    pub fn new(
        mut boxes: Vec<SdfBoxBody>,
        world_body: BodyHandle,
        physics_origin_mm: [i64; 3],
        mip: u8,
        limits: SdfBoxBatchLimits,
    ) -> Result<Self, SdfBoxBatchError> {
        if !(1..=MAX_MANIFOLD_POINTS).contains(&limits.max_points_per_box) {
            return Err(SdfBoxBatchError::InvalidPointLimit {
                value: limits.max_points_per_box,
            });
        }
        if boxes.len() > limits.max_boxes {
            return Err(SdfBoxBatchError::BoxLimitExceeded {
                required: boxes.len(),
                limit: limits.max_boxes,
            });
        }
        let work = boxes
            .len()
            .checked_mul(SDF_BOX_QUERIES_PER_BOX)
            .ok_or(SdfBoxBatchError::ArithmeticOverflow)?;
        if work > limits.max_work {
            return Err(SdfBoxBatchError::WorkLimitExceeded {
                required: work,
                limit: limits.max_work,
            });
        }
        let required_scratch_bytes = boxes
            .len()
            .checked_mul(size_of::<ContactManifold>())
            .ok_or(SdfBoxBatchError::ArithmeticOverflow)?;
        if required_scratch_bytes > limits.max_scratch_bytes {
            return Err(SdfBoxBatchError::ScratchBudgetExceeded {
                required: required_scratch_bytes,
                limit: limits.max_scratch_bytes,
            });
        }
        if world_body == BodyHandle::INVALID {
            return Err(SdfBoxBatchError::InvalidWorldBody);
        }
        for box_body in &boxes {
            if box_body.body == BodyHandle::INVALID {
                return Err(SdfBoxBatchError::InvalidBoxHandle);
            }
            if box_body.body == world_body {
                return Err(SdfBoxBatchError::BoxIsWorldBody(box_body.body));
            }
            SdfOrientedBox::new(box_body.half_extents_mm, SdfFixedBasis::IDENTITY)?;
        }
        boxes.sort_unstable_by_key(|box_body| (box_body.body.index(), box_body.body.generation()));
        for pair in boxes.windows(2) {
            if pair[0].body == pair[1].body {
                return Err(SdfBoxBatchError::DuplicateBoxHandle(pair[0].body));
            }
        }
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(boxes.len())
            .map_err(|_| SdfBoxBatchError::AllocationFailed)?;
        Ok(Self {
            boxes,
            world_body,
            physics_origin_mm,
            mip,
            limits,
            required_scratch_bytes,
            scratch,
        })
    }

    /// Returns the sorted immutable box descriptors.
    #[must_use]
    pub fn boxes(&self) -> &[SdfBoxBody] {
        &self.boxes
    }

    /// Returns the static SDF body.
    #[must_use]
    pub const fn world_body(&self) -> BodyHandle {
        self.world_body
    }

    /// Returns the millimetre offset from world space to SDF physics space.
    #[must_use]
    pub const fn physics_origin_mm(&self) -> [i64; 3] {
        self.physics_origin_mm
    }

    /// Returns the SDF mip level used for queries.
    #[must_use]
    pub const fn mip(&self) -> u8 {
        self.mip
    }

    /// Returns the configured logical scratch requirement in bytes.
    #[must_use]
    pub const fn required_scratch_bytes(&self) -> usize {
        self.required_scratch_bytes
    }

    /// Returns the worst-case contact point count of this descriptor set.
    #[must_use]
    pub fn worst_case_contacts(&self) -> usize {
        self.boxes
            .len()
            .saturating_mul(self.limits.max_points_per_box)
    }

    /// Queries every box and appends its support-face manifold to `output`.
    ///
    /// Queries fill the private scratch first; `output` is only reserved and
    /// extended after every box succeeded, so an error leaves it untouched.
    pub fn generate(
        &mut self,
        snapshot: &SdfPhysicsSnapshot,
        world: &PhysicsWorld,
        output: &mut Vec<ContactManifold>,
    ) -> Result<SdfBoxBatchReport, SdfBoxBatchError> {
        let count = self.boxes.len();
        if count > self.limits.max_boxes {
            return Err(SdfBoxBatchError::BoxLimitExceeded {
                required: count,
                limit: self.limits.max_boxes,
            });
        }
        let work = count
            .checked_mul(SDF_BOX_QUERIES_PER_BOX)
            .ok_or(SdfBoxBatchError::ArithmeticOverflow)?;
        if work > self.limits.max_work {
            return Err(SdfBoxBatchError::WorkLimitExceeded {
                required: work,
                limit: self.limits.max_work,
            });
        }
        let Some(properties) = world.bodies.mass_properties(self.world_body) else {
            return Err(SdfBoxBatchError::InvalidWorldBody);
        };
        if properties.inv_mass != 0.0 || properties.inv_inertia != Vec3::ZERO {
            return Err(SdfBoxBatchError::WorldBodyMovable);
        }

        self.scratch.clear();
        let mut report = SdfBoxBatchReport {
            boxes: count,
            ..SdfBoxBatchReport::default()
        };
        for box_body in &self.boxes {
            let Some(position) = world.bodies.position(box_body.body) else {
                return Err(SdfBoxBatchError::InvalidBoxBody(box_body.body));
            };
            let Some(orientation) = world.bodies.orientation(box_body.body) else {
                return Err(SdfBoxBatchError::InvalidBoxBody(box_body.body));
            };
            if !position.is_finite() || !orientation.is_finite() {
                return Err(SdfBoxBatchError::NonFiniteBoxState(box_body.body));
            }
            let center_mm = position_to_world_mm(position, self.physics_origin_mm)
                .ok_or(SdfBoxBatchError::PositionOutOfRange(box_body.body))?;
            let basis = SdfFixedBasis::from_quat(orientation)?;
            let shape = SdfOrientedBox::new(box_body.half_extents_mm, basis)?;

            let Some((_, reference)) =
                self.query(snapshot, center_mm, box_body.body, &mut report)?
            else {
                continue;
            };
            // The field normal points away from the terrain, so the face in
            // contact is the one facing the opposite way. Asking for the face
            // most aligned with `-normal` also keeps the selection correct when
            // the box is tilted far enough for a side face to touch.
            let (face_axis, sign) =
                shape.support_face([-reference[0], -reference[1], -reference[2]]);
            let corners = shape.support_face_corners_mm(face_axis, sign);

            let mut candidates = [None; MAX_MANIFOLD_POINTS];
            let mut candidate_count = 0_usize;
            let mut deepest = 0_usize;
            let mut deepest_penetration = f64::NEG_INFINITY;
            for (corner_index, offset) in corners.iter().enumerate() {
                let world_mm = offset_to_world_mm(center_mm, *offset)
                    .ok_or(SdfBoxBatchError::PositionOutOfRange(box_body.body))?;
                let Some((distance_mm, normal)) =
                    self.query(snapshot, world_mm, box_body.body, &mut report)?
                else {
                    continue;
                };
                if distance_mm > 0.0 {
                    continue;
                }
                let penetration = -distance_mm / 1_000.0;
                let corner_id = u32::try_from(corner_index)
                    .map_err(|_| SdfBoxBatchError::ArithmeticOverflow)?;
                let Some(slot) = candidates.get_mut(candidate_count) else {
                    return Err(SdfBoxBatchError::ArithmeticOverflow);
                };
                *slot = Some(Candidate {
                    corner: corner_id,
                    penetration,
                    offset_mm: *offset,
                    normal,
                });
                if penetration > deepest_penetration {
                    deepest_penetration = penetration;
                    deepest = candidate_count;
                }
                candidate_count += 1;
            }
            if candidate_count == 0 {
                continue;
            }
            let manifold_normal = candidates[deepest]
                .map(|candidate| candidate.normal)
                .ok_or(SdfBoxBatchError::InvalidFieldGradient(box_body.body))?;

            let mut manifold =
                ContactManifold::new(self.world_body, box_body.body, vec3(manifold_normal));
            if self.limits.max_points_per_box == 1 {
                let candidate = candidates[deepest]
                    .ok_or(SdfBoxBatchError::InvalidFieldGradient(box_body.body))?;
                push_candidate(
                    &mut manifold,
                    candidate,
                    manifold_normal,
                    center_mm,
                    box_body.body,
                )?;
                report.max_penetration_m =
                    report.max_penetration_m.max(candidate.penetration as f32);
            } else {
                // Emit in fixed corner order so the feature index is stable
                // while the penetrating subset stays the same.
                let mut order = [0_usize; MAX_MANIFOLD_POINTS];
                let mut order_len = 0_usize;
                for index in 0..candidate_count {
                    order[order_len] = index;
                    order_len += 1;
                }
                order[..order_len].sort_unstable_by_key(|index| {
                    candidates[*index].map_or(u32::MAX, |candidate| candidate.corner)
                });
                for index in &order[..order_len] {
                    let candidate = candidates[*index]
                        .ok_or(SdfBoxBatchError::InvalidFieldGradient(box_body.body))?;
                    push_candidate(
                        &mut manifold,
                        candidate,
                        manifold_normal,
                        center_mm,
                        box_body.body,
                    )?;
                    report.max_penetration_m =
                        report.max_penetration_m.max(candidate.penetration as f32);
                }
            }
            report.contacts = report.contacts.saturating_add(manifold.len());
            report.boxes_with_contacts = report.boxes_with_contacts.saturating_add(1);
            self.scratch.push(manifold);
        }

        output
            .try_reserve(self.scratch.len())
            .map_err(|_| SdfBoxBatchError::AllocationFailed)?;
        output.extend_from_slice(&self.scratch);
        Ok(report)
    }

    /// Queries one world position and returns its distance plus unit gradient.
    fn query(
        &self,
        snapshot: &SdfPhysicsSnapshot,
        world_mm: [i64; 3],
        body: BodyHandle,
        report: &mut SdfBoxBatchReport,
    ) -> Result<Option<(f64, [f64; 3])>, SdfBoxBatchError> {
        report.queries = report.queries.saturating_add(1);
        let query = snapshot
            .query_world_distance_gradient_mm(world_mm, self.mip)
            .map_err(SdfBoxBatchError::Query)?;
        match query {
            SdfQueryResult::Value(gradient) => match gradient.unit_normal() {
                Some(normal) => Ok(Some((gradient.distance_mm, normal))),
                None => Err(SdfBoxBatchError::InvalidFieldGradient(body)),
            },
            SdfQueryResult::Miss => {
                report.misses = report.misses.saturating_add(1);
                Ok(None)
            }
            SdfQueryResult::Unknown => {
                report.unknown = report.unknown.saturating_add(1);
                Ok(None)
            }
        }
    }
}

/// One penetrating corner of the support face.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    corner: u32,
    penetration: f64,
    offset_mm: [f64; 3],
    normal: [f64; 3],
}

fn push_candidate(
    manifold: &mut ContactManifold,
    candidate: Candidate,
    manifold_normal: [f64; 3],
    center_mm: [i64; 3],
    body: BodyHandle,
) -> Result<(), SdfBoxBatchError> {
    let point_b = offset_to_local_m(center_mm, candidate.offset_mm)
        .ok_or(SdfBoxBatchError::PositionOutOfRange(body))?;
    let point_a = [
        point_b[0] + manifold_normal[0] * candidate.penetration,
        point_b[1] + manifold_normal[1] * candidate.penetration,
        point_b[2] + manifold_normal[2] * candidate.penetration,
    ];
    let point_a = vec3(point_a);
    let point_b = vec3(point_b);
    if !point_a.is_finite() || !point_b.is_finite() || !candidate.penetration.is_finite() {
        return Err(SdfBoxBatchError::NonFiniteContact(body));
    }
    if !manifold.push(ContactPoint::new(
        point_a,
        point_b,
        candidate.penetration as f32,
    )) {
        return Err(SdfBoxBatchError::NonFiniteContact(body));
    }
    Ok(())
}

fn vec3(value: [f64; 3]) -> Vec3 {
    Vec3::new(value[0] as f32, value[1] as f32, value[2] as f32)
}

fn offset_to_world_mm(center_mm: [i64; 3], offset_mm: [f64; 3]) -> Option<[i64; 3]> {
    let mut world = [0_i64; 3];
    for axis in 0..3 {
        let value = (center_mm[axis] as f64) + offset_mm[axis];
        if !value.is_finite() || value < i64::MIN as f64 || value > i64::MAX as f64 {
            return None;
        }
        world[axis] = value.round() as i64;
    }
    Some(world)
}

fn offset_to_local_m(center_mm: [i64; 3], offset_mm: [f64; 3]) -> Option<[f64; 3]> {
    let mut local = [0.0_f64; 3];
    for axis in 0..3 {
        let value = ((center_mm[axis] as f64) + offset_mm[axis]) / 1_000.0;
        if !value.is_finite() {
            return None;
        }
        local[axis] = value;
    }
    Some(local)
}
