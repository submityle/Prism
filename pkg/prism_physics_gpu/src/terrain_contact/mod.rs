//! Terrain-triangle contact: a `GPU` channel for the box-versus-terrain narrow
//! phase, integer-exact end to end.
//!
//! The terrain narrow phase in
//! `prism_world_physics_bridge::sdf::terrain_contact` is already fixed-point: a
//! box is a centre, three half extents and an orthonormal `Q16.16` basis, all in
//! micrometres; a triangle is three micrometre corners and a `Q16.16` normal;
//! and every geometric decision is an integer comparison. Its two contact
//! families are
//!
//! * **corner-on-face** (角点压面): a box corner below the triangle's plane
//!   whose projection lands inside the triangle, and
//! * **triangle-corner-in-box** (三角顶点入盒): a triangle corner inside the
//!   box, pushed out through the box face its own normal exits.
//!
//! Because no step of either family needs a division other than by a constant or
//! by a validated small integer, the whole computation ports to `WGSL`'s
//! 32-bit-only integer arithmetic on top of a two-limb `i64` emulation, and the
//! result is **byte-for-byte** identical to the `CPU` twin — not close, not
//! within a tolerance. That is the point of this module: the `SDF` terrain path
//! currently drops to the `CPU` for every batch exactly because the analytic
//! shapes the other narrow-phase channels handle cannot express a triangle mesh.
//!
//! # The frame trick that makes 64 bits enough
//!
//! `WGSL` has no `i64`, so the kernel carries 64-bit signed integers as an
//! `(hi: i32, lo: u32)` pair (the module-private `GpuI64`). Carrying `i64` rather than
//! `i128` (which the `CPU` reference uses for its products) is only sound
//! because of two observations, both proved in
//! `docs/prism_physics_gpu_terrain_contact_design_zh.md`:
//!
//! 1. Every step of the `CPU` algorithm consumes **differences** of
//!    coordinates, never absolute positions: `signed_distance_um` subtracts the
//!    first triangle corner, `box_local_um` subtracts the box centre, and
//!    `point_in_triangle_um` works on edge vectors. The published witnesses are
//!    the only absolute values, and they are re-based by an exact integer add.
//!    So the kernel runs in a box-centred frame without changing a single
//!    decision.
//! 2. All inputs are bounded before dispatch — coordinates by
//!    [`TERRAIN_MAX_CENTER_UM`], basis and normal components by `Q16.16`, and
//!    the box-centre-to-corner reach by [`TERRAIN_MAX_REACH_UM`] — so every
//!    intermediate stays below `2^49` and the `i64` limbs never overflow.
//!
//! # Routing and degradation
//!
//! [`TerrainContactRuntime`] mirrors [`crate::runtime::MpmRuntime`]: a
//! [`TerrainBackendPolicy`] selects `CPU`-only, prefer-`GPU`, or require-`GPU`,
//! and a prefer-`GPU` call that cannot dispatch falls back to the twin, *fills
//! the caller's output with the twin's contacts* (never silently dropping a
//! pair), reports the [`TerrainFallbackReason`], and increments a counter. A
//! budget overrun is not a fallback: it is a typed error returned before any
//! buffer exists, because it means the caller's batch is mis-sized rather than
//! that this machine lacks a device.
//!
//! # Scope boundary
//!
//! This module covers the **box**-versus-terrain pair only. The capsule terrain
//! path stays on the `CPU` and is reported as
//! [`TerrainFallbackReason::UnsupportedShape`] when a caller asks for it, because
//! its narrow phase is `f64` and has no integer form to mirror.
//!
//! Provenance: the two contact families are the ones implemented by Prism's own
//! `prism_world_physics_bridge` terrain narrow phase; no Unreal Engine source or
//! derived code.

mod cpu;
mod gpu;
mod layout;

pub use cpu::cpu_terrain_triangle_contacts;
pub use gpu::GpuTerrainContact;

use core::fmt;

use wgpu::Limits;

use crate::context::GpuContext;
use crate::context::GpuFault;

/// One in `Q16.16` fixed point, the only scale a normal or basis component uses.
pub const TERRAIN_ONE_Q16: i32 = 1 << 16;

/// Ordinal offset the terrain manifolds publish, matching the `CPU` bridge.
///
/// A published contact's `triangle` field is `TERRAIN_ORDINAL_BASE + index` so a
/// consumer can tell a terrain ordinal from a collider handle; keeping the same
/// base here lets the two paths' output be compared without translation.
pub const TERRAIN_ORDINAL_BASE: u32 = 1 << 20;

/// Largest distance, in micrometres, a triangle corner may sit from the box
/// centre it is paired with.
///
/// This is the bound that keeps the kernel's `i64` arithmetic safe (see the
/// module docs) and it is also the physical scale of a terrain contact: a box
/// whose nearest triangle is more than a metre away is not touching the ground.
pub const TERRAIN_MAX_REACH_UM: i64 = 1 << 20;

/// Largest absolute box centre, in micrometres, this channel accepts.
///
/// Roughly 1.1 million kilometres from the origin, i.e. far beyond any world
/// Prism simulates, but small enough that re-basing a contact witness back to
/// absolute micrometres stays inside `i64`.
pub const TERRAIN_MAX_CENTER_UM: i64 = 1 << 40;

/// Most candidate points one (box, triangle) pair can produce: eight box
/// corners on the face plus three triangle corners in the box.
pub const TERRAIN_MAX_CANDIDATES: usize = 11;

/// Most contact points one pair may publish, matching the solver's manifold
/// budget ([`crate::narrowphase::MAX_MANIFOLD_POINTS`]).
pub const TERRAIN_MAX_POINTS: usize = 4;

/// Work units one pair costs, matching the `CPU` bridge's per-triangle weight.
pub const TERRAIN_WORK_PER_PAIR: u64 = 1;

/// One fixed-point oriented box, the terrain narrow phase's body shape.
///
/// The field set and integer convention are the `CPU` bridge's `SdfPairBox`,
/// quantised one step further into micrometres: `centre_um` and
/// `half_extents_um` are `i64` micrometres and `basis_q16[axis]` is the world
/// direction of local axis `axis` in `Q16.16`, with magnitude at most
/// [`TERRAIN_ONE_Q16`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainBox {
    /// Box centre in micrometres.
    pub center_um: [i64; 3],
    /// Half extents along the local axes in micrometres, each non-negative.
    pub half_extents_um: [i64; 3],
    /// World direction of each local axis in `Q16.16`, row `axis` being one axis.
    pub basis_q16: [[i32; 3]; 3],
}

impl TerrainBox {
    /// Builds a box from its fixed-point fields without validating it.
    ///
    /// Validation happens once per batch in [`TerrainContactRequest::plan`], so
    /// a caller that builds many boxes pays no per-shape cost here.
    #[must_use]
    pub const fn new(
        center_um: [i64; 3],
        half_extents_um: [i64; 3],
        basis_q16: [[i32; 3]; 3],
    ) -> TerrainBox {
        TerrainBox {
            center_um,
            half_extents_um,
            basis_q16,
        }
    }

    /// Builds an axis-aligned box with the identity basis.
    #[must_use]
    pub const fn axis_aligned(center_um: [i64; 3], half_extents_um: [i64; 3]) -> TerrainBox {
        TerrainBox {
            center_um,
            half_extents_um,
            basis_q16: [
                [TERRAIN_ONE_Q16, 0, 0],
                [0, TERRAIN_ONE_Q16, 0],
                [0, 0, TERRAIN_ONE_Q16],
            ],
        }
    }
}

/// One terrain triangle in the fixed-point convention the `CPU` bridge uses.
///
/// `normal_q16` points toward the side the terrain solid occupies, so a point
/// with a negative signed distance is *below* the surface — the direction a box
/// must be pushed out of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainTriangle {
    /// Triangle corners in micrometres, in winding order.
    pub corners_um: [[i64; 3]; 3],
    /// Unit surface normal in `Q16.16`.
    pub normal_q16: [i32; 3],
}

impl TerrainTriangle {
    /// Builds a triangle from its fixed-point fields without validating it.
    #[must_use]
    pub const fn new(corners_um: [[i64; 3]; 3], normal_q16: [i32; 3]) -> TerrainTriangle {
        TerrainTriangle {
            corners_um,
            normal_q16,
        }
    }

    /// Derives the `Q16.16` normal of the triangle's own winding in micrometres.
    ///
    /// Quantising the cross product once, rather than quantising two edge
    /// vertices and crossing those, matches the `CPU` bridge's geometric-normal
    /// fallback: the bridge normalises the `f64` cross product of the *exact*
    /// corners and quantises the result, so this helper redoes that in `f64` and
    /// is therefore only used by tests and by callers building synthetic
    /// terrain. The zero-area case yields a zero normal, which the batch
    /// validator rejects with [`TerrainContactError::ComponentOutOfRange`].
    #[must_use]
    pub fn geometric_normal_q16(corners_um: [[i64; 3]; 3]) -> [i32; 3] {
        let e1 = sub(corners_um[1], corners_um[0]);
        let e2 = sub(corners_um[2], corners_um[0]);
        let cross = [
            as_f64(e1[1]) * as_f64(e2[2]) - as_f64(e1[2]) * as_f64(e2[1]),
            as_f64(e1[2]) * as_f64(e2[0]) - as_f64(e1[0]) * as_f64(e2[2]),
            as_f64(e1[0]) * as_f64(e2[1]) - as_f64(e1[1]) * as_f64(e2[0]),
        ];
        let length = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if length < 1.0 {
            return [0; 3];
        }
        [
            quantise_q16(cross[0] / length),
            quantise_q16(cross[1] / length),
            quantise_q16(cross[2] / length),
        ]
    }
}

/// One candidate (box, triangle) pair, as rising `(box, triangle)` indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TerrainPair {
    /// Index into [`TerrainContactRequest::boxes`].
    pub box_index: u32,
    /// Index into [`TerrainContactRequest::triangles`].
    pub triangle_index: u32,
}

impl TerrainPair {
    /// Builds a pair from its two indices.
    #[must_use]
    pub const fn new(box_index: u32, triangle_index: u32) -> TerrainPair {
        TerrainPair {
            box_index,
            triangle_index,
        }
    }
}

/// Caps one terrain batch may consume, mirroring the `CPU` bridge's limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainContactConfig {
    /// Maximum number of pairs one batch may carry.
    pub max_pairs: usize,
    /// Maximum contact points kept per pair, in `1..=`[`TERRAIN_MAX_POINTS`].
    pub max_points_per_pair: usize,
    /// Maximum contact slots the dense output may allocate.
    pub max_contacts: usize,
}

impl TerrainContactConfig {
    /// Creates explicit caps.
    #[must_use]
    pub const fn new(max_pairs: usize, max_points_per_pair: usize, max_contacts: usize) -> Self {
        TerrainContactConfig {
            max_pairs,
            max_points_per_pair,
            max_contacts,
        }
    }
}

impl Default for TerrainContactConfig {
    fn default() -> Self {
        TerrainContactConfig::new(1 << 16, TERRAIN_MAX_POINTS, 1 << 16)
    }
}

/// One fixed-point terrain batch: shapes, candidate pairs, and caps.
#[derive(Clone, Copy, Debug)]
pub struct TerrainContactRequest<'a> {
    /// Boxes the pairs index into.
    pub boxes: &'a [TerrainBox],
    /// Triangles the pairs index into.
    pub triangles: &'a [TerrainTriangle],
    /// Candidate pairs, strictly ascending by `(box, triangle)`.
    pub pairs: &'a [TerrainPair],
    /// Caps this batch must stay inside.
    pub config: TerrainContactConfig,
}

impl<'a> TerrainContactRequest<'a> {
    /// Builds a request with the default [`TerrainContactConfig`].
    #[must_use]
    pub const fn new(
        boxes: &'a [TerrainBox],
        triangles: &'a [TerrainTriangle],
        pairs: &'a [TerrainPair],
    ) -> TerrainContactRequest<'a> {
        TerrainContactRequest {
            boxes,
            triangles,
            pairs,
            config: TerrainContactConfig::new(1 << 16, TERRAIN_MAX_POINTS, 1 << 16),
        }
    }

    /// Builds a request with an explicit cap set.
    #[must_use]
    pub const fn with_config(
        boxes: &'a [TerrainBox],
        triangles: &'a [TerrainTriangle],
        pairs: &'a [TerrainPair],
        config: TerrainContactConfig,
    ) -> TerrainContactRequest<'a> {
        TerrainContactRequest {
            boxes,
            triangles,
            pairs,
            config,
        }
    }

    /// Validates this batch and returns its exact buffer and dispatch plan.
    ///
    /// Every rejection here is fail-closed and happens before a single byte is
    /// allocated on either backend, so a caller that gets an `Err` has spent
    /// nothing and changed nothing.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainContactError`] when a cap is exceeded, a pair is
    /// unsorted or duplicated, an index is out of range, a fixed-point field is
    /// out of its declared bound, or a paired triangle reaches further than
    /// [`TERRAIN_MAX_REACH_UM`] from its box centre.
    pub fn plan(&self) -> Result<TerrainContactPlan, TerrainContactError> {
        validate_config(self.config)?;
        if self.pairs.len() > self.config.max_pairs {
            return Err(TerrainContactError::PairCountExceeded {
                requested: self.pairs.len(),
                limit: self.config.max_pairs,
            });
        }
        // The kernel indexes pairs with a `u32` lane, so a batch the plan could
        // otherwise accept but no dispatch could address is rejected here rather
        // than silently truncated during packing.
        if u32::try_from(self.pairs.len()).is_err() {
            return Err(TerrainContactError::PairCountExceeded {
                requested: self.pairs.len(),
                limit: u32::MAX as usize,
            });
        }
        let slots = self
            .pairs
            .len()
            .checked_mul(self.config.max_points_per_pair)
            .ok_or(TerrainContactError::ContactCountExceeded {
                requested: usize::MAX,
                limit: self.config.max_contacts,
            })?;
        if slots > self.config.max_contacts {
            return Err(TerrainContactError::ContactCountExceeded {
                requested: slots,
                limit: self.config.max_contacts,
            });
        }
        if u32::try_from(slots).is_err() {
            return Err(TerrainContactError::ContactCountExceeded {
                requested: slots,
                limit: u32::MAX as usize,
            });
        }
        for (at, box_shape) in self.boxes.iter().enumerate() {
            validate_box(at, box_shape)?;
        }
        for (at, triangle) in self.triangles.iter().enumerate() {
            validate_triangle(at, triangle)?;
        }
        let mut previous: Option<TerrainPair> = None;
        for (at, pair) in self.pairs.iter().enumerate() {
            if let Some(previous) = previous {
                match pair.cmp(&previous) {
                    core::cmp::Ordering::Less => {
                        return Err(TerrainContactError::UnsortedPairs { at });
                    }
                    core::cmp::Ordering::Equal => {
                        return Err(TerrainContactError::DuplicatePair { at });
                    }
                    core::cmp::Ordering::Greater => {}
                }
            }
            previous = Some(*pair);
            let box_shape = self.boxes.get(pair.box_index as usize).ok_or(
                TerrainContactError::IndexOutOfRange {
                    buffer: "boxes",
                    at,
                    index: pair.box_index,
                    len: self.boxes.len(),
                },
            )?;
            let triangle = self.triangles.get(pair.triangle_index as usize).ok_or(
                TerrainContactError::IndexOutOfRange {
                    buffer: "triangles",
                    at,
                    index: pair.triangle_index,
                    len: self.triangles.len(),
                },
            )?;
            validate_reach(at, box_shape, triangle)?;
        }
        TerrainContactPlan::from_request(self)
    }
}

/// The exact resources one validated batch needs, computed before allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainContactPlan {
    boxes: usize,
    triangles: usize,
    pairs: usize,
    points_per_pair: usize,
    groups: u32,
}

impl TerrainContactPlan {
    /// Bytes of one packed box slot.
    pub const BOX_BYTES: u64 = 96;
    /// Bytes of one packed triangle slot.
    pub const TRIANGLE_BYTES: u64 = 88;
    /// Bytes of one packed pair slot.
    pub const PAIR_BYTES: u64 = 8;
    /// Bytes of one packed contact slot.
    pub const SLOT_BYTES: u64 = 64;
    /// Bytes of the uniform parameter block.
    pub const PARAMS_BYTES: u64 = 32;
    /// Lanes per workgroup; must match `@workgroup_size` in the kernel.
    pub const WORKGROUP: usize = 64;

    /// Builds the plan for an already validated request.
    fn from_request(
        request: &TerrainContactRequest<'_>,
    ) -> Result<TerrainContactPlan, TerrainContactError> {
        let groups =
            u32::try_from(request.pairs.len().div_ceil(Self::WORKGROUP)).map_err(|_| {
                TerrainContactError::DispatchLimitExceeded {
                    groups: u32::MAX,
                    limit: u32::MAX,
                }
            })?;
        Ok(TerrainContactPlan {
            boxes: request.boxes.len(),
            triangles: request.triangles.len(),
            pairs: request.pairs.len(),
            points_per_pair: request.config.max_points_per_pair,
            groups,
        })
    }

    /// Number of pairs the batch dispatches.
    #[must_use]
    pub fn pairs(&self) -> usize {
        self.pairs
    }

    /// Number of points each pair's dense output group holds.
    #[must_use]
    pub fn points_per_pair(&self) -> usize {
        self.points_per_pair
    }

    /// Workgroups the dispatch launches.
    #[must_use]
    pub fn groups(&self) -> u32 {
        self.groups
    }

    /// Bytes each named buffer occupies, in binding order.
    ///
    /// The six entries are the uniform parameters, the box table, the triangle
    /// table, the pair table, the dense contact output, and the readback
    /// staging copy. Every one is checked against the device's binding limit
    /// before anything is allocated.
    ///
    /// # Panics
    ///
    /// Never in practice: the buffer sizes are products of a `usize` count and
    /// a `u64` constant stride, and `u64` cannot overflow on any host whose
    /// `usize` is at most 64 bits wide, which every supported target is. The
    /// overflow-free arithmetic is nevertheless expressed with saturation so a
    /// pathological count degrades into a rejected budget rather than a wrap.
    #[must_use]
    pub fn buffers(&self) -> [(&'static str, u64); 6] {
        let boxes = (self.boxes as u64).saturating_mul(Self::BOX_BYTES);
        let triangles = (self.triangles as u64).saturating_mul(Self::TRIANGLE_BYTES);
        let pairs = (self.pairs as u64).saturating_mul(Self::PAIR_BYTES);
        let contacts = (self.pairs as u64)
            .saturating_mul(self.points_per_pair as u64)
            .saturating_mul(Self::SLOT_BYTES);
        [
            ("params", Self::PARAMS_BYTES),
            ("boxes", boxes),
            ("triangles", triangles),
            ("pairs", pairs),
            ("contacts", contacts),
            ("staging", contacts),
        ]
    }

    /// Total bytes across every buffer in [`Self::buffers`].
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.buffers()
            .iter()
            .fold(0, |total: u64, (_, bytes)| total.saturating_add(*bytes))
    }

    /// Rejects the plan unless every buffer fits the device's binding limit.
    ///
    /// The limit is the device's `max_buffer_size` capped by
    /// `max_storage_buffer_binding_size`, i.e. the smaller of what an allocation
    /// and a binding may be. A request of exactly the limit is accepted; one
    /// byte more is rejected, so an off-by-one in a caller's sizing shows up as
    /// a hard error instead of a driver-side allocation failure.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainContactError::BudgetExceeded`] naming the first buffer
    /// whose request exceeds the limit, and
    /// [`TerrainContactError::DispatchLimitExceeded`] when the dispatch needs
    /// more workgroups than the device allows in one dimension.
    pub fn check_limits(&self, limits: &Limits) -> Result<(), TerrainContactError> {
        let limit = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        for (buffer, requested) in self.buffers() {
            if requested > limit {
                return Err(TerrainContactError::BudgetExceeded {
                    buffer,
                    requested,
                    limit,
                });
            }
        }
        if self.groups > limits.max_compute_workgroups_per_dimension {
            return Err(TerrainContactError::DispatchLimitExceeded {
                groups: self.groups,
                limit: limits.max_compute_workgroups_per_dimension,
            });
        }
        Ok(())
    }
}

/// Which contact family a published point came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainContactClass {
    /// A box corner below the triangle's plane, projected into the triangle
    /// (角点压面).
    BoxCornerOnFace,
    /// A triangle corner inside the box, pushed out through a box face
    /// (三角顶点入盒).
    TriangleCornerInBox,
}

impl TerrainContactClass {
    /// The kernel's and twin's shared wire code for this family.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            TerrainContactClass::BoxCornerOnFace => 1,
            TerrainContactClass::TriangleCornerInBox => 2,
        }
    }

    /// Decodes a wire code, or [`None`] for a code this version does not define.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<TerrainContactClass> {
        match code {
            1 => Some(TerrainContactClass::BoxCornerOnFace),
            2 => Some(TerrainContactClass::TriangleCornerInBox),
            _ => None,
        }
    }
}

/// One published terrain contact point, in micrometres.
///
/// The witnesses follow the `CPU` bridge: `point_a_um` is the terrain-side
/// witness (the projected box corner for a corner-on-face point, the triangle
/// vertex for a corner-in-box point) and `point_b_um` is the body-side witness.
/// Together they carry the lever arms the solver needs; `depth_um` is the
/// penetration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainTriangleContact {
    /// Index of the pair that produced this point.
    pub pair: u32,
    /// Terrain triangle index, without the ordinal offset.
    pub triangle: u32,
    /// Contact ordinal published to the solver, `TERRAIN_ORDINAL_BASE + triangle`.
    pub ordinal: u32,
    /// Which family produced the point.
    pub class: TerrainContactClass,
    /// Rank within the pair's manifold, `0` being the deepest.
    pub rank: u32,
    /// Triangle normal in `Q16.16`, copied from the triangle unchanged.
    pub normal_q16: [i32; 3],
    /// Terrain-side witness in micrometres.
    pub point_a_um: [i64; 3],
    /// Body-side witness in micrometres.
    pub point_b_um: [i64; 3],
    /// Penetration depth in micrometres, non-negative.
    pub depth_um: i64,
}

impl TerrainTriangleContact {
    /// Penetration depth in metres, the unit the solver works in.
    #[must_use]
    pub fn depth_m(&self) -> f64 {
        as_f64(self.depth_um) * 1.0e-6
    }

    /// Terrain-side witness in metres.
    #[must_use]
    pub fn point_a_m(&self) -> [f64; 3] {
        um_to_m(self.point_a_um)
    }

    /// Body-side witness in metres.
    #[must_use]
    pub fn point_b_m(&self) -> [f64; 3] {
        um_to_m(self.point_b_um)
    }
}

/// Which backend produced a batch's contacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainRoute {
    /// The `GPU` channel dispatched and its readback is the output.
    Gpu,
    /// The `CPU` twin computed the output, either by policy or by fallback.
    Cpu,
}

/// Selects how a terrain batch acquires its backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainBackendPolicy {
    /// Always run the `CPU` twin; the device is never touched.
    Cpu,
    /// Prefer the `GPU` and report an explicit `CPU` fallback when unavailable.
    PreferGpu,
    /// Require a usable `GPU` and fail the batch instead of falling back.
    RequireGpu,
}

/// Why a preferred-`GPU` batch ran on the `CPU` instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainFallbackReason {
    /// The policy is [`TerrainBackendPolicy::Cpu`], so no dispatch was attempted.
    CpuPolicy,
    /// The caller supplied no [`GpuContext`], i.e. no adapter could be acquired.
    GpuUnavailable,
    /// The adapter is a software rasteriser, which cannot beat the twin.
    SoftwareAdapter,
    /// The context latched a device fault, or the readback raised one.
    DeviceFault {
        /// The fault the context reported.
        fault: GpuFault,
    },
    /// The pair names a shape this channel does not port, e.g. a capsule.
    UnsupportedShape,
}

/// What one `generate` call did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainContactReport {
    /// Backend that produced the contacts.
    pub route: TerrainRoute,
    /// Why the batch had to fall back, or [`None`] when it ran as asked.
    pub fallback: Option<TerrainFallbackReason>,
    /// Pairs the batch carried.
    pub pairs: usize,
    /// Contact points published into the caller's output.
    pub contacts: usize,
    /// Work units spent, `pairs * TERRAIN_WORK_PER_PAIR`.
    pub work: u64,
    /// Cumulative fallbacks this runtime has taken, including this batch.
    pub fallbacks_total: u64,
}

impl TerrainContactReport {
    /// Whether this batch ran on the `CPU` because the `GPU` was unavailable.
    #[must_use]
    pub fn fell_back(&self) -> bool {
        self.fallback.is_some()
    }
}

/// Failures a terrain batch can report.
///
/// Every variant is a fail-closed rejection raised before the first side
/// effect: no buffer was allocated, no workgroup was dispatched, and the
/// caller's output vector was not touched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainContactError {
    /// The batch carries more pairs than its config allows.
    PairCountExceeded {
        /// Pairs the batch carries.
        requested: usize,
        /// Pairs the config allows.
        limit: usize,
    },
    /// The per-pair point cap is outside `1..=`[`TERRAIN_MAX_POINTS`].
    PointsPerPairOutOfRange {
        /// Points per pair requested.
        requested: usize,
        /// Largest allowed points per pair.
        limit: usize,
    },
    /// The dense output would allocate more slots than the config allows.
    ContactCountExceeded {
        /// Slots the batch would allocate.
        requested: usize,
        /// Slots the config allows.
        limit: usize,
    },
    /// The pair table is not strictly ascending by `(box, triangle)`.
    UnsortedPairs {
        /// Index of the first pair that breaks the order.
        at: usize,
    },
    /// The pair table repeats a pair, which would alias two output groups.
    DuplicatePair {
        /// Index of the repeated pair.
        at: usize,
    },
    /// A pair index is past the end of the table it indexes.
    IndexOutOfRange {
        /// Which table was indexed, `"boxes"` or `"triangles"`.
        buffer: &'static str,
        /// Index of the offending pair.
        at: usize,
        /// The out-of-range index.
        index: u32,
        /// Length of the table.
        len: usize,
    },
    /// A coordinate exceeds the bound the kernel's `i64` arithmetic assumes.
    CoordinateOutOfRange {
        /// Which table holds the value, `"boxes"` or `"triangles"`.
        buffer: &'static str,
        /// Index of the offending shape.
        at: usize,
        /// Axis the value belongs to.
        axis: usize,
        /// The offending value.
        value: i64,
        /// Bound the value exceeded.
        limit: i64,
    },
    /// A `Q16.16` component exceeds one, i.e. the vector is not unit-length.
    ComponentOutOfRange {
        /// Which table holds the value, `"boxes"` or `"triangles"`.
        buffer: &'static str,
        /// Index of the offending shape.
        at: usize,
        /// Flat index of the offending component.
        component: usize,
        /// The offending value.
        value: i32,
        /// Bound the value exceeded.
        limit: i32,
    },
    /// A paired triangle corner is further from its box centre than allowed.
    ReachExceeded {
        /// Index of the offending pair.
        at: usize,
        /// Axis along which the corner is furthest out.
        axis: usize,
        /// Distance along that axis.
        distance: i64,
        /// Bound the distance exceeded.
        limit: i64,
    },
    /// A buffer would exceed the device's binding limit.
    BudgetExceeded {
        /// Which buffer, as named by [`TerrainContactPlan::buffers`].
        buffer: &'static str,
        /// Bytes requested.
        requested: u64,
        /// Bytes the device allows.
        limit: u64,
    },
    /// The dispatch needs more workgroups than the device allows.
    DispatchLimitExceeded {
        /// Workgroups requested.
        groups: u32,
        /// Workgroups the device allows.
        limit: u32,
    },
    /// A [`TerrainBackendPolicy::RequireGpu`] batch could not use the device.
    RequireGpuUnavailable {
        /// Why the device was unusable.
        reason: TerrainFallbackReason,
    },
}

impl fmt::Display for TerrainContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TerrainContactError::PairCountExceeded { requested, limit } => write!(
                f,
                "terrain batch carries {requested} pairs but the config allows {limit}"
            ),
            TerrainContactError::PointsPerPairOutOfRange { requested, limit } => write!(
                f,
                "terrain batch asks for {requested} points per pair, outside 1..={limit}"
            ),
            TerrainContactError::ContactCountExceeded { requested, limit } => write!(
                f,
                "terrain batch would allocate {requested} contact slots but the config allows {limit}"
            ),
            TerrainContactError::UnsortedPairs { at } => write!(
                f,
                "terrain pair {at} is not greater than its predecessor; pairs must be strictly ascending"
            ),
            TerrainContactError::DuplicatePair { at } => write!(
                f,
                "terrain pair {at} repeats its predecessor, which would alias one output group"
            ),
            TerrainContactError::IndexOutOfRange {
                buffer,
                at,
                index,
                len,
            } => write!(
                f,
                "terrain pair {at} indexes {buffer} at {index} but that table holds {len}"
            ),
            TerrainContactError::CoordinateOutOfRange {
                buffer,
                at,
                axis,
                value,
                limit,
            } => write!(
                f,
                "terrain {buffer}[{at}] axis {axis} is {value} um, outside the +/-{limit} um bound"
            ),
            TerrainContactError::ComponentOutOfRange {
                buffer,
                at,
                component,
                value,
                limit,
            } => write!(
                f,
                "terrain {buffer}[{at}] component {component} is {value} q16, outside the +/-{limit} bound"
            ),
            TerrainContactError::ReachExceeded {
                at,
                axis,
                distance,
                limit,
            } => write!(
                f,
                "terrain pair {at} pairs a triangle corner {distance} um out on axis {axis}, past the {limit} um reach bound"
            ),
            TerrainContactError::BudgetExceeded {
                buffer,
                requested,
                limit,
            } => write!(
                f,
                "terrain {buffer} buffer needs {requested} bytes but the device allows {limit}"
            ),
            TerrainContactError::DispatchLimitExceeded { groups, limit } => write!(
                f,
                "terrain batch dispatches {groups} workgroups but the device allows {limit}"
            ),
            TerrainContactError::RequireGpuUnavailable { reason } => write!(
                f,
                "terrain batch requires a GPU but none was usable: {reason}"
            ),
        }
    }
}

impl fmt::Display for TerrainFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TerrainFallbackReason::CpuPolicy => write!(f, "the policy selected the CPU"),
            TerrainFallbackReason::GpuUnavailable => write!(f, "no GPU context was available"),
            TerrainFallbackReason::SoftwareAdapter => {
                write!(f, "the adapter is a software rasteriser")
            }
            TerrainFallbackReason::DeviceFault { fault } => {
                write!(f, "the device faulted: {fault}")
            }
            TerrainFallbackReason::UnsupportedShape => {
                write!(f, "the pair names a shape this channel does not port")
            }
        }
    }
}

impl core::error::Error for TerrainContactError {}

/// Backend-selecting terrain contact runtime, mirroring [`crate::runtime`].
///
/// Construction never touches a device, so a runtime exists even on a host with
/// no adapter; the `GPU` pipeline is built on the first batch that actually
/// dispatches, and dropped again after a device fault so a later batch cannot
/// reuse a pipeline whose device is gone.
#[derive(Debug)]
pub struct TerrainContactRuntime {
    policy: TerrainBackendPolicy,
    pipeline: Option<GpuTerrainContact>,
    fallbacks: u64,
}

impl TerrainContactRuntime {
    /// Creates a runtime under `policy` without acquiring a device.
    #[must_use]
    pub const fn new(policy: TerrainBackendPolicy) -> TerrainContactRuntime {
        TerrainContactRuntime {
            policy,
            pipeline: None,
            fallbacks: 0,
        }
    }

    /// The policy this runtime routes under.
    #[must_use]
    pub const fn policy(&self) -> TerrainBackendPolicy {
        self.policy
    }

    /// Cumulative `CPU` fallbacks this runtime has taken.
    #[must_use]
    pub const fn fallbacks(&self) -> u64 {
        self.fallbacks
    }

    /// Whether a `GPU` pipeline is cached from an earlier batch.
    #[must_use]
    pub const fn has_pipeline(&self) -> bool {
        self.pipeline.is_some()
    }

    /// Computes a terrain batch, on the `GPU` when the policy and hardware
    /// allow, and on the twin otherwise.
    ///
    /// `ctx` is the caller's device, or [`None`] when no adapter could be
    /// acquired; the runtime deliberately does not acquire one itself so a
    /// caller that already owns a [`GpuContext`] shares its device and a caller
    /// that does not is never surprised by a device being opened.
    ///
    /// On fallback the twin's contacts are appended to `out` — a fallback never
    /// drops a pair — and [`TerrainContactReport::fallback`] names the reason.
    /// Under [`TerrainBackendPolicy::RequireGpu`] the same condition is instead
    /// [`TerrainContactError::RequireGpuUnavailable`].
    ///
    /// # Errors
    ///
    /// Any [`TerrainContactError`] from [`TerrainContactRequest::plan`] or
    /// [`TerrainContactPlan::check_limits`], and
    /// [`TerrainContactError::RequireGpuUnavailable`] for a require-`GPU` batch
    /// that cannot dispatch.
    pub fn generate(
        &mut self,
        ctx: Option<&GpuContext>,
        request: &TerrainContactRequest<'_>,
        out: &mut Vec<TerrainTriangleContact>,
    ) -> Result<TerrainContactReport, TerrainContactError> {
        let plan = request.plan()?;

        if self.policy != TerrainBackendPolicy::Cpu
            && let Some(ctx) = ctx
        {
            plan.check_limits(&ctx.device().limits())?;
        }

        let blocked = match (self.policy, ctx) {
            (TerrainBackendPolicy::Cpu, _) => Some(TerrainFallbackReason::CpuPolicy),
            (_, None) => Some(TerrainFallbackReason::GpuUnavailable),
            (_, Some(ctx)) => blocked_reason(ctx),
        };

        match blocked {
            None => {
                let Some(ctx) = ctx else {
                    // `blocked` is `None` only for a `(policy, Some(ctx))` match
                    // arm, so this arm is unreachable; it exists so the module
                    // stays panic-free.
                    return Err(TerrainContactError::RequireGpuUnavailable {
                        reason: TerrainFallbackReason::GpuUnavailable,
                    });
                };
                if self.pipeline.is_none() {
                    self.pipeline = Some(GpuTerrainContact::new(ctx));
                }
                let Some(pipeline) = self.pipeline.as_ref() else {
                    return Err(TerrainContactError::RequireGpuUnavailable {
                        reason: TerrainFallbackReason::GpuUnavailable,
                    });
                };
                match pipeline.dispatch(ctx, request, plan, out) {
                    Ok(report) => {
                        return Ok(TerrainContactReport {
                            fallbacks_total: self.fallbacks,
                            ..report
                        });
                    }
                    Err(fault) => {
                        // The pipeline belongs to a device that may be lost;
                        // rebuilding it after a fault would dispatch into the
                        // same broken context, so drop it and fall back.
                        self.pipeline = None;
                        if self.policy == TerrainBackendPolicy::RequireGpu {
                            return Err(TerrainContactError::RequireGpuUnavailable {
                                reason: TerrainFallbackReason::DeviceFault { fault },
                            });
                        }
                        return self.fall_back(
                            request,
                            TerrainFallbackReason::DeviceFault { fault },
                            out,
                        );
                    }
                }
            }
            Some(reason) => {
                if self.policy == TerrainBackendPolicy::RequireGpu {
                    return Err(TerrainContactError::RequireGpuUnavailable { reason });
                }
                self.fall_back(request, reason, out)
            }
        }
    }

    /// Runs the twin and records the fallback.
    fn fall_back(
        &mut self,
        request: &TerrainContactRequest<'_>,
        reason: TerrainFallbackReason,
        out: &mut Vec<TerrainTriangleContact>,
    ) -> Result<TerrainContactReport, TerrainContactError> {
        let contacts = cpu_terrain_triangle_contacts(request)?;
        let pairs = request.pairs.len();
        self.fallbacks = self.fallbacks.saturating_add(1);
        out.extend_from_slice(&contacts);
        Ok(TerrainContactReport {
            route: TerrainRoute::Cpu,
            fallback: Some(reason),
            pairs,
            contacts: contacts.len(),
            work: (pairs as u64).saturating_mul(TERRAIN_WORK_PER_PAIR),
            fallbacks_total: self.fallbacks,
        })
    }
}

impl Default for TerrainContactRuntime {
    fn default() -> Self {
        TerrainContactRuntime::new(TerrainBackendPolicy::PreferGpu)
    }
}

/// Why `ctx` cannot dispatch this batch, or [`None`] when it can.
fn blocked_reason(ctx: &GpuContext) -> Option<TerrainFallbackReason> {
    if let Some(fault) = ctx.fault() {
        return Some(TerrainFallbackReason::DeviceFault { fault });
    }
    match ctx.adapter().get_info().device_type {
        wgpu::DeviceType::Cpu => Some(TerrainFallbackReason::SoftwareAdapter),
        _ => None,
    }
}

/// Rejects a per-pair point cap outside `1..=TERRAIN_MAX_POINTS`.
fn validate_config(config: TerrainContactConfig) -> Result<(), TerrainContactError> {
    if config.max_points_per_pair == 0 || config.max_points_per_pair > TERRAIN_MAX_POINTS {
        return Err(TerrainContactError::PointsPerPairOutOfRange {
            requested: config.max_points_per_pair,
            limit: TERRAIN_MAX_POINTS,
        });
    }
    Ok(())
}

/// Rejects a box whose fixed-point fields exceed the kernel's arithmetic bound.
fn validate_box(at: usize, box_shape: &TerrainBox) -> Result<(), TerrainContactError> {
    for axis in 0..3 {
        let center = box_shape.center_um[axis];
        if center.unsigned_abs() > TERRAIN_MAX_CENTER_UM as u64 {
            return Err(TerrainContactError::CoordinateOutOfRange {
                buffer: "boxes",
                at,
                axis,
                value: center,
                limit: TERRAIN_MAX_CENTER_UM,
            });
        }
        let half = box_shape.half_extents_um[axis];
        // Half extents are lengths, so a negative one is as invalid as an
        // oversized one; both would break the corner and exit computations.
        if half < 0 || half > TERRAIN_MAX_REACH_UM {
            return Err(TerrainContactError::CoordinateOutOfRange {
                buffer: "boxes",
                at,
                axis,
                value: half,
                limit: TERRAIN_MAX_REACH_UM,
            });
        }
    }
    for axis in 0..3 {
        for column in 0..3 {
            let value = box_shape.basis_q16[axis][column];
            if value.unsigned_abs() > TERRAIN_ONE_Q16 as u32 {
                return Err(TerrainContactError::ComponentOutOfRange {
                    buffer: "boxes",
                    at,
                    component: axis * 3 + column,
                    value,
                    limit: TERRAIN_ONE_Q16,
                });
            }
        }
    }
    Ok(())
}

/// Rejects a triangle whose fixed-point fields exceed the arithmetic bound.
fn validate_triangle(at: usize, triangle: &TerrainTriangle) -> Result<(), TerrainContactError> {
    for (corner, corner_um) in triangle.corners_um.iter().enumerate() {
        for axis in 0..3 {
            let value = corner_um[axis];
            if value.unsigned_abs() > TERRAIN_MAX_CENTER_UM as u64 {
                return Err(TerrainContactError::CoordinateOutOfRange {
                    buffer: "triangles",
                    at,
                    axis,
                    value,
                    limit: TERRAIN_MAX_CENTER_UM,
                });
            }
        }
        let _ = corner;
    }
    let mut zero = true;
    for (axis, value) in triangle.normal_q16.iter().enumerate() {
        if value.unsigned_abs() > TERRAIN_ONE_Q16 as u32 {
            return Err(TerrainContactError::ComponentOutOfRange {
                buffer: "triangles",
                at,
                component: axis,
                value: *value,
                limit: TERRAIN_ONE_Q16,
            });
        }
        zero &= *value == 0;
    }
    if zero {
        // A zero normal would make `signed_distance_um` report every point as
        // on the plane, publishing a full eight-point manifold out of nothing.
        return Err(TerrainContactError::ComponentOutOfRange {
            buffer: "triangles",
            at,
            component: 0,
            value: 0,
            limit: TERRAIN_ONE_Q16,
        });
    }
    Ok(())
}

/// Rejects a pair whose triangle corners are too far from the box centre.
fn validate_reach(
    at: usize,
    box_shape: &TerrainBox,
    triangle: &TerrainTriangle,
) -> Result<(), TerrainContactError> {
    for corner_um in triangle.corners_um {
        for axis in 0..3 {
            let distance = corner_um[axis].saturating_sub(box_shape.center_um[axis]);
            if distance.unsigned_abs() > TERRAIN_MAX_REACH_UM as u64 {
                return Err(TerrainContactError::ReachExceeded {
                    at,
                    axis,
                    distance,
                    limit: TERRAIN_MAX_REACH_UM,
                });
            }
        }
    }
    Ok(())
}

/// Quantises a metre value to micrometres with round-half-away-from-zero.
#[must_use]
pub fn quantise_um(value: f64) -> i64 {
    (value * 1.0e6).round() as i64
}

/// Quantises a scalar to `Q16.16` with round-half-away-from-zero.
#[must_use]
pub fn quantise_q16(value: f64) -> i32 {
    (value * f64::from(TERRAIN_ONE_Q16)).round() as i32
}

/// Converts an `i64` to `f64` without an `as` cast in the arithmetic paths.
pub(crate) fn as_f64(value: i64) -> f64 {
    value as f64
}

/// Converts a micrometre vector to metres.
#[must_use]
pub fn um_to_m(point: [i64; 3]) -> [f64; 3] {
    [
        as_f64(point[0]) * 1.0e-6,
        as_f64(point[1]) * 1.0e-6,
        as_f64(point[2]) * 1.0e-6,
    ]
}

/// Subtracts two micrometre vectors, saturating so a hostile input cannot wrap.
pub(crate) fn sub(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    [
        a[0].saturating_sub(b[0]),
        a[1].saturating_sub(b[1]),
        a[2].saturating_sub(b[2]),
    ]
}
