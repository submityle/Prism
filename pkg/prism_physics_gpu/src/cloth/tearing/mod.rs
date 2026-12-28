//! `GPU` cloth tearing: per-edge break-flag evaluation for over-stretched edges.
//!
//! Tearing drops a distance edge from the solve once its tensile strain exceeds
//! a break threshold, so an over-stretched garment rips instead of stretching
//! without bound. The authoritative per-edge decision lives in
//! [`prism_physics_core`] as
//! [`tear_flag`](prism_physics_core::tear_flag); this module runs that exact
//! predicate over every edge in parallel on the device and reports, per edge,
//! whether it would tear.
//!
//! # Flags, not compaction
//!
//! [ `GpuClothTearing` ] computes only the per-edge *break flag* (`1` = tears)
//! plus an atomic tally of torn edges — the exact `tear_flags` /
//! `apply_tearing` return core's host path consumes. The flag pass is
//! embarrassingly parallel: each edge reads a shared, read-only position
//! snapshot and writes only *its own* flag, so there is no colouring and no
//! inter-thread barrier.
//!
//! Compaction is the resident second half: [`resident::ClothTopologyResident`]
//! consumes that same device flag buffer and rebuilds the particle table, the
//! edge table, and both forward maps with a mark-scan-compact pass sequence
//! recorded into the *same* encoder, so no topology crosses the bus in steady
//! state. [`cpu::cpu_rebuild_topology`] is its golden twin.
//!
//! # Layout
//!
//! - [`ClothTearEdge`] — the `GPU` crate's public, `Pod` re-statement of a
//!   distance edge (two particle indices plus a rest length), since
//!   [`prism_physics_core`]'s `DistanceConstraint` stores crate-private handles.
//! - [`cpu`] — the [`cpu_cloth_tearing`] golden twin, delegating the break
//!   decision to [`prism_physics_core::tear_flag`], plus the
//!   [`cpu_rebuild_topology`](cpu::cpu_rebuild_topology) golden twin of the
//!   resident rebuild.
//! - [`gpu`] — the real-device [`GpuClothTearing`] pipeline.
//! - [`resident`] — the device-resident topology rebuild
//!   ([`ClothTopologyResident`](resident::ClothTopologyResident)) and the
//!   [`TopologyPlan`] / [`TopologyError`] admission model.
//!
//! # Provenance
//!
//! Removing a constraint whose strain exceeds a threshold is a standard,
//! publicly documented position-based-dynamics technique. No Unreal Engine
//! source or derived code.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub mod cpu;
pub mod gpu;
pub mod resident;

pub use cpu::{cpu_cloth_tearing, cpu_rebuild_topology, CpuTopologyRebuild};
pub use gpu::{GpuClothTearing, TearRecord};
pub use resident::{
    ClothTopologyRebuild, ClothTopologyResident, TOPOLOGY_WORKGROUP, TopologyInput,
    TopologySnapshot, TopologyTables,
};

/// One tearable distance edge, over raw particle indices.
///
/// This is the `GPU` crate's public re-statement of a
/// [`prism_physics_core`] `DistanceConstraint` for the tearing pass, which only
/// needs the two endpoints and the (immutable) rest length against which strain
/// is measured. The field layout is also the exact bytes uploaded to the
/// device, so it is `Pod`.
///
/// All three fields are 4-byte scalars, so the `std430` struct alignment is `4`
/// and the array stride is a packed `12` bytes with no padding — matching this
/// `#[repr(C)]` layout and the `WGSL` `Edge` struct exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClothTearEdge {
    /// First coupled particle index.
    pub a: u32,
    /// Second coupled particle index.
    pub b: u32,
    /// Rest (reference) length of the edge, in metres. Tensile strain is
    /// measured against this; a degenerate (`<= EPS_REST`) rest length never
    /// tears.
    pub rest_length: f32,
}

impl ClothTearEdge {
    /// Creates a tearable edge over `a`-`b` with the given `rest_length`.
    ///
    /// Mirrors [`prism_physics_core`]'s `DistanceConstraint::new` floor:
    /// `rest_length` is clamped to be non-negative. A degenerate (`<= EPS_REST`)
    /// rest length makes the edge inert in the pass (it never tears).
    #[must_use]
    pub fn new(a: u32, b: u32, rest_length: f32) -> Self {
        ClothTearEdge {
            a,
            b,
            rest_length: rest_length.max(0.0),
        }
    }
}

// ---------------------------------------------------------------------------
// Resident topology tables
// ---------------------------------------------------------------------------

/// Rest length at or below which a constraint is degenerate and inert.
///
/// Must match `EPS_REST` in `shaders/cloth_tearing.wgsl`,
/// `shaders/cloth_topology.wgsl`, and [`cpu`].
pub const EPS_REST: f32 = 1.0e-9;

/// First value of a *split-duplicate* endpoint encoding.
///
/// An appended-edge endpoint below [`SPLIT_BASE`] is a real particle slot,
/// remapped through the particle forward map. One at or above it encodes a
/// split duplicate: the low 31 bits are the split ordinal and the dense slot is
/// `live_vertices + ordinal`. Real indices are far below `2^31`, so the two
/// spaces cannot collide.
pub const SPLIT_BASE: u32 = 0x8000_0000;

/// Words in the published counter block; must match `COUNT_SLOTS` in
/// [`resident`] and the `COUNT_*` constants in `shaders/cloth_topology.wgsl`.
pub const TOPOLOGY_COUNT_SLOTS: usize = 8;

/// Encodes a split ordinal as an appended-edge endpoint naming the duplicate.
#[must_use]
pub const fn split_endpoint(ordinal: u32) -> u32 {
    SPLIT_BASE | ordinal
}

/// Decodes a split-duplicate endpoint, or `None` for a real particle slot.
#[must_use]
pub const fn split_ordinal(endpoint: u32) -> Option<u32> {
    if endpoint >= SPLIT_BASE {
        Some(endpoint - SPLIT_BASE)
    } else {
        None
    }
}

/// One cloth particle's payload, as it travels through a topology rebuild.
///
/// The rebuild is a permutation of the particle table, so the record must carry
/// *everything* the simulation owns per particle: position, velocity, inverse
/// mass, plastic damage, and the stable authored `root` id. Gathering these
/// records into dense slots is therefore the whole physics state moving, not a
/// resampling of it.
///
/// The layout is `std430`-compatible and 48 bytes: `vec3<f32>` occupies 12
/// bytes with 16-byte alignment, so `inverse_mass` sits at byte 12, exactly
/// matching this `#[repr(C)]` struct and `Vertex` in
/// `shaders/cloth_topology.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TopologyVertex {
    /// World-space position, in metres.
    pub position: [f32; 3],
    /// Inverse mass; `0` pins the particle.
    pub inverse_mass: f32,
    /// World-space velocity, in metres per second.
    pub velocity: [f32; 3],
    /// Accumulated plastic damage in `[0, 1]`.
    pub damage: f32,
    /// Stable authored identity of this particle, unchanged by renumbering.
    pub root: u32,
    /// Padding to the 16-byte `std430` stride.
    pub _pad: [u32; 3],
}

impl TopologyVertex {
    /// Byte size of one record; must match `size_of::<Vertex>()` on device.
    pub const STRIDE: u64 = 48;

    /// Creates a particle payload.
    #[must_use]
    pub fn new(
        position: Vec3,
        velocity: Vec3,
        inverse_mass: f32,
        damage: f32,
        root: u32,
    ) -> Self {
        TopologyVertex {
            position: position.to_array(),
            inverse_mass,
            velocity: velocity.to_array(),
            damage,
            root,
            _pad: [0; 3],
        }
    }

    /// The particle's position.
    #[must_use]
    pub fn position(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }

    /// The particle's velocity.
    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        Vec3::from_array(self.velocity)
    }
}

/// One cloth distance constraint, as it travels through a topology rebuild.
///
/// Carries the full constraint payload — endpoints, rest length, compliance,
/// and plastic damage — so a rebuild preserves the constraint graph exactly,
/// only renumbered. A torn constraint is *removed* by the rebuild that observes
/// its flag, so there is no persisted break bit: absence is the only encoding of
/// a break, and it cannot be resurrected because nothing re-adds it.
///
/// 20 bytes with no interior padding, matching `Edge` in
/// `shaders/cloth_topology.wgsl` and in `shaders/cloth_tearing.wgsl` (the tear
/// pass reads the resident table directly, with no host repack).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TopologyEdge {
    /// Lower particle slot of the constraint.
    pub a: u32,
    /// Upper particle slot of the constraint.
    pub b: u32,
    /// Rest length, in metres.
    pub rest_length: f32,
    /// Compliance (inverse stiffness); `0` is perfectly rigid.
    pub compliance: f32,
    /// Accumulated plastic damage in `[0, 1]`.
    pub damage: f32,
}

impl TopologyEdge {
    /// Byte size of one record; must match `size_of::<Edge>()` on device.
    pub const STRIDE: u64 = 20;

    /// Creates an intact constraint over `a`-`b`, canonicalised so `a <= b`.
    ///
    /// Canonical order is load-bearing: compaction preserves the relative order
    /// of survivors (a scan gather is order-preserving), so `a <= b` stays true
    /// through every rebuild. Appended edges whose endpoints encode split
    /// duplicates stay canonical too, because a duplicate's dense slot lies
    /// past every live particle slot.
    ///
    /// The values are stored verbatim: admission — not this constructor — is
    /// what rejects a degenerate rest length or a non-finite compliance, so a
    /// caller can never get a silently clamped constraint that merely looks
    /// valid.
    #[must_use]
    pub fn new(a: u32, b: u32, rest_length: f32, compliance: f32) -> Self {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        TopologyEdge {
            a,
            b,
            rest_length,
            compliance,
            damage: 0.0,
        }
    }
}

/// One vertex-split request: duplicate `source` into the next fresh tail slot.
///
/// Splits apply in slice order, and split ordinal `s` lands in slot
/// `live_vertices + s`, which is what
/// [ `split_endpoint(s)` ](split_endpoint) refers to from an appended edge.
///
/// The duplicate carries a *distinct* `root`: a split produces a new particle,
/// so it needs its own stable identity. Reusing the source's root would give two
/// live particles the same identity and silently collide every consumer keyed by
/// root, so the caller must supply the duplicate's root explicitly.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TopologySplit {
    /// Particle slot to duplicate; must be below the particle-table capacity.
    pub source: u32,
    /// Stable identity assigned to the duplicate.
    pub root: u32,
    /// Padding to the 16-byte stride.
    pub _pad0: u32,
    /// Padding to the 16-byte stride.
    pub _pad1: u32,
}

impl TopologySplit {
    /// Byte size of one record; must match `size_of::<Split>()` on device.
    pub const STRIDE: u64 = 16;

    /// Splits the particle at `source` into a duplicate with stable id `root`.
    #[must_use]
    pub fn new(source: u32, root: u32) -> Self {
        TopologySplit {
            source,
            root,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// One constraint a split introduces, appended after the surviving edges.
///
/// Endpoints follow the [ `SPLIT_BASE` ] encoding. Appends land at
/// `surviving_edges + authored_ordinal`, so their placement is deterministic and
/// the survivor table stays dense.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TopologyAppend {
    /// First endpoint: a particle slot or a [ `split_endpoint` ].
    pub a: u32,
    /// Second endpoint: a particle slot or a [ `split_endpoint` ].
    pub b: u32,
    /// Rest length, in metres; must be finite and above [`EPS_REST`].
    pub rest_length: f32,
    /// Compliance (inverse stiffness); must be finite and non-negative.
    pub compliance: f32,
}

impl TopologyAppend {
    /// Byte size of one record; must match `size_of::<Append>()` on device.
    pub const STRIDE: u64 = 16;

    /// Creates an appended constraint, canonicalised so `a <= b`.
    #[must_use]
    pub fn new(a: u32, b: u32, rest_length: f32, compliance: f32) -> Self {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        TopologyAppend {
            a,
            b,
            rest_length,
            compliance,
        }
    }
}

/// The device-resident counter block a rebuild publishes.
///
/// Consumers read it on the device (bind [`TopologyTables::counts`]);
/// [`ClothTopologyResident::read_counts`](resident::ClothTopologyResident::read_counts)
/// is the explicit, synchronising path for verification only.
///
/// # Version discipline
///
/// `version` is written by the *host* before the rebuild is submitted, and the
/// shader never touches it. That is deliberate: a device-side rejection cannot
/// be observed without a readback, so a device-written counter would let the
/// host's notion of the current generation drift from the device's. Writing the
/// epoch host-side keeps both sides derived from the same increment — one
/// `queue.write_buffer` of four bytes, ordered before the submit, so the
/// mutation path still never synchronises.
///
/// A rebuild the host refuses publishes nothing and consumes no epoch; a rebuild
/// the device refuses still consumes one, because the host recorded it. The
/// device-side verdict is carried by `reject_reason`, which is what makes a
/// refusal typed and observable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopologyCounts {
    /// Dense particle slots after the rebuild.
    pub live_vertices: u32,
    /// Dense constraint slots after the rebuild.
    pub live_edges: u32,
    /// Edges dropped this rebuild because they named a particle slot that is
    /// dead, the same particle twice, or a degenerate rest length.
    pub dropped_edges: u32,
    /// Split duplicates applied this rebuild.
    pub splits: u32,
    /// Constraints appended this rebuild.
    pub appends: u32,
    /// Rebuild epoch, written by the host before the rebuild runs.
    pub version: u32,
    /// Zero when the rebuild was accepted, otherwise a [`RejectReason`] code.
    pub reject_reason: u32,
    /// The record that triggered a rejection, else `0`.
    pub reject_detail: u32,
}

impl TopologyCounts {
    /// Packs the block into its device word order.
    #[must_use]
    pub fn as_words(self) -> [u32; TOPOLOGY_COUNT_SLOTS] {
        [
            self.live_vertices,
            self.live_edges,
            self.dropped_edges,
            self.splits,
            self.appends,
            self.version,
            self.reject_reason,
            self.reject_detail,
        ]
    }

    /// Unpacks a device word block, treating a short slice as zeros.
    #[must_use]
    pub fn from_words(words: &[u32]) -> Self {
        let word = |index: usize| words.get(index).copied().unwrap_or(0);
        TopologyCounts {
            live_vertices: word(0),
            live_edges: word(1),
            dropped_edges: word(2),
            splits: word(3),
            appends: word(4),
            version: word(5),
            reject_reason: word(6),
            reject_detail: word(7),
        }
    }

    /// The device-side rejection, if the last rebuild was refused wholesale.
    ///
    /// `Some` means the device published *nothing*: the live tables and the live
    /// counts are the ones the previous accepted rebuild left, and the rejected
    /// record was not partially applied. `None` is the normal case.
    #[must_use]
    pub fn rejection(&self) -> Option<TopologyRejection> {
        RejectReason::from_code(self.reject_reason).map(|reason| TopologyRejection {
            reason,
            record: self.reject_detail,
        })
    }

    /// Whether the rebuild accepted everything it was given.
    ///
    /// A consumer that requires exact topology (a determinism check, a network
    /// replication hash) must treat `false` as a hard failure rather than
    /// simulating a table it knows is incomplete.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.dropped_edges == 0 && self.reject_reason == 0
    }
}

/// A rebuild the device refused wholesale, decoded from [`TopologyCounts`].
///
/// The refusal happens *before* any table is written, and the commit pass copies
/// the previous generation forward, so a rejection leaves the resident exactly
/// as it was rather than half-mutated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopologyRejection {
    /// Why the rebuild was refused.
    pub reason: RejectReason,
    /// The record that triggered the refusal (`0` for a table-wide refusal).
    pub record: u32,
}

/// Why the device refused a rebuild.
///
/// These are the conditions admission cannot check on the host, because they
/// depend on the live counts the device owns. The codes are the published
/// `reject_reason` values; they must match the `REJECT_*` constants in
/// `shaders/cloth_topology.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    /// A split named a particle slot the device knows is dead.
    SplitSourceDead,
    /// An appended edge named a particle slot the device knows is dead.
    AppendEndpointDead,
    /// The rebuilt particle table would not fit its capacity.
    VertexCapacity,
    /// The rebuilt edge table would not fit its capacity.
    EdgeCapacity,
    /// The tear-flag buffer does not cover every live edge.
    TearFlagsTooShort,
}

impl RejectReason {
    /// The published `reject_reason` code.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            RejectReason::SplitSourceDead => 1,
            RejectReason::AppendEndpointDead => 2,
            RejectReason::VertexCapacity => 3,
            RejectReason::EdgeCapacity => 4,
            RejectReason::TearFlagsTooShort => 5,
        }
    }

    /// Decodes a published `reject_reason` code; `0` (accepted) is `None`.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(RejectReason::SplitSourceDead),
            2 => Some(RejectReason::AppendEndpointDead),
            3 => Some(RejectReason::VertexCapacity),
            4 => Some(RejectReason::EdgeCapacity),
            5 => Some(RejectReason::TearFlagsTooShort),
            _ => None,
        }
    }
}

/// The capacity budget a resident rebuild is admitted against.
///
/// Every buffer the rebuild allocates is sized from this plan, and
/// [`TopologyPlan::new`] checks each size against the device's
/// `max_buffer_size` / `max_storage_buffer_binding_size` before anything is
/// allocated. A plan that does not fit fails with
/// [`TopologyError::DeviceLimit`] instead of failing later at dispatch or being
/// silently truncated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopologyPlan {
    vertex_capacity: usize,
    edge_capacity: usize,
    split_capacity: usize,
    append_capacity: usize,
    vertex_table_bytes: u64,
    edge_table_bytes: u64,
}

impl TopologyPlan {
    /// Admits a plan against the device `ctx` was created with.
    ///
    /// The convenience form of [`TopologyPlan::new`] for callers that hold a
    /// [`GpuContext`](crate::context::GpuContext) rather than a raw
    /// [`wgpu::Limits`] value.
    ///
    /// # Errors
    ///
    /// See [`TopologyPlan::new`].
    pub fn for_context(
        ctx: &crate::context::GpuContext,
        vertex_capacity: usize,
        edge_capacity: usize,
        split_capacity: usize,
        append_capacity: usize,
    ) -> Result<Self, TopologyError> {
        Self::new(
            &ctx.device().limits(),
            vertex_capacity,
            edge_capacity,
            split_capacity,
            append_capacity,
        )
    }

    /// Admits a plan with the given capacities against `limits`.
    ///
    /// `vertex_capacity` and `edge_capacity` must be at least one slot: the two
    /// compaction scans run over the whole capacity, so an empty table has
    /// nothing to scan. Split and append capacities may be zero.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError::EmptyCapacity`] for an empty particle or edge
    /// table, [`TopologyError::CapacityTooLarge`] for a capacity that does not
    /// fit the device's index space, and [`TopologyError::DeviceLimit`] when a
    /// buffer of the required size exceeds the device's storage limits.
    pub fn new(
        limits: &wgpu::Limits,
        vertex_capacity: usize,
        edge_capacity: usize,
        split_capacity: usize,
        append_capacity: usize,
    ) -> Result<Self, TopologyError> {
        if vertex_capacity == 0 {
            return Err(TopologyError::EmptyCapacity { table: "vertex" });
        }
        if edge_capacity == 0 {
            return Err(TopologyError::EmptyCapacity { table: "edge" });
        }
        let limit = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let vertex_table_capacity = vertex_capacity
            .checked_add(split_capacity)
            .ok_or(TopologyError::CapacityTooLarge {
                table: "vertex",
                requested: usize::MAX,
                limit: u32::MAX as usize,
            })?;
        let edge_table_capacity = edge_capacity
            .checked_add(append_capacity)
            .ok_or(TopologyError::CapacityTooLarge {
                table: "edge",
                requested: usize::MAX,
                limit: u32::MAX as usize,
            })?;
        for (table, count) in [
            ("vertex", vertex_table_capacity),
            ("edge", edge_table_capacity),
            ("split", split_capacity),
            ("append", append_capacity),
        ] {
            if count > u32::MAX as usize {
                return Err(TopologyError::CapacityTooLarge {
                    table,
                    requested: count,
                    limit: u32::MAX as usize,
                });
            }
        }

        let vertex_table_bytes = (vertex_table_capacity as u64) * TopologyVertex::STRIDE;
        let edge_table_bytes = (edge_table_capacity as u64) * TopologyEdge::STRIDE;
        // Every buffer the rebuild creates, with the scan pyramid's largest
        // level (the input level) accounted first and the pyramid's shrinking
        // tail folded in by `scan_bytes`. Every per-slot buffer is sized from the
        // TABLE capacity, never the authored one: the rebuild visits every table
        // slot, including the duplicates and appends past the authored capacity.
        let demand: [(&'static str, u64); 12] = [
            ("vertex table", vertex_table_bytes),
            ("edge table", edge_table_bytes),
            (
                "split records",
                (split_capacity as u64)
                    .saturating_mul(TopologySplit::STRIDE)
                    .max(4),
            ),
            (
                "append records",
                (append_capacity as u64)
                    .saturating_mul(TopologyAppend::STRIDE)
                    .max(4),
            ),
            ("edge scan", scan_bytes(edge_table_capacity)),
            ("vertex scan", scan_bytes(vertex_table_capacity)),
            ("edge flags", (edge_table_capacity as u64) * 4),
            ("vertex marks", (vertex_table_capacity as u64) * 4),
            ("edge forward map", (edge_table_capacity as u64) * 4),
            ("vertex forward map", (vertex_table_capacity as u64) * 4),
            ("counters", (TOPOLOGY_COUNT_SLOTS as u64) * 4),
            ("parameters", 32),
        ];
        for (buffer, requested) in demand {
            if requested > limit {
                return Err(TopologyError::DeviceLimit {
                    buffer,
                    requested,
                    limit,
                });
            }
        }

        Ok(TopologyPlan {
            vertex_capacity,
            edge_capacity,
            split_capacity,
            append_capacity,
            vertex_table_bytes,
            edge_table_bytes,
        })
    }

    /// Live particle slots the table can hold, excluding split duplicates.
    #[must_use]
    pub fn vertex_capacity(&self) -> usize {
        self.vertex_capacity
    }

    /// Live constraint slots the table can hold, excluding appended edges.
    #[must_use]
    pub fn edge_capacity(&self) -> usize {
        self.edge_capacity
    }

    /// Split duplicates a single rebuild may apply.
    #[must_use]
    pub fn split_capacity(&self) -> usize {
        self.split_capacity
    }

    /// Appended constraints a single rebuild may add.
    #[must_use]
    pub fn append_capacity(&self) -> usize {
        self.append_capacity
    }

    /// Particle-table slots, including room for `split_capacity` duplicates.
    #[must_use]
    pub fn vertex_table_capacity(&self) -> usize {
        self.vertex_capacity + self.split_capacity
    }

    /// Edge-table slots, including room for `append_capacity` appends.
    #[must_use]
    pub fn edge_table_capacity(&self) -> usize {
        self.edge_capacity + self.append_capacity
    }

    /// Bytes in one particle-table buffer.
    #[must_use]
    pub fn vertex_table_bytes(&self) -> u64 {
        self.vertex_table_bytes
    }

    /// Bytes in one edge-table buffer.
    #[must_use]
    pub fn edge_table_bytes(&self) -> u64 {
        self.edge_table_bytes
    }

    /// Bytes in the split-record buffer.
    #[must_use]
    pub fn split_bytes(&self) -> u64 {
        ((self.split_capacity as u64) * TopologySplit::STRIDE).max(4)
    }

    /// Bytes in the append-record buffer.
    #[must_use]
    pub fn append_bytes(&self) -> u64 {
        ((self.append_capacity as u64) * TopologyAppend::STRIDE).max(4)
    }
}

/// Bytes a full `GPU` scan of `n` elements occupies, pyramid included.
fn scan_bytes(n: usize) -> u64 {
    let mut total = 0u64;
    let mut len = n;
    loop {
        total = total.saturating_add((len as u64) * 4);
        if len <= 1 {
            return total.max(4);
        }
        len = len.div_ceil(prism_physics_gpu_scan_block() as usize);
    }
}

/// The scan block width, re-exported through a function so the accounting above
/// stays in lockstep with [`crate::scan::config`].
const fn prism_physics_gpu_scan_block() -> u32 {
    crate::scan::config::BLOCK
}

/// A rejection from topology admission or a rebuild record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TopologyError {
    /// A required table was admitted with zero slots, which the capacity-wide
    /// scans cannot cover.
    EmptyCapacity {
        /// The table that was empty.
        table: &'static str,
    },
    /// A capacity does not fit the device's index space or the plan's bounds.
    CapacityTooLarge {
        /// The table that was too large.
        table: &'static str,
        /// The requested entry count.
        requested: usize,
        /// The largest accepted entry count.
        limit: usize,
    },
    /// A buffer the plan requires exceeds the device's storage limits.
    DeviceLimit {
        /// The buffer that did not fit.
        buffer: &'static str,
        /// The bytes requested.
        requested: u64,
        /// The bytes the device allows.
        limit: u64,
    },
    /// A caller-supplied buffer is smaller than the rebuild reads.
    BackingBufferTooSmall {
        /// The buffer that was too small.
        buffer: &'static str,
        /// The bytes required.
        requested: u64,
        /// The bytes actually bound.
        actual: u64,
    },
    /// An initial or authored edge names a particle outside the table.
    EdgeEndpointOutOfRange {
        /// Index of the offending edge.
        index: usize,
        /// The out-of-range endpoint.
        endpoint: u32,
        /// The particle count it was checked against.
        vertex_count: usize,
    },
    /// An edge or append names one particle twice.
    SelfEdge {
        /// Index of the offending record.
        index: usize,
    },
    /// A split names a particle slot outside the table.
    SplitOutOfRange {
        /// Index of the offending split.
        index: usize,
        /// The out-of-range source slot.
        source: u32,
        /// The particle-table capacity it was checked against.
        vertex_table_capacity: usize,
    },
    /// Two splits name the same source, so one would be a duplicate of the other.
    DuplicateSplit {
        /// Index of the second split naming `source`.
        index: usize,
        /// The source slot named twice.
        source: u32,
    },
    /// An appended edge names a particle slot outside the table.
    AppendEndpointOutOfRange {
        /// Index of the offending append.
        index: usize,
        /// The out-of-range endpoint.
        endpoint: u32,
        /// The particle-table capacity it was checked against.
        vertex_table_capacity: usize,
    },
    /// A constraint in the initial edge table has a non-finite or degenerate
    /// rest length.
    DegenerateRest {
        /// Index of the offending edge.
        index: usize,
        /// The rejected rest length.
        rest_length: f32,
    },
    /// A constraint in the initial edge table has a non-finite or negative
    /// compliance.
    InvalidCompliance {
        /// Index of the offending edge.
        index: usize,
        /// The rejected compliance.
        compliance: f32,
    },
    /// An appended edge names a split duplicate this rebuild does not create.
    AppendSplitOrdinalOutOfRange {
        /// Index of the offending append.
        index: usize,
        /// The encoded endpoint.
        endpoint: u32,
        /// The number of splits this rebuild applies.
        split_count: usize,
    },
    /// An appended edge has a non-finite or degenerate rest length.
    AppendDegenerateRest {
        /// Index of the offending append.
        index: usize,
        /// The rejected rest length.
        rest_length: f32,
    },
    /// An appended edge has a non-finite or negative compliance.
    AppendInvalidCompliance {
        /// Index of the offending append.
        index: usize,
        /// The rejected compliance.
        compliance: f32,
    },
    /// A rebuild authored more splits than the plan has duplicate slots for.
    TooManySplits {
        /// The number of splits authored.
        count: usize,
        /// The plan's split capacity.
        capacity: usize,
    },
    /// A rebuild authored more appended constraints than the plan has slots for.
    TooManyAppends {
        /// The number of appended constraints authored.
        count: usize,
        /// The plan's append capacity.
        capacity: usize,
    },
}

impl core::fmt::Display for TopologyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            TopologyError::EmptyCapacity { table } => {
                write!(f, "the {table} table was admitted with zero slots")
            }
            TopologyError::CapacityTooLarge {
                table,
                requested,
                limit,
            } => write!(
                f,
                "the {table} table needs {requested} entries, more than the {limit} admitted"
            ),
            TopologyError::DeviceLimit {
                buffer,
                requested,
                limit,
            } => write!(
                f,
                "the {buffer} buffer needs {requested} bytes, more than the device's {limit}"
            ),
            TopologyError::BackingBufferTooSmall {
                buffer,
                requested,
                actual,
            } => write!(
                f,
                "the {buffer} buffer was bound with {actual} bytes, but {requested} are read"
            ),
            TopologyError::EdgeEndpointOutOfRange {
                index,
                endpoint,
                vertex_count,
            } => write!(
                f,
                "edge {index} names particle {endpoint}, outside the {vertex_count}-particle table"
            ),
            TopologyError::SelfEdge { index } => {
                write!(f, "edge {index} names the same particle twice")
            }
            TopologyError::SplitOutOfRange {
                index,
                source,
                vertex_table_capacity,
            } => write!(
                f,
                "split {index} duplicates particle {source}, outside the {vertex_table_capacity}-slot table"
            ),
            TopologyError::DuplicateSplit { index, source } => write!(
                f,
                "split {index} duplicates particle {source}, which an earlier split already did"
            ),
            TopologyError::AppendEndpointOutOfRange {
                index,
                endpoint,
                vertex_table_capacity,
            } => write!(
                f,
                "append {index} names particle {endpoint}, outside the {vertex_table_capacity}-slot table"
            ),
            TopologyError::DegenerateRest { index, rest_length } => write!(
                f,
                "edge {index} has rest length {rest_length}, which is not above {EPS_REST}"
            ),
            TopologyError::InvalidCompliance { index, compliance } => write!(
                f,
                "edge {index} has compliance {compliance}, which is negative or not finite"
            ),
            TopologyError::AppendSplitOrdinalOutOfRange {
                index,
                endpoint,
                split_count,
            } => write!(
                f,
                "append {index} names split duplicate {endpoint} but only {split_count} splits are applied"
            ),
            TopologyError::AppendDegenerateRest { index, rest_length } => write!(
                f,
                "append {index} has rest length {rest_length}, which is not above {EPS_REST}"
            ),
            TopologyError::AppendInvalidCompliance { index, compliance } => write!(
                f,
                "append {index} has compliance {compliance}, which is negative or not finite"
            ),
            TopologyError::TooManySplits { count, capacity } => write!(
                f,
                "the rebuild authored {count} splits, more than the {capacity} admitted"
            ),
            TopologyError::TooManyAppends { count, capacity } => write!(
                f,
                "the rebuild authored {count} appends, more than the {capacity} admitted"
            ),
        }
    }
}

impl core::error::Error for TopologyError {}
