//! Real-device, resident cloth topology rebuild after tearing.
//!
//! Tearing does not stop at a per-edge flag: breaking an edge changes the
//! constraint graph, which renumbers particles, edges, and every table indexed
//! by them. Doing that on the host means reading the tear flags back every
//! frame — a pipeline stall in the middle of a step, and a full upload of both
//! tables afterwards. [`ClothTopologyResident`] instead keeps both tables on
//! the device and rebuilds them with a mark → scan → compact pass sequence
//! recorded into the *same* encoder that ran the tear-flag pass, so nothing
//! crosses the bus in steady state.
//!
//! # What a rebuild produces
//!
//! - a dense particle table ([`TopologyVertex`]) in which every entry still
//!   referenced by a surviving or appended constraint survives, in its original
//!   relative order,
//! - a dense edge table ([`TopologyEdge`]) whose endpoints are remapped into
//!   that particle order, with torn and previously broken constraints removed,
//! - two forward maps (old slot → dense slot, `DEAD` when the slot vanished),
//!   which are what a renderer or collision pass needs to carry its own
//!   per-slot data across the renumbering, and
//! - a device-resident counter block ([`TopologyCounts`]) with the new live
//!   counts and a monotonically bumped topology version.
//!
//! # Payload invariance
//!
//! The rebuild is a *permutation*, not a resampling: [`TopologyVertex`] carries
//! the whole particle payload (position, velocity, inverse mass, damage, stable
//! root id) and [`TopologyEdge`] carries the whole constraint payload (rest
//! length, compliance, damage). A rebuild therefore cannot perturb a
//! simulation: the same physics state is the same state, addressed by different
//! slots. [`ClothTopologyResident::read_snapshot`] plus the CPU twin
//! [`cpu_rebuild_topology`](super::cpu::cpu_rebuild_topology) is how that is
//! verified.
//!
//! # Determinism
//!
//! Survivors keep their relative order because compaction is an
//! exclusive-scan gather (not an atomic-append), and appended split edges take
//! `survivor_total + authored_ordinal`. The only atomics in the rebuild are the
//! order-independent `atomicOr` liveness marks and the defect tallies, so two
//! identical inputs yield byte-identical tables.
//!
//! # Rejection is wholesale
//!
//! A rebuild either advances the state or changes nothing; there is no partial
//! mutation. That is why the device-side refusals — a split of a particle the
//! previous rebuild deleted, an appended edge naming such a particle, a rebuild
//! that would overflow a table, a tear-flag buffer that does not cover every
//! live edge — are decided by the `validate_*` passes *before* any table is
//! written, and why the final `commit` pass copies the previous generation
//! forward verbatim when it is set. The host may therefore keep flipping its
//! front buffer unconditionally: a rejected rebuild publishes two identical
//! table generations plus a diagnostic in the counters.
//!
//! The host cannot decide those cases itself, because the live counts are
//! device state the host would have to read back to know (see
//! [`ClothTopologyResident::sync_count`]). What the host *can* decide — the
//! record shapes, the capacities, the endpoint encodings — is rejected by
//! [`ClothTopologyResident::record`] with a typed [`TopologyError`] before a
//! single dispatch is recorded.
//!
//! # The topology epoch
//!
//! [`TopologyCounts::version`] is written by the *host*, before the submit: a
//! device-written epoch would let host and device disagree about which
//! generation is current after a rejection the host never observed. A rebuild
//! refused by [`ClothTopologyResident::record`] therefore consumes no epoch,
//! while one refused by the device still advances it — the attempt happened, it
//! just changed nothing, and the counters say so.
//!
//! # Ownership
//!
//! There is exactly one writer of the resident state: the resident itself. It
//! owns both table generations, both forward maps, the flag tables, and every
//! counter slot but the epoch, which the host writes through `record` before the
//! submit. A consumer never mutates what it is handed — it binds the buffers of
//! the [`TopologyTables`] it received and reads them on the device — so the only
//! way a table changes underneath a consumer is a later rebuild, which is
//! exactly what [`TopologyTables::is_current`] reports: a handle carries the
//! epoch it was published for, and comparing it with
//! [`ClothTopologyResident::version`] is the generation check a consumer must
//! run before it trusts a slot number from a previous generation.
//!
//! # Provenance
//!
//! Mark-scan-compact is the classical `GPU` stream-compaction primitive
//! (Blelloch 1990; Harris, Sengupta, Owens, GPU Gems 3, 2007) applied to a
//! cloth constraint graph, the same primitive the design note's §28.9 GPU
//! topology change calls for. No Unreal Engine source or derived code.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::max;
use core::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupLayout, BindGroupLayoutDescriptor, Buffer,
    BufferBindingType, CommandEncoder, ComputePass, ComputePassDescriptor, ComputePipeline,
    ComputePipelineDescriptor, Device, PipelineCompilationOptions, PipelineLayoutDescriptor,
    ShaderModule, ShaderModuleDescriptor, ShaderSource,
};

use crate::buffer;
use crate::cloth::layout::{buffer_entry, entry};
use crate::context::GpuContext;
use crate::scan::GpuScan;
use crate::scan::gpu::ScanLevels;

use super::{
    split_ordinal, TopologyAppend, TopologyCounts, TopologyEdge, TopologyError, TopologyPlan,
    TopologySplit, TopologyVertex, EPS_REST, TOPOLOGY_COUNT_SLOTS,
};

/// Lanes per workgroup; must match `@workgroup_size` in
/// `shaders/cloth_topology.wgsl`.
pub const TOPOLOGY_WORKGROUP: usize = 64;

/// Forward-map value for a slot that did not survive the rebuild.
const DEAD: u32 = u32::MAX;

/// Counter slot holding the epoch.
const COUNT_VERSION_SLOT: usize = 5;

/// First counter slot holding a per-rebuild tally (`dropped_edges`).
const COUNT_TALLY_FIRST: usize = 2;

/// Number of per-rebuild tallies the host clears: `dropped_edges`, `splits`,
/// `appends`.
const COUNT_TALLY_SLOTS: usize = 3;

/// First counter slot holding the packed rejection word.
const COUNT_REJECT_FIRST: usize = 6;

/// Number of rejection slots: reason and detail.
const COUNT_REJECT_SLOTS: usize = 2;

/// Uniform parameters shared with `Params` in `shaders/cloth_topology.wgsl`
/// (32 bytes / 8 words).
///
/// The field order mirrors the `WGSL` struct exactly.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    /// Capacity of the particle table.
    vertex_table_capacity: u32,
    /// Capacity of the edge table.
    edge_table_capacity: u32,
    /// Split records this rebuild consumes.
    split_count: u32,
    /// Appended edges this rebuild consumes.
    append_count: u32,
    /// Number of `u32` tear flags the caller bound.
    tear_flag_capacity: u32,
    /// Padding, keeps the uniform at 32 bytes.
    _pad0: u32,
    /// Padding, keeps the uniform at 32 bytes.
    _pad1: u32,
    /// Padding, keeps the uniform at 32 bytes.
    _pad2: u32,
}

/// One rebuilt table pair plus the forward maps and counters describing it.
///
/// The handles are cheap `wgpu` clones of buffers the resident owns; they stay
/// valid for as long as the resident does. A consumer binds them directly
/// (they are `STORAGE | COPY_SRC | COPY_DST`) instead of waiting for a readback.
///
/// A handle describes *one* epoch: [`TopologyTables::version`] is the epoch it
/// was published for, and [`TopologyTables::is_current`] is how a consumer
/// checks that the resident has not advanced past it. That check matters
/// because the forward maps are rewritten in place by every accepted rebuild —
/// they always describe the newest published generation, not necessarily the
/// one this handle was taken from.
#[derive(Clone, Debug)]
pub struct TopologyTables {
    /// The dense particle table, `live_vertices` entries long.
    pub vertices: Buffer,
    /// The dense edge table, `live_edges` entries long.
    pub edges: Buffer,
    /// Old particle slot → dense slot, `DEAD` when the particle vanished.
    pub vertex_forward: Buffer,
    /// Old edge slot → dense slot, `DEAD` when the constraint was removed.
    pub edge_forward: Buffer,
    /// Device-resident counter block, see [`TopologyCounts`].
    pub counts: Buffer,
    /// The topology epoch these tables were published for.
    pub version: u32,
}

impl TopologyTables {
    /// Whether `resident` still publishes this exact generation.
    #[must_use]
    pub fn is_current(&self, resident: &ClothTopologyResident) -> bool {
        self.version == resident.version()
    }
}

/// The records one rebuild applies, borrowed from the caller.
///
/// `tear_flags` is the output of a
/// [`GpuClothTearing`](super::GpuClothTearing) pass over the current
/// generation: one `u32` per live edge, non-zero for a broken constraint.
#[derive(Clone, Copy, Debug)]
pub struct TopologyInput<'a> {
    /// One flag per live edge; non-zero breaks the constraint.
    pub tear_flags: &'a Buffer,
    /// Duplicates to create, applied in order.
    pub splits: &'a [TopologySplit],
    /// Constraints to append after the survivors, applied in order.
    pub appends: &'a [TopologyAppend],
}

impl<'a> TopologyInput<'a> {
    /// A rebuild that only applies `tear_flags`.
    #[must_use]
    pub fn from_flags(tear_flags: &'a Buffer) -> Self {
        Self {
            tear_flags,
            splits: &[],
            appends: &[],
        }
    }
}

/// A snapshot of the resident state, for verification and diagnostics.
///
/// Reading one costs a host round-trip (one submit plus its readbacks), so a
/// production steady path must never take one: it consumes [`TopologyTables`]
/// on the device instead.
#[derive(Clone, Debug)]
pub struct TopologySnapshot {
    /// The published counter block.
    pub counts: TopologyCounts,
    /// The live particle table (length `counts.live_vertices`).
    pub vertices: Vec<TopologyVertex>,
    /// The live edge table (length `counts.live_edges`).
    pub edges: Vec<TopologyEdge>,
    /// Old particle slot → dense slot over the whole particle table.
    pub vertex_forward: Vec<u32>,
    /// Old edge slot → dense slot over the whole edge table.
    pub edge_forward: Vec<u32>,
}

/// The compiled rebuild pipelines.
///
/// Holds the shader module, the three bind-group layouts, and the nine entry
/// points. [`ClothTopologyResident`] owns one.
pub struct ClothTopologyRebuild {
    /// Kept alive so the pipelines it produced stay valid.
    #[expect(
        dead_code,
        reason = "kept alive so the pipelines it produced stay valid"
    )]
    module: ShaderModule,
    /// Bindings for one generation: counters, the table pair, and the scratch
    /// flags.
    table_layout: BindGroupLayout,
    /// Bindings for the scan/forward/total buffers, shared by both generations.
    forward_layout: BindGroupLayout,
    /// Bindings for the per-rebuild input: parameters, flags, and records.
    input_layout: BindGroupLayout,
    /// Refuses records naming a slot the current generation does not have.
    validate_records: ComputePipeline,
    /// Decides which edges survive.
    edge_mark: ComputePipeline,
    /// Marks particles referenced by survivors and appends.
    mark_vertices: ComputePipeline,
    /// Refuses a rebuild whose survivors plus records do not fit.
    validate_capacity: ComputePipeline,
    /// Gathers live particles and writes their forward map.
    vertex_compact: ComputePipeline,
    /// Duplicates split sources into fresh tail slots.
    split_copy: ComputePipeline,
    /// Gathers surviving edges and remaps their endpoints.
    edge_compact: ComputePipeline,
    /// Appends split-introduced constraints.
    edge_append: ComputePipeline,
    /// Publishes the new counts, or copies the previous generation forward.
    commit: ComputePipeline,
}

impl ClothTopologyRebuild {
    /// Compiles the topology rebuild kernels on `ctx`.
    #[must_use]
    pub fn new(ctx: &GpuContext) -> ClothTopologyRebuild {
        let device = ctx.device();
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_cloth_topology"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/cloth_topology.wgsl").into()),
        });
        let read = BufferBindingType::Storage { read_only: true };
        let write = BufferBindingType::Storage { read_only: false };

        let table_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_cloth_topology_table_layout"),
            entries: &[
                buffer_entry(0, write),
                buffer_entry(1, read),
                buffer_entry(2, read),
                buffer_entry(3, write),
                buffer_entry(4, write),
                buffer_entry(5, write),
                buffer_entry(6, write),
            ],
        });
        let forward_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_cloth_topology_forward_layout"),
            entries: &[
                buffer_entry(0, write),
                buffer_entry(1, write),
                buffer_entry(2, read),
                buffer_entry(3, read),
                buffer_entry(4, write),
                buffer_entry(5, write),
            ],
        });
        let input_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism_cloth_topology_input_layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, read),
                buffer_entry(2, read),
                buffer_entry(3, read),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("prism_cloth_topology_pipeline_layout"),
            bind_group_layouts: &[
                Some(&table_layout),
                Some(&forward_layout),
                Some(&input_layout),
            ],
            immediate_size: 0,
        });
        let pipeline = |label: &str, entry_point: &str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        ClothTopologyRebuild {
            validate_records: pipeline("prism_cloth_topology_validate_records", "validate_records"),
            edge_mark: pipeline("prism_cloth_topology_edge_mark", "edge_mark"),
            mark_vertices: pipeline("prism_cloth_topology_mark_vertices", "mark_vertices"),
            validate_capacity: pipeline(
                "prism_cloth_topology_validate_capacity",
                "validate_capacity",
            ),
            vertex_compact: pipeline("prism_cloth_topology_vertex_compact", "vertex_compact"),
            split_copy: pipeline("prism_cloth_topology_split_copy", "split_copy"),
            edge_compact: pipeline("prism_cloth_topology_edge_compact", "edge_compact"),
            edge_append: pipeline("prism_cloth_topology_edge_append", "edge_append"),
            commit: pipeline("prism_cloth_topology_commit", "commit"),
            table_layout,
            forward_layout,
            input_layout,
            module,
        }
    }
}

/// One table generation: the particle table and the edge table.
struct TableSet {
    /// Particle payloads, `plan.vertex_table_capacity` entries.
    vertices: Buffer,
    /// Distance constraints, `plan.edge_table_capacity` entries.
    edges: Buffer,
}

/// The resident cloth topology, rebuilt on the device after every tear event.
///
/// Construct one with [`ClothTopologyResident::new`], feed it the tear flags a
/// [`GpuClothTearing`](super::GpuClothTearing) pass published, and record the
/// rebuild into the same encoder. Both table generations live on the device and
/// alternate, so a rebuild never re-uploads a table and never reads one back.
pub struct ClothTopologyResident {
    /// The admission-checked capacities and buffer accounting.
    plan: TopologyPlan,
    /// The compiled rebuild passes.
    rebuild: ClothTopologyRebuild,
    /// Scan host orchestration for the two compaction scans.
    scan: GpuScan,
    /// The two alternating table generations; `front` is the current one.
    sets: [TableSet; 2],
    /// `@group(0)` per *direction*: index `i` reads `sets[i]` and writes
    /// `sets[1 - i]`. A table generation cannot be both the read and the write
    /// binding of one group, so the pair is baked into the bind group.
    table_binds: [BindGroup; 2],
    /// Index of the current generation in `sets`.
    front: usize,
    /// Published counters, shared by both generations.
    counts: Buffer,
    /// Old particle slot → dense slot.
    vertex_forward: Buffer,
    /// Old edge slot → dense slot.
    edge_forward: Buffer,
    /// Per-edge survivor flags, rewritten every rebuild.
    edge_keep: Buffer,
    /// Scan input and, afterwards, the per-edge exclusive scan.
    edge_scan: Buffer,
    /// Per-particle liveness marks (atomic), cleared every rebuild.
    vertex_mark: Buffer,
    /// Scan input and, afterwards, the per-particle exclusive scan.
    vertex_scan: Buffer,
    /// The surviving-edge total, copied out of the scan pyramid.
    edge_total: Buffer,
    /// The live-particle total, copied out of the scan pyramid.
    vertex_total: Buffer,
    /// `@group(1)`: the scan, forward, and total buffers.
    forward_bind: BindGroup,
    /// Scan levels recorded by the newest rebuild; their buffers must outlive
    /// the encoder that referenced them.
    scan_keepalive: Vec<ScanLevels>,
    /// The epoch of the newest rebuild attempt.
    version: u32,
    /// Device→host waits this resident has performed.
    syncs: AtomicU64,
    /// The last counters the host observed.
    observed: TopologyCounts,
}

impl ClothTopologyResident {
    /// Uploads `vertices`/`edges` as generation 0 and compiles the passes.
    ///
    /// `vertices` and `edges` are the live prefix of each table, in slot order;
    /// they must fit the authored capacities of `plan`, and every edge must name
    /// two distinct particles inside `vertices` with a finite, non-degenerate
    /// rest length and a finite, non-negative compliance. Anything else is a
    /// typed [`TopologyError`], never a clamp: a renumbering cannot repair a
    /// malformed constraint, so accepting one would corrupt every later
    /// generation.
    ///
    /// # Errors
    ///
    /// Returns the first violated [`TopologyError`], checked in table order.
    pub fn new(
        ctx: &GpuContext,
        plan: &TopologyPlan,
        vertices: &[TopologyVertex],
        edges: &[TopologyEdge],
    ) -> Result<Self, TopologyError> {
        let plan = *plan;
        if vertices.len() > plan.vertex_capacity() {
            return Err(TopologyError::CapacityTooLarge {
                table: "particle",
                requested: vertices.len(),
                limit: plan.vertex_capacity(),
            });
        }
        if edges.len() > plan.edge_capacity() {
            return Err(TopologyError::CapacityTooLarge {
                table: "edge",
                requested: edges.len(),
                limit: plan.edge_capacity(),
            });
        }
        for (index, edge) in edges.iter().enumerate() {
            for endpoint in [edge.a, edge.b] {
                if endpoint as usize >= vertices.len() {
                    return Err(TopologyError::EdgeEndpointOutOfRange {
                        index,
                        endpoint,
                        vertex_count: vertices.len(),
                    });
                }
            }
            if edge.a == edge.b {
                return Err(TopologyError::SelfEdge { index });
            }
            if !(edge.rest_length.is_finite() && edge.rest_length > EPS_REST) {
                return Err(TopologyError::DegenerateRest {
                    index,
                    rest_length: edge.rest_length,
                });
            }
            if !(edge.compliance.is_finite() && edge.compliance >= 0.0) {
                return Err(TopologyError::InvalidCompliance {
                    index,
                    compliance: edge.compliance,
                });
            }
        }

        let device = ctx.device();
        let vertex_table_capacity = plan.vertex_table_capacity();
        let edge_table_capacity = plan.edge_table_capacity();
        let rebuild = ClothTopologyRebuild::new(ctx);

        let counts = storage(device, "prism_cloth_topology_counts", (TOPOLOGY_COUNT_SLOTS * 4) as u64);
        let vertex_forward = storage(
            device,
            "prism_cloth_topology_vertex_forward",
            (vertex_table_capacity * 4) as u64,
        );
        let edge_forward = storage(
            device,
            "prism_cloth_topology_edge_forward",
            (edge_table_capacity * 4) as u64,
        );
        let edge_keep = storage(
            device,
            "prism_cloth_topology_edge_keep",
            (edge_table_capacity * 4) as u64,
        );
        let edge_scan = storage(
            device,
            "prism_cloth_topology_edge_scan",
            (edge_table_capacity * 4) as u64,
        );
        let vertex_mark = storage(
            device,
            "prism_cloth_topology_vertex_mark",
            (vertex_table_capacity * 4) as u64,
        );
        let vertex_scan = storage(
            device,
            "prism_cloth_topology_vertex_scan",
            (vertex_table_capacity * 4) as u64,
        );
        let edge_total = storage(device, "prism_cloth_topology_edge_total", 4);
        let vertex_total = storage(device, "prism_cloth_topology_vertex_total", 4);

        // Generation 0 is a rebuild that has not run yet: the identity maps are
        // the only honest description of it, and an aborted first rebuild must
        // not leave a map that claims every slot maps to zero.
        let mut identity_vertices: Vec<u32> = vec![DEAD; vertex_table_capacity];
        for (slot, entry) in identity_vertices.iter_mut().enumerate().take(vertices.len()) {
            *entry = u32::try_from(slot).unwrap_or(DEAD);
        }
        let mut identity_edges: Vec<u32> = vec![DEAD; edge_table_capacity];
        for (slot, entry) in identity_edges.iter_mut().enumerate().take(edges.len()) {
            *entry = u32::try_from(slot).unwrap_or(DEAD);
        }
        let queue = ctx.queue();
        queue.write_buffer(&vertex_forward, 0, bytemuck::cast_slice(&identity_vertices));
        queue.write_buffer(&edge_forward, 0, bytemuck::cast_slice(&identity_edges));

        let observed = TopologyCounts {
            live_vertices: u32::try_from(vertices.len()).unwrap_or(u32::MAX),
            live_edges: u32::try_from(edges.len()).unwrap_or(u32::MAX),
            dropped_edges: 0,
            splits: 0,
            appends: 0,
            version: 0,
            reject_reason: 0,
            reject_detail: 0,
        };
        queue.write_buffer(&counts, 0, bytemuck::cast_slice(&observed.as_words()));

        let padded_vertices = pad_table(vertices, vertex_table_capacity);
        let padded_edges = pad_table(edges, edge_table_capacity);
        let forward_bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism_cloth_topology_forward_bind"),
            layout: &rebuild.forward_layout,
            entries: &[
                entry(0, &edge_scan),
                entry(1, &vertex_scan),
                entry(2, &edge_total),
                entry(3, &vertex_total),
                entry(4, &vertex_forward),
                entry(5, &edge_forward),
            ],
        });
        let init = |label: &str, vertices: &[TopologyVertex], edges: &[TopologyEdge]| {
            let vertex_buf = storage(device, label, plan.vertex_table_bytes());
            let edge_buf = storage(device, label, plan.edge_table_bytes());
            queue.write_buffer(&vertex_buf, 0, bytemuck::cast_slice(vertices));
            queue.write_buffer(&edge_buf, 0, bytemuck::cast_slice(edges));
            TableSet {
                vertices: vertex_buf,
                edges: edge_buf,
            }
        };
        let sets = [
            init("prism_cloth_topology_table_a", &padded_vertices, &padded_edges),
            init("prism_cloth_topology_table_b", &padded_vertices, &padded_edges),
        ];
        let table_binds = [
            table_bind(
                device,
                &rebuild.table_layout,
                &counts,
                (&sets[0].vertices, &sets[0].edges),
                (&sets[1].vertices, &sets[1].edges),
                (&edge_keep, &vertex_mark),
            ),
            table_bind(
                device,
                &rebuild.table_layout,
                &counts,
                (&sets[1].vertices, &sets[1].edges),
                (&sets[0].vertices, &sets[0].edges),
                (&edge_keep, &vertex_mark),
            ),
        ];

        Ok(Self {
            plan,
            rebuild,
            scan: GpuScan::new(ctx),
            sets,
            table_binds,
            front: 0,
            counts,
            vertex_forward,
            edge_forward,
            edge_keep,
            edge_scan,
            vertex_mark,
            vertex_scan,
            edge_total,
            vertex_total,
            forward_bind,
            scan_keepalive: Vec::new(),
            version: 0,
            syncs: AtomicU64::new(0),
            observed,
        })
    }

    /// The capacities this resident was built for.
    #[must_use]
    pub fn plan(&self) -> TopologyPlan {
        self.plan
    }

    /// The epoch of the newest rebuild attempt.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Device→host waits this resident has performed.
    ///
    /// Scoped on purpose: [`Self::record`] never increments it, so
    /// `sync_count()` staying at zero across a step is proof that the mutation
    /// path performed no readback. Both [`Self::read_counts`] and
    /// [`Self::read_snapshot`] increment it exactly once per published
    /// round-trip.
    #[must_use]
    pub fn sync_count(&self) -> u64 {
        self.syncs.load(Ordering::Relaxed)
    }

    /// The counters as of the last observation the host made.
    ///
    /// This is the constructor's view or the result of the newest
    /// [`Self::read_counts`] — it is *not* a readback. Use it for sizing and
    /// diagnostics, never as evidence about a rebuild the host has not observed.
    #[must_use]
    pub fn observed_counts(&self) -> TopologyCounts {
        self.observed
    }

    /// Records the rebuild into `encoder` and returns the new generation.
    ///
    /// The caller submits `encoder` before the next call: the rebuild reads the
    /// front generation, which only exists once the previous encoder has run.
    ///
    /// # Errors
    ///
    /// Returns a typed [`TopologyError`] for every record the host can judge
    /// without device state — and records no dispatch at all in that case, so a
    /// refused rebuild publishes nothing and consumes no epoch. Refusals that
    /// need the live counts (a split of a deleted particle, a rebuild that would
    /// overflow a table, a tear-flag buffer that is too short) happen on the
    /// device and are reported in the counters instead; see
    /// [`TopologyCounts::rejection`].
    pub fn record(
        &mut self,
        ctx: &GpuContext,
        encoder: &mut CommandEncoder,
        input: TopologyInput<'_>,
    ) -> Result<TopologyTables, TopologyError> {
        self.admit(&input)?;
        self.version = self.version.wrapping_add(1);

        let device = ctx.device();
        let plan = self.plan;
        let vertex_table_capacity = plan.vertex_table_capacity();
        let edge_table_capacity = plan.edge_table_capacity();
        let edge_flag_bytes = (edge_table_capacity * 4) as u64;

        // The epoch is published before the submit, so the counter block never
        // disagrees with the host about which generation is current. The tallies
        // and the rejection word start empty; the live counts stay, because they
        // describe the generation this rebuild reads.
        ctx.queue().write_buffer(
            &self.counts,
            (COUNT_VERSION_SLOT * 4) as u64,
            &self.version.to_le_bytes(),
        );
        encoder.clear_buffer(
            &self.counts,
            (COUNT_TALLY_FIRST * 4) as u64,
            Some((COUNT_TALLY_SLOTS * 4) as u64),
        );
        encoder.clear_buffer(
            &self.counts,
            (COUNT_REJECT_FIRST * 4) as u64,
            Some((COUNT_REJECT_SLOTS * 4) as u64),
        );
        encoder.clear_buffer(&self.vertex_mark, 0, Some((vertex_table_capacity * 4) as u64));

        let params = Params {
            vertex_table_capacity: u32::try_from(vertex_table_capacity).unwrap_or(u32::MAX),
            edge_table_capacity: u32::try_from(edge_table_capacity).unwrap_or(u32::MAX),
            split_count: u32::try_from(input.splits.len()).unwrap_or(u32::MAX),
            append_count: u32::try_from(input.appends.len()).unwrap_or(u32::MAX),
            tear_flag_capacity: u32::try_from(input.tear_flags.size() / 4).unwrap_or(u32::MAX),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let params_buf = buffer::uniform(device, "prism_cloth_topology_params", &params);
        let splits = pad_records(input.splits);
        let appends = pad_records(input.appends);
        let splits_buf = buffer::storage_read(device, "prism_cloth_topology_splits", &splits);
        let appends_buf = buffer::storage_read(device, "prism_cloth_topology_appends", &appends);
        let input_bind = device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism_cloth_topology_input_bind"),
            layout: &self.rebuild.input_layout,
            entries: &[
                entry(0, &params_buf),
                entry(1, input.tear_flags),
                entry(2, &splits_buf),
                entry(3, &appends_buf),
            ],
        });

        let front = self.front;
        let back = 1 - front;
        // Index `front` reads the current generation and writes the other one.
        let table_bind = &self.table_binds[front];

        // 1. Records the host cannot judge (dead sources/endpoints, a short flag
        //    buffer) are refused first, so the mutating passes see a decision.
        {
            let mut pass = begin(encoder, "prism_cloth_topology_validate_records");
            stage(
                &mut pass,
                &self.rebuild.validate_records,
                [table_bind, &self.forward_bind, &input_bind],
                max(input.splits.len(), input.appends.len()),
            );
        }

        // 2. Survivor flags, then the edge scan.
        {
            let mut pass = begin(encoder, "prism_cloth_topology_edge_mark");
            stage(
                &mut pass,
                &self.rebuild.edge_mark,
                [table_bind, &self.forward_bind, &input_bind],
                edge_table_capacity,
            );
        }
        encoder.copy_buffer_to_buffer(&self.edge_keep, 0, &self.edge_scan, 0, edge_flag_bytes);

        let edge_scan = self
            .scan
            .record_scan(device, encoder, self.edge_scan.clone(), edge_table_capacity);
        encoder.copy_buffer_to_buffer(edge_scan.total(), 0, &self.edge_total, 0, 4);

        // 3. Liveness marks, then the particle scan. The marks cover the append
        //    endpoints too, which is what keeps an appended constraint's particle
        //    from being compacted away underneath it.
        {
            let mut pass = begin(encoder, "prism_cloth_topology_mark_vertices");
            stage(
                &mut pass,
                &self.rebuild.mark_vertices,
                [table_bind, &self.forward_bind, &input_bind],
                edge_table_capacity,
            );
        }
        encoder.copy_buffer_to_buffer(
            &self.vertex_mark,
            0,
            &self.vertex_scan,
            0,
            (vertex_table_capacity * 4) as u64,
        );

        let vertex_scan = self
            .scan
            .record_scan(device, encoder, self.vertex_scan.clone(), vertex_table_capacity);
        encoder.copy_buffer_to_buffer(vertex_scan.total(), 0, &self.vertex_total, 0, 4);

        // 4. Both totals are known now, so the capacity refusals can be decided
        //    before a single table slot is written.
        {
            let mut pass = begin(encoder, "prism_cloth_topology_validate_capacity");
            stage(
                &mut pass,
                &self.rebuild.validate_capacity,
                [table_bind, &self.forward_bind, &input_bind],
                1,
            );
        }

        // 5. The mutating passes; each returns immediately when rejected, and
        //    `commit` then republishes the previous generation verbatim.
        for (label, pipeline, count) in [
            (
                "prism_cloth_topology_vertex_compact",
                &self.rebuild.vertex_compact,
                vertex_table_capacity,
            ),
            (
                "prism_cloth_topology_split_copy",
                &self.rebuild.split_copy,
                input.splits.len(),
            ),
            (
                "prism_cloth_topology_edge_compact",
                &self.rebuild.edge_compact,
                edge_table_capacity,
            ),
            (
                "prism_cloth_topology_edge_append",
                &self.rebuild.edge_append,
                input.appends.len(),
            ),
            (
                "prism_cloth_topology_commit",
                &self.rebuild.commit,
                max(vertex_table_capacity, edge_table_capacity),
            ),
        ] {
            let mut pass = begin(encoder, label);
            stage(
                &mut pass,
                pipeline,
                [table_bind, &self.forward_bind, &input_bind],
                count,
            );
        }

        self.scan_keepalive.clear();
        self.scan_keepalive.push(edge_scan);
        self.scan_keepalive.push(vertex_scan);
        self.front = back;

        Ok(TopologyTables {
            vertices: self.sets[back].vertices.clone(),
            edges: self.sets[back].edges.clone(),
            vertex_forward: self.vertex_forward.clone(),
            edge_forward: self.edge_forward.clone(),
            counts: self.counts.clone(),
            version: self.version,
        })
    }

    /// Reads the counter block back, costing one device→host wait.
    #[must_use]
    pub fn read_counts(&mut self, ctx: &GpuContext) -> TopologyCounts {
        self.syncs.fetch_add(1, Ordering::Relaxed);
        let device = ctx.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("prism_cloth_topology_read_counts"),
        });
        let stage = buffer::staging(device, "prism_cloth_topology_counts_stage", 32);
        buffer::copy(&mut encoder, &self.counts, &stage, 32);
        ctx.queue().submit([encoder.finish()]);
        let words = buffer::read_back::<u32>(ctx, &stage);
        self.observed = TopologyCounts::from_words(&words);
        self.observed
    }

    /// Reads the counters and both live tables back, costing one round-trip.
    ///
    /// The tables are truncated to the live counts reported by the same
    /// readback, so the snapshot is a consistent view of one generation even
    /// though it spans five buffers. The forward maps are always full-table,
    /// with `DEAD` in every slot that did not survive.
    #[must_use]
    pub fn read_snapshot(&mut self, ctx: &GpuContext) -> TopologySnapshot {
        self.syncs.fetch_add(1, Ordering::Relaxed);
        let device = ctx.device();
        let plan = self.plan;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("prism_cloth_topology_read_snapshot"),
        });
        let counts_stage = buffer::staging(device, "prism_cloth_topology_counts_stage", 32);
        let vertex_bytes = plan.vertex_table_bytes();
        let edge_bytes = plan.edge_table_bytes();
        let vertex_map_bytes = (plan.vertex_table_capacity() * 4) as u64;
        let edge_map_bytes = (plan.edge_table_capacity() * 4) as u64;
        let vertices_stage =
            buffer::staging(device, "prism_cloth_topology_vertices_stage", vertex_bytes);
        let edges_stage = buffer::staging(device, "prism_cloth_topology_edges_stage", edge_bytes);
        let vertex_map_stage =
            buffer::staging(device, "prism_cloth_topology_vertex_map_stage", vertex_map_bytes);
        let edge_map_stage =
            buffer::staging(device, "prism_cloth_topology_edge_map_stage", edge_map_bytes);

        buffer::copy(&mut encoder, &self.counts, &counts_stage, 32);
        buffer::copy(
            &mut encoder,
            &self.sets[self.front].vertices,
            &vertices_stage,
            vertex_bytes,
        );
        buffer::copy(
            &mut encoder,
            &self.sets[self.front].edges,
            &edges_stage,
            edge_bytes,
        );
        buffer::copy(
            &mut encoder,
            &self.vertex_forward,
            &vertex_map_stage,
            vertex_map_bytes,
        );
        buffer::copy(
            &mut encoder,
            &self.edge_forward,
            &edge_map_stage,
            edge_map_bytes,
        );
        ctx.queue().submit([encoder.finish()]);

        self.observed = TopologyCounts::from_words(&buffer::read_back::<u32>(ctx, &counts_stage));
        let mut vertices = buffer::read_back::<TopologyVertex>(ctx, &vertices_stage);
        let mut edges = buffer::read_back::<TopologyEdge>(ctx, &edges_stage);
        vertices.truncate(self.observed.live_vertices as usize);
        edges.truncate(self.observed.live_edges as usize);
        TopologySnapshot {
            counts: self.observed,
            vertices,
            edges,
            vertex_forward: buffer::read_back::<u32>(ctx, &vertex_map_stage),
            edge_forward: buffer::read_back::<u32>(ctx, &edge_map_stage),
        }
    }

    /// Host-side admission: everything decidable without device state.
    fn admit(&self, input: &TopologyInput<'_>) -> Result<(), TopologyError> {
        let plan = self.plan;
        if input.splits.len() > plan.split_capacity() {
            return Err(TopologyError::TooManySplits {
                count: input.splits.len(),
                capacity: plan.split_capacity(),
            });
        }
        if input.appends.len() > plan.append_capacity() {
            return Err(TopologyError::TooManyAppends {
                count: input.appends.len(),
                capacity: plan.append_capacity(),
            });
        }
        if input.tear_flags.size() < 4 {
            return Err(TopologyError::BackingBufferTooSmall {
                buffer: "tear flags",
                requested: 4,
                actual: input.tear_flags.size(),
            });
        }

        let vertex_table_capacity = plan.vertex_table_capacity();
        for (index, split) in input.splits.iter().enumerate() {
            if split.source as usize >= vertex_table_capacity {
                return Err(TopologyError::SplitOutOfRange {
                    index,
                    source: split.source,
                    vertex_table_capacity,
                });
            }
        }
        // Two splits of the same particle would create two duplicates of one
        // slot, so the second has no well-defined source payload.
        let mut by_source: Vec<usize> = (0..input.splits.len()).collect();
        by_source.sort_unstable_by_key(|&index| input.splits[index].source);
        for pair in by_source.windows(2) {
            let [first, second] = [pair[0], pair[1]];
            if input.splits[first].source == input.splits[second].source {
                return Err(TopologyError::DuplicateSplit {
                    index: max(first, second),
                    source: input.splits[first].source,
                });
            }
        }

        for (index, append) in input.appends.iter().enumerate() {
            for endpoint in [append.a, append.b] {
                match split_ordinal(endpoint) {
                    Some(ordinal) => {
                        if ordinal as usize >= input.splits.len() {
                            return Err(TopologyError::AppendSplitOrdinalOutOfRange {
                                index,
                                endpoint,
                                split_count: input.splits.len(),
                            });
                        }
                    }
                    None => {
                        if endpoint as usize >= vertex_table_capacity {
                            return Err(TopologyError::AppendEndpointOutOfRange {
                                index,
                                endpoint,
                                vertex_table_capacity,
                            });
                        }
                    }
                }
            }
            if append.a == append.b {
                return Err(TopologyError::SelfEdge { index });
            }
            if !(append.rest_length.is_finite() && append.rest_length > EPS_REST) {
                return Err(TopologyError::AppendDegenerateRest {
                    index,
                    rest_length: append.rest_length,
                });
            }
            if !(append.compliance.is_finite() && append.compliance >= 0.0) {
                return Err(TopologyError::AppendInvalidCompliance {
                    index,
                    compliance: append.compliance,
                });
            }
        }
        Ok(())
    }
}

/// Allocates a zeroed storage table.
fn storage(device: &Device, label: &str, len_bytes: u64) -> Buffer {
    buffer::storage_rw_zeroed(device, label, len_bytes)
}

/// Builds the `@group(0)` bind group for one rebuild direction.
///
/// `inputs` is the generation being read, `outputs` the one being written, and
/// `scratch` the shared flags (`edge_keep`, `vertex_mark`).
fn table_bind(
    device: &Device,
    layout: &BindGroupLayout,
    counts: &Buffer,
    inputs: (&Buffer, &Buffer),
    outputs: (&Buffer, &Buffer),
    scratch: (&Buffer, &Buffer),
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("prism_cloth_topology_table_bind"),
        layout,
        entries: &[
            entry(0, counts),
            entry(1, inputs.0),
            entry(2, inputs.1),
            entry(3, outputs.0),
            entry(4, outputs.1),
            entry(5, scratch.0),
            entry(6, scratch.1),
        ],
    })
}

/// Copies `values` into a table of `capacity` slots, default-filling the tail.
fn pad_table<T: Copy + Default>(values: &[T], capacity: usize) -> Vec<T> {
    let mut table = vec![T::default(); capacity];
    table[..values.len()].copy_from_slice(values);
    table
}

/// Copies the records, substituting one default when there are none.
///
/// `wgpu` cannot create an empty buffer and a zero-count dispatch still needs a
/// valid binding, so an empty record list binds a single unused element.
fn pad_records<T: Copy + Default>(records: &[T]) -> Vec<T> {
    if records.is_empty() {
        vec![T::default()]
    } else {
        records.to_vec()
    }
}

/// Begins one compute pass for a single stage of the rebuild.
fn begin<'a>(encoder: &'a mut CommandEncoder, label: &str) -> ComputePass<'a> {
    encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    })
}

/// Binds the three groups and dispatches `count` lanes, rounded up to whole
/// workgroups and never zero.
fn stage(
    pass: &mut ComputePass<'_>,
    pipeline: &ComputePipeline,
    binds: [&BindGroup; 3],
    count: usize,
) {
    pass.set_pipeline(pipeline);
    for (group, bind) in binds.iter().enumerate() {
        pass.set_bind_group(u32::try_from(group).unwrap_or(0), *bind, &[]);
    }
    let workgroups = u32::try_from(count.div_ceil(TOPOLOGY_WORKGROUP))
        .unwrap_or(u32::MAX)
        .max(1);
    pass.dispatch_workgroups(workgroups, 1, 1);
}
