//! The resident, device-stepped rigid world.
//!
//! Everything on the step path is scheduled by this module but *executed* — and,
//! where it matters, *sized* — on the device: the broad-phase histogram scan
//! decides where each owner leaf's pairs land, the pair count decides how many
//! narrow-phase workgroups run, and the incidence histograms decide the order in
//! which each body sums its contact impulses. The host writes no simulation state
//! after construction and reads none during a step.
//!
//! # Buffer ownership
//!
//! | buffer | owner | notes |
//! | --- | --- | --- |
//! | bodies, wake flags, counters | this module | one upload at construction |
//! | manifolds (parity pair), impulses | this module | warm start across frames |
//! | aabb min/max, children, parents, node bounds, sorted indices | [`GpuResidentLbvh`] | built once, refit in place |
//! | leaf/body histograms, incidence slab | this module | rewritten per frame |
//! | dispatch arguments | this module | written by the device, read by indirect dispatches |
//! | metrics staging (3 slots) | this module | asynchronous ring |
//!
//! The hierarchy is built once, host-side, from the initial boxes and then
//! refined incrementally: `update_aabb` rewrites the primitive boxes in original
//! order from the integrated poses, `clear_bounds` retires the interior nodes,
//! and `build_bounds` climbs back to fill them. That is the refit path of
//! [`GpuBvhRefit`](crate::bvh::GpuBvhRefit), re-recorded against this world's own
//! bind groups so the boxes never leave the device.
//!
//! # Failure model
//!
//! Two things can go wrong at run time, and neither may produce a silently
//! truncated solve. If the broad phase emits more pairs than the buffer holds, or
//! the incidence slab overflows, or a pair has no exact analytic manifold, the
//! kernel sets a bit in the counter block instead of writing out of bounds.
//! [`GpuResidentRigidWorld::step`] drains that counter block asynchronously at the
//! top of every frame; the first frame reporting a fault latches the world into a
//! poisoned state ([`ResidentRigidError::WorldPoisoned`]) and every later step and
//! readback refuses to run. Recovery means rebuilding with a larger capacity or a
//! supported scene: the poisoned world's body state is not a valid simulation.
//!
//! Device-level failures are separate from those scene faults and are reported
//! as [`ResidentRigidError::DeviceFault`]: a lost adapter, a refused allocation,
//! or a wait the host could not complete. Both host-observed sites — the drained
//! metrics ring and the body readback — return the typed
//! [`GpuFault`](crate::context::GpuFault) the context latched, tagged with the
//! pass that observed it, and the world refuses every later step because the
//! per-frame submission state is unknowable. No buffer is re-created and no
//! partially-solved frame is continued; recovery means rebuilding from
//! `CPU`-authoritative state on a fresh context.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoder, CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline,
    ComputePipelineDescriptor, Device, MapMode, PipelineCompilationOptions, PipelineLayout,
    PipelineLayoutDescriptor, Queue, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages,
};

use crate::buffer;
use crate::bvh::{Aabb, GpuLbvh, GpuResidentLbvh};
use crate::context::{GpuContext, GpuFault};
use crate::xpbd::SoftParams;

use super::error::{LatchedFailure, ResidentRigidError};
use super::instance::{
    validate_instance_mappings, ResidentInstanceBuffer, ResidentInstanceMapping,
    ResidentInstanceRow, INSTANCE_LAYOUT_VERSION, INSTANCE_ROW_BYTES, INSTANCE_ROW_NONE,
};
use super::joint::{
    articulation_lists, check_body_range, pack_joint_from_poses, pack_joints,
    validate_joint_geometry, ResidentJoint, ResidentJointDamping, ResidentJointHandle,
    ResidentJointSnapshot, ISLAND_NONE,
};
use super::layout::{
    GpuBody, GpuImpulse, GpuJoint, GpuJointImpulse, GpuManifold, GpuParams, COUNTER_ARRAY_LEN,
    JOINT_KIND_DEAD, MAX_POINTS,
};
use super::scene::{ResidentBody, ResidentShape, ResidentWorldConfig};
use super::{
    pair_is_supported, validate_scene_with_joints, FLAG_DYNAMIC, SHAPE_BOX, SHAPE_CAPSULE,
    SHAPE_HALFSPACE, SHAPE_SPHERE,
};

/// Workgroup size of every resident kernel, matching `@workgroup_size(64)`.
const WORKGROUP: u32 = 64;

/// Byte offset of the `counts` lane in [`GpuParams`].
///
/// A body mutation rewrites it in place; the layout is `gravity, damping, soft,
/// counts`, so the offset is three `vec4`s rather than a magic 48.
const PARAMS_COUNTS_OFFSET: u64 = core::mem::offset_of!(GpuParams, counts) as u64;

/// Extent of the inverted box a spare or retired body slot carries.
///
/// The hierarchy's leaf set is fixed at the body *slot* count, so every spare slot
/// owns a leaf and has to be given a box at construction. An inverted box is the
/// right placeholder: `overlaps` rejects it against every real box, the bounds
/// refit takes a component-wise min/max so it contributes nothing to any ancestor,
/// and a subtree of nothing but spare slots stays the cleared identity. It must
/// match the retired branch of `update_aabb` in `resident_rigid_step.wgsl`.
pub(crate) const RETIRED_EXTENT: f32 = 3.0e38;

/// How far the region a removal probes for resting neighbours is grown.
///
/// Two cells of the default slop: a body that was resting on the departing one
/// touched it to within the solver's own tolerance, so a box that overlaps only
/// inside this margin was still in contact.
const WAKE_MARGIN: f32 = 0.05;

/// The inverted box a spare or retired body slot carries.
fn retired_box() -> Aabb {
    Aabb::new(Vec3::splat(RETIRED_EXTENT), Vec3::splat(-RETIRED_EXTENT))
}

/// Largest workgroup count this device class accepts along one dimension; must
/// match `MAX_GROUPS` in `resident_rigid_args.wgsl`.
const MAX_GROUPS_PER_DIM: u32 = 65_535;

/// Elements one scan workgroup covers, matching `BLOCK` in `scan.wgsl`.
const SCAN_BLOCK: usize = 512;

/// Bytes per resident body.
const BODY_BYTES: u64 = size_of::<GpuBody>() as u64;

/// Bytes per applied-impulse slot.
const IMPULSE_BYTES: u64 = 48;

/// Bytes per contact manifold.
const MANIFOLD_BYTES: u64 = 304;

/// Bytes of the device-written counter block.
const COUNTER_BYTES: u64 = (COUNTER_ARRAY_LEN * 4) as u64;

/// Bytes of one indirect dispatch-argument block.
const ARGS_BYTES: u64 = 4 * 4;

/// Argument blocks the joint stage's gate writes: one for the joint-slot
/// dispatches, one for the per-body dispatches, then one per joint row scan
/// level.
const JOINT_ARGS_LEVELS: usize = 8;

/// Bytes of the joint stage's indirect argument block, matching `MAX_SCAN_LEVELS`
/// in `resident_rigid_joint_args.wgsl`. Eight levels cover `512^8` elements, which
/// is far past any `u32` body capacity, so a real chain never truncates.
const JOINT_ARGS_BYTES: u64 = 2 * ARGS_BYTES + 4 * JOINT_ARGS_LEVELS as u64;

/// Bytes of the joint gate mirror copied into the metrics ring: the joint-slot
/// block, the per-body block, and the row scan's first level.
const JOINT_GATE_BYTES: u64 = 3 * ARGS_BYTES;

/// Rows a joint contributes to the per-body row table, matching `MAX_ROWS` in
/// `resident_rigid_joint.wgsl`. The row index is packed into four bits, so this
/// may not exceed 16.
const JOINT_ROWS: u32 = 8;

/// Bytes per packed joint table slot.
const JOINT_BYTES: u64 = size_of::<GpuJoint>() as u64;

/// Byte offset of a joint slot's kind tag (`ab.z`) within [`GpuJoint`].
///
/// Retiring a slot is a four-byte write at this offset: it is the only field any
/// kernel branches on before it touches a counter, so stamping it makes the slot
/// invisible without disturbing the rest of the entry.
const JOINT_KIND_OFFSET: u64 = 2 * 4;

/// Byte offset of a joint's damping coefficient (`limit.w`) within [`GpuJoint`].
const JOINT_DAMPING_OFFSET: u64 = 7 * 16 + 12;

/// Byte offset of a body's quiet timer (`pos.w`) within [`GpuBody`].
///
/// Waking a body clears this alongside `FLAG_ASLEEP`: the timer is how long the
/// body has been at rest, and a body woken with its timer still saturated would
/// be promoted back to sleep on the very next frame, before it had a chance to
/// move. The adoption is the same reason the articulation tick resets it.
const BODY_QUIET_TIMER_OFFSET: u64 = 3 * 4;

/// Bytes per joint impulse slot.
const JOINT_IMPULSE_BYTES: u64 = size_of::<GpuJointImpulse>() as u64;

/// Source of the ids stamped on joint handles.
///
/// The value is process-wide and never reaches the device, so it cannot change a
/// simulation result. It only has to make "this handle belongs to another world"
/// distinguishable from "this handle names a live slot here".
static NEXT_WORLD_ID: AtomicU64 = AtomicU64::new(1);

/// The next unused world id, for a world being constructed.
fn next_world_id() -> u64 {
    NEXT_WORLD_ID.fetch_add(1, Ordering::Relaxed)
}

/// A uniform buffer the host may rewrite with [`Queue::write_buffer`].
///
/// `buffer::uniform` is a write-once buffer: correct for the parameter blocks a
/// frame never edits, wrong for the four a mutation republishes (the body extent
/// in the parameter block, the joint extent in the joint block and the joint-args
/// block, the island and joint counts in the articulation block). Those need
/// `COPY_DST` as well, and only a mutation writes them, so they stay out of the
/// step path exactly like the rest.
fn writable_uniform<T: Pod>(device: &Device, queue: &Queue, label: &str, value: &T) -> Buffer {
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: size_of::<T>() as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(value));
    buffer
}

/// Number of metrics staging slots in the readback ring.
///
/// Three, so a readback can be in flight for two frames while the third is being
/// filled; a slot that is still mapped is skipped rather than awaited, which
/// keeps the ring from ever blocking the step path.
const METRICS_SLOTS: usize = 3;

/// Counter lane holding the number of candidate pairs emitted this frame.
const COUNTER_PAIRS: usize = 0;

/// Counter lane holding the overflow bit set.
const COUNTER_OVERFLOW: usize = 1;

/// Counter lane holding the unsupported-pair count.
const COUNTER_UNSUPPORTED: usize = 2;

/// Counter lane holding the number of contact points resolved this frame.
const COUNTER_POINTS: usize = 3;

/// Counter lane holding the number of warm-started contact points.
const COUNTER_WARM_ADOPTED: usize = 4;

/// Counter lane holding the previous frame's "any body moved" flag.
const COUNTER_MOVED: usize = 5;

/// Counter lane holding whether this frame reused the previous pair set.
const COUNTER_SKIPPED: usize = 6;

/// Counter lane holding the number of publish passes the device has completed.
///
/// Lane 7 is the one lane the `reset_scratch` kernel does not clear — it zeroes
/// lanes `0..7` — so this counter only ever counts up and a host can read "how
/// many frames have been published" without a per-frame write.
const COUNTER_PUBLISHED: usize = 7;

/// Uniform parameters of the publish pass, mirroring `InstanceParams` in
/// `resident_rigid_instance.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct InstanceParams {
    /// `x` body count, `yzw` reserved.
    counts: [u32; 4],
}

/// Uniform parameters of one scan dispatch, mirroring `Params` in `scan.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ScanParams {
    /// Number of elements in the level this dispatch scans.
    n: u32,
    /// Padding to a 16-byte boundary.
    pad0: u32,
    /// Padding to a 16-byte boundary.
    pad1: u32,
    /// Padding to a 16-byte boundary.
    pad2: u32,
}

/// Uniform parameters of the indirect-argument builder, mirroring `ArgsParams`
/// in `resident_rigid_args.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ArgsParams {
    /// Workgroup size of the pass that consumes these arguments.
    workgroup_size: u32,
    /// Largest work-item count that pass's buffers can hold.
    capacity: u32,
    /// Lane of the counter block holding the requested work-item count.
    count_offset: u32,
    /// Padding to a 16-byte boundary.
    pad: u32,
}

/// Uniform parameters of the joint-stage motion gate, mirroring
/// `JointArgsParams` in `resident_rigid_joint_args.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct JointArgsParams {
    /// `(joint slot count, body count, body capacity, movement flag lane)`.
    counts: [u32; 4],
    /// `(joint workgroup size, body workgroup size, scan block width, row scan
    /// level count)`.
    workgroups: [u32; 4],
}

/// Uniform parameters of the articulation stage, mirroring
/// `ArticulationParams` in `resident_rigid_articulation.wgsl`.
///
/// The sleep thresholds are copied from the world parameters rather than shared
/// with them because the articulation kernels bind their own group: the body
/// array and the joint table they need are not part of any existing group that
/// also carries the sleep constants. The configuration is immutable after
/// construction, so the two copies cannot drift.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ArticulationParams {
    /// `(body count, body capacity, island count, joint count)`.
    counts: [u32; 4],
    /// `(frame duration, sleep linear velocity squared, sleep angular velocity
    /// squared, sleep time)`.
    info: [f32; 4],
}

///
/// Uniform parameters of the broad-phase motion gate, mirroring `MotionParams`
/// in `resident_rigid_motion_args.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct MotionParams {
    /// Number of owner leaves the broad phase would cover.
    leaf_count: u32,
    /// Workgroup size of the broad-phase passes reading these arguments.
    workgroup_size: u32,
    /// Lane of the counter block holding the previous frame's movement flag.
    flag_lane: u32,
    /// Padding to a 16-byte boundary.
    pad: u32,
}

/// Uniform parameters of the bounds-clearing pass, mirroring the struct in
/// `bvh_refit_clear.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ClearParams {
    /// Number of interior nodes to retire.
    num_internal: u32,
    /// Padding to a 16-byte boundary.
    pad0: u32,
    /// Padding to a 16-byte boundary.
    pad1: u32,
    /// Padding to a 16-byte boundary.
    pad2: u32,
}

/// Uniform parameters of the bounds-building pass, mirroring `Params` in
/// `bvh_bbox.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BboxParams {
    /// Number of leaf primitives taking part in the refit.
    n: u32,
    /// Number of interior nodes, i.e. the encoded leaf id offset.
    num_internal: u32,
    /// Padding to a 16-byte boundary.
    pad0: u32,
    /// Padding to a 16-byte boundary.
    pad1: u32,
}

/// Uniform parameters of the joint kernels, mirroring `JointParams` in
/// `resident_rigid_joint.wgsl`.
///
/// Every lane is known at construction and never changes: the joint table is
/// immutable, the row budget is derived from it, and the substep time step is
/// fixed by the configuration. This block is therefore written once and read by
/// every joint pass, with no device-side rewrite.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct JointParams {
    /// x joint count, y body count, z row capacity, w rows per joint.
    counts: [u32; 4],
    /// x position-projection factor, yzw reserved.
    info: [f32; 4],
}

/// A handle that names one live body of a world.
///
/// The handle is what [`GpuResidentRigidWorld::add_body`] hands back and what
/// [`GpuResidentRigidWorld::remove_body`] takes. It is deliberately not an
/// index: a removed slot is reused, so a bare index would silently address a
/// different body after the removal. `slot` names the array lane, `generation`
/// changes every time that lane is retired, and `world` identifies the world
/// that minted it — a stale handle and a foreign handle are both rejected with a
/// typed error rather than acting on whatever is in the slot now.
///
/// A handle from [`GpuResidentRigidWorld::body_handle`] is the same value the
/// corresponding `add_body` returned, so an authored body index converts into a
/// handle and back without keeping a side table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResidentBodyHandle {
    /// The array slot this handle names.
    slot: u32,
    /// The generation the slot was at when the handle was minted.
    generation: u32,
    /// The world that minted the handle.
    world: u64,
}

impl ResidentBodyHandle {
    /// The slot this handle names, for diagnostics.
    #[must_use]
    pub const fn slot(&self) -> u32 {
        self.slot
    }

    /// The generation this handle was minted at, for diagnostics.
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// The id of the world that minted this handle, for diagnostics.
    #[must_use]
    pub const fn world(&self) -> u64 {
        self.world
    }

    /// Mints a handle for `slot` at `generation` in `world`.
    pub(crate) const fn new(slot: u32, generation: u32, world: u64) -> Self {
        Self {
            slot,
            generation,
            world,
        }
    }
}

/// A host-side view of one body, as read back by
/// [`GpuResidentRigidWorld::read_bodies`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentBodySnapshot {
    /// World-space centre of mass.
    pub position: Vec3,
    /// World-space orientation.
    pub orientation: Quat,
    /// Linear velocity.
    pub linear_velocity: Vec3,
    /// Angular velocity, in world space.
    pub angular_velocity: Vec3,
    /// Whether the device considers the body asleep at this point.
    pub asleep: bool,
}

/// One contact point a frame built, as read back for diagnosis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentContactPointSnapshot {
    /// Contact anchor in body a's frame.
    pub local_a: Vec3,
    /// Contact anchor in body b's frame.
    pub local_b: Vec3,
    /// Separation at frame start (`-penetration`, negative while overlapping).
    pub base_separation: f32,
    /// Separation re-linearised against the pose the solver last saw.
    pub live_separation: f32,
    /// Penetration depth the narrow phase measured.
    pub penetration: f32,
    /// Accumulated normal and tangent impulse.
    pub impulse: Vec3,
    /// Impulse the last solve pass applied, in world space.
    pub applied: Vec3,
}

/// One contact manifold a frame built, as read back for diagnosis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentContactManifoldSnapshot {
    /// Body index on the a side.
    pub body_a: u32,
    /// Body index on the b side.
    pub body_b: u32,
    /// Point count actually in use.
    pub count: u32,
    /// Contact normal, pointing from body b toward body a.
    pub normal: Vec3,
    /// Friction, restitution and the frame-start approach speed.
    pub material: Vec3,
    /// The points in use.
    pub points: [ResidentContactPointSnapshot; MAX_POINTS],
}

/// One frame's device-measured work counters.
///
/// Produced by the asynchronous metrics ring, so the values describe an earlier
/// frame; [`frame_index`](Self::frame_index) says which. Reading metrics never
/// stalls the pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentMetrics {
    /// Candidate pairs the broad phase emitted.
    pub pairs: u32,
    /// Contact points the narrow phase resolved.
    pub points: u32,
    /// Contact points that adopted last frame's accumulated impulse.
    pub warm_started: u32,
    /// Overflow bits observed this frame (bit 0 pairs, bit 1 incidence).
    pub overflow: u32,
    /// Pairs that had no supported analytic manifold.
    pub unsupported: u32,
    /// One if this frame reused the previous frame's pair set because no body
    /// moved, zero if the broad phase rebuilt it.
    pub skipped: u32,
    /// Workgroup counts the joint stage's own motion gate produced for this
    /// frame: the joint-slot dispatches, the per-body dispatches, and the first
    /// level of the joint row scan. All zero means the joint stage did no work
    /// at all — not one of its passes launched a workgroup — which is the
    /// device-side statement that a settled articulated scene is free.
    pub joint_workgroups: [u32; 3],
    /// Number of instance-transform publish passes the device has completed.
    ///
    /// Zero until the first frame, then advancing by exactly one per frame for a
    /// world that has an instance map authored. It is monotonic across the
    /// world's lifetime — the lane it is copied from is the one lane the frame's
    /// reset does not clear — so a renderer can tell "the table I sampled is
    /// newer than the one I drew last frame" without asking, and without a
    /// readback.
    pub published_revision: u32,
    /// Index of the frame these counters describe.
    pub frame_index: u64,
}

/// State of one metrics staging slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// Ready to receive another counter copy.
    Idle,
    /// A copy and its map request are in flight.
    Mapping,
}

/// One slot of the asynchronous metrics ring.
struct MetricsSlot {
    /// Map-read staging buffer the counter block is copied into.
    staging: Buffer,
    /// Set by the map callback once the copy is visible to the host.
    ready: Arc<AtomicBool>,
    /// Whether this slot is free to be filled again.
    state: SlotState,
    /// Index of the frame whose counters this slot holds.
    frame: u64,
}

/// The asynchronous metrics ring.
struct MetricsRing {
    /// The ring's slots, filled round-robin.
    slots: [MetricsSlot; METRICS_SLOTS],
    /// Index of the next slot to try.
    next: usize,
}

/// A pre-built multi-level exclusive scan over one persistent buffer.
///
/// Built once at world construction: every level's values buffer, its uniform
/// parameter block, and its bind group are allocated up front, so recording a
/// scan is nothing but `set_bind_group` plus a dispatch, twice per level.
struct ScanChain {
    /// Element count per level, coarsest last.
    lens: Vec<usize>,
    /// The scanned values per level; `values[0]` is the caller's buffer.
    values: Vec<Buffer>,
    /// The per-level uniform parameter blocks, kept alive for submission.
    params: Vec<Buffer>,
    /// The per-level bind groups, one fewer than the number of levels.
    binds: Vec<BindGroup>,
}

/// The scan module's level pyramid for `n` elements.
///
/// Mirrors [`crate::scan::gpu`]'s level layout: the input level, one level per
/// `BLOCK`-fold until a level fits in a single block, and one extra level holding
/// the grand total.
fn scan_level_lens(n: usize) -> Vec<usize> {
    let mut lens = vec![n.max(1)];
    while let Some(&last) = lens.last() {
        if last <= SCAN_BLOCK {
            break;
        }
        lens.push(last.div_ceil(SCAN_BLOCK));
    }
    let last = lens.last().copied().unwrap_or(1);
    lens.push(last.div_ceil(SCAN_BLOCK));
    lens
}

impl ScanChain {
    /// Builds the chain over `values0`, which must hold `n` elements.
    fn new(device: &Device, label: &str, values0: Buffer, n: usize) -> ScanChain {
        let lens = scan_level_lens(n);
        let bind_layout = scan_layout(device, &format!("{label}-layout"));

        let mut values = Vec::with_capacity(lens.len());
        values.push(values0);
        for (level, &len) in lens.iter().enumerate().skip(1) {
            values.push(buffer::storage_rw_zeroed(
                device,
                &format!("{label}-level-{level}"),
                (len * size_of::<u32>()) as u64,
            ));
        }

        let mut params = Vec::with_capacity(lens.len());
        for (level, &len) in lens.iter().enumerate() {
            let n = u32::try_from(len).unwrap_or(u32::MAX);
            params.push(buffer::uniform(
                device,
                &format!("{label}-params-{level}"),
                &ScanParams {
                    n,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            ));
        }

        let mut binds = Vec::with_capacity(lens.len().saturating_sub(1));
        for level in 0..lens.len().saturating_sub(1) {
            binds.push(device.create_bind_group(&BindGroupDescriptor {
                label: Some(&format!("{label}-bind-{level}")),
                layout: &bind_layout,
                entries: &[
                    entry(0, &params[level]),
                    entry(1, &values[level]),
                    entry(2, &values[level + 1]),
                ],
            }));
        }

        ScanChain {
            lens,
            values,
            params,
            binds,
        }
    }
}

/// The bind-group layout shared by both scan entry points.
fn scan_layout(device: &Device, label: &str) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            buffer_entry(0, BufferBindingType::Uniform),
            buffer_entry(1, BufferBindingType::Storage { read_only: false }),
            buffer_entry(2, BufferBindingType::Storage { read_only: false }),
        ],
    })
}

/// The bind-group layout every joint kernel shares.
///
/// One uniform block plus eight storage buffers: bodies, the joint table, the
/// accumulated impulse, the per-row applied impulse, the row table, its offsets,
/// its fill cursors and the per-body joint fanout. The bodies buffer is the same
/// one the contact group binds; binding it twice is how the joint passes read and
/// write the velocities the contact passes just updated without the two groups
/// having to know about each other.
fn joint_layout(device: &Device, label: &str) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            buffer_entry(0, BufferBindingType::Uniform),
            buffer_entry(1, BufferBindingType::Storage { read_only: false }),
            buffer_entry(2, BufferBindingType::Storage { read_only: true }),
            buffer_entry(3, BufferBindingType::Storage { read_only: false }),
            buffer_entry(4, BufferBindingType::Storage { read_only: false }),
            buffer_entry(5, BufferBindingType::Storage { read_only: false }),
            buffer_entry(6, BufferBindingType::Storage { read_only: false }),
            buffer_entry(7, BufferBindingType::Storage { read_only: false }),
            buffer_entry(8, BufferBindingType::Storage { read_only: false }),
        ],
    })
}

/// The bind-group layout the articulation kernels share.
///
/// One uniform block plus seven storage buffers: the bodies, the joint table, the
/// per-body incident-joint slab and its offsets, the per-island body slab and its
/// offsets, and the wake-request table. The bodies buffer is the same allocation
/// the contact and joint groups bind, and the joint table is the same immutable
/// allocation the joint group reads; neither group needs to know about the other.
fn articulation_layout(device: &Device, label: &str) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            buffer_entry(0, BufferBindingType::Uniform),
            buffer_entry(1, BufferBindingType::Storage { read_only: false }),
            buffer_entry(2, BufferBindingType::Storage { read_only: true }),
            buffer_entry(3, BufferBindingType::Storage { read_only: true }),
            buffer_entry(4, BufferBindingType::Storage { read_only: true }),
            buffer_entry(5, BufferBindingType::Storage { read_only: true }),
            buffer_entry(6, BufferBindingType::Storage { read_only: true }),
            buffer_entry(7, BufferBindingType::Storage { read_only: false }),
        ],
    })
}

/// Builds a compute-visible buffer binding layout entry for `binding`.
fn buffer_entry(binding: u32, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Builds a bind-group entry binding all of `buffer` to `binding`.
fn entry(binding: u32, buffer: &Buffer) -> BindGroupEntry<'_> {
    BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Compiles one entry point of `module` against `layout`.
fn compile(
    device: &Device,
    module: &ShaderModule,
    layout: &PipelineLayout,
    label: &str,
    entry_point: &str,
) -> ComputePipeline {
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// The world's compiled pipelines.
struct Pipelines {
    /// Kept alive so the resident pipelines it produced stay valid.
    #[expect(dead_code, reason = "kept alive so its pipelines stay valid")]
    resident_module: ShaderModule,
    /// Kept alive so the refit pipeline it produced stays valid.
    #[expect(dead_code, reason = "kept alive so its pipeline stays valid")]
    clear_module: ShaderModule,
    /// Kept alive so the bounds pipeline it produced stays valid.
    #[expect(dead_code, reason = "kept alive so its pipeline stays valid")]
    bbox_module: ShaderModule,
    /// Kept alive so the scan pipelines it produced stay valid.
    #[expect(dead_code, reason = "kept alive so its pipelines stay valid")]
    scan_module: ShaderModule,
    /// Kept alive so the argument pipeline it produced stays valid.
    #[expect(dead_code, reason = "kept alive so its pipeline stays valid")]
    args_module: ShaderModule,
    /// Kept alive so the motion gate pipeline it produced stays valid.
    #[expect(dead_code, reason = "kept alive so its pipeline stays valid")]
    motion_args_module: ShaderModule,
    /// Kept alive so the joint pipelines it produced stay valid.
    #[expect(dead_code, reason = "kept alive so its pipelines stay valid")]
    joint_module: ShaderModule,
    /// Kept alive so the joint gate pipeline it produced stays valid.
    #[expect(dead_code, reason = "kept alive so its pipeline stays valid")]
    joint_args_module: ShaderModule,
    /// Kept alive so the articulation pipelines it produced stay valid.
    #[expect(dead_code, reason = "kept alive so its pipelines stay valid")]
    articulation_module: ShaderModule,
    /// Kept alive so the publish pipeline it produced stays valid.
    #[expect(dead_code, reason = "kept alive so its pipeline stays valid")]
    instance_module: ShaderModule,

    reset_scratch: ComputePipeline,
    capture_frame_pose: ComputePipeline,
    integrate_velocities: ComputePipeline,
    integrate_positions: ComputePipeline,
    update_aabb: ComputePipeline,
    sleep_update: ComputePipeline,
    broadphase_count: ComputePipeline,
    broadphase_fill: ComputePipeline,
    narrow_phase: ComputePipeline,
    incidence_count: ComputePipeline,
    incidence_fill: ComputePipeline,
    incidence_sort: ComputePipeline,
    wake_apply: ComputePipeline,
    warm_transfer: ComputePipeline,
    warm_start_impulse: ComputePipeline,
    relinearise: ComputePipeline,
    solve_impulse: ComputePipeline,
    relax_impulse: ComputePipeline,
    restitution_impulse: ComputePipeline,
    gather_apply: ComputePipeline,

    joint_clear: ComputePipeline,
    joint_row_count: ComputePipeline,
    joint_row_fill: ComputePipeline,
    joint_row_sort: ComputePipeline,
    joint_warm_start: ComputePipeline,
    joint_project: ComputePipeline,
    joint_solve: ComputePipeline,
    joint_relax: ComputePipeline,
    joint_apply_position: ComputePipeline,
    joint_apply: ComputePipeline,

    articulation_tick: ComputePipeline,
    articulation_wake: ComputePipeline,
    articulation_promote: ComputePipeline,

    clear_bounds: ComputePipeline,
    build_bounds: ComputePipeline,
    scan_block: ComputePipeline,
    add_offsets: ComputePipeline,
    build_args: ComputePipeline,
    /// Turns the previous frame's movement flag into broad-phase workgroup counts.
    build_motion_args: ComputePipeline,
    /// Turns the same movement flag into the joint stage's workgroup counts.
    build_joint_args: ComputePipeline,
    /// Records, after the solve, whether any body left its frame-start pose.
    motion_probe: ComputePipeline,
    /// Mirrors each mapped body's final pose into the renderer's transform table.
    publish_instances: ComputePipeline,
}

/// A device-resident rigid-body world.
///
/// Construct with [`new`](Self::new), advance with [`step`](Self::step), inspect
/// with [`read_bodies`](Self::read_bodies), and observe frame sizes with
/// [`poll_metrics`](Self::poll_metrics). Nothing else is needed, and nothing else
/// is allowed: the world owns its state and refuses host-side mutation.
pub struct GpuResidentRigidWorld {
    /// The context this world's buffers belong to; also the readback handle.
    ctx: GpuContext,
    /// The logical device, cloned for buffer creation.
    device: Device,
    /// The queue every frame is submitted to.
    queue: Queue,
    /// The configuration the world was built with.
    config: ResidentWorldConfig,
    /// Substeps per frame.
    substeps: u32,
    /// Velocity iterations per substep.
    velocity_iterations: u32,
    /// Relaxation iterations per substep.
    relax_iterations: u32,

    /// Number of live bodies.
    ///
    /// A body authoring call changes this; a step never does.
    body_count: u32,
    /// Body slots the world reserved at construction.
    ///
    /// Every per-body array and the hierarchy's leaf set are allocated at this
    /// count, so a runtime [`Self::add_body`] writes a lane that already exists
    /// rather than reallocating a buffer a bind group holds. Fixed for the life of
    /// the world: growing it means rebuilding.
    body_capacity: u32,
    /// Length of the per-body arrays: [`Self::body_capacity`] plus one sentinel
    /// lane.
    ///
    /// The per-body scans turn a histogram into slab offsets by reading one
    /// boundary past the last body, and the only pass that clears those arrays is
    /// bounded by the array length itself, so the sentinel has to be inside that
    /// bound.
    body_stride: u32,
    /// One past the highest live body slot, i.e. the extent every per-body pass is
    /// dispatched over.
    ///
    /// Shrinks back over retired slots the way [`Self::joint_extent`] does, so a
    /// world whose spare slots are all above the extent pays nothing for them on
    /// the step path beyond the arrays themselves.
    body_extent: u32,
    /// Capacity of the candidate-pair buffers.
    pair_capacity: u32,
    /// Capacity of the incidence slab.
    incidence_capacity: u32,
    /// Number of authored joints, i.e. live slots, zero when the feature is off.
    joint_count: u32,
    /// The configured joint capacity.
    joint_capacity: u32,
    /// Identity this world stamps on the handles it mints.
    ///
    /// Only handles carry it, so it never reaches the device and never enters a
    /// simulation result: it exists so a handle from another world is rejected as
    /// unknown instead of naming a stranger's joint.
    world_id: u64,
    /// Number of joint table slots allocated: the configured capacity, or one
    /// placeholder slot when the feature is off, so the joint bind group is
    /// always total while every joint dispatch stays zero-sized.
    joint_slots: u32,
    /// Number of applied-impulse rows the joint table can address, i.e.
    /// `joint_slots * JOINT_ROWS * 2`: every joint contributes its row set once
    /// to each of its two bodies.
    joint_row_capacity: u32,
    /// Number of joint-connected islands the articulation stage tracks. One per
    /// joint-connected component of the live joint table, so an unjointed body is
    /// an island of one. Re-computed by [`Self::rebake_articulation`] whenever a
    /// joint is added or removed.
    island_count: u32,
    /// Per-island body slab, ascending body index within each island and islands
    /// in ascending smallest-body order. Kept host-side so [`Self::island_bodies`]
    /// can describe the decomposition without a readback.
    island_bodies: Vec<u32>,
    /// `island_count + 1` slab boundaries into [`Self::island_bodies`].
    island_offsets: Vec<u32>,
    /// Host mirror of the body lanes, one per slot.
    ///
    /// The authoritative record of what each slot *is* — inverse mass, shape kind,
    /// liveness — as opposed to where it currently is. None of it changes on the
    /// device (a body's mass and shape are fixed for its life), so the mirror is
    /// exact without a readback, and the two runtime decisions that must not
    /// synchronise the device read it: whether a body can be woken, and whether a
    /// shape pair has a kernel. A retired lane holds
    /// [`GpuBody::retired`](super::layout::GpuBody).
    body_authored: Vec<GpuBody>,
    /// Generation of every body slot, bumped when a slot is retired.
    ///
    /// A handle is `(slot, generation)`, so this is what makes a spent handle
    /// distinguishable from a live one that happens to name the same slot after
    /// reuse.
    body_generations: Vec<u32>,
    /// Host mirror of the authored box of every slot.
    ///
    /// Written once per body at construction or at the moment it is added, and
    /// reverted to [`retired_box`] when its slot retires — the pose the device
    /// holds is never read back for it. This is what lets a removal wake the bodies
    /// that were resting on the departing one without a readback: a sleeping body
    /// only ever wakes because something touches it, and the something just left.
    body_boxes: Vec<Aabb>,
    /// Spare body slots, LIFO: the last entry is handed out first.
    ///
    /// Initialised with the slots above the authored block in ascending order, so
    /// the first runtime add takes slot `body_count`, the next `body_count + 1`,
    /// and so on; a removal pushes its slot back and the next add reuses it.
    body_free: Vec<u32>,
    /// The island each body belongs to, indexed by body. The transpose of
    /// [`Self::island_bodies`], maintained by [`Self::rebake_articulation`] so a
    /// mutation can name "the island body `a` is in" without scanning the slabs.
    body_island: Vec<u32>,
    /// The host mirror of the device joint table: one entry per slot, `None` for a
    /// retired slot. This is the authority the connectivity is re-derived from,
    /// and the reason a removal costs no readback.
    joint_table: Vec<Option<GpuJoint>>,
    /// Retired slots, in removal order, popped last-in-first-out by
    /// [`Self::add_joint`]. A stack rather than a heap because reuse order is then
    /// a pure function of the mutation sequence, so two runs that add and remove
    /// the same joints get the same slots.
    joint_free: Vec<u32>,
    /// The next slot that has never held a joint. Slots below it are either live
    /// or on [`Self::joint_free`].
    joint_next: u32,
    /// The slot extent the device dispatches over: one past the highest live slot.
    ///
    /// The joint kernels are dispatched over slots, not over live joints, because
    /// a slot's neighbours in the table are not its neighbours in the world. The
    /// extent is therefore the dispatch size — not the live count, which would
    /// skip live joints above a hole, and not the capacity, which would dispatch
    /// over slots no joint has ever occupied.
    joint_extent: u32,
    /// The generation each slot is on. Bumped when a slot is retired, so a handle
    /// from a previous occupant is rejected instead of removing its replacement.
    joint_generations: Vec<u32>,
    /// Number of leaves in the hierarchy (equal to the body count).
    leaf_count: u32,
    /// Number of interior hierarchy nodes.
    num_internal: u32,
    /// Host mirror of [`Self::instance_row_table`]: one lane per body, holding the
    /// scene row that body publishes into or [`INSTANCE_ROW_NONE`].
    instance_rows: Vec<u32>,
    /// Number of lanes of [`Self::instance_rows`] that name a row.
    ///
    /// The publish pass is skipped entirely while this is zero, so a world that
    /// configured a table but never authored a map records no dispatch at all.
    instance_mapped: u32,

    /// The resident parameter block, written once.
    params: Buffer,
    /// The resident body array.
    bodies: Buffer,
    /// One wake-request flag per body.
    wake_flags: Buffer,
    /// The device-written counter block.
    counters: Buffer,
    /// Body index of each candidate pair's `a` side.
    pairs_a: Buffer,
    /// Body index of each candidate pair's `b` side.
    pairs_b: Buffer,
    /// This frame's manifolds.
    manifold_a: Buffer,
    /// The other half of the manifold parity pair.
    manifold_b: Buffer,
    /// Per-contact applied impulses, indexed `pair * 4 + point`.
    impulses: Buffer,
    /// The packed joint slot table. Written once at construction and then one slot
    /// at a time by [`Self::add_joint`] and [`Self::remove_joint`]; the kernels
    /// only ever read it.
    joints: Buffer,
    /// Per-joint accumulated impulses, warm started by stable joint slot.
    joint_impulses: Buffer,
    /// The joint kernels' parameter block: counts, row budget, substep time.
    joint_params: Buffer,
    /// Applied joint impulses, indexed `(joint * JOINT_ROWS) + row`.
    joint_pairs: Buffer,
    /// The packed `(joint, row, side)` row table.
    joint_rows: Buffer,
    /// Per-body joint-row histogram, scanned into slab offsets.
    joint_row_counts: Buffer,
    /// Per-body joint-row write tails.
    joint_row_tails: Buffer,
    /// Per-body number of incident joints, for the row-set relaxation.
    joint_fanout: Buffer,
    /// The articulation kernels' parameter block: counts and sleep thresholds.
    articulation_params: Buffer,
    /// The joint gate's parameter block. Kept as a field (not a construction
    /// local) because its joint-slot count is the slot extent, which a mutation
    /// changes.
    joint_args_params: Buffer,
    /// Per-body incident-joint slab, ascending joint index per body.
    body_joints: Buffer,
    /// `body_count + 1` slab boundaries into `body_joints`.
    body_joint_offsets: Buffer,
    /// Per-island body slab, the connectivity the articulation passes walk.
    component_bodies: Buffer,
    /// `island_count + 1` slab boundaries into `component_bodies`.
    component_offsets: Buffer,
    /// Per-leaf candidate-pair histogram, scanned into slab offsets.
    leaf_counts: Buffer,
    /// Per-body incidence histogram, scanned into slab offsets.
    body_counts: Buffer,
    /// Per-body incidence write tails.
    body_tails: Buffer,
    /// The packed `(pair, point, side)` incidence slab.
    incidence: Buffer,
    /// The indirect dispatch-argument block.
    args: Buffer,
    /// The broad-phase motion gate's argument block: zero groups when the
    /// previous frame reported no movement.
    args_motion: Buffer,
    /// The joint stage's gate arguments: one joint-slot block, one per-body
    /// block, and one per joint row scan level, each zero-sized when the
    /// previous frame reported no movement.
    args_joint: Buffer,
    /// Staging buffer for [`Self::read_bodies`].
    body_staging: Buffer,
    /// The published instance-transform table, `None` when the world publishes
    /// nothing — the default, and the only state that costs no device storage.
    instances: Option<Buffer>,
    /// The `body -> scene row` map the publish pass reads, `None` when the world
    /// publishes nothing.
    instance_row_table: Option<Buffer>,
    /// The publish pass's parameter block.
    instance_params: Option<Buffer>,
    /// Staging buffer for [`Self::read_instances`], `None` when the world
    /// publishes nothing.
    instance_staging: Option<Buffer>,

    /// The hierarchy the refit maintains.
    tree: GpuResidentLbvh,

    /// The compiled pipelines.
    pipelines: Pipelines,

    /// Bind groups over the simulation state, one per manifold parity.
    bg_sim: [BindGroup; 2],
    /// Bind group over the hierarchy buffers.
    bg_bvh: BindGroup,
    /// Bind group over the histograms and incidence slab.
    bg_scratch: BindGroup,
    /// Bind group over the counter block and the argument block.
    bg_args: BindGroup,
    /// Bind group over the motion gate's parameters, counters and arguments.
    bg_motion: BindGroup,
    /// Bind group over the joint gate's parameters, counters and arguments.
    bg_joint_args: BindGroup,
    /// Bind group over the refit clear pass's parameters and node bounds.
    bg_clear: BindGroup,
    /// Bind group over the bounds pass's parameters and inputs.
    bg_bbox: BindGroup,
    /// Bind group over the joint table, its impulses and its row table.
    bg_joint: BindGroup,
    /// Bind group over the articulation stage's sleep state and connectivity.
    bg_articulation: BindGroup,
    /// Bind group over the publish pass's parameters, body array, map, table and
    /// counters, `None` when the world publishes nothing.
    bg_instance: Option<BindGroup>,

    /// The per-leaf pair histogram scan.
    leaf_scan: ScanChain,
    /// The per-body incidence histogram scan.
    body_scan: ScanChain,
    /// The per-body joint-row histogram scan.
    joint_row_scan: ScanChain,

    /// The asynchronous metrics ring.
    metrics: MetricsRing,
    /// The most recent metrics snapshot, if any has landed.
    latest: Option<ResidentMetrics>,
    /// Which manifold parity the next frame writes.
    parity: usize,
    /// Number of host synchronisation points performed so far.
    host_syncs: u64,
    /// Number of frames submitted so far.
    steps: u64,
    /// The first latched run-time fault, if any.
    poisoned: Option<LatchedFailure>,
}

impl GpuResidentRigidWorld {
    /// Builds a resident world over `bodies` on `ctx`'s device.
    ///
    /// This is the only call that touches the host/device boundary on behalf of
    /// the simulation: it validates the scene, uploads each body once, and builds
    /// the hierarchy. Every later frame is device-resident.
    ///
    /// # Errors
    ///
    /// Returns a typed [`ResidentRigidError`] for a rejected scene (too few
    /// bodies, an unsupported shape pair, a configuration value outside its
    /// domain) or an impossible capacity. Nothing is stepped or silently
    /// approximated on the error path.
    pub fn new(
        ctx: &GpuContext,
        bodies: &[ResidentBody],
        config: ResidentWorldConfig,
    ) -> Result<GpuResidentRigidWorld, ResidentRigidError> {
        GpuResidentRigidWorld::new_with_joints(ctx, bodies, &[], config)
    }

    /// Builds a resident world over `bodies` joined by `joints`.
    ///
    /// The joints are authored here and never change: the joint table is written
    /// once, and the per-body joint rows are derived from it at construction.
    /// `config.joint_capacity` must be at least `joints.len()`; the default of
    /// zero is how the feature stays off, and an empty `joints` slice at zero
    /// capacity builds exactly the world [`Self::new`] builds.
    ///
    /// # Errors
    ///
    /// Returns every [`Self::new`] failure plus the joint rejections documented
    /// on [`validate_scene_with_joints`](super::validate_scene_with_joints).
    /// Validation, including the joint checks, runs before the first device
    /// allocation, so a rejected scene allocates nothing.
    pub fn new_with_joints(
        ctx: &GpuContext,
        bodies: &[ResidentBody],
        joints: &[ResidentJoint],
        config: ResidentWorldConfig,
    ) -> Result<GpuResidentRigidWorld, ResidentRigidError> {
        validate_scene_with_joints(bodies, joints, config)?;
        let mut view = shapes_and_boxes(bodies)?;
        let count = view.bodies.len();

        let device = ctx.device().clone();
        let queue = ctx.queue().clone();
        let body_count = u32::try_from(count)
            .map_err(|_| ResidentRigidError::TooManyBodies { bodies: count })?;
        // Slot capacity. Bodies are added to and removed from *slots* after
        // construction, so every per-body array — and the hierarchy's leaf set —
        // is allocated at the slot count rather than at the authored count.
        // `None` reserves exactly the authored count, which is what leaves a world
        // built before runtime authoring existed byte-for-byte the world it was.
        let body_capacity = config.body_capacity.unwrap_or(body_count);
        if body_capacity < body_count {
            return Err(ResidentRigidError::InvalidInput {
                what: "body capacity",
                reason: "is smaller than the authored body count",
            });
        }
        // One lane past the last slot is the sentinel the per-body scans need:
        // their last boundary has to be a zero the cleared arrays supply.
        let body_stride = body_capacity
            .checked_add(1)
            .ok_or(ResidentRigidError::TooManyBodies { bodies: count })?;
        // Spare slots start retired: the body array and the leaf boxes are padded
        // to the slot count, so a later `add_body` writes a lane that already
        // exists instead of resizing a buffer a bind group holds.
        view.bodies
            .resize(body_capacity as usize, GpuBody::retired());
        view.boxes.resize(body_capacity as usize, retired_box());
        let packed_joints = pack_joints(joints, bodies, config.joint_damping)?;
        let joint_count = u32::try_from(packed_joints.len()).map_err(|_| {
            ResidentRigidError::JointCapacityExceeded {
                joints: packed_joints.len(),
                capacity: config.joint_capacity,
            }
        })?;
        debug_assert!(joint_count <= config.joint_capacity);
        // One placeholder slot keeps both joint buffers non-empty and the joint
        // bind group total even when the feature is off; nothing dispatches over
        // it, so the cost is 176 bytes of unused device storage and no work.
        let joint_slots = config.joint_capacity.max(1);

        // The host mirror of the slot table. The packed list is dense and in
        // authoring order, so slot `i` holds authored joint `i` and every slot
        // above it is free.
        let mut joint_table: Vec<Option<GpuJoint>> = vec![None; joint_slots as usize];
        for (slot, joint) in packed_joints.iter().enumerate() {
            joint_table[slot] = Some(*joint);
        }

        // The articulation stage's connectivity: the joint-connected islands the
        // sleep and wake decisions are taken over, and the per-body incident-joint
        // slab the quiet test reads. Both are properties of the live joint set,
        // baked here — and re-baked by every mutation — so no device pass has to
        // re-derive them.
        let body_authored = view.bodies.clone();
        let live_mask: Vec<bool> = (0..body_stride).map(|index| index < body_count).collect();
        let articulation = articulation_lists(&joint_table, body_stride, &live_mask);
        let island_count = u32::try_from(articulation.component_offsets.len().saturating_sub(1))
            .map_err(|_| ResidentRigidError::TooManyBodies { bodies: count })?;

        let pair_capacity = config.pair_capacity.unwrap_or_else(|| {
            body_capacity
                .saturating_mul(16)
                .saturating_add(256)
                .clamp(1024, 4_194_304)
        });
        if pair_capacity == 0 {
            return Err(ResidentRigidError::InvalidInput {
                what: "pair capacity",
                reason: "must be at least one",
            });
        }
        if pair_capacity > super::MAX_PAIR_CAPACITY {
            return Err(ResidentRigidError::InvalidInput {
                what: "pair capacity",
                reason: "exceeds the indirect dispatch limit of 65535 workgroups",
            });
        }
        // Worst case an active pair contributes its four points to both bodies.
        let Some(incidence_capacity) = pair_capacity.checked_mul(8) else {
            return Err(ResidentRigidError::InvalidInput {
                what: "incidence capacity",
                reason: "pair capacity is too large to size the incidence slab",
            });
        };

        // The published instance table is bound whole by the publish pass, so its
        // extent has to fit both the device's largest buffer and its largest
        // storage binding. Checked here, before the first allocation, rather than
        // letting `create_bind_group` reject it: a rejected allocation makes
        // `wgpu` raise an uncaptured error, which is not a typed scene rejection.
        let instance_capacity = config.instance_capacity;
        if instance_capacity > 0 {
            let bytes = u64::from(instance_capacity) * INSTANCE_ROW_BYTES;
            let limits = device.limits();
            if bytes > limits.max_buffer_size {
                return Err(ResidentRigidError::InvalidInput {
                    what: "instance capacity",
                    reason: "the instance-transform table would exceed the device's buffer limit",
                });
            }
            if bytes > limits.max_storage_buffer_binding_size {
                return Err(ResidentRigidError::InvalidInput {
                    what: "instance capacity",
                    reason: "the instance-transform table would exceed the device's storage \
                             binding limit",
                });
            }
        }

        // Build the hierarchy once. It sorts the leaves internally, so all later
        // per-body arrays stay in original (body) order.
        let builder = GpuLbvh::new(ctx);
        let tree = builder.build_resident(ctx, &view.boxes);
        let inner = tree
            .buffers()
            .ok_or(ResidentRigidError::TooFewBodies { bodies: count })?;
        let leaf_count = u32::try_from(tree.num_leaves())
            .map_err(|_| ResidentRigidError::TooManyBodies { bodies: count })?;
        let num_internal = u32::try_from(tree.num_internal())
            .map_err(|_| ResidentRigidError::TooManyBodies { bodies: count })?;
        if leaf_count != body_capacity {
            return Err(ResidentRigidError::InvalidInput {
                what: "hierarchy",
                reason: "the resident build did not produce one leaf per body slot",
            });
        }

        // ---- parameters ----------------------------------------------------
        let substep = config.substep();
        let soft = if config.contact_hertz > 0.0 {
            SoftParams::from_hertz(config.contact_hertz, config.contact_damping_ratio, substep)
        } else {
            SoftParams::rigid(substep)
        };
        let params_value = GpuParams {
            gravity: [
                config.gravity.x,
                config.gravity.y,
                config.gravity.z,
                config.time_step,
            ],
            damping: [
                (1.0 - config.linear_damping * substep).max(0.0),
                (1.0 - config.angular_damping * substep).max(0.0),
                substep,
                1.0 / substep,
            ],
            soft: [
                soft.bias_rate,
                soft.mass_scale,
                soft.impulse_scale,
                config.slop,
            ],
            counts: [body_count, body_stride, pair_capacity, leaf_count],
            tree: [
                num_internal,
                inner.root,
                config.substeps,
                config.relax_iterations,
            ],
            misc: [
                config.restitution_threshold,
                config.sleep_linear_velocity * config.sleep_linear_velocity,
                config.sleep_angular_velocity * config.sleep_angular_velocity,
                config.sleep_time,
            ],
            limits: [incidence_capacity, 0, 0, 0],
        };

        // ---- buffers -------------------------------------------------------
        // Writable: a body mutation republishes the dispatch extents in the
        // parameter block (see `publish_body_counts`).
        let params = writable_uniform(&device, &queue, "resident-rigid-params", &params_value);
        let bodies_buf = buffer::storage_rw_init(&device, "resident-rigid-bodies", &view.bodies);
        let wake_flags =
            buffer::storage_rw_zeroed(&device, "resident-rigid-wake", u64::from(body_stride) * 4);
        let counters = buffer::storage_rw_zeroed(&device, "resident-rigid-counters", COUNTER_BYTES);
        // Frame zero must build its pair set: the first frame has no previous
        // movement report, so the gate would skip it and start the world with no
        // contacts at all. Seeding the flag once, here, is the only host-side
        // initialisation the gate needs; every later value is device-written.
        let mut counter_seed = [0u32; COUNTER_ARRAY_LEN];
        counter_seed[COUNTER_MOVED] = 1;
        queue.write_buffer(&counters, 0, bytemuck::cast_slice(&counter_seed));
        let pairs_a = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-pairs-a",
            u64::from(pair_capacity) * 4,
        );
        let pairs_b = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-pairs-b",
            u64::from(pair_capacity) * 4,
        );
        let manifold_bytes = u64::from(pair_capacity) * MANIFOLD_BYTES;
        let manifold_a =
            buffer::storage_rw_zeroed(&device, "resident-rigid-manifolds-a", manifold_bytes);
        let manifold_b =
            buffer::storage_rw_zeroed(&device, "resident-rigid-manifolds-b", manifold_bytes);
        let impulses = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-impulses",
            u64::from(pair_capacity) * 4 * IMPULSE_BYTES,
        );
        // The table is uploaded once and is read-only to every kernel, so it is
        // seeded zero and then written rather than sized from the authored slice:
        // the allocation must cover the configured capacity even when fewer
        // joints were authored.
        let joints_buf = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joints",
            u64::from(joint_slots) * JOINT_BYTES,
        );
        if !packed_joints.is_empty() {
            queue.write_buffer(&joints_buf, 0, bytemuck::cast_slice(&packed_joints));
        }
        let joint_impulses = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joint-impulses",
            u64::from(joint_slots) * JOINT_IMPULSE_BYTES,
        );
        // Every joint contributes a fixed row set to both of its bodies, so the
        // row table is sized from the configured capacity rather than from the
        // authored count: the table is addressed by slot and a shorter table
        // would have to be resized the moment a scene is re-authored.
        //
        // The factor of two is the per-side row set, and it is not slack: the row
        // fill writes `row_count(joint)` rows for *each* movable incident body, so
        // a joint between two movable bodies addresses twice its row set. Sized at
        // one side, the table silently dropped the second body's rows (`row_fill`
        // stops at `params.counts.z`, and the sort clamps a body's span to it) as
        // soon as a scene used its whole joint capacity — a scene with slack is
        // fine and a scene without it is wrong, which is exactly the shape of a
        // ragdoll, where `joint_capacity == joint count`.
        let joint_row_capacity = joint_slots.saturating_mul(JOINT_ROWS).saturating_mul(2);
        let joint_params_value = JointParams {
            counts: [joint_count, body_stride, joint_row_capacity, JOINT_ROWS],
            // x the fraction of the pose error one projection removes, y the
            // substep duration the motor's effort cap is expressed against.
            info: [1.0, config.substep(), 0.0, 0.0],
        };
        let joint_params = writable_uniform(
            &device,
            &queue,
            "resident-rigid-joint-params",
            &joint_params_value,
        );
        let joint_rows = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joint-rows",
            u64::from(joint_row_capacity) * 4,
        );
        let joint_row_counts = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joint-row-counts",
            u64::from(body_stride) * 4,
        );
        let joint_row_tails = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joint-row-tails",
            u64::from(body_stride) * 4,
        );
        let joint_fanout = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joint-fanout",
            u64::from(body_stride) * 4,
        );
        let joint_pairs = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-joint-pairs",
            u64::from(joint_row_capacity) * IMPULSE_BYTES,
        );
        // The articulation stage's own tables. They are sized by *capacity*, not by
        // the baked lists, because a runtime add or remove re-bakes the lists and
        // rewrites them in place: growing them is not an option (the bind groups
        // hold the old buffers), so they must already be large enough for the
        // largest joint set the world can ever hold. The bounds are exact:
        // `body_joints` lists each live joint once per body, so at most twice the
        // slot count; `body_joint_offsets` has one entry per body plus the sentinel;
        // `component_bodies` holds every body exactly once; `component_offsets` has
        // one island boundary per body plus the sentinel.
        let articulation_params_value = ArticulationParams {
            counts: [body_count, body_stride, island_count, joint_count],
            info: [
                config.time_step,
                config.sleep_linear_velocity * config.sleep_linear_velocity,
                config.sleep_angular_velocity * config.sleep_angular_velocity,
                config.sleep_time,
            ],
        };
        let articulation_params = writable_uniform(
            &device,
            &queue,
            "resident-rigid-articulation-params",
            &articulation_params_value,
        );
        let body_joints_buf = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-body-joints",
            u64::from(joint_slots) * 2 * 4,
        );
        if !articulation.body_joints.is_empty() {
            queue.write_buffer(
                &body_joints_buf,
                0,
                bytemuck::cast_slice(&articulation.body_joints),
            );
        }
        // `stride + 1`: one slab boundary per body lane *plus* the terminal one the
        // last lane's `[i + 1]` reads. Without it the rebake's write of the whole
        // prefix-sum array overruns the buffer by one lane.
        let body_joint_offsets = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-body-joint-offsets",
            (u64::from(body_stride) + 1) * 4,
        );
        if !articulation.body_joint_offsets.is_empty() {
            queue.write_buffer(
                &body_joint_offsets,
                0,
                bytemuck::cast_slice(&articulation.body_joint_offsets),
            );
        }
        let component_bodies = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-component-bodies",
            u64::from(body_stride) * 4,
        );
        if !articulation.component_bodies.is_empty() {
            queue.write_buffer(
                &component_bodies,
                0,
                bytemuck::cast_slice(&articulation.component_bodies),
            );
        }
        // `stride + 1` for the same reason: `island_count + 1` boundaries, and the
        // rebake writes all of them.
        let component_offsets = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-component-offsets",
            (u64::from(body_stride) + 1) * 4,
        );
        if !articulation.component_offsets.is_empty() {
            queue.write_buffer(
                &component_offsets,
                0,
                bytemuck::cast_slice(&articulation.component_offsets),
            );
        }
        let leaf_counts = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-leaf-counts",
            u64::from(leaf_count) * 4,
        );
        let body_counts = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-body-counts",
            u64::from(body_stride) * 4,
        );
        let body_tails = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-body-tails",
            u64::from(body_stride) * 4,
        );
        let incidence = buffer::storage_rw_zeroed(
            &device,
            "resident-rigid-incidence",
            u64::from(incidence_capacity) * 4,
        );
        let args = device.create_buffer(&BufferDescriptor {
            label: Some("resident-rigid-args"),
            size: ARGS_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args_motion = device.create_buffer(&BufferDescriptor {
            label: Some("resident-rigid-args-motion"),
            size: ARGS_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args_joint = device.create_buffer(&BufferDescriptor {
            label: Some("resident-rigid-args-joint"),
            size: JOINT_ARGS_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Sized at capacity: a readback after a mutation copies the whole live
        // extent, which can be any prefix of the slots.
        let body_staging = buffer::staging(
            &device,
            "resident-rigid-body-staging",
            u64::from(body_capacity) * BODY_BYTES,
        );
        // ---- published instance table --------------------------------------
        // Only allocated when the scene asked to publish: `None` is the default
        // and costs not one byte, so a world built before this feature existed is
        // bit-identical to one built now with `instance_capacity: 0`.
        let instance_bytes = u64::from(instance_capacity) * INSTANCE_ROW_BYTES;
        let publish = instance_capacity > 0;
        let instances = publish.then(|| {
            buffer::storage_rw_zeroed(&device, "resident-rigid-instances", instance_bytes)
        });
        let instance_row_table = publish.then(|| {
            // One lane per body, zeroed to `0` — but the sentinel is `u32::MAX`, so
            // the host mirror is authoritative until the first authoring call and
            // the pass is never dispatched before one.
            buffer::storage_rw_zeroed(
                &device,
                "resident-rigid-instance-rows",
                u64::from(body_stride) * 4,
            )
        });
        let instance_params = publish.then(|| {
            writable_uniform(
                &device,
                &queue,
                "resident-rigid-instance-params",
                &InstanceParams {
                    counts: [body_count, 0, 0, 0],
                },
            )
        });
        // The read-back staging buffer is *not* allocated here: a production frame
        // never reads the table, so a scene should not pay a second copy of it in
        // host-visible memory for a path only tests and diagnostics take. It is
        // created on the first `read_instances`.

        // ---- layouts -------------------------------------------------------
        let sim_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-sim-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: false }),
                buffer_entry(2, BufferBindingType::Storage { read_only: false }),
                buffer_entry(3, BufferBindingType::Storage { read_only: false }),
                buffer_entry(4, BufferBindingType::Storage { read_only: false }),
                buffer_entry(5, BufferBindingType::Storage { read_only: false }),
                buffer_entry(6, BufferBindingType::Storage { read_only: false }),
                buffer_entry(7, BufferBindingType::Storage { read_only: true }),
                buffer_entry(8, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let bvh_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-bvh-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Storage { read_only: false }),
                buffer_entry(1, BufferBindingType::Storage { read_only: false }),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: true }),
                buffer_entry(4, BufferBindingType::Storage { read_only: true }),
                buffer_entry(5, BufferBindingType::Storage { read_only: true }),
                buffer_entry(6, BufferBindingType::Storage { read_only: true }),
                buffer_entry(7, BufferBindingType::Storage { read_only: true }),
            ],
        });
        let scratch_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-scratch-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Storage { read_only: false }),
                buffer_entry(1, BufferBindingType::Storage { read_only: false }),
                buffer_entry(2, BufferBindingType::Storage { read_only: false }),
                buffer_entry(3, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let args_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-args-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let clear_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-clear-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: false }),
                buffer_entry(2, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let bbox_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-bbox-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: true }),
                buffer_entry(4, BufferBindingType::Storage { read_only: true }),
                buffer_entry(5, BufferBindingType::Storage { read_only: false }),
                buffer_entry(6, BufferBindingType::Storage { read_only: false }),
            ],
        });
        let scan_bind_layout = scan_layout(&device, "resident-rigid-scan-layout");
        let instance_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("resident-rigid-instance-layout"),
            entries: &[
                buffer_entry(0, BufferBindingType::Uniform),
                buffer_entry(1, BufferBindingType::Storage { read_only: true }),
                buffer_entry(2, BufferBindingType::Storage { read_only: true }),
                buffer_entry(3, BufferBindingType::Storage { read_only: false }),
                buffer_entry(4, BufferBindingType::Storage { read_only: false }),
            ],
        });

        // ---- pipeline layouts ---------------------------------------------
        let sim_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-sim-pipeline-layout"),
            bind_group_layouts: &[Some(&sim_layout), Some(&bvh_layout), Some(&scratch_layout)],
            immediate_size: 0,
        });
        let clear_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-clear-pipeline-layout"),
            bind_group_layouts: &[Some(&clear_layout)],
            immediate_size: 0,
        });
        let bbox_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-bbox-pipeline-layout"),
            bind_group_layouts: &[Some(&bbox_layout)],
            immediate_size: 0,
        });
        let scan_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-scan-pipeline-layout"),
            bind_group_layouts: &[Some(&scan_bind_layout)],
            immediate_size: 0,
        });
        let args_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-args-pipeline-layout"),
            bind_group_layouts: &[Some(&args_layout)],
            immediate_size: 0,
        });
        let joint_bind_layout = joint_layout(&device, "resident-rigid-joint-layout");
        let articulation_bind_layout =
            articulation_layout(&device, "resident-rigid-articulation-layout");
        let joint_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-joint-pipeline-layout"),
            bind_group_layouts: &[Some(&joint_bind_layout)],
            immediate_size: 0,
        });
        let articulation_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-articulation-pipeline-layout"),
            bind_group_layouts: &[Some(&articulation_bind_layout)],
            immediate_size: 0,
        });
        let instance_pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("resident-rigid-instance-pipeline-layout"),
            bind_group_layouts: &[Some(&instance_layout)],
            immediate_size: 0,
        });

        // ---- shader modules ------------------------------------------------
        let resident_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_step.wgsl").into(),
            ),
        });
        let clear_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_clear"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/bvh_refit_clear.wgsl").into()),
        });
        let bbox_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_bbox"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/bvh_bbox.wgsl").into()),
        });
        let scan_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_scan"),
            source: ShaderSource::Wgsl(include_str!("../../shaders/scan.wgsl").into()),
        });
        let motion_args_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("resident-motion-args"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_motion_args.wgsl").into(),
            ),
        });
        let args_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_args"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_args.wgsl").into(),
            ),
        });
        let joint_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_joint"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_joint.wgsl").into(),
            ),
        });
        let joint_args_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_joint_args"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_joint_args.wgsl").into(),
            ),
        });
        let articulation_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_articulation"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_articulation.wgsl").into(),
            ),
        });
        let instance_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("prism_resident_rigid_instance"),
            source: ShaderSource::Wgsl(
                include_str!("../../shaders/resident_rigid_instance.wgsl").into(),
            ),
        });

        // ---- pipelines -----------------------------------------------------
        let pipelines = Pipelines {
            reset_scratch: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-reset-scratch",
                "reset_scratch",
            ),
            capture_frame_pose: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-capture-pose",
                "capture_frame_pose",
            ),
            integrate_velocities: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-integrate-velocities",
                "integrate_velocities",
            ),
            integrate_positions: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-integrate-positions",
                "integrate_positions",
            ),
            motion_probe: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-motion-probe",
                "motion_probe",
            ),
            publish_instances: compile(
                &device,
                &instance_module,
                &instance_pl_layout,
                "resident-publish-instances",
                "publish_instances",
            ),
            instance_module,
            update_aabb: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-update-aabb",
                "update_aabb",
            ),
            sleep_update: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-sleep-update",
                "sleep_update",
            ),
            broadphase_count: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-broadphase-count",
                "broadphase_count",
            ),
            broadphase_fill: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-broadphase-fill",
                "broadphase_fill",
            ),
            narrow_phase: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-narrow-phase",
                "narrow_phase",
            ),
            incidence_count: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-incidence-count",
                "incidence_count",
            ),
            incidence_fill: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-incidence-fill",
                "incidence_fill",
            ),
            incidence_sort: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-incidence-sort",
                "incidence_sort",
            ),
            wake_apply: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-wake-apply",
                "wake_apply",
            ),
            warm_transfer: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-warm-transfer",
                "warm_transfer",
            ),
            warm_start_impulse: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-warm-start",
                "warm_start_impulse",
            ),
            relinearise: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-relinearise",
                "relinearise",
            ),
            solve_impulse: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-solve-impulse",
                "solve_impulse",
            ),
            relax_impulse: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-relax-impulse",
                "relax_impulse",
            ),
            restitution_impulse: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-restitution-impulse",
                "restitution_impulse",
            ),
            gather_apply: compile(
                &device,
                &resident_module,
                &sim_pl_layout,
                "resident-gather-apply",
                "gather_apply",
            ),
            joint_clear: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-clear",
                "joint_clear",
            ),
            joint_row_count: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-row-count",
                "joint_row_count",
            ),
            joint_row_fill: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-row-fill",
                "joint_row_fill",
            ),
            joint_row_sort: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-row-sort",
                "joint_row_sort",
            ),
            joint_warm_start: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-warm-start",
                "joint_warm_start",
            ),
            joint_project: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-project",
                "joint_project",
            ),
            joint_solve: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-solve",
                "joint_solve",
            ),
            joint_relax: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-relax",
                "joint_relax",
            ),
            joint_apply_position: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-apply-position",
                "joint_apply_position",
            ),
            joint_apply: compile(
                &device,
                &joint_module,
                &joint_pl_layout,
                "resident-joint-apply",
                "joint_apply",
            ),
            articulation_tick: compile(
                &device,
                &articulation_module,
                &articulation_pl_layout,
                "resident-articulation-tick",
                "articulation_tick",
            ),
            articulation_wake: compile(
                &device,
                &articulation_module,
                &articulation_pl_layout,
                "resident-articulation-wake",
                "articulation_wake",
            ),
            articulation_promote: compile(
                &device,
                &articulation_module,
                &articulation_pl_layout,
                "resident-articulation-promote",
                "articulation_promote",
            ),
            clear_bounds: compile(
                &device,
                &clear_module,
                &clear_pl_layout,
                "resident-clear-bounds",
                "clear_bounds",
            ),
            build_bounds: compile(
                &device,
                &bbox_module,
                &bbox_pl_layout,
                "resident-build-bounds",
                "build_bounds",
            ),
            scan_block: compile(
                &device,
                &scan_module,
                &scan_pl_layout,
                "resident-scan-block",
                "scan_block",
            ),
            add_offsets: compile(
                &device,
                &scan_module,
                &scan_pl_layout,
                "resident-scan-add-offsets",
                "add_offsets",
            ),
            build_args: compile(
                &device,
                &args_module,
                &args_pl_layout,
                "resident-build-args",
                "build_args",
            ),
            build_motion_args: compile(
                &device,
                &motion_args_module,
                &args_pl_layout,
                "resident-build-motion-args",
                "build_motion_args",
            ),
            build_joint_args: compile(
                &device,
                &joint_args_module,
                &args_pl_layout,
                "resident-build-joint-args",
                "build_joint_args",
            ),
            resident_module,
            clear_module,
            bbox_module,
            scan_module,
            args_module,
            motion_args_module,
            joint_module,
            joint_args_module,
            articulation_module,
        };

        // ---- bind groups ---------------------------------------------------
        let bg_sim = [
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("resident-rigid-sim-bind-0"),
                layout: &sim_layout,
                entries: &[
                    entry(0, &params),
                    entry(1, &bodies_buf),
                    entry(2, &wake_flags),
                    entry(3, &counters),
                    entry(4, &pairs_a),
                    entry(5, &pairs_b),
                    entry(6, &manifold_a),
                    entry(7, &manifold_b),
                    entry(8, &impulses),
                ],
            }),
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("resident-rigid-sim-bind-1"),
                layout: &sim_layout,
                entries: &[
                    entry(0, &params),
                    entry(1, &bodies_buf),
                    entry(2, &wake_flags),
                    entry(3, &counters),
                    entry(4, &pairs_a),
                    entry(5, &pairs_b),
                    entry(6, &manifold_b),
                    entry(7, &manifold_a),
                    entry(8, &impulses),
                ],
            }),
        ];
        let bg_bvh = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-bvh-bind"),
            layout: &bvh_layout,
            entries: &[
                entry(0, &inner.aabb_min),
                entry(1, &inner.aabb_max),
                entry(2, &inner.left),
                entry(3, &inner.right),
                entry(4, &inner.parent),
                entry(5, &inner.node_min),
                entry(6, &inner.node_max),
                entry(7, inner.sorted.values()),
            ],
        });
        let bg_scratch = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-scratch-bind"),
            layout: &scratch_layout,
            entries: &[
                entry(0, &leaf_counts),
                entry(1, &body_counts),
                entry(2, &body_tails),
                entry(3, &incidence),
            ],
        });

        let clear_params = buffer::uniform(
            &device,
            "resident-rigid-clear-params",
            &ClearParams {
                num_internal,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        );
        let bbox_params = buffer::uniform(
            &device,
            "resident-rigid-bbox-params",
            &BboxParams {
                n: leaf_count,
                num_internal,
                pad0: 0,
                pad1: 0,
            },
        );
        let args_params = buffer::uniform(
            &device,
            "resident-rigid-args-params",
            &ArgsParams {
                workgroup_size: WORKGROUP,
                capacity: pair_capacity,
                count_offset: COUNTER_PAIRS as u32,
                pad: 0,
            },
        );

        let bg_clear = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-clear-bind"),
            layout: &clear_layout,
            entries: &[
                entry(0, &clear_params),
                entry(1, &inner.node_min),
                entry(2, &inner.node_max),
            ],
        });
        let bg_bbox = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-bbox-bind"),
            layout: &bbox_layout,
            entries: &[
                entry(0, &bbox_params),
                entry(1, &inner.parent),
                entry(2, inner.sorted.values()),
                entry(3, &inner.aabb_min),
                entry(4, &inner.aabb_max),
                entry(5, &inner.node_min),
                entry(6, &inner.node_max),
            ],
        });
        let bg_args = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-args-bind"),
            layout: &args_layout,
            entries: &[entry(0, &args_params), entry(1, &counters), entry(2, &args)],
        });
        let motion_params = buffer::uniform(
            &device,
            "resident-rigid-motion-params",
            &MotionParams {
                leaf_count,
                workgroup_size: WORKGROUP,
                flag_lane: COUNTER_MOVED as u32,
                pad: 0,
            },
        );
        let bg_motion = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-motion-bind"),
            layout: &args_layout,
            entries: &[
                entry(0, &motion_params),
                entry(1, &counters),
                entry(2, &args_motion),
            ],
        });
        let joint_args_params = writable_uniform(
            &device,
            &queue,
            "resident-rigid-joint-args-params",
            &JointArgsParams {
                counts: [
                    joint_count,
                    // Body stride, not body count: the row table carries one
                    // sentinel slot past the last body slot, `joint_clear` fills
                    // it, and the per-body passes that only need the body count
                    // guard themselves.
                    body_stride,
                    COUNTER_MOVED as u32,
                    0,
                ],
                workgroups: [
                    WORKGROUP,
                    WORKGROUP,
                    u32::try_from(SCAN_BLOCK).unwrap_or(u32::MAX),
                    // The joint row scan covers `body_stride` elements and folds
                    // by one block per level, so its pyramid depth is a pure
                    // function of that capacity — the same function
                    // `ScanChain::new` uses to size the chain.
                    u32::try_from(scan_level_lens(body_stride as usize).len()).unwrap_or(u32::MAX),
                ],
            },
        );
        let bg_joint_args = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-joint-args-bind"),
            layout: &args_layout,
            entries: &[
                entry(0, &joint_args_params),
                entry(1, &counters),
                entry(2, &args_joint),
            ],
        });
        let bg_joint = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-joint-bind"),
            layout: &joint_bind_layout,
            entries: &[
                entry(0, &joint_params),
                entry(1, &bodies_buf),
                entry(2, &joints_buf),
                entry(3, &joint_impulses),
                entry(4, &joint_pairs),
                entry(5, &joint_rows),
                entry(6, &joint_row_counts),
                entry(7, &joint_row_tails),
                entry(8, &joint_fanout),
            ],
        });
        let bg_articulation = device.create_bind_group(&BindGroupDescriptor {
            label: Some("resident-rigid-articulation-bind"),
            layout: &articulation_bind_layout,
            entries: &[
                entry(0, &articulation_params),
                entry(1, &bodies_buf),
                entry(2, &joints_buf),
                entry(3, &body_joints_buf),
                entry(4, &body_joint_offsets),
                entry(5, &component_bodies),
                entry(6, &component_offsets),
                entry(7, &wake_flags),
            ],
        });
        let bg_instance = match (&instance_params, &instance_row_table, &instances) {
            (Some(params), Some(row_table), Some(table)) => {
                Some(device.create_bind_group(&BindGroupDescriptor {
                    label: Some("resident-rigid-instance-bind"),
                    layout: &instance_layout,
                    entries: &[
                        entry(0, params),
                        entry(1, &bodies_buf),
                        entry(2, row_table),
                        entry(3, table),
                        entry(4, &counters),
                    ],
                }))
            }
            _ => None,
        };

        // ---- scans ---------------------------------------------------------
        let leaf_scan = ScanChain::new(
            &device,
            "resident-rigid-leaf-scan",
            leaf_counts.clone(),
            leaf_count as usize,
        );
        let body_scan = ScanChain::new(
            &device,
            "resident-rigid-body-scan",
            body_counts.clone(),
            body_stride as usize,
        );
        // The joint row table uses the same count/scan/fill shape as the contact
        // incidence table, so it reuses the same scan chain; the level-0 buffer
        // is the joint row count array, and element `body_count` ends up holding
        // the total, exactly as the contact table relies on.
        let joint_row_scan = ScanChain::new(
            &device,
            "resident-rigid-joint-row-scan",
            joint_row_counts.clone(),
            body_stride as usize,
        );

        // ---- metrics ring --------------------------------------------------
        let slots = std::array::from_fn(|index| MetricsSlot {
            staging: buffer::staging(
                &device,
                &format!("resident-rigid-metrics-{index}"),
                COUNTER_BYTES + JOINT_GATE_BYTES,
            ),
            ready: Arc::new(AtomicBool::new(false)),
            state: SlotState::Idle,
            frame: 0,
        });

        Ok(GpuResidentRigidWorld {
            ctx: ctx.clone(),
            device,
            queue,
            config,
            substeps: config.substeps,
            velocity_iterations: config.velocity_iterations,
            relax_iterations: config.relax_iterations,
            body_count,
            body_capacity,
            body_stride,
            body_extent: body_count,
            pair_capacity,
            incidence_capacity,
            joint_count,
            joint_capacity: config.joint_capacity,
            world_id: next_world_id(),
            joint_slots,
            joint_row_capacity,
            island_count,
            island_bodies: articulation.component_bodies.clone(),
            island_offsets: articulation.component_offsets.clone(),
            body_generations: vec![0; body_capacity as usize],
            body_free: (body_count..body_capacity).rev().collect(),
            body_island: articulation.body_island.clone(),
            joint_table,
            joint_free: Vec::new(),
            joint_next: joint_count,
            joint_extent: joint_count,
            joint_generations: vec![0; joint_slots as usize],
            leaf_count,
            num_internal,
            instance_rows: vec![INSTANCE_ROW_NONE; body_stride as usize],
            instance_mapped: 0,
            params,
            bodies: bodies_buf,
            body_authored,
            body_boxes: view.boxes.clone(),
            wake_flags,
            counters,
            pairs_a,
            pairs_b,
            manifold_a,
            manifold_b,
            impulses,
            joints: joints_buf,
            joint_impulses,
            joint_params,
            joint_pairs,
            joint_rows,
            joint_row_counts,
            joint_row_tails,
            joint_fanout,
            articulation_params,
            joint_args_params,
            body_joints: body_joints_buf,
            body_joint_offsets,
            component_bodies,
            component_offsets,
            leaf_counts,
            body_counts,
            body_tails,
            incidence,
            args,
            args_motion,
            args_joint,
            body_staging,
            instances,
            instance_row_table,
            instance_params,
            instance_staging: None,
            tree,
            pipelines,
            bg_sim,
            bg_bvh,
            bg_scratch,
            bg_args,
            bg_motion,
            bg_joint_args,
            bg_clear,
            bg_bbox,
            bg_joint,
            bg_articulation,
            bg_instance,
            leaf_scan,
            body_scan,
            joint_row_scan,
            metrics: MetricsRing { slots, next: 0 },
            latest: None,
            parity: 0,
            host_syncs: 0,
            steps: 0,
            poisoned: None,
        })
    }

    /// The configuration this world was built with.
    #[must_use]
    pub fn config(&self) -> ResidentWorldConfig {
        self.config
    }

    /// The number of live bodies in the world.
    ///
    /// This is the count a runtime mutation changes: it names bodies, not slots,
    /// so a removed body disappears from it while its slot stays reserved for the
    /// next [`add_body`](Self::add_body).
    #[must_use]
    pub fn body_count(&self) -> u32 {
        self.body_count
    }

    /// The number of body slots this world reserved.
    ///
    /// Equal to the authored body count unless
    /// [`ResidentWorldConfig::body_capacity`](super::ResidentWorldConfig::body_capacity)
    /// asked for more. The slot count fixes every per-body and per-leaf buffer, so
    /// it is also the ceiling on live bodies: it cannot grow after construction,
    /// because the bind groups and the hierarchy hold those buffers.
    #[must_use]
    pub fn body_capacity(&self) -> u32 {
        self.body_capacity
    }

    /// The number of candidate-pair slots this world allocated.
    #[must_use]
    pub fn pair_capacity(&self) -> u32 {
        self.pair_capacity
    }

    /// The number of incidence slots this world allocated.
    #[must_use]
    pub fn incidence_capacity(&self) -> u32 {
        self.incidence_capacity
    }

    /// The number of instance-transform rows this world can publish into.
    ///
    /// Zero — the default — means the world has no publish pass and allocated
    /// nothing for one. See
    /// [`ResidentWorldConfig::instance_capacity`](super::ResidentWorldConfig::instance_capacity).
    #[must_use]
    pub fn instance_capacity(&self) -> u32 {
        self.config.instance_capacity
    }

    /// The published instance-transform table, if the scene configured one.
    ///
    /// Hands back the world's own buffer together with the layout contract a
    /// renderer needs to bind it where its current-transform table lives:
    /// [`INSTANCE_ROW_BYTES`] bytes per row, row-major affine 3×4 with the
    /// translation in the fourth column, [`INSTANCE_LAYOUT_VERSION`] as the format
    /// version, and the newest published revision. `None` means the world publishes
    /// nothing, which is the only state that costs no device storage at all.
    ///
    /// This is a handle, not a copy: nothing is read back and
    /// [`Self::host_sync_count`] does not move.
    #[must_use]
    pub fn instance_buffer(&self) -> Option<ResidentInstanceBuffer<'_>> {
        let buffer = self.instances.as_ref()?;
        Some(ResidentInstanceBuffer {
            buffer,
            capacity: self.config.instance_capacity,
            row_bytes: INSTANCE_ROW_BYTES,
            layout_version: INSTANCE_LAYOUT_VERSION,
            revision: self.latest.map_or(0, |metrics| metrics.published_revision),
        })
    }

    /// The scene row `body` publishes into, or `None` when it publishes nothing.
    #[must_use]
    pub fn instance_row_of(&self, body: u32) -> Option<u32> {
        self.instance_rows
            .get(body as usize)
            .copied()
            .filter(|row| *row != INSTANCE_ROW_NONE)
    }

    /// Replaces the whole `body -> scene row` map the publish pass reads.
    ///
    /// # Why a whole table rather than one assignment at a time
    ///
    /// This is the hardest-to-misuse shape the API can take, for three reasons:
    ///
    /// * It is a *replacement*, not an edit: the map is exactly the last argument,
    ///   so there is no half-authored state and no way for a stale assignment to
    ///   survive a scene change. Dropping a body out of the slice unmaps it, which
    ///   is the only rule that composes when a scene rebuilds its instance table.
    /// * The pair is a struct with named fields
    ///   ([`ResidentInstanceMapping`]), so `body` and `scene_row` cannot be
    ///   swapped positionally at the call site — the mistake that would otherwise
    ///   produce a plausible-looking table in which every body draws another
    ///   body's transform.
    /// * Both directions are validated *before* anything is written: a body mapped
    ///   twice, or a row claimed by two bodies, is rejected rather than resolved by
    ///   iteration order. A row with two writers is a device-side race, and that is
    ///   the one failure mode this API exists to make impossible.
    ///
    /// A rejected call leaves the previous map in force, so a caller can keep
    /// stepping after a mistake.
    ///
    /// Authoring never clears the table itself: a row that leaves the map keeps
    /// whatever the last publish pass wrote into it, so a renderer must not assume
    /// an unmapped row is the identity.
    ///
    /// # Errors
    ///
    /// [`ResidentRigidError::InvalidInput`] when the world was built with
    /// `instance_capacity` `0`, when a `body` or a `scene_row` is outside its
    /// domain, or when the request maps a body or a row twice.
    /// [`ResidentRigidError::WorldPoisoned`] for a world that latched a run-time
    /// fault.
    pub fn author_instance_rows(
        &mut self,
        mappings: &[ResidentInstanceMapping],
    ) -> Result<(), ResidentRigidError> {
        self.refuse_if_poisoned()?;
        let table =
            validate_instance_mappings(mappings, self.body_count, self.config.instance_capacity)?;
        let (Some(row_table), Some(_)) = (&self.instance_row_table, &self.instances) else {
            return Err(ResidentRigidError::InvalidInput {
                what: "instance mapping",
                reason: "the world has no instance-transform table",
            });
        };
        // One upload of the whole map, ordered before the next frame's submit on
        // the same queue: the device therefore sees the new map from the next
        // step on, and never a mixture of two authoring calls.
        self.queue
            .write_buffer(row_table, 0, bytemuck::cast_slice(&table));
        let mapped = table
            .iter()
            .filter(|row| **row != INSTANCE_ROW_NONE)
            .count();
        self.instance_mapped = u32::try_from(mapped).unwrap_or(u32::MAX);
        self.instance_rows = table;
        Ok(())
    }

    /// Clears the map, so every body stops publishing.
    ///
    /// The table's contents are left exactly as the last publish pass left them:
    /// this is the "unmapped rows keep their contents" contract, and it is what
    /// lets a scene stop publishing without a full-table write or a stall.
    ///
    /// # Errors
    ///
    /// Same as [`Self::author_instance_rows`]. On a world with no table this is
    /// *not* an error only if it is already empty — a call on a world built with
    /// `instance_capacity: 0` is rejected like any other authoring call.
    pub fn clear_instance_rows(&mut self) -> Result<(), ResidentRigidError> {
        self.author_instance_rows(&[])
    }

    /// Copies the published instance-transform table back to the host.
    ///
    /// Diagnosis and testing only. This is a host synchronisation point — it
    /// submits a copy and waits for it, then counts itself in
    /// [`Self::host_sync_count`] — so it is deliberately *not* on the step path and
    /// a renderer must never call it per frame. A world with no table returns an
    /// empty vector and performs no sync.
    ///
    /// # Errors
    ///
    /// [`ResidentRigidError::WorldPoisoned`] for a poisoned world, and
    /// [`ResidentRigidError::DeviceFault`] if the copy or the map fails.
    pub fn read_instances(&mut self) -> Result<Vec<ResidentInstanceRow>, ResidentRigidError> {
        self.refuse_if_poisoned()?;
        let Some(instances) = self.instances.clone() else {
            return Ok(Vec::new());
        };
        let rows = self.config.instance_capacity;
        // Allocated on first use: a frame never reads the table, so the world's
        // steady-state footprint is the table alone.
        let staging = if let Some(staging) = self.instance_staging.clone() {
            staging
        } else {
            let staging = buffer::staging(
                &self.device,
                "resident-rigid-instance-staging",
                u64::from(rows) * INSTANCE_ROW_BYTES,
            );
            self.instance_staging = Some(staging.clone());
            staging
        };
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("resident-rigid-read-instances"),
            });
        buffer::copy(
            &mut encoder,
            &instances,
            &staging,
            u64::from(rows) * INSTANCE_ROW_BYTES,
        );
        self.queue.submit([encoder.finish()]);

        self.host_syncs += 1;
        let packed = buffer::try_read_back::<ResidentInstanceRow>(
            &self.ctx,
            &staging,
            "resident-rigid.read_instances",
        )
        .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;
        Ok(packed.into_iter().take(rows as usize).collect())
    }

    /// The number of joints this world was built with.
    #[must_use]
    pub fn joint_count(&self) -> u32 {
        self.joint_count
    }

    /// The joint capacity the configuration asked for, `0` meaning no joint
    /// stage.
    #[must_use]
    pub fn joint_capacity(&self) -> u32 {
        self.joint_capacity
    }

    /// The number of joint rows the world holds: eight per joint table slot.
    #[must_use]
    pub fn joint_row_capacity(&self) -> u32 {
        self.joint_row_capacity
    }

    /// The number of islands the articulation stage tracks.
    ///
    /// An island is one joint-connected component of the immutable joint table, so
    /// a body with no incident joint is an island of one and an unjointed world has
    /// one island per body. Sleeping and waking are decided per island, which is
    /// what makes a settled articulated scene gate as a whole instead of never.
    #[must_use]
    pub fn island_count(&self) -> u32 {
        self.island_count
    }

    /// The body indices of one island, ascending.
    ///
    /// Returns `None` for an island index at or past [`Self::island_count`]. The
    /// decomposition is a construction-time property of the joint table, so this
    /// answers from host state and never reads the device.
    #[must_use]
    pub fn island_bodies(&self, island: u32) -> Option<&[u32]> {
        let first = *self.island_offsets.get(island as usize)? as usize;
        let last = *self.island_offsets.get(island as usize + 1)? as usize;
        self.island_bodies.get(first..last)
    }

    /// The number of joint table slots actually allocated: the configured
    /// capacity, or one placeholder slot when the feature is off.
    #[must_use]
    pub fn joint_slots(&self) -> u32 {
        self.joint_slots
    }

    /// The number of frames submitted so far.
    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.steps
    }

    /// How many host synchronisation points this world has performed.
    ///
    /// The step path never increments this: only [`Self::read_bodies`] and the
    /// metrics drain do, and the latter only maps a buffer that is already
    /// available. A test asserting this counter is unchanged across a long run is
    /// asserting that a frame never waited on the device.
    #[must_use]
    pub fn host_sync_count(&self) -> u64 {
        self.host_syncs
    }

    /// Total device storage this world has allocated, in bytes.
    ///
    /// Every buffer the world owns is included — the resident state, the
    /// histograms, the hierarchy the refit maintains, the scan pyramids, and the
    /// metrics ring — so an allocation regression is visible without a profiler.
    /// The value is constant for the world's lifetime: no pass on the step path
    /// allocates.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let world = [
            &self.params,
            &self.bodies,
            &self.wake_flags,
            &self.counters,
            &self.pairs_a,
            &self.pairs_b,
            &self.manifold_a,
            &self.manifold_b,
            &self.impulses,
            &self.joints,
            &self.joint_impulses,
            &self.joint_params,
            &self.joint_pairs,
            &self.joint_rows,
            &self.joint_row_counts,
            &self.joint_row_tails,
            &self.joint_fanout,
            &self.articulation_params,
            &self.body_joints,
            &self.body_joint_offsets,
            &self.component_bodies,
            &self.component_offsets,
            &self.leaf_counts,
            &self.body_counts,
            &self.body_tails,
            &self.incidence,
            &self.args,
            &self.body_staging,
        ]
        .into_iter()
        .map(Buffer::size)
        .sum::<u64>();

        // Only present when the scene publishes instance transforms; absent is
        // exactly zero bytes, which is what makes `instance_capacity: 0` free.
        let published = [
            &self.instances,
            &self.instance_row_table,
            &self.instance_params,
            &self.instance_staging,
        ]
        .into_iter()
        .flatten()
        .map(Buffer::size)
        .sum::<u64>();

        let scans = [&self.leaf_scan, &self.body_scan, &self.joint_row_scan]
            .into_iter()
            .map(|chain| {
                chain.values.iter().map(Buffer::size).sum::<u64>()
                    + chain.params.iter().map(Buffer::size).sum::<u64>()
            })
            .sum::<u64>();

        let tree = self.tree.buffers().map_or(0, |inner| {
            [
                &inner.aabb_min,
                &inner.aabb_max,
                inner.sorted.keys(),
                inner.sorted.values(),
                &inner.left,
                &inner.right,
                &inner.parent,
                &inner.node_min,
                &inner.node_max,
            ]
            .into_iter()
            .map(Buffer::size)
            .sum::<u64>()
        });

        let metrics = self
            .metrics
            .slots
            .iter()
            .map(|slot| slot.staging.size())
            .sum::<u64>();

        world + published + scans + tree + metrics
    }

    /// The most recent metrics snapshot that has landed, if any.
    #[must_use]
    pub fn latest_metrics(&self) -> Option<ResidentMetrics> {
        self.latest
    }

    /// Drains the metrics ring without blocking and returns the newest snapshot
    /// it observed, if any.
    ///
    /// Slots whose counter copy is still in flight are skipped; this never
    /// waits for the device. A fault reported by the drained counters latches the
    /// world immediately, so the next [`Self::step`] fails.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::DeviceFault`] if the context has latched a
    /// device fault — including one raised asynchronously by a previous frame's
    /// metrics `map_async` callback — or if the non-blocking poll fails. A
    /// mapped slot that cannot be read while the device claims to be healthy
    /// also poisons the context, because the ring's mapping state is then
    /// unknowable.
    ///
    /// A drained slot whose counters report a scene fault still latches
    /// [`LatchedFailure`] rather than returning an error here: that condition is
    /// a property of the scene, observed on the next [`Self::step`] as
    /// [`ResidentRigidError::WorldPoisoned`].
    pub fn try_poll_metrics(&mut self) -> Result<Option<ResidentMetrics>, ResidentRigidError> {
        // `Poll` checks for completed work without waiting for new work.
        self.ctx
            .try_poll("resident-rigid.poll_metrics")
            .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;

        let mut seen: [Option<ResidentMetrics>; METRICS_SLOTS] = [None; METRICS_SLOTS];
        for (index, slot) in self.metrics.slots.iter_mut().enumerate() {
            if slot.state != SlotState::Mapping || !slot.ready.load(Ordering::Acquire) {
                continue;
            }
            let Ok(view) = slot.staging.slice(..).get_mapped_range() else {
                let fault = GpuFault::Internal {
                    stage: "resident-rigid.poll_metrics.map",
                };
                self.ctx.latch_fault(fault);
                return Err(ResidentRigidError::DeviceFault { fault });
            };
            let mut lanes = [0u32; COUNTER_ARRAY_LEN];
            for (lane, bytes) in lanes.iter_mut().zip(view.chunks_exact(4)) {
                *lane = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
            let gate_base = usize::try_from(COUNTER_BYTES / 4).unwrap_or(0);
            let mut joint_workgroups = [0u32; 3];
            for (lanes, groups) in joint_workgroups.iter_mut().enumerate() {
                let base = gate_base + lanes * 4;
                // The mirror is three `(x, y, z, unused)` blocks; the first lane
                // of each is the workgroup count.
                *groups = view
                    .get(base * 4..base * 4 + 4)
                    .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
                    .map_or(0, u32::from_le_bytes);
            }
            drop(view);
            slot.staging.unmap();
            slot.state = SlotState::Idle;
            seen[index] = Some(ResidentMetrics {
                pairs: lanes[COUNTER_PAIRS],
                points: lanes[COUNTER_POINTS],
                warm_started: lanes[COUNTER_WARM_ADOPTED],
                overflow: lanes[COUNTER_OVERFLOW],
                unsupported: lanes[COUNTER_UNSUPPORTED],
                skipped: lanes[COUNTER_SKIPPED],
                joint_workgroups,
                published_revision: lanes[COUNTER_PUBLISHED],
                frame_index: slot.frame,
            });
        }

        let mut newest = None;
        for metrics in seen.into_iter().flatten() {
            self.latch(metrics);
            self.latest = Some(metrics);
            newest = Some(metrics);
        }
        Ok(newest)
    }

    /// Drains the metrics ring without blocking and returns the newest snapshot
    /// it observed, if any.
    ///
    /// Slots whose counter copy is still in flight are skipped; this never
    /// waits for the device.
    ///
    /// # Panics
    ///
    /// Panics with the latched [`crate::context::GpuFault`]'s
    /// [`Display`](core::fmt::Display) if [`Self::try_poll_metrics`] fails. This
    /// infallible form remains because the benchmarks and smoke tests poll the
    /// ring for reporting and have no useful response to a lost device; a
    /// caller that does calls `try_poll_metrics`.
    pub fn poll_metrics(&mut self) -> Option<ResidentMetrics> {
        match self.try_poll_metrics() {
            Ok(metrics) => metrics,
            Err(fault) => panic!("{fault}"),
        }
    }

    /// Advances the world one frame.
    ///
    /// Records the whole frame — broad phase, narrow phase, incidence,
    /// substepped solve, integration, and the hierarchy refit — into a single
    /// command buffer, submits it, and returns. No host-visible value is read, so
    /// this function cannot block on the device.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::WorldPoisoned`] if an earlier frame
    /// overflowed a capacity or hit an unsupported pair, or if this frame's
    /// asynchronously drained counters report one, and
    /// [`ResidentRigidError::DeviceFault`] if the device that owns this world
    /// failed. A device fault can surface here from the drained metrics ring or
    /// from the frame's own metrics `map_async`; the frame was already
    /// submitted, so its result is unknown and the world must be rebuilt.
    pub fn step(&mut self) -> Result<(), ResidentRigidError> {
        self.refuse_if_poisoned()?;
        self.try_poll_metrics()?;
        self.refuse_if_poisoned()?;

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("resident-rigid-frame"),
            });

        let parity = self.parity;
        // Every per-body pass is dispatched over the live extent, not the slot
        // capacity: a retired or never-used slot above the extent is skipped both
        // by the dispatch bound and by the retired shape kind, so spare capacity
        // costs the arrays it reserves and nothing per frame.
        let body_count = self.body_extent;
        let leaf_count = self.leaf_count;

        // Frame prologue: turn the previous frame's movement flag into this
        // frame's broad-phase workgroup count, then clear the histograms and
        // counters, and snapshot the frame-start pose the substep linearisation
        // measures against. The argument builder runs first because
        // `reset_scratch` clears the flag it reads.
        self.dispatch_single(
            &mut encoder,
            &self.pipelines.build_motion_args,
            "build-motion-args",
            &self.bg_motion,
            1,
        );
        // The joint stage consumes the same flag, so its argument block is built
        // here too — before `reset_scratch` clears the lane both builders read.
        // One workgroup, one frame: the joint stage's own gate costs a single
        // compute dispatch per frame and no host work.
        if self.joint_count > 0 {
            self.dispatch_single(
                &mut encoder,
                &self.pipelines.build_joint_args,
                "build-joint-args",
                &self.bg_joint_args,
                1,
            );
        }
        self.dispatch(
            &mut encoder,
            &self.pipelines.reset_scratch,
            "reset-scratch",
            self.body_stride.max(leaf_count),
            parity,
        );
        self.dispatch(
            &mut encoder,
            &self.pipelines.capture_frame_pose,
            "capture-frame-pose",
            body_count,
            parity,
        );

        // Broad phase: per-owner-leaf counts, their exclusive scan, then the
        // emission into the scanned slabs.
        self.dispatch_indirect_on(
            &mut encoder,
            &self.pipelines.broadphase_count,
            "broadphase-count",
            &self.args_motion,
            parity,
        );
        self.record_scan(&mut encoder, &self.leaf_scan);
        self.dispatch_indirect_on(
            &mut encoder,
            &self.pipelines.broadphase_fill,
            "broadphase-fill",
            &self.args_motion,
            parity,
        );

        // The pair count is now on the device; turn it into an indirect block so
        // every later pair-shaped dispatch sizes itself.
        self.dispatch_single(
            &mut encoder,
            &self.pipelines.build_args,
            "build-args",
            &self.bg_args,
            1,
        );

        // Narrow phase and warm start.
        self.dispatch_indirect(
            &mut encoder,
            &self.pipelines.narrow_phase,
            "narrow-phase",
            parity,
        );
        self.dispatch_indirect(
            &mut encoder,
            &self.pipelines.warm_transfer,
            "warm-transfer",
            parity,
        );

        // Incidence: how many contact points touch each body, their exclusive
        // scan, the packed fill, then the per-body sort that makes the gather
        // order deterministic.
        self.dispatch_indirect(
            &mut encoder,
            &self.pipelines.incidence_count,
            "incidence-count",
            parity,
        );
        self.record_scan(&mut encoder, &self.body_scan);
        self.dispatch_indirect(
            &mut encoder,
            &self.pipelines.incidence_fill,
            "incidence-fill",
            parity,
        );
        self.dispatch(
            &mut encoder,
            &self.pipelines.incidence_sort,
            "incidence-sort",
            body_count,
            parity,
        );

        // A contact with an awake body wakes its sleeping partner now, before
        // the solver asks whether that partner is movable: waking inside the
        // solve would leave a one-frame window in which a sleeping body is
        // penetrated and does not respond. An articulated partner is reached the
        // same way, one pass earlier: `articulation_wake` turns "some body of this
        // island is awake" into a wake request for the whole island, so the joint
        // rows below never connect an awake body to an asleep one.
        if self.joint_count > 0 {
            self.dispatch_single(
                &mut encoder,
                &self.pipelines.articulation_wake,
                "articulation-wake",
                &self.bg_articulation,
                self.island_count.div_ceil(WORKGROUP),
            );
        }
        self.dispatch(
            &mut encoder,
            &self.pipelines.wake_apply,
            "wake-apply",
            body_count,
            parity,
        );

        // Joint rows: the same count / scan / fill / sort shape as the contact
        // incidence table, over the immutable joint slot map. The fanout counts
        // ride along in `joint_row_count` because a row set is relaxed by the
        // number of joint sets sharing a body, which is known before the solve.
        if self.joint_count > 0 {
            self.dispatch_joint_indirect(
                &mut encoder,
                &self.pipelines.joint_clear,
                "joint-clear",
                ARGS_BYTES,
            );
            self.dispatch_joint_indirect(
                &mut encoder,
                &self.pipelines.joint_row_count,
                "joint-row-count",
                0,
            );
            self.record_joint_row_scan(&mut encoder);
            self.dispatch_joint_indirect(
                &mut encoder,
                &self.pipelines.joint_row_fill,
                "joint-row-fill",
                0,
            );
            self.dispatch_joint_indirect(
                &mut encoder,
                &self.pipelines.joint_row_sort,
                "joint-row-sort",
                ARGS_BYTES,
            );
        }

        // Substepped solve. Each substep integrates velocities, re-applies the
        // warm start, re-linearises the contacts against the current pose, runs
        // the bias-bearing velocity iterations, integrates positions, then runs
        // the bias-free relaxation iterations.
        for _ in 0..self.substeps {
            self.dispatch(
                &mut encoder,
                &self.pipelines.integrate_velocities,
                "integrate-velocities",
                body_count,
                parity,
            );
            self.dispatch_indirect(
                &mut encoder,
                &self.pipelines.warm_start_impulse,
                "warm-start-impulse",
                parity,
            );
            self.dispatch(
                &mut encoder,
                &self.pipelines.gather_apply,
                "gather-warm-start",
                body_count,
                parity,
            );
            self.dispatch_indirect(
                &mut encoder,
                &self.pipelines.relinearise,
                "relinearise",
                parity,
            );
            // The joint warm start re-applies each joint's accumulated impulse
            // from the previous substep before the first iteration, so a settled
            // joint holds its load instead of re-deriving it from scratch.
            if self.joint_count > 0 {
                self.dispatch_joint_indirect(
                    &mut encoder,
                    &self.pipelines.joint_warm_start,
                    "joint-warm-start",
                    0,
                );
                self.dispatch_joint_indirect(
                    &mut encoder,
                    &self.pipelines.joint_apply,
                    "joint-gather-warm-start",
                    ARGS_BYTES,
                );
            }
            for _ in 0..self.velocity_iterations {
                self.dispatch_indirect(
                    &mut encoder,
                    &self.pipelines.solve_impulse,
                    "solve-impulse",
                    parity,
                );
                self.dispatch(
                    &mut encoder,
                    &self.pipelines.gather_apply,
                    "gather-solve",
                    body_count,
                    parity,
                );
                // Block Gauss-Seidel between contacts and joints: the joints
                // solve against the velocities the contact gather just produced,
                // and the next contact iteration solves against the velocities
                // the joint gather produces. Jacobi within each row set, so the
                // result stays independent of workgroup scheduling.
                if self.joint_count > 0 {
                    self.dispatch_joint_indirect(
                        &mut encoder,
                        &self.pipelines.joint_solve,
                        "joint-solve",
                        0,
                    );
                    self.dispatch_joint_indirect(
                        &mut encoder,
                        &self.pipelines.joint_apply,
                        "joint-gather-solve",
                        ARGS_BYTES,
                    );
                }
            }
            self.dispatch(
                &mut encoder,
                &self.pipelines.integrate_positions,
                "integrate-positions",
                body_count,
                parity,
            );
            // Position-level joint projection: it removes the drift the substep
            // just integrated, without touching a velocity, so it cannot inject
            // energy. The relax iterations below then re-solve the anchor
            // velocities against the corrected pose.
            if self.joint_count > 0 {
                self.dispatch_joint_indirect(
                    &mut encoder,
                    &self.pipelines.joint_project,
                    "joint-project",
                    0,
                );
                self.dispatch_joint_indirect(
                    &mut encoder,
                    &self.pipelines.joint_apply_position,
                    "joint-apply-position",
                    ARGS_BYTES,
                );
            }
            for _ in 0..self.relax_iterations {
                self.dispatch_indirect(
                    &mut encoder,
                    &self.pipelines.relax_impulse,
                    "relax-impulse",
                    parity,
                );
                self.dispatch(
                    &mut encoder,
                    &self.pipelines.gather_apply,
                    "gather-relax",
                    body_count,
                    parity,
                );
                if self.joint_count > 0 {
                    self.dispatch_joint_indirect(
                        &mut encoder,
                        &self.pipelines.joint_relax,
                        "joint-relax",
                        0,
                    );
                    self.dispatch_joint_indirect(
                        &mut encoder,
                        &self.pipelines.joint_apply,
                        "joint-gather-relax",
                        ARGS_BYTES,
                    );
                }
            }
        }

        // Restitution is a per-frame decision against the pre-solve approach
        // speed, so it runs after every substep rather than inside them. Each
        // sweep is followed by its own gather, so the next sweep sees the normal
        // velocities this one produced and only has to drive down the residual:
        // the sweep itself recomputes the impulse from the live velocity, so
        // repeating it without a gather in between would apply it twice.
        //
        // One sweep is the default and is bit-identical to the single-pass
        // behaviour a world built before this knob existed had. More sweeps cost
        // one solve plus one gather per sweep and are a per-scene trade: they pay
        // off when several contact points share a body within one frame, which is
        // exactly the case a single sweep resolves sequentially.
        for _ in 0..self.config.restitution_iterations {
            self.dispatch_indirect(
                &mut encoder,
                &self.pipelines.restitution_impulse,
                "restitution-impulse",
                parity,
            );
            self.dispatch(
                &mut encoder,
                &self.pipelines.gather_apply,
                "gather-restitution",
                body_count,
                parity,
            );
        }

        // Record whether this frame left any body off its frame-start pose: the
        // gate the next frame's broad phase reads. This runs after the last
        // solve pass, so it observes the frame's final pose.
        self.dispatch(
            &mut encoder,
            &self.pipelines.motion_probe,
            "motion-probe",
            body_count,
            parity,
        );

        // Frame epilogue: primitive boxes, quiet timers, then the incremental
        // hierarchy refit the next frame's broad phase traverses.
        self.dispatch(
            &mut encoder,
            &self.pipelines.update_aabb,
            "update-aabb",
            body_count,
            parity,
        );
        // Sleep: with no joints, one pass decides per body exactly as it always
        // has. With joints, the timer advances per body under the articulated
        // criterion and the freeze happens per island, so an articulated scene
        // gates as one unit or not at all. The two decisions cannot share a pass:
        // a body may only be frozen together with the rest of its island, and only
        // the island scan knows whether that is allowed.
        if self.joint_count > 0 {
            self.dispatch_single(
                &mut encoder,
                &self.pipelines.articulation_tick,
                "articulation-tick",
                &self.bg_articulation,
                body_count.div_ceil(WORKGROUP),
            );
            self.dispatch_single(
                &mut encoder,
                &self.pipelines.articulation_promote,
                "articulation-promote",
                &self.bg_articulation,
                self.island_count.div_ceil(WORKGROUP),
            );
        } else {
            self.dispatch(
                &mut encoder,
                &self.pipelines.sleep_update,
                "sleep-update",
                body_count,
                parity,
            );
        }

        // Zero-copy publish: the frame's final poses are now fixed, so mirror the
        // mapped ones into the renderer's instance-transform table. This is the
        // last thing that reads a pose and the only pass a renderer consumes
        // directly; it runs inside this frame's encoder and submission, so the
        // table is never sampled between a solve and its copy, and it writes
        // nothing back to the host.
        //
        // It is deliberately not gated by the movement flag: a settled scene's
        // poses do not change, but the revision still has to advance once per
        // frame, and a renderer uses that "the table I sampled is this frame's" to
        // decide whether it must re-upload anything. The cost is one dispatch per
        // frame while a map is authored — and zero dispatches, not a cheap one,
        // when it is not.
        if self.instance_mapped > 0
            && let Some(bg_instance) = &self.bg_instance
        {
            self.dispatch_single(
                &mut encoder,
                &self.pipelines.publish_instances,
                "publish-instances",
                bg_instance,
                body_count.div_ceil(WORKGROUP),
            );
        }
        self.dispatch_single(
            &mut encoder,
            &self.pipelines.clear_bounds,
            "clear-bounds",
            &self.bg_clear,
            self.num_internal.div_ceil(WORKGROUP),
        );
        self.dispatch_single(
            &mut encoder,
            &self.pipelines.build_bounds,
            "build-bounds",
            &self.bg_bbox,
            leaf_count.div_ceil(WORKGROUP),
        );

        // Metrics: copy the counter block into a free staging slot. The map is
        // requested after submission, never awaited.
        let slot = self.free_metrics_slot();
        if let Some(slot) = slot {
            buffer::copy(
                &mut encoder,
                &self.counters,
                &self.metrics.slots[slot].staging,
                COUNTER_BYTES,
            );
            // Mirror the joint gate's own argument block into the same slot, so
            // "the joint stage ran" is a number the host can audit without a
            // readback stall. The copy is ordered after the gate kernel that
            // wrote it by being recorded later in the same encoder.
            encoder.copy_buffer_to_buffer(
                &self.args_joint,
                0,
                &self.metrics.slots[slot].staging,
                COUNTER_BYTES,
                JOINT_GATE_BYTES,
            );
        }

        let frame = self.steps;
        self.queue.submit([encoder.finish()]);
        self.parity ^= 1;
        self.steps += 1;

        if let Some(slot) = slot {
            let slot = &mut self.metrics.slots[slot];
            slot.frame = frame;
            slot.state = SlotState::Mapping;
            slot.ready.store(false, Ordering::Release);
            let ready = Arc::clone(&slot.ready);
            let latch = self.ctx.fault_latch();
            slot.staging
                .slice(..)
                .map_async(MapMode::Read, move |result| {
                    // The callback is the one reliable loss signal: the copy
                    // into the ring never completed, so record which pass
                    // observed it before marking the slot readable.
                    if result.is_err() {
                        latch.trip(GpuFault::DeviceLost {
                            stage: "resident-rigid.step.metrics_map",
                        });
                    }
                    ready.store(true, Ordering::Release);
                });
            // Observe a fault raised by this frame's own map before reporting
            // success: a frame submitted to a dead device is not a step.
            self.ctx
                .try_poll("resident-rigid.step.metrics_map")
                .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;
        }

        Ok(())
    }

    /// Nudges one body awake by setting its linear velocity, without a sync.
    ///
    /// A settled world has no other way in: every wake path is device-side and
    /// `reset_scratch` clears the per-body wake flags at the head of each frame, so
    /// a host cannot raise `FLAG_WAKE` between frames and have it survive. This
    /// method is the deliberate exception — the one place the host writes live
    /// simulation state — and it exists because the alternative, rebuilding the
    /// world, would discard exactly the settled state the caller wanted to poke.
    ///
    /// It writes three things, each for a reason:
    ///
    /// - `flags.x = FLAG_DYNAMIC`, the only way to clear `FLAG_ASLEEP`: while a
    ///   body is asleep `sleep_update` zeroes its velocity every frame and never
    ///   wakes it on its own, so a velocity write alone would be discarded.
    /// - `lin.xyz = linear`, the velocity the body starts the next frame with. The
    ///   write only covers the flag word, so the packed shape kind beside it is
    ///   untouched.
    /// - `counters[COUNTER_MOVED] = 1`, which opens this frame's movement gate:
    ///   the device is told what its own probe would have reported, that state
    ///   changed since the last frame. Without it the poke would only take effect
    ///   one frame later, because the probe that observes the new velocity runs at
    ///   the *end* of the frame.
    ///
    /// Nothing here waits on the device or reads anything back, so
    /// [`Self::host_sync_count`] does not move, and the writes are ordered before
    /// every command of the next [`Self::step`] because they travel on the same
    /// queue. This is a per-poke host write, not a per-frame one: a world stepped
    /// every frame without a poke still runs with zero host interaction.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::WorldPoisoned`] for a world that has latched a
    /// run-time fault, and [`ResidentRigidError::InvalidInput`] if `index` is not a
    /// body of this world or `linear` is not finite.
    pub fn wake_body(&mut self, index: u32, linear: Vec3) -> Result<(), ResidentRigidError> {
        self.refuse_if_poisoned()?;
        if index >= self.body_extent || !self.slot_is_live(index) {
            return Err(ResidentRigidError::InvalidInput {
                what: "wake_body index",
                reason: "index must address a live body of this world",
            });
        }
        if !linear.is_finite() {
            return Err(ResidentRigidError::InvalidInput {
                what: "wake_body velocity",
                reason: "velocity must be finite",
            });
        }

        let lane = u64::from(index) * BODY_BYTES;
        let flags = core::mem::offset_of!(GpuBody, flags);
        let lin = core::mem::offset_of!(GpuBody, lin);
        self.queue.write_buffer(
            &self.bodies,
            lane + flags as u64,
            &FLAG_DYNAMIC.to_le_bytes(),
        );
        self.queue.write_buffer(
            &self.bodies,
            lane + lin as u64,
            bytemuck::bytes_of(&[linear.x, linear.y, linear.z, 0.0_f32]),
        );
        // The quiet timer restarts, so a body poked to a standstill is not
        // re-promoted on the next frame because of time it spent asleep.
        self.queue.write_buffer(
            &self.bodies,
            lane + BODY_QUIET_TIMER_OFFSET,
            &0.0_f32.to_le_bytes(),
        );
        self.queue.write_buffer(
            &self.counters,
            COUNTER_MOVED as u64 * 4,
            &1_u32.to_le_bytes(),
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Runtime body mutation
    // -----------------------------------------------------------------------

    /// The handle of the body in `slot`, or `None` when the slot holds no live
    /// body.
    ///
    /// This is how an authored body index becomes a handle: the world mints the
    /// same value [`add_body`](Self::add_body) would have returned for that slot,
    /// generation included, so a caller that keeps indices can still address a
    /// body across a removal that reused the slot.
    #[must_use]
    pub fn body_handle(&self, slot: u32) -> Option<ResidentBodyHandle> {
        if slot >= self.body_capacity {
            return None;
        }
        if !self.slot_is_live(slot) {
            return None;
        }
        Some(ResidentBodyHandle::new(
            slot,
            self.body_generations
                .get(slot as usize)
                .copied()
                .unwrap_or(0),
            self.world_id,
        ))
    }

    /// Adds one body to a running world and returns the handle that names it.
    ///
    /// This is the runtime counterpart of the body list
    /// [`new_with_joints`](Self::new_with_joints) takes: spawning a ragdoll, a
    /// debris piece or a spawned prop no longer means rebuilding the world, which
    /// would drop every warm-start impulse and re-upload the hierarchy. The body is
    /// the same typed description the constructor accepts and it is validated by the
    /// same rules, so a body is rejected for the same reason whether it was authored
    /// or added.
    ///
    /// # Contract
    ///
    /// * **No host synchronisation.** The slot, the generations and the shape-pair
    ///   matrix are all host state, so an add never reads the device back:
    ///   [`host_sync_count`](Self::host_sync_count) does not move. No bind group is
    ///   rebuilt either — every buffer was allocated at capacity — so the cost does
    ///   not grow with the number of mutations the world has seen.
    /// * **The cost is one lane, one submit.** 176 bytes for the body, 16 for the
    ///   parameter counts, 4 for the articulation count and 4 for the publish count
    ///   (when the world publishes), plus the articulation rebake — the joint
    ///   adjacency, the island lists and the component offsets, `O(live bodies +
    ///   joints)` host bytes — plus one submitted command buffer holding the box
    ///   rewrite of the live extent and the full hierarchy refit (`leaf_count`
    ///   invocations of `build_bounds`, plus `num_internal` of `clear_bounds`).
    ///   Nothing is allocated and nothing is read back.
    /// * **The slot is reused, never reclaimed.** A new body takes the lowest free
    ///   slot, so filling spare capacity the first time grows the dispatched extent
    ///   by one body and nothing else; after a removal the slot comes back from the
    ///   free list with its previous pose. Only the extent bounds the per-frame
    ///   passes, so a world with capacity and no live bodies still costs its leaves
    ///   and nothing per body.
    /// * **Nothing partial on rejection.**
    ///   [`BodyCapacityExceeded`](ResidentRigidError::BodyCapacityExceeded), the
    ///   constructor's body rejections and
    ///   [`UnsupportedPair`](ResidentRigidError::UnsupportedPair) are all raised
    ///   before the first device write: a refused add leaves the free list, the
    ///   generations, the device lanes and the articulation tables untouched.
    ///
    /// # Errors
    ///
    /// [`WorldPoisoned`](ResidentRigidError::WorldPoisoned) for a world that has
    /// latched a run-time fault, [`BodyCapacityExceeded`](ResidentRigidError::BodyCapacityExceeded)
    /// when every slot is live, the constructor's own body rejections
    /// ([`InvalidInput`](ResidentRigidError::InvalidInput),
    /// [`UnsupportedShape`](ResidentRigidError::UnsupportedShape)) and
    /// [`UnsupportedPair`](ResidentRigidError::UnsupportedPair) when the new body's
    /// shape has no manifold kernel against a live body's shape (in practice: a
    /// second halfspace).
    pub fn add_body(
        &mut self,
        body: ResidentBody,
    ) -> Result<ResidentBodyHandle, ResidentRigidError> {
        self.refuse_if_poisoned()?;
        // Reserve the slot without committing: every rejection below returns before
        // the first write, so a refused add cannot leave a half-mutated world.
        let Some(slot) = self.body_free.last().copied() else {
            return Err(ResidentRigidError::BodyCapacityExceeded {
                bodies: self.body_count as usize + 1,
                capacity: self.body_capacity,
            });
        };
        let body = body.validated()?;
        self.check_added_pairs(body.shape)?;
        let packed = pack_body(&body);

        // The lane first: the refit below reads it, and the frame that follows is
        // the first that sees the body.
        self.queue.write_buffer(
            &self.bodies,
            u64::from(slot) * BODY_BYTES,
            bytemuck::bytes_of(&packed),
        );
        // A slot that has been used before may still be mapped to a scene row. A new
        // body starts unpublished — the caller maps it with `author_instance_rows` —
        // so the stale mapping is dropped here rather than publishing a body into a
        // row the caller believes is still the previous one's.
        if self.instance_mapped > 0 {
            self.instance_rows[slot as usize] = INSTANCE_ROW_NONE;
            if let Some(table) = &self.instance_row_table {
                self.queue.write_buffer(
                    table,
                    u64::from(slot) * 4,
                    &INSTANCE_ROW_NONE.to_le_bytes(),
                );
            }
        }
        self.body_authored[slot as usize] = packed;
        self.body_boxes[slot as usize] = body_aabb(&body);
        self.body_count += 1;
        self.body_extent = self.body_extent.max(slot + 1);
        self.body_free.pop();

        self.publish_body_counts();
        self.refit_boxes(self.body_extent);
        self.rebake_articulation();
        Ok(ResidentBodyHandle::new(
            slot,
            self.body_generations
                .get(slot as usize)
                .copied()
                .unwrap_or(0),
            self.world_id,
        ))
    }

    /// Removes one body from a running world.
    ///
    /// The body's slot is retired — not reclaimed — and its incidence of the world
    /// goes with it: **every joint attached to the body is killed**, because a joint
    /// row naming a retired slot would be a dangling row, and refusing instead would
    /// put the burden of unwinding a ragdoll on every caller. The alternative
    /// contract (refuse until the caller removes the joints) would make the common
    /// case — "delete this body and its constraints" — a two-step dance through a
    /// typed error, and would still need the same sweep to be written by hand. The
    /// incident joints are therefore retired here, in one mutation, and their
    /// handles become [`BodyHandleReleased`](ResidentRigidError::BodyHandleReleased)
    /// like any other removed joint's.
    ///
    /// # Contract
    ///
    /// * **The island wakes first.** A body that is about to vanish must not leave
    ///   its neighbours in a sleep state they only inherited because it was there:
    ///   the island the body belonged to — and, because islands here are made of
    ///   joints rather than contacts, every body whose authored box touched the
    ///   departing one — is woken *before* the body is retired, so the remaining
    ///   members integrate, re-settle and fall asleep again on their own terms. That
    ///   second wake is a host pass over the mirrored boxes: no dispatch, no
    ///   readback, and a body that is merely near without touching stays asleep.
    ///   This is the same wake a joint mutation performs, for the same
    ///   reason.
    /// * **No host synchronisation.** Nothing here needs a readback: the incident
    ///   joints come from the host-side joint table, the island from the host-side
    ///   articulation tables and the masses from the host-side body mirror this
    ///   world keeps for exactly this purpose.
    ///   [`host_sync_count`](Self::host_sync_count) does not move.
    /// * **What it uploads.** One retired body lane (176 bytes), one 4-byte kind
    ///   stamp and one 64-byte impulse clear per killed joint, the parameter blocks
    ///   whose counts changed, the articulation tables the rebake rewrites, and one
    ///   hierarchy refit over the pre-removal extent so the retired leaf's box is
    ///   inverted before the next broad phase. No bind group is rebuilt.
    /// * **A published body stops publishing.** If the body was mapped to a scene
    ///   row its mapping is dropped and the row it last published is blanked, so a
    ///   renderer sampling the table cannot draw the final pose of a body that no
    ///   longer exists.
    /// * **Nothing partial on rejection.** A foreign world, an out-of-range slot and
    ///   a spent generation all fail before the first write.
    ///
    /// # Errors
    ///
    /// [`WorldPoisoned`](ResidentRigidError::WorldPoisoned) for a world that has
    /// latched a run-time fault,
    /// [`BodyHandleUnknown`](ResidentRigidError::BodyHandleUnknown) for a handle from
    /// another world or a slot this world never issued, and
    /// [`BodyHandleReleased`](ResidentRigidError::BodyHandleReleased) for a handle
    /// whose body has already been removed.
    pub fn remove_body(&mut self, handle: ResidentBodyHandle) -> Result<(), ResidentRigidError> {
        self.refuse_if_poisoned()?;
        let slot = self.slot_of_live_body(handle)?;

        // Wake first, while the tables still include the body: the neighbours keep
        // their velocity state and their timer, and "one member of this island is
        // about to vanish" must not read as "everything is still at rest".
        self.wake_island(slot);
        self.wake_touched(slot);

        // A joint row may not name a retired slot, so the joints die with the body.
        self.retire_incident_joints(slot);

        // The retired lane is written before the refit: `update_aabb` reads it and
        // gives the leaf an inverted box, which is what takes the slot out of the
        // broad phase without touching the tree's shape.
        let extent_before = self.body_extent;
        let retired = GpuBody::retired();
        self.queue.write_buffer(
            &self.bodies,
            u64::from(slot) * BODY_BYTES,
            bytemuck::bytes_of(&retired),
        );
        self.body_authored[slot as usize] = retired;
        self.body_boxes[slot as usize] = retired_box();
        self.body_count -= 1;
        if let Some(generation) = self.body_generations.get_mut(slot as usize) {
            *generation = generation.wrapping_add(1);
        }
        self.body_free.push(slot);

        if let Some(row) = self
            .instance_rows
            .get_mut(slot as usize)
            .filter(|row| **row != INSTANCE_ROW_NONE)
        {
            let published = *row;
            *row = INSTANCE_ROW_NONE;
            self.instance_mapped = self.instance_mapped.saturating_sub(1);
            if let Some(table) = &self.instances {
                let blank = ResidentInstanceRow::zeroed();
                self.queue.write_buffer(
                    table,
                    u64::from(published) * INSTANCE_ROW_BYTES,
                    bytemuck::bytes_of(&blank),
                );
            }
        }
        if let Some(table) = &self.instance_row_table {
            self.queue
                .write_buffer(table, u64::from(slot) * 4, &INSTANCE_ROW_NONE.to_le_bytes());
        }

        // Refit over the extent the body was still inside, then shrink the extent
        // over the retired lanes at the top of it. Both orders are needed: the refit
        // has to see the retired lane, and the extent has to be the post-removal one
        // before the frame's per-body passes run.
        self.refit_boxes(extent_before);
        while self.body_extent > 0
            && self
                .body_authored
                .get(self.body_extent as usize - 1)
                .is_some_and(|lane: &GpuBody| lane.is_retired())
        {
            self.body_extent -= 1;
        }
        self.publish_body_counts();
        self.rebake_articulation();
        Ok(())
    }

    /// Whether `slot` holds a live body.
    fn slot_is_live(&self, slot: u32) -> bool {
        self.body_authored
            .get(slot as usize)
            .is_some_and(|body| !body.is_retired())
    }

    /// Resolves a handle to the slot of a live body.
    fn slot_of_live_body(&self, handle: ResidentBodyHandle) -> Result<u32, ResidentRigidError> {
        let slot = handle.slot();
        if handle.world() != self.world_id || slot >= self.body_capacity {
            return Err(ResidentRigidError::BodyHandleUnknown { slot });
        }
        // A live slot whose generation moved on is a *stale* handle: the caller
        // kept it across a removal and another body took the slot. Without this
        // check the stale handle would retire the body that replaced it.
        let generation = self
            .body_generations
            .get(slot as usize)
            .copied()
            .unwrap_or(0);
        if !self.slot_is_live(slot) || generation != handle.generation() {
            return Err(ResidentRigidError::BodyHandleReleased {
                slot,
                generation: handle.generation(),
            });
        }
        Ok(slot)
    }

    /// Checks the new body's shape against every live body's shape.
    ///
    /// The pair matrix is the constructor's: `pair_is_supported` decides, and the
    /// only pair it rejects is two halfspaces, which have no bounded contact patch.
    /// A single live halfspace combined with a new one is the case that matters, but
    /// the loop is written against the matrix rather than against that one pair so
    /// the two checks cannot drift apart.
    fn check_added_pairs(&self, shape: ResidentShape) -> Result<(), ResidentRigidError> {
        for lane in &self.body_authored {
            if lane.is_retired() {
                continue;
            }
            let Some(other) = shape_of_kind(lane.shape_kind()) else {
                continue;
            };
            if !pair_is_supported(shape, other) {
                return Err(ResidentRigidError::UnsupportedPair {
                    a: shape.name(),
                    b: other.name(),
                });
            }
        }
        // The new body is not in the mirror yet, so its diagonal is checked here —
        // and only when a body of the same kind is already live, because a lone body
        // never forms a pair with itself.
        if !pair_is_supported(shape, shape)
            && self
                .body_authored
                .iter()
                .any(|lane| !lane.is_retired() && lane.shape_kind() == shape.kind())
        {
            return Err(ResidentRigidError::UnsupportedPair {
                a: shape.name(),
                b: shape.name(),
            });
        }
        Ok(())
    }

    /// Retires every joint attached to `body`, returning how many were killed.
    ///
    /// This is the joint-side half of [`remove_body`](Self::remove_body): the joints
    /// are stamped dead exactly as [`remove_joint`](Self::remove_joint) stamps them,
    /// so their handles become released, their impulses are cleared and their slots
    /// return to the joint free list. The rebake at the end of the mutation rewrites
    /// the articulation tables; nothing here publishes counts.
    fn retire_incident_joints(&mut self, body: u32) -> u32 {
        let mut killed = 0_u32;
        for slot in 0..self.joint_slots {
            let index = slot as usize;
            let Some(joint) = self.joint_table.get(index).copied().flatten() else {
                continue;
            };
            if joint.ab[0] != body && joint.ab[1] != body {
                continue;
            }
            self.joint_table[index] = None;
            self.queue.write_buffer(
                &self.joints,
                u64::from(slot) * JOINT_BYTES + JOINT_KIND_OFFSET as u64,
                &JOINT_KIND_DEAD.to_le_bytes(),
            );
            self.clear_slot_impulses(slot);
            self.joint_count = self.joint_count.saturating_sub(1);
            if let Some(generation) = self.joint_generations.get_mut(index) {
                *generation = generation.wrapping_add(1);
            }
            self.joint_free.push(slot);
            killed += 1;
        }
        while self.joint_extent > 0
            && self
                .joint_table
                .get(self.joint_extent as usize - 1)
                .is_none_or(Option::is_none)
        {
            self.joint_extent -= 1;
        }
        killed
    }

    /// Wakes every dynamic body of the island `body` belongs to.
    ///
    /// The mass column comes from the host mirror, not from a readback: a body's
    /// inverse mass is authored and never changes on the device, so the mirror is
    /// the same answer for free.
    fn wake_island(&mut self, body: u32) {
        let Some(island) = self.body_island.get(body as usize).copied() else {
            return;
        };
        if island == ISLAND_NONE {
            return;
        }
        let island = island as usize;
        let (Some(start), Some(end)) = (
            self.island_offsets.get(island).copied(),
            self.island_offsets.get(island + 1).copied(),
        ) else {
            return;
        };
        let Some(members) = self.island_bodies.get(start as usize..end as usize) else {
            return;
        };
        // Copied out: the wake writes below take `&mut self`.
        let members = members.to_vec();
        for member in members {
            // A static body is never "awake": it does not integrate, and stamping the
            // dynamic flag on it would make the sleep stage treat it as promotable.
            let dynamic = self
                .body_authored
                .get(member as usize)
                .is_some_and(|lane| !lane.is_retired() && lane.material[0] > 0.0);
            if dynamic {
                self.wake_lane(member);
            }
        }
        self.write_moved();
    }

    /// Wakes every body whose box touches the departing body's box.
    ///
    /// Islands here are made of joints, not contacts, so
    /// [`wake_island`](Self::wake_island) cannot see a box that merely *rests* on
    /// the one being removed — and a resting body is exactly the one that loses its
    /// support. The contact graph lives on the device, so the alternative would be a
    /// readback; this walks the host mirror of the authored boxes instead, which is
    /// exact for the same reason [`Self::body_authored`] is: a body's box only moves
    /// when the host moves it. Cost is one host pass over the live extent per
    /// removal — no dispatch, no readback.
    fn wake_touched(&mut self, slot: u32) -> u32 {
        let Some(departing) = self.body_boxes.get(slot as usize).copied() else {
            return 0;
        };
        let region = Aabb::new(
            departing.min - Vec3::splat(WAKE_MARGIN),
            departing.max + Vec3::splat(WAKE_MARGIN),
        );
        // Collected first: the wake writes below take `&mut self`.
        let mut woke: Vec<u32> = Vec::new();
        for (index, lane) in self.body_authored.iter().enumerate() {
            if index as u32 == slot || lane.is_retired() || lane.material[0] <= 0.0 {
                continue;
            }
            // The mirror cannot tell a sleeping body from an awake one — the sleep
            // bit is device state, and this lane never sees a device write — so the
            // test is the box alone. Waking a body that was already awake costs it
            // one quiet period and nothing else.
            let Some(boxes) = self.body_boxes.get(index).copied() else {
                continue;
            };
            if boxes.min.x > region.max.x
                || region.min.x > boxes.max.x
                || boxes.min.y > region.max.y
                || region.min.y > boxes.max.y
                || boxes.min.z > region.max.z
                || region.min.z > boxes.max.z
            {
                continue;
            }
            woke.push(index as u32);
        }
        for body in &woke {
            self.wake_lane(*body);
        }
        if !woke.is_empty() {
            self.write_moved();
        }
        u32::try_from(woke.len()).unwrap_or(u32::MAX)
    }

    /// Marks one lane awake.
    ///
    /// Writing the dynamic flag replaces `flags.x` wholesale, which is what clears
    /// the sleep bit; the quiet timer restarts because the time a body spent asleep
    /// must not re-promote it the moment something touches it.
    fn wake_lane(&mut self, body: u32) {
        let lane = u64::from(body) * BODY_BYTES;
        let flags = core::mem::offset_of!(GpuBody, flags) as u64;
        self.queue
            .write_buffer(&self.bodies, lane + flags, &FLAG_DYNAMIC.to_le_bytes());
        self.queue.write_buffer(
            &self.bodies,
            lane + BODY_QUIET_TIMER_OFFSET,
            &0.0_f32.to_le_bytes(),
        );
    }

    /// Reopens the movement gate for the frame that follows a mutation.
    fn write_moved(&mut self) {
        self.queue.write_buffer(
            &self.counters,
            COUNTER_MOVED as u64 * 4,
            &1_u32.to_le_bytes(),
        );
    }

    /// Publishes the body counts a mutation changed.
    ///
    /// Three blocks carry a body count: the frame parameters (`counts.x` the live
    /// extent every per-body pass is dispatched over, `counts.y` the lane stride the
    /// scans fold, `counts.z`/`counts.w` the capacities, which never change), the
    /// articulation parameters (`counts.x`, the per-body timer pass) and, when the
    /// world publishes, the instance parameters (`counts.x`, the publish pass). The
    /// joint parameters are the joint mutation's business; a body mutation only
    /// changes them through the rebake.
    fn publish_body_counts(&mut self) {
        let counts = [
            self.body_extent.to_le_bytes(),
            self.body_stride.to_le_bytes(),
            self.pair_capacity.to_le_bytes(),
            self.leaf_count.to_le_bytes(),
        ]
        .concat();
        self.queue
            .write_buffer(&self.params, PARAMS_COUNTS_OFFSET, &counts);
        self.queue.write_buffer(
            &self.articulation_params,
            0,
            &self.body_extent.to_le_bytes(),
        );
        if let Some(params) = &self.instance_params {
            self.queue
                .write_buffer(params, 0, &self.body_extent.to_le_bytes());
        }
    }

    /// Refits the hierarchy after a body mutation, in the frame's own submission
    /// form but on its own submit.
    ///
    /// `update_aabb` rewrites the primitive boxes from the body lanes, `clear_bounds`
    /// retires the interior nodes and `build_bounds` climbs back — the same three
    /// passes the frame runs, over `extent` instead of the frame's extent, so a lane
    /// that has just been retired is inside the rewrite and gets its inverted box.
    /// One encoder, one submit, no readback. The frame's own refit stays where it is,
    /// so the two never disagree: this one is submitted after it and before the next
    /// frame's broad phase.
    fn refit_boxes(&mut self, extent: u32) {
        let parity = self.parity;
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("resident-rigid-body-mutation-refit"),
            });
        self.dispatch(
            &mut encoder,
            &self.pipelines.update_aabb,
            "mutation-update-aabb",
            extent,
            parity,
        );
        self.dispatch_single(
            &mut encoder,
            &self.pipelines.clear_bounds,
            "mutation-clear-bounds",
            &self.bg_clear,
            self.num_internal.div_ceil(WORKGROUP),
        );
        self.dispatch_single(
            &mut encoder,
            &self.pipelines.build_bounds,
            "mutation-build-bounds",
            &self.bg_bbox,
            self.leaf_count.div_ceil(WORKGROUP),
        );
        self.queue.submit([encoder.finish()]);
    }

    // -----------------------------------------------------------------------
    // Runtime joint mutation
    // -----------------------------------------------------------------------

    /// Adds a joint to a running world and returns the handle that names it.
    ///
    /// This is the runtime counterpart of the joint list
    /// [`new_with_joints`](Self::new_with_joints) takes: spawning a ragdoll, or
    /// dismembering one, no longer means rebuilding the world. The joint is the
    /// same typed description the constructor accepts and it is validated by the
    /// same rules, in the same order, so a joint is rejected for the same reason
    /// whether it was authored or added.
    ///
    /// # Contract
    ///
    /// * **Call it between frames.** A mutation rewrites one joint table slot, the
    ///   articulation tables and the joint stage's dispatch counts. It has no
    ///   re-entrancy and must not be called from inside a frame: the frame recorded
    ///   after it is the first that sees the change.
    /// * **The reference pose is the current pose.** A joint's anchors, hinge axes
    ///   and limits are measured against the pose the two bodies are in when the
    ///   joint is created, so a runtime joint is authored against where the world
    ///   *is*, not against where the scene was authored. That needs the live
    ///   orientation, which only the device knows: this call performs **one** body
    ///   readback and counts it in [`host_sync_count`](Self::host_sync_count). It is
    ///   a mutation cost, not a step cost, and it is the only host sync a mutation
    ///   performs — [`remove_joint`](Self::remove_joint) performs none.
    /// * **The merged island wakes.** The two bodies may have belonged to islands
    ///   that disagreed about being at rest, so the whole merged island is woken
    ///   rather than the two endpoints: waking only the endpoints could leave a
    ///   joint row connecting an awake dynamic body to an asleep one, which is the
    ///   invariant the sleep stage rests on. The cost is one frame of solver work
    ///   for an island that was already settling, not a rebuild.
    /// * **Nothing partial on rejection.** The slot is chosen before anything is
    ///   written and every rejection returns before the free list, the generation
    ///   table, the device table and the articulation tables are touched.
    ///
    /// # Errors
    ///
    /// The constructor's joint rejections —
    /// [`JointBodyOutOfRange`](ResidentRigidError::JointBodyOutOfRange),
    /// [`JointBetweenStaticBodies`](ResidentRigidError::JointBetweenStaticBodies),
    /// [`DegenerateJointAxis`](ResidentRigidError::DegenerateJointAxis),
    /// [`JointInvalid`](ResidentRigidError::JointInvalid) — plus
    /// [`JointCapacityExceeded`](ResidentRigidError::JointCapacityExceeded) once
    /// every slot is in use,
    /// [`WorldPoisoned`](ResidentRigidError::WorldPoisoned) for a latched world, and
    /// [`DeviceFault`](ResidentRigidError::DeviceFault) when the reference-pose
    /// readback fails.
    pub fn add_joint(
        &mut self,
        joint: ResidentJoint,
    ) -> Result<ResidentJointHandle, ResidentRigidError> {
        self.refuse_if_poisoned()?;

        // Choose the slot without committing to it, so a rejection below leaves the
        // free list, the generation table and the device table exactly as they were.
        let slot = self
            .joint_free
            .last()
            .copied()
            .or_else(|| (self.joint_next < self.joint_capacity).then_some(self.joint_next))
            .ok_or(ResidentRigidError::JointCapacityExceeded {
                joints: self.joint_count as usize + 1,
                capacity: self.joint_capacity,
            })?;
        let index = slot as usize;

        check_body_range(index, &joint, self.body_count as usize)?;
        let (body_a, body_b) = (joint.body_a() as usize, joint.body_b() as usize);
        // The reference pose, and the only reason this call reads the device. The
        // body indices are known to be in range, so the table indexes directly.
        let table = self.read_body_table()?;
        let static_a = table[body_a].material[0] <= 0.0;
        let static_b = table[body_b].material[0] <= 0.0;
        if static_a && static_b {
            return Err(ResidentRigidError::JointBetweenStaticBodies {
                joint: index,
                body_a,
                body_b,
            });
        }
        validate_joint_geometry(index, &joint)?;

        let packed = pack_joint_from_poses(
            &joint,
            table[body_a].orientation().normalize(),
            table[body_b].orientation().normalize(),
            self.config.joint_damping,
        );

        // Commit. The slot came from the top of the free list or off the never-used
        // cursor, so exactly one of the two moves.
        if self.joint_free.last() == Some(&slot) {
            self.joint_free.pop();
        } else {
            self.joint_next = slot + 1;
        }
        self.joint_table[index] = Some(packed);
        self.queue.write_buffer(
            &self.joints,
            u64::from(slot) * JOINT_BYTES,
            bytemuck::bytes_of(&packed),
        );
        // A joint starts with no accumulated impulse. The slot may be a reused one,
        // so this clears rather than assumes: the previous occupant's impulse would
        // otherwise be warm started into a constraint that never solved it.
        self.clear_slot_impulses(slot);
        self.joint_count += 1;
        self.joint_extent = self.joint_extent.max(slot + 1);

        self.rebake_articulation();
        self.wake_island(u32::try_from(body_a).unwrap_or(u32::MAX));
        Ok(ResidentJointHandle::new(
            slot,
            self.joint_generations[index],
            self.world_id,
        ))
    }

    /// Removes the joint `handle` names and returns the description it had.
    ///
    /// The slot is retired rather than compacted: the joint table is a slot table,
    /// so closing the hole by moving joints down would invalidate every handle above
    /// it and rewrite the warm starts of joints that had nothing to do with the
    /// removal. A retired slot is skipped by every joint kernel, so a hole costs a
    /// dispatch lane and nothing else.
    ///
    /// # Contract
    ///
    /// * **Call it between frames**, as for [`add_joint`](Self::add_joint).
    /// * **No host sync.** The connectivity is re-derived from the host mirror of
    ///   the table, which the world already holds, so this call reads nothing back.
    /// * **Nothing is woken.** Splitting an island produces subsets of a homogeneous
    ///   set: an island of bodies all at rest becomes islands of bodies all at rest,
    ///   and an island that was solving keeps solving. The removed joint's
    ///   association stops mattering because the connectivity is re-baked, so no
    ///   body is left asleep *by association* with a joint that no longer exists —
    ///   it stays asleep exactly as long as its own island does.
    /// * **Other joints keep their warm starts.** Only the retired slot's impulse
    ///   and row impulses are zeroed; every live joint's accumulated impulse is
    ///   untouched, so the next frame resumes from exactly where it left off.
    ///
    /// # Errors
    ///
    /// [`JointHandleUnknown`](ResidentRigidError::JointHandleUnknown) for a slot at
    /// or past the joint capacity, and
    /// [`JointHandleReleased`](ResidentRigidError::JointHandleReleased) for a slot
    /// that is not live at the handle's generation — which is what a second removal
    /// of the same handle, or a handle whose slot has since been reused, looks like.
    pub fn remove_joint(
        &mut self,
        handle: ResidentJointHandle,
    ) -> Result<ResidentJointSnapshot, ResidentRigidError> {
        self.refuse_if_poisoned()?;
        let slot = handle.slot();
        // A handle from another world names nothing here, whatever its slot holds.
        if handle.world() != self.world_id || slot >= self.joint_capacity {
            return Err(ResidentRigidError::JointHandleUnknown { slot });
        }
        let index = slot as usize;
        // `slot < joint_capacity <= joint_slots`, so the mirror always has the lane.
        let Some(packed) = self.joint_table[index] else {
            return Err(ResidentRigidError::JointHandleReleased {
                slot,
                generation: handle.generation(),
            });
        };
        if self.joint_generations[index] != handle.generation() {
            return Err(ResidentRigidError::JointHandleReleased {
                slot,
                generation: handle.generation(),
            });
        }
        // Decode before mutating: a joint the table cannot describe is left in place
        // rather than retired into a snapshot the caller never receives.
        let snapshot = ResidentJointSnapshot::from_gpu(&packed, index)?;

        self.joint_table[index] = None;
        self.queue.write_buffer(
            &self.joints,
            u64::from(slot) * JOINT_BYTES + JOINT_KIND_OFFSET,
            &JOINT_KIND_DEAD.to_le_bytes(),
        );
        self.clear_slot_impulses(slot);
        self.joint_count -= 1;
        self.joint_generations[index] = self.joint_generations[index].wrapping_add(1);
        self.joint_free.push(slot);
        // The dispatch extent is one past the highest live slot, so it shrinks only
        // when the slot just retired was the top of the table.
        while self.joint_extent > 0 && self.joint_table[self.joint_extent as usize - 1].is_none() {
            self.joint_extent -= 1;
        }

        self.rebake_articulation();
        Ok(snapshot)
    }

    /// The handle naming the live joint in `slot`, if there is one.
    ///
    /// A joint authored at construction has no handle until somebody asks: the
    /// constructor cannot return handles for a list whose layout the caller chose,
    /// and a caller that wants to dismember an authored ragdoll should not have to
    /// remember which slot each joint landed in. This mints the handle a
    /// [`remove_joint`](Self::remove_joint) accepts for that slot, at the slot's
    /// current generation, so a handle obtained here ages exactly like one from
    /// [`add_joint`](Self::add_joint).
    ///
    /// Reads nothing from the device; costs nothing.
    #[must_use]
    pub fn joint_handle(&self, slot: u32) -> Option<ResidentJointHandle> {
        if slot >= self.joint_capacity {
            return None;
        }
        let index = slot as usize;
        self.joint_table.get(index)?.as_ref()?;
        Some(ResidentJointHandle::new(
            slot,
            *self.joint_generations.get(index)?,
            self.world_id,
        ))
    }

    /// Sets one live joint's passive damping coefficient.
    ///
    /// The coefficient is device state on that joint's slot, so this costs one
    /// four-byte upload and no host sync: it is a mutation, and like
    /// [`add_joint`](Self::add_joint) it belongs between frames. A joint's
    /// accumulated impulses are left untouched, so changing the coefficient does
    /// not disturb the solve it is already part of.
    ///
    /// The coefficient is applied from the next substep. See
    /// [`ResidentJointDamping`] for the formula and for why damping a joint cannot
    /// pull its anchors apart.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::JointHandleUnknown`] for a handle this world
    /// did not mint, [`ResidentRigidError::JointHandleReleased`] for one whose
    /// joint is gone, and [`ResidentRigidError::WorldPoisoned`] for a latched
    /// failure.
    pub fn set_joint_damping(
        &mut self,
        handle: ResidentJointHandle,
        damping: ResidentJointDamping,
    ) -> Result<(), ResidentRigidError> {
        self.refuse_if_poisoned()?;
        self.slot_of_live_joint(handle)?;
        let slot = handle.slot();
        self.queue.write_buffer(
            &self.joints,
            u64::from(slot) * JOINT_BYTES + JOINT_DAMPING_OFFSET,
            &damping.coefficient().to_le_bytes(),
        );
        if let Some(joint) = self.joint_table[slot as usize].as_mut() {
            joint.limit[3] = damping.coefficient();
        }
        Ok(())
    }

    /// One live joint's damping coefficient, read from the host mirror.
    ///
    /// Costs nothing and synchronises nothing: the mirror is what the host last
    /// uploaded, so this is the same value the device holds.
    #[must_use]
    pub fn joint_damping(&self, handle: ResidentJointHandle) -> Option<ResidentJointDamping> {
        if handle.world() != self.world_id || handle.slot() >= self.joint_capacity {
            return None;
        }
        let joint = self.joint_table.get(handle.slot() as usize)?.as_ref()?;
        if *self.joint_generations.get(handle.slot() as usize)? != handle.generation() {
            return None;
        }
        Some(ResidentJointDamping::from_coefficient(joint.limit[3]))
    }

    /// The slot behind a handle that names a live joint of this world.
    fn slot_of_live_joint(&self, handle: ResidentJointHandle) -> Result<u32, ResidentRigidError> {
        let slot = handle.slot();
        if handle.world() != self.world_id || slot >= self.joint_capacity {
            return Err(ResidentRigidError::JointHandleUnknown { slot });
        }
        let index = slot as usize;
        let live = self.joint_table.get(index).is_some_and(Option::is_some)
            && self.joint_generations.get(index).copied() == Some(handle.generation());
        if !live {
            return Err(ResidentRigidError::JointHandleReleased {
                slot,
                generation: handle.generation(),
            });
        }
        Ok(slot)
    }

    /// The number of joint table slots the joint kernels dispatch over.
    ///
    /// One past the highest live slot. Not the live count — a live joint above a
    /// hole would then be skipped — and not the capacity, which would dispatch over
    /// slots no joint has ever occupied.
    #[must_use]
    pub fn joint_extent(&self) -> u32 {
        self.joint_extent
    }

    /// Zeroes one slot's accumulated impulse and its row impulses.
    fn clear_slot_impulses(&mut self, slot: u32) {
        self.queue.write_buffer(
            &self.joint_impulses,
            u64::from(slot) * JOINT_IMPULSE_BYTES,
            &[0_u8; JOINT_IMPULSE_BYTES as usize],
        );
        self.queue.write_buffer(
            &self.joint_pairs,
            u64::from(slot) * u64::from(JOINT_ROWS) * IMPULSE_BYTES,
            &[0_u8; (JOINT_ROWS as usize) * (IMPULSE_BYTES as usize)],
        );
    }

    /// Re-derives the connectivity and the dispatch counts from the live joint set.
    ///
    /// This is the whole mutation-time cost besides the reference-pose readback: a
    /// union-find over the live slots and five small buffer writes. It is not on the
    /// step path and it is not per-frame — the device never re-derives the islands,
    /// because a labelling pass would have to agree with itself across frames for
    /// the sleep timers to mean anything.
    fn rebake_articulation(&mut self) {
        let live = live_body_mask(&self.body_authored);
        let lists = articulation_lists(&self.joint_table, self.body_stride, &live);
        self.island_count = lists.component_offsets.len().saturating_sub(1) as u32;
        if !lists.body_joints.is_empty() {
            self.queue.write_buffer(
                &self.body_joints,
                0,
                bytemuck::cast_slice(&lists.body_joints),
            );
        }
        self.queue.write_buffer(
            &self.body_joint_offsets,
            0,
            bytemuck::cast_slice(&lists.body_joint_offsets),
        );
        self.queue.write_buffer(
            &self.component_bodies,
            0,
            bytemuck::cast_slice(&lists.component_bodies),
        );
        self.queue.write_buffer(
            &self.component_offsets,
            0,
            bytemuck::cast_slice(&lists.component_offsets),
        );
        self.island_bodies = lists.component_bodies;
        self.island_offsets = lists.component_offsets;
        self.body_island = lists.body_island;

        // The two counts the joint stage dispatches over: the slot extent, published
        // to both the joint parameter block and the gate's argument block, and the
        // live joint count the articulation block reports.
        let extent = self.joint_extent.to_le_bytes();
        self.queue.write_buffer(&self.joint_params, 0, &extent);
        self.queue.write_buffer(&self.joint_args_params, 0, &extent);
        let counts = [
            self.island_count.to_le_bytes(),
            self.joint_count.to_le_bytes(),
        ]
        .concat();
        self.queue
            .write_buffer(&self.articulation_params, 8, &counts);
        // The gate takes `open` from the moved lane: a mutation is exactly the case
        // where the dispatch sizes must be rebuilt rather than reused.
        self.queue.write_buffer(
            &self.counters,
            COUNTER_MOVED as u64 * 4,
            &1_u32.to_le_bytes(),
        );
    }

    /// Reads every body's current state back to the host.
    ///
    /// This is an explicit, counted host synchronisation point: it copies the
    /// body array into a staging buffer, waits for the device, and maps it.
    /// Nothing in [`Self::step`] does this.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::WorldPoisoned`] for a world that has latched
    /// a run-time fault, because a poisoned frame's body state is not a valid
    /// simulation, and [`ResidentRigidError::DeviceFault`] if the device failed —
    /// the copied bytes are unknown, so no snapshot is invented.
    pub fn read_bodies(&mut self) -> Result<Vec<ResidentBodySnapshot>, ResidentRigidError> {
        self.refuse_if_poisoned()?;
        let packed = self.read_body_table()?;
        Ok(packed
            .iter()
            .map(|body| ResidentBodySnapshot {
                position: body.position(),
                orientation: body.orientation(),
                linear_velocity: body.linear_velocity(),
                angular_velocity: body.angular_velocity(),
                // A retired lane has no simulation state to report; "at rest" is
                // the only honest answer, and it keeps the flag contract (a body
                // that does not integrate is not awake) true for callers that
                // iterate the slot range.
                asleep: body.is_asleep() || body.is_retired(),
            })
            .collect())
    }

    /// The single body readback, in the packed device form.
    ///
    /// One host synchronisation, counted. `read_bodies` decodes it into snapshots
    /// and `add_joint` needs the raw rows because it wants the reference pose and
    /// the mass column, not a simulation snapshot. The caller has already refused a
    /// poisoned world.
    fn read_body_table(&mut self) -> Result<Vec<GpuBody>, ResidentRigidError> {
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("resident-rigid-read-bodies"),
            });
        buffer::copy(
            &mut encoder,
            &self.bodies,
            &self.body_staging,
            u64::from(self.body_extent) * BODY_BYTES,
        );
        self.queue.submit([encoder.finish()]);

        self.host_syncs += 1;
        let packed = buffer::try_read_back::<GpuBody>(
            &self.ctx,
            &self.body_staging,
            "resident-rigid.read_bodies",
        )
        .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;
        Ok(packed.into_iter().take(self.body_extent as usize).collect())
    }

    /// Copies the pair slots, the manifolds the last frame built and the impulses
    /// it applied back to the host.
    ///
    /// Diagnosis only: this is the frame-level ground truth a scene comparison
    /// needs when a manifold misbehaves, and it counts as a host sync like any
    /// other readback.
    pub fn read_contacts(
        &mut self,
    ) -> Result<Vec<ResidentContactManifoldSnapshot>, ResidentRigidError> {
        self.refuse_if_poisoned()?;

        let pairs = self
            .latest_metrics()
            .map_or(self.pair_capacity, |metrics| metrics.pairs);

        let manifold_bytes = u64::from(self.pair_capacity) * MANIFOLD_BYTES;
        let impulse_bytes = u64::from(self.pair_capacity) * MAX_POINTS as u64 * IMPULSE_BYTES;
        let manifold_staging = buffer::staging(
            &self.device,
            "resident-rigid-contact-staging",
            manifold_bytes,
        );
        let impulse_staging = buffer::staging(
            &self.device,
            "resident-rigid-impulse-staging",
            impulse_bytes,
        );
        // `step` flips the parity after submitting, so the buffer it just wrote is
        // the one the flipped index no longer names.
        let last = if self.parity == 0 {
            &self.manifold_b
        } else {
            &self.manifold_a
        };
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("resident-rigid-read-contacts"),
            });
        buffer::copy(&mut encoder, last, &manifold_staging, manifold_bytes);
        buffer::copy(
            &mut encoder,
            &self.impulses,
            &impulse_staging,
            impulse_bytes,
        );
        self.queue.submit([encoder.finish()]);
        self.host_syncs += 1;

        let packed = buffer::try_read_back::<GpuManifold>(
            &self.ctx,
            &manifold_staging,
            "resident-rigid.read_contacts",
        )
        .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;
        let applied = buffer::try_read_back::<GpuImpulse>(
            &self.ctx,
            &impulse_staging,
            "resident-rigid.read_contacts",
        )
        .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;

        Ok((0..pairs as usize)
            .map(|slot| {
                let manifold = packed[slot];
                ResidentContactManifoldSnapshot {
                    body_a: manifold.ab[0],
                    body_b: manifold.ab[1],
                    count: manifold.ab[2],
                    normal: Vec3::new(manifold.normal[0], manifold.normal[1], manifold.normal[2]),
                    material: Vec3::new(
                        manifold.material[0],
                        manifold.material[1],
                        manifold.material[2],
                    ),
                    points: std::array::from_fn(|index| {
                        let point = manifold.points[index];
                        let applied = applied[slot * MAX_POINTS + index];
                        ResidentContactPointSnapshot {
                            local_a: Vec3::new(
                                point.local_a[0],
                                point.local_a[1],
                                point.local_a[2],
                            ),
                            local_b: Vec3::new(
                                point.local_b[0],
                                point.local_b[1],
                                point.local_b[2],
                            ),
                            base_separation: point.sep[0],
                            live_separation: point.sep[1],
                            penetration: point.sep[2],
                            impulse: Vec3::new(
                                point.impulse[0],
                                point.impulse[1],
                                point.impulse[2],
                            ),
                            applied: Vec3::new(applied.p[0], applied.p[1], applied.p[2]),
                        }
                    }),
                }
            })
            .collect())
    }

    /// Reads the packed joint table back to the host, live joints only.
    ///
    /// Diagnosis and verification only: no kernel mutates the table, so this exists
    /// to let a caller prove the upload round-trips, to inspect the derived hinge
    /// axes, and to check what a [`add_joint`](Self::add_joint) actually packed. The
    /// result is in slot order with retired slots omitted, so it is the live joint
    /// set in slot order rather than a compacted copy. Like every readback it counts
    /// as a host synchronisation point.
    ///
    /// # Errors
    ///
    /// Returns [`ResidentRigidError::WorldPoisoned`] for a poisoned world and
    /// [`ResidentRigidError::DeviceFault`] if the device failed — the copied
    /// bytes are unknown then, so no joint is invented. A live slot whose packed
    /// kind is neither ball nor revolute (impossible from this crate's own upload)
    /// returns [`ResidentRigidError::JointInvalid`] rather than guessing.
    pub fn read_joints(&mut self) -> Result<Vec<ResidentJointSnapshot>, ResidentRigidError> {
        self.refuse_if_poisoned()?;
        if self.joint_count == 0 {
            return Ok(Vec::new());
        }

        // The dispatch extent, not the live count: live slots may sit above a hole.
        let slots = self.joint_extent as usize;
        let bytes = self.joint_extent as u64 * JOINT_BYTES;
        let staging = buffer::staging(&self.device, "resident-rigid-joint-staging", bytes);
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("resident-rigid-read-joints"),
            });
        buffer::copy(&mut encoder, &self.joints, &staging, bytes);
        self.queue.submit([encoder.finish()]);

        self.host_syncs += 1;
        let packed =
            buffer::try_read_back::<GpuJoint>(&self.ctx, &staging, "resident-rigid.read_joints")
                .map_err(|fault| ResidentRigidError::DeviceFault { fault })?;
        packed
            .iter()
            .take(slots)
            .enumerate()
            .filter(|(index, _)| self.joint_table[*index].is_some())
            .map(|(index, joint)| ResidentJointSnapshot::from_gpu(joint, index))
            .collect()
    }

    /// Refuses to touch the device once a fault has been latched.
    fn refuse_if_poisoned(&self) -> Result<(), ResidentRigidError> {
        // A device fault poisons the world exactly as a scene fault does, but it
        // is reported with its own typed payload so the caller can tell "rebuild
        // with a bigger capacity" from "the adapter is gone".
        if let Some(fault) = self.ctx.fault() {
            return Err(ResidentRigidError::DeviceFault { fault });
        }
        match self.poisoned {
            Some(first) => Err(ResidentRigidError::WorldPoisoned { first }),
            None => Ok(()),
        }
    }

    /// Latches the first run-time fault a metrics snapshot reports.
    fn latch(&mut self, metrics: ResidentMetrics) {
        if self.poisoned.is_some() {
            return;
        }
        if metrics.unsupported != 0 {
            self.poisoned = Some(LatchedFailure::UnsupportedPair);
        } else if metrics.overflow & 1 != 0 {
            self.poisoned = Some(LatchedFailure::PairCapacity);
        } else if metrics.overflow & 2 != 0 {
            self.poisoned = Some(LatchedFailure::IncidenceCapacity);
        }
    }

    /// The index of a staging slot free to receive a counter copy.
    ///
    /// Round-robin with a bounded search: if every slot is still in flight this
    /// frame's metrics are dropped rather than awaited, which is the whole point
    /// of the asynchronous ring.
    fn free_metrics_slot(&mut self) -> Option<usize> {
        let ring = &mut self.metrics;
        for _ in 0..METRICS_SLOTS {
            let index = ring.next;
            ring.next = (ring.next + 1) % METRICS_SLOTS;
            if ring.slots[index].state == SlotState::Idle {
                return Some(index);
            }
        }
        None
    }

    /// Records one directly-sized dispatch of a resident pipeline.
    fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        label: &str,
        count: u32,
        parity: usize,
    ) {
        let groups = count.div_ceil(WORKGROUP);
        if groups == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bg_sim[parity], &[]);
        pass.set_bind_group(1, &self.bg_bvh, &[]);
        pass.set_bind_group(2, &self.bg_scratch, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Records one dispatch of a joint pipeline, sized by the joint stage's gate.
    ///
    /// The joint pipelines bind only group 0 — their own table, impulses and row
    /// slab — so they cannot share [`Self::dispatch`], which binds the contact
    /// state at groups 0 through 2. No parity applies: none of the joint buffers
    /// is double-buffered, because no joint pass reads a previous frame's output.
    ///
    /// Every joint dispatch is indirect: the group count lives in
    /// [`Self::args_joint`], which the gate kernel rewrites each frame from the
    /// same movement flag the broad phase reads. There is no host-sized joint
    /// dispatch left, so "the joint stage did nothing on a settled frame" is a
    /// device-side fact rather than a host-side assumption.
    ///
    /// `offset` selects the argument block: `0` for joint-slot passes, one
    /// [`ARGS_BYTES`] for per-body passes, and two blocks plus one per level for
    /// the joint row scan.
    fn dispatch_joint_indirect(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        label: &str,
        offset: u64,
    ) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bg_joint, &[]);
        pass.dispatch_workgroups_indirect(&self.args_joint, offset);
    }

    /// Records one indirectly-sized dispatch of a resident pipeline.
    fn dispatch_indirect(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        label: &str,
        parity: usize,
    ) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bg_sim[parity], &[]);
        pass.set_bind_group(1, &self.bg_bvh, &[]);
        pass.set_bind_group(2, &self.bg_scratch, &[]);
        pass.dispatch_workgroups_indirect(&self.args, 0);
    }

    /// Records one indirectly-sized dispatch that reads its group counts from an
    /// arbitrary argument block instead of the pair-shaped one.
    fn dispatch_indirect_on(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        label: &str,
        args: &Buffer,
        parity: usize,
    ) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bg_sim[parity], &[]);
        pass.set_bind_group(1, &self.bg_bvh, &[]);
        pass.set_bind_group(2, &self.bg_scratch, &[]);
        pass.dispatch_workgroups_indirect(args, 0);
    }

    /// Records one single-bind-group dispatch (scan, refit, argument builder).
    fn dispatch_single(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        label: &str,
        bind: &BindGroup,
        groups: u32,
    ) {
        if groups == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Records one single-bind-group dispatch sized by an indirect argument block.
    fn dispatch_single_indirect(
        &self,
        encoder: &mut CommandEncoder,
        pipeline: &ComputePipeline,
        label: &str,
        bind: &BindGroup,
        args: &Buffer,
        offset: u64,
    ) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups_indirect(args, offset);
    }

    /// Records the full multi-level scan of the joint row chain, gated per level.
    ///
    /// Every level reads its own argument block, so the joint gate's decision
    /// reaches the scan too: a closed gate makes the whole pyramid zero-sized.
    /// Each level keeps its own block rather than sharing the level-0 count
    /// because the scan writes one `block_sums` entry per launched workgroup, and
    /// a level sized for `n` elements would over-write its shorter child level's
    /// slab.
    fn record_joint_row_scan(&self, encoder: &mut CommandEncoder) {
        let chain = &self.joint_row_scan;
        debug_assert!(
            chain.binds.len() <= JOINT_ARGS_LEVELS,
            "joint row scan is deeper than the joint gate reserves argument blocks for"
        );
        for level in 0..chain.binds.len() {
            self.dispatch_single_indirect(
                encoder,
                &self.pipelines.scan_block,
                "joint-row-scan-block",
                &chain.binds[level],
                &self.args_joint,
                joint_scan_args_offset(level),
            );
        }
        for level in (0..chain.binds.len().saturating_sub(1)).rev() {
            self.dispatch_single_indirect(
                encoder,
                &self.pipelines.add_offsets,
                "joint-row-scan-add-offsets",
                &chain.binds[level],
                &self.args_joint,
                joint_scan_args_offset(level),
            );
        }
    }

    /// Records the full multi-level scan of one chain.
    fn record_scan(&self, encoder: &mut CommandEncoder, chain: &ScanChain) {
        // Down the pyramid: each level in place, emitting the next level of
        // per-block totals.
        for level in 0..chain.binds.len() {
            let groups = scan_groups(chain.lens[level]);
            self.dispatch_single(
                encoder,
                &self.pipelines.scan_block,
                "scan-block",
                &chain.binds[level],
                groups,
            );
        }
        // Up the pyramid: fold each coarser level's globally scanned offsets back
        // into the level below.
        for level in (0..chain.binds.len().saturating_sub(1)).rev() {
            let groups = scan_groups(chain.lens[level]);
            self.dispatch_single(
                encoder,
                &self.pipelines.add_offsets,
                "scan-add-offsets",
                &chain.binds[level],
                groups,
            );
        }
    }
}

/// The workgroup count that scans `len` elements, matching `scan.wgsl`'s `BLOCK`.
fn scan_groups(len: usize) -> u32 {
    u32::try_from(len.div_ceil(SCAN_BLOCK))
        .unwrap_or(u32::MAX)
        .min(MAX_GROUPS_PER_DIM)
}

/// Byte offset of the joint gate's argument block for joint row scan `level`.
///
/// The gate reserves one block per level, so the offset is a plain stride past the
/// joint-slot and per-body blocks. A chain deeper than the reservation is
/// impossible for a `u32` body capacity (five levels suffice for `u32::MAX`
/// elements) and `record_joint_row_scan` asserts it.
fn joint_scan_args_offset(level: usize) -> u64 {
    2 * ARGS_BYTES + level.min(JOINT_ARGS_LEVELS - 1) as u64 * ARGS_BYTES
}

/// The validated packed bodies and their initial primitive boxes.
struct SceneView {
    /// The bodies in device form, in original order.
    bodies: Vec<GpuBody>,
    /// The initial primitive box of each body, in the same order.
    boxes: Vec<Aabb>,
}

/// Validates each body, then packs it and derives its primitive box.
/// `body_authored` as a liveness mask, one entry per slot.
///
/// The articulation rebake takes the mask rather than the lanes because it needs to
/// know which slots exist, not what they are: a retired slot is skipped by every
/// list it builds, so a stale joint edge to it is dropped instead of writing a row
/// into a body that no longer integrates.
fn live_body_mask(lanes: &[GpuBody]) -> Vec<bool> {
    lanes.iter().map(|lane| !lane.is_retired()).collect()
}

/// A stand-in shape of the given kind, for the pair matrix.
///
/// `pair_is_supported` is a predicate over shape *kinds* — the magnitudes of the
/// radius, the half extents and the plane offset never enter it — so a mutation can
/// ask the same matrix the constructor asks without re-reading the shapes.
fn shape_of_kind(kind: u32) -> Option<ResidentShape> {
    match kind {
        SHAPE_SPHERE => Some(ResidentShape::Sphere { radius: 1.0 }),
        SHAPE_BOX => Some(ResidentShape::Box {
            half_extents: Vec3::ONE,
        }),
        SHAPE_CAPSULE => Some(ResidentShape::Capsule {
            a: -Vec3::Y,
            b: Vec3::Y,
            radius: 1.0,
        }),
        SHAPE_HALFSPACE => Some(ResidentShape::Halfspace {
            normal: Vec3::Y,
            offset: 0.0,
        }),
        _ => None,
    }
}

fn shapes_and_boxes(bodies: &[ResidentBody]) -> Result<SceneView, ResidentRigidError> {
    let mut packed = Vec::with_capacity(bodies.len());
    let mut boxes = Vec::with_capacity(bodies.len());
    for body in bodies {
        // The packed halfspace normal must be the normalised one the kernels
        // assume, so pack the validated body rather than the caller's copy.
        let body = body.validated()?;
        packed.push(pack_body(&body));
        boxes.push(body_aabb(&body));
    }
    Ok(SceneView {
        bodies: packed,
        boxes,
    })
}

/// Packs a validated body into its device form.
fn pack_body(body: &ResidentBody) -> GpuBody {
    let (shape, shape_ext) = body.shape.packed();
    GpuBody::new(
        body.position,
        body.orientation,
        body.linear_velocity,
        body.angular_velocity,
        body.inverse_mass,
        body.inverse_inertia,
        shape,
        shape_ext,
        body.shape.kind(),
        body.friction,
        body.restitution,
    )
}

/// The primitive box of a body, matching `update_aabb` in the resident shader.
///
/// A halfspace keeps a degenerate box: it is never a tree candidate, because it
/// owns its own pairs instead of being found by overlap with other leaves.
fn body_aabb(body: &ResidentBody) -> Aabb {
    let position = body.position;
    match body.shape {
        ResidentShape::Sphere { radius } => Aabb::new(
            position - Vec3::splat(radius),
            position + Vec3::splat(radius),
        ),
        ResidentShape::Box { half_extents } => {
            let rotation = Mat3::from_quat(body.orientation);
            let extent = Vec3::new(
                rotation.x_axis.x.abs() * half_extents.x
                    + rotation.y_axis.x.abs() * half_extents.y
                    + rotation.z_axis.x.abs() * half_extents.z,
                rotation.x_axis.y.abs() * half_extents.x
                    + rotation.y_axis.y.abs() * half_extents.y
                    + rotation.z_axis.y.abs() * half_extents.z,
                rotation.x_axis.z.abs() * half_extents.x
                    + rotation.y_axis.z.abs() * half_extents.y
                    + rotation.z_axis.z.abs() * half_extents.z,
            );
            Aabb::new(position - extent, position + extent)
        }
        ResidentShape::Capsule { a, b, radius } => {
            // The box of a swept sphere is the box of its segment grown by the
            // radius on every axis, which is exact rather than conservative.
            let rotation = Mat3::from_quat(body.orientation);
            let first = position + rotation * a;
            let second = position + rotation * b;
            let margin = Vec3::splat(radius);
            Aabb::new(first.min(second) - margin, first.max(second) + margin)
        }
        ResidentShape::Halfspace { .. } => Aabb::new(position, position),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_pyramid_terminates_and_covers_the_input() {
        assert_eq!(scan_level_lens(1), vec![1, 1]);
        assert_eq!(scan_level_lens(100), vec![100, 1]);
        assert_eq!(scan_level_lens(512), vec![512, 1]);
        assert_eq!(scan_level_lens(513), vec![513, 2, 1]);
        assert_eq!(scan_level_lens(10_001), vec![10_001, 20, 1]);
    }

    #[test]
    fn scan_groups_follow_the_block_width() {
        assert_eq!(scan_groups(1), 1);
        assert_eq!(scan_groups(512), 1);
        assert_eq!(scan_groups(513), 2);
        assert_eq!(scan_groups(1024), 2);
    }

    #[test]
    fn sphere_and_box_boxes_enclose_the_shape() {
        let sphere = ResidentBody::solid_sphere(Vec3::new(1.0, 2.0, 3.0), 0.5, 1000.0);
        let box3 = body_aabb(&sphere);
        assert!((box3.min - Vec3::new(0.5, 1.5, 2.5)).length() < 1e-6);
        assert!((box3.max - Vec3::new(1.5, 2.5, 3.5)).length() < 1e-6);

        let rotated = ResidentBody::solid_box(
            Vec3::ZERO,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_4),
            Vec3::new(1.0, 0.5, 0.25),
            1000.0,
        );
        // A 45 degree box has a square footprint of side (1 + 0.5) * sqrt(2).
        let boxed = body_aabb(&rotated);
        let expected = (1.0 + 0.5) * std::f32::consts::FRAC_1_SQRT_2;
        assert!((boxed.max.x - expected).abs() < 1e-5, "{}", boxed.max.x);
        assert!((boxed.min.x + expected).abs() < 1e-5, "{}", boxed.min.x);
        assert!((boxed.max.z - 0.25).abs() < 1e-5, "{}", boxed.max.z);
    }

    #[test]
    fn a_capsule_boxes_enclose_its_swept_segment() {
        // A capsule is a swept sphere, so its exact box is the segment box grown
        // by the radius in every direction.
        let upright = ResidentBody::solid_capsule(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::IDENTITY,
            0.75,
            0.25,
            1000.0,
        );
        let box3 = body_aabb(&upright);
        assert!(
            (box3.min - Vec3::new(0.75, 1.0, 2.75)).length() < 1e-6,
            "{box3:?}"
        );
        assert!(
            (box3.max - Vec3::new(1.25, 3.0, 3.25)).length() < 1e-6,
            "{box3:?}"
        );

        let sideways = ResidentBody::solid_capsule(
            Vec3::ZERO,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            0.75,
            0.25,
            1000.0,
        );
        let boxed = body_aabb(&sideways);
        assert!(
            (boxed.min - Vec3::new(-1.0, -0.25, -0.25)).length() < 1e-6,
            "{boxed:?}"
        );
        assert!(
            (boxed.max - Vec3::new(1.0, 0.25, 0.25)).length() < 1e-6,
            "{boxed:?}"
        );
    }

    #[test]
    fn a_halfspace_has_a_degenerate_box() {
        let ground = ResidentBody::halfspace(Vec3::Y, 0.0);
        let box3 = body_aabb(&ground);
        assert_eq!(box3.min, Vec3::ZERO);
        assert_eq!(box3.max, Vec3::ZERO);
    }

    #[test]
    fn body_flags_drive_the_sleep_bit() {
        assert_eq!(super::super::FLAG_ASLEEP, 2);
        assert_eq!(super::super::FLAG_WAKE, 4);
    }
}
