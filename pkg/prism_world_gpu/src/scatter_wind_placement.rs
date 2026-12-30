//! Scatter wind poses for the world placement instance data flow (ABI v2).
//!
//! `prism_world_residency::pose_scatter_instances` already derives a wind pose
//! (lean, bend, load) per scatter instance on the CPU, but the placement GPU
//! instance record carried no orientation at all, so wind never existed on the
//! screen. This module is the missing consumer: it quantises a
//! [`ScatterWindPose`] into a 16-byte pose side-band entry, and applies that
//! entry to the instance record in WGSL.
//!
//! # Placement record ABI v2 (breaking, boxed explicitly)
//!
//! The producer's record stays **116 bytes / 29 `u32` words**; nothing is added
//! to it, because its consumer `planet_placement_draw` reads `word(slot, field)`
//! with a hard-coded `29` stride and is not part of this change.
//!
//! * v1 (`planet_placement`): `0..6` identity, `6..18` xyz signed-i128
//!   frame-local millimetres, `18..21` f32 normal, `21..28` acceptance/rank/
//!   height numerator, `28` reserved zero.
//! * v2 (this module): every v1 byte keeps its meaning with exactly two changes.
//!   `words[18..21]` now carry the **wind-tilted** normal and `words[28]` carries
//!   the applied lean magnitude in milli-degrees instead of the reserved zero.
//!   A still pose reproduces the v1 bytes and writes `0` to word 28, so a
//!   consumer can distinguish "not tilted" from "wind never applied".
//!
//! The lean axis and the quantised load live in an adjacent side-band, one
//! `vec4<u32>` (16 bytes) per instance, so record size and stride never change:
//!
//! | word | meaning |
//! |------|---------|
//! | 0 | lean axis X, Q1.15, stored as the bit pattern of an `i32` (`32767 == 1.0`) |
//! | 1 | lean axis Z, Q1.15, stored as the bit pattern of an `i32` |
//! | 2 | lean magnitude in milli-degrees (`0 == still`, at most 90 000) |
//! | 3 | low 16 bits strength UNORM16, high 16 bits [`ScatterWindPoseWord::flags`] |
//!
//! # Precision
//!
//! The residency lean is already integer milli-degrees, so the angle survives
//! unchanged. Only the lean *direction* is quantised: the unit XZ axis is stored
//! with half an LSB of `1/32767`, hence at most `0.5 * sqrt(2) / 32767 =
//! 2.158e-5 rad = 1.24` milli-degrees of direction error. The integer magnitude
//! adds at most one milli-degree from its integer square root, and the shader's
//! f32 `sin`/`cos`/`inverseSqrt` add a few ULPs, well below `1e-3`
//! milli-degrees. Total worst-case lean error is therefore bounded by
//! **1.5 milli-degrees = 2.62e-5 rad**, i.e. under 0.14 mm of tip displacement
//! at a 5 m lever arm.
//!
//! # Determinism
//!
//! Packing is integer and fixed-point only: no float, no hash map, no global
//! state. Every entry depends only on its own pose, so the output is a pure
//! row-wise function of the input rows and independent of the batch order. The
//! GPU kernel is deterministic per adapter and IEEE-ish across f32 `sin`/`cos`,
//! but is not bit-exact across vendors; the readback test in
//! `text/integration/scatter_wind_placement_gpu.rs` pins the tolerance.
//!
//! # Budgets
//!
//! Instance count, pose bytes, buffer size and capacity are all validated
//! *before* any allocation or upload, and a rejected batch leaves the staging
//! buffer and the device resources untouched.

use core::num::NonZeroUsize;

use bytemuck::Pod;
use bytemuck::Zeroable;
use prism_world_residency::{
    pose_scatter_instances, ScatterWindBudget, ScatterWindError, ScatterWindField,
    ScatterWindInstance, ScatterWindOutput, ScatterWindPose, ScatterWindPoseConfig,
};
use wgpu::util::DeviceExt;

use crate::gpu::GpuContext;

/// Revision of the pose side-band and the record semantics it implies.
///
/// `2` is a deliberate, breaking semantic bump of the 116-byte placement
/// record: see the module documentation for the two changed words.
pub const SCATTER_WIND_PLACEMENT_ABI_VERSION: u32 = 2;

/// Bytes of one pose side-band entry.
pub const SCATTER_WIND_POSE_BYTES: u64 = 16;

/// `u32` words of one pose side-band entry.
pub const SCATTER_WIND_POSE_WORDS: usize = 4;

/// Bytes of one placement instance record; unchanged from ABI v1.
pub const SCATTER_WIND_PLACEMENT_RECORD_BYTES: u64 = 116;

/// `u32` words of one placement instance record; unchanged from ABI v1.
pub const SCATTER_WIND_PLACEMENT_RECORD_WORDS: usize = 29;

/// First record word holding the f32 normal X component.
pub const SCATTER_WIND_PLACEMENT_NORMAL_WORD: usize = 18;

/// Record word carrying the applied lean magnitude in ABI v2.
pub const SCATTER_WIND_PLACEMENT_TILT_WORD: usize = 28;

/// Fixed-point scale of the stored lean axis (`Q1.15` maximum).
pub const SCATTER_WIND_AXIS_Q15: i32 = 32767;

/// Largest lean magnitude the residency pose contract can produce.
pub const SCATTER_WIND_MAX_TILT_MILLI_DEG: u64 = 90_000;

/// Workgroup size of the pose application kernel.
pub const SCATTER_WIND_PLACEMENT_WORKGROUP: u32 = 64;

/// Entry point of the pose application kernel.
pub const SCATTER_WIND_PLACEMENT_ENTRY: &str = "scatter_wind_main";

/// Set when the pose carries a nonzero bend offset that this ABI does not ship.
pub const SCATTER_WIND_POSE_FLAG_BEND: u16 = 1 << 0;

/// Set when the pose is exactly the identity: no lean, no bend, no load.
pub const SCATTER_WIND_POSE_FLAG_STILL: u16 = 1 << 1;

/// The pose application kernel source; validated without a device in
/// `text/unit/scatter_wind_placement.rs`.
pub const SCATTER_WIND_PLACEMENT_WGSL: &str = include_str!("shaders/scatter_wind_placement.wgsl");

/// One quantised wind pose: the 16-byte side-band entry next to a record.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ScatterWindPoseWord {
    words: [u32; SCATTER_WIND_POSE_WORDS],
}

impl ScatterWindPoseWord {
    /// Quantises a residency pose into one side-band entry.
    ///
    /// The lean magnitude must stay within the residency contract
    /// (`0..=90 000` milli-degrees); anything else is rejected instead of being
    /// clamped, so an out-of-contract producer cannot silently change the
    /// rendered silhouette.
    pub fn from_pose(pose: &ScatterWindPose) -> Result<Self, ScatterWindPlacementError> {
        let mut flags = 0u16;
        if pose.bend_offset_mm.iter().any(|&component| component != 0) {
            flags |= SCATTER_WIND_POSE_FLAG_BEND;
        }
        Self::from_tilt(pose.tilt_milli_deg, pose.strength01, flags)
    }

    /// Quantises an explicit lean plus a caller-supplied flag word.
    ///
    /// `flags` is masked to its low 16 bits; [`SCATTER_WIND_POSE_FLAG_STILL`] is
    /// always recomputed here so a caller cannot claim "still" while shipping a
    /// lean.
    pub fn from_tilt(
        tilt_milli_deg: [i32; 2],
        strength01: u16,
        flags: u16,
    ) -> Result<Self, ScatterWindPlacementError> {
        let [x, z] = tilt_milli_deg;
        for component in [x, z] {
            if u64::from(component.unsigned_abs()) > SCATTER_WIND_MAX_TILT_MILLI_DEG {
                return Err(ScatterWindPlacementError::TiltOutOfRange { component });
            }
        }
        let x_scaled = u64::from(x.unsigned_abs());
        let z_scaled = u64::from(z.unsigned_abs());
        let magnitude = integer_sqrt(
            x_scaled
                .checked_mul(x_scaled)
                .and_then(|xx| {
                    z_scaled
                        .checked_mul(z_scaled)
                        .and_then(|zz| xx.checked_add(zz))
                })
                .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?,
        );
        if magnitude > SCATTER_WIND_MAX_TILT_MILLI_DEG {
            return Err(ScatterWindPlacementError::TiltMagnitudeOutOfRange { magnitude });
        }
        let magnitude_u32 = u32::try_from(magnitude)
            .map_err(|_| ScatterWindPlacementError::TiltMagnitudeOutOfRange { magnitude })?;
        let (axis_x, axis_z) = if magnitude == 0 {
            (0i32, 0i32)
        } else {
            let scale = i64::from(SCATTER_WIND_AXIS_Q15);
            let denominator = i64::from(magnitude_u32.max(1));
            let axis_x = i32::try_from(round_div_signed(i64::from(x) * scale, denominator))
                .map_err(|_| ScatterWindPlacementError::ArithmeticOverflow)?;
            let axis_z = i32::try_from(round_div_signed(i64::from(z) * scale, denominator))
                .map_err(|_| ScatterWindPlacementError::ArithmeticOverflow)?;
            (axis_x, axis_z)
        };
        let mut flags = flags & !SCATTER_WIND_POSE_FLAG_STILL;
        if magnitude_u32 == 0 && strength01 == 0 && flags == 0 {
            flags |= SCATTER_WIND_POSE_FLAG_STILL;
        }
        Ok(Self {
            words: [
                axis_x.cast_unsigned(),
                axis_z.cast_unsigned(),
                magnitude_u32,
                u32::from(strength01) | (u32::from(flags) << 16),
            ],
        })
    }

    /// Raw side-band words in upload order.
    #[must_use]
    pub const fn words(&self) -> [u32; SCATTER_WIND_POSE_WORDS] {
        self.words
    }

    /// Lean axis in XZ, `Q1.15` signed.
    #[must_use]
    pub fn axis_q15(&self) -> [i32; 2] {
        [self.words[0].cast_signed(), self.words[1].cast_signed()]
    }

    /// Lean magnitude in milli-degrees; `0` means the kernel applies no lean.
    #[must_use]
    pub const fn tilt_milli_deg(&self) -> u32 {
        self.words[2]
    }

    /// Caller load in UNORM16 (wind strength or interaction load).
    #[must_use]
    pub fn strength01(&self) -> u16 {
        self.words[3] as u16
    }

    /// Flag word described by [`SCATTER_WIND_POSE_FLAG_BEND`] and friends.
    #[must_use]
    pub fn flags(&self) -> u16 {
        (self.words[3] >> 16) as u16
    }

    /// Whether the pose carries no motion of any kind.
    ///
    /// This is stricter than "the kernel leaves the record byte-identical": a
    /// bend-only pose also leaves the normal alone, but it reports
    /// [`SCATTER_WIND_POSE_FLAG_BEND`] instead of [`SCATTER_WIND_POSE_FLAG_STILL`]
    /// so a consumer can tell "still" from "moved, but not in a way this ABI
    /// ships". [`Self::from_tilt`] is the only constructor and always recomputes
    /// the still bit, so the flag word is authoritative.
    #[must_use]
    pub const fn is_still(&self) -> bool {
        (self.words[3] >> 16) as u16 == SCATTER_WIND_POSE_FLAG_STILL
    }
}

/// Fail-closed limits for one pose packing batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterWindPlacementBudget {
    /// Maximum instances accepted in one staging batch.
    pub max_instances: usize,
    /// Maximum pose side-band bytes accepted in one staging batch.
    pub max_pose_bytes: u64,
}

impl ScatterWindPlacementBudget {
    /// Derives a budget from an instance ceiling and its exact byte footprint.
    #[must_use]
    pub const fn for_instances(max_instances: usize) -> Self {
        Self {
            max_instances,
            max_pose_bytes: max_instances as u64 * SCATTER_WIND_POSE_BYTES,
        }
    }
}

/// Reusable host staging buffer for pose side-band words.
///
/// The batch entry points never allocate per instance: the backing `Vec` grows
/// only when a batch is larger than every earlier batch, and a rejected batch
/// restores the buffer to its previous contents.
#[derive(Debug)]
pub struct ScatterWindPoseScratch {
    poses: Vec<ScatterWindPoseWord>,
    budget: ScatterWindPlacementBudget,
}

impl ScatterWindPoseScratch {
    /// Creates an empty staging buffer under `budget`.
    #[must_use]
    pub fn new(budget: ScatterWindPlacementBudget) -> Self {
        Self {
            poses: Vec::new(),
            budget,
        }
    }

    /// Staged instances.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.poses.len()
    }

    /// Currently allocated instance capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.poses.capacity()
    }

    /// Staged side-band bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.poses.len() as u64 * SCATTER_WIND_POSE_BYTES
    }

    /// Effective budget.
    #[must_use]
    pub const fn budget(&self) -> ScatterWindPlacementBudget {
        self.budget
    }

    /// Staged entries in upload order.
    #[must_use]
    pub fn poses(&self) -> &[ScatterWindPoseWord] {
        &self.poses
    }

    /// Drops every staged entry without releasing the allocation.
    pub fn clear(&mut self) {
        self.poses.clear();
    }

    /// Reserves room for `instances` entries, rejecting the batch before any
    /// allocation when the budget would be exceeded.
    pub fn reserve(&mut self, instances: usize) -> Result<(), ScatterWindPlacementError> {
        self.admit(instances)?;
        if instances > self.poses.capacity() {
            self.poses.reserve(instances - self.poses.len());
        }
        Ok(())
    }

    /// Packs an already quantised pose and appends it to the staged batch.
    ///
    /// Callers that quantise poses ahead of time (a cached pose table, or a
    /// caller with its own lean convention) use this instead of a whole
    /// residency output.
    pub fn push(&mut self, word: ScatterWindPoseWord) -> Result<(), ScatterWindPlacementError> {
        self.admit(1)?;
        self.poses.push(word);
        Ok(())
    }

    /// Packs an already computed residency output, replacing the staged batch.
    ///
    /// Rows keep the residency output order (ascending structural key), and row
    /// `i` depends only on row `i`, so reordering the input only permutes rows.
    pub fn pack_output(
        &mut self,
        output: &ScatterWindOutput,
    ) -> Result<usize, ScatterWindPlacementError> {
        // Validate the whole batch, then check the budget, and only then replace
        // the staged entries: a rejected batch leaves both the staging buffer and
        // the previously packed batch exactly as they were.
        for instance in &output.instances {
            ScatterWindPoseWord::from_pose(&instance.combined)?;
        }
        Self::admit_batch(self.budget, output.instances.len())?;
        self.clear();
        for instance in &output.instances {
            self.poses
                .push(ScatterWindPoseWord::from_pose(&instance.combined)?);
        }
        Ok(self.poses.len())
    }

    /// Runs the residency pose kernel and packs its output in one call.
    ///
    /// The temporary [`ScatterWindOutput`] is the residency kernel's own
    /// allocation; this staging buffer adds only its own growth.
    pub fn pack_instances(
        &mut self,
        field: ScatterWindField,
        config: ScatterWindPoseConfig,
        instances: &[ScatterWindInstance],
        budget: ScatterWindBudget,
    ) -> Result<usize, ScatterWindPlacementError> {
        let output = pose_scatter_instances(field, config, instances, budget)?;
        self.pack_output(&output)
    }

    fn admit(&self, additional: usize) -> Result<(), ScatterWindPlacementError> {
        let required = self
            .poses
            .len()
            .checked_add(additional)
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        Self::admit_batch(self.budget, required)
    }

    fn admit_batch(
        budget: ScatterWindPlacementBudget,
        required: usize,
    ) -> Result<(), ScatterWindPlacementError> {
        if required > budget.max_instances {
            return Err(ScatterWindPlacementError::InstanceLimitExceeded {
                required,
                limit: budget.max_instances,
            });
        }
        let bytes = (required as u64)
            .checked_mul(SCATTER_WIND_POSE_BYTES)
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        if bytes > budget.max_pose_bytes {
            return Err(ScatterWindPlacementError::PoseByteBudgetExceeded {
                required: bytes,
                limit: budget.max_pose_bytes,
            });
        }
        Ok(())
    }
}

/// Returns the floor of the integer square root of `value`.
fn integer_sqrt(value: u64) -> u64 {
    let mut remainder = value;
    let mut root = 0u64;
    let mut bit = 1u64 << 62;
    while bit > remainder {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// Rounds `numerator / denominator` half away from zero without any float.
///
/// `denominator` must be positive; every caller supplies a magnitude.
fn round_div_signed(numerator: i64, denominator: i64) -> i64 {
    if denominator <= 0 {
        return 0;
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder.unsigned_abs() * 2 >= denominator.unsigned_abs() {
        quotient + numerator.signum()
    } else {
        quotient
    }
}

/// Device-side pose application: fixed capacity, owned buffers, no per-frame
/// allocation.
///
/// The base record buffer belongs to the placement producer and is borrowed for
/// the bind group; this object only owns the pose side-band, the v2 output
/// records, and the 16-byte dispatch uniform.
pub struct GpuScatterWindPlacement {
    queue: wgpu::Queue,
    capacity: usize,
    poses: wgpu::Buffer,
    records: wgpu::Buffer,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl GpuScatterWindPlacement {
    /// Creates the fixed-capacity pose application stage.
    ///
    /// `base_records` must come from the same device as `context` and must carry
    /// the `STORAGE` usage plus at least `116 * capacity` bytes; `wgpu` cannot
    /// report usage, so that part is a documented precondition rather than a
    /// checked one.
    pub fn new(
        context: &GpuContext,
        base_records: &wgpu::Buffer,
        capacity: NonZeroUsize,
        max_buffer_bytes: u64,
    ) -> Result<Self, ScatterWindPlacementError> {
        let capacity = capacity.get();
        let poses_bytes = (capacity as u64)
            .checked_mul(SCATTER_WIND_POSE_BYTES)
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        let records_bytes = (capacity as u64)
            .checked_mul(SCATTER_WIND_PLACEMENT_RECORD_BYTES)
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        let owned_bytes = poses_bytes
            .checked_add(records_bytes)
            .and_then(|total| total.checked_add(SCATTER_WIND_POSE_BYTES))
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        if owned_bytes > max_buffer_bytes {
            return Err(ScatterWindPlacementError::BufferBudgetExceeded {
                required: owned_bytes,
                limit: max_buffer_bytes,
            });
        }
        if base_records.size() < records_bytes {
            return Err(ScatterWindPlacementError::BaseRecordsTooSmall {
                required: records_bytes,
                available: base_records.size(),
            });
        }

        let device = context.device();
        let poses = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind placement poses"),
            size: poses_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter wind placement records v2"),
            size: records_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter wind placement dispatch"),
            contents: bytemuck::bytes_of(&[0u32; SCATTER_WIND_POSE_WORDS]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter wind placement bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(SCATTER_WIND_POSE_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, SCATTER_WIND_POSE_BYTES, true),
                storage_entry(2, SCATTER_WIND_PLACEMENT_RECORD_BYTES, true),
                storage_entry(3, SCATTER_WIND_PLACEMENT_RECORD_BYTES, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter wind placement"),
            source: wgpu::ShaderSource::Wgsl(SCATTER_WIND_PLACEMENT_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter wind placement layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scatter wind placement pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(SCATTER_WIND_PLACEMENT_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scatter wind placement stage"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: poses.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: base_records.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: records.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            queue: context.queue().clone(),
            capacity,
            poses,
            records,
            params,
            pipeline,
            bind_group,
        })
    }

    /// Fixed instance capacity of this stage.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Owned logical bytes: pose side-band, v2 records and the dispatch uniform.
    #[must_use]
    pub fn logical_bytes(&self) -> u64 {
        self.poses.size() + self.records.size() + self.params.size()
    }

    /// Pose side-band buffer, for callers that upload it themselves.
    #[must_use]
    pub const fn poses(&self) -> &wgpu::Buffer {
        &self.poses
    }

    /// v2 output records, readable by any placement draw consumer.
    #[must_use]
    pub const fn records(&self) -> &wgpu::Buffer {
        &self.records
    }

    /// Uploads the first `instances` staged poses and the dispatch count.
    ///
    /// Must run before the encoder that calls [`Self::encode`] is submitted.
    pub fn upload_poses(
        &self,
        scratch: &ScatterWindPoseScratch,
        instances: usize,
    ) -> Result<(), ScatterWindPlacementError> {
        if instances > self.capacity {
            return Err(ScatterWindPlacementError::InstanceCountExceedsCapacity {
                required: instances,
                capacity: self.capacity,
            });
        }
        if instances > scratch.instance_count() {
            return Err(ScatterWindPlacementError::ScratchTooSmall {
                required: instances,
                available: scratch.instance_count(),
            });
        }
        if instances == 0 {
            return Ok(());
        }
        self.queue.write_buffer(
            &self.poses,
            0,
            bytemuck::cast_slice(&scratch.poses()[..instances]),
        );
        let count =
            u32::try_from(instances).map_err(|_| ScatterWindPlacementError::ArithmeticOverflow)?;
        self.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&count));
        Ok(())
    }

    /// Encodes the pose application dispatch for `instances` records.
    ///
    /// Zero instances encode nothing, which keeps an empty placement stream free
    /// of an empty dispatch.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        instances: usize,
    ) -> Result<(), ScatterWindPlacementError> {
        if instances > self.capacity {
            return Err(ScatterWindPlacementError::InstanceCountExceedsCapacity {
                required: instances,
                capacity: self.capacity,
            });
        }
        if instances == 0 {
            return Ok(());
        }
        let instances_u32 =
            u32::try_from(instances).map_err(|_| ScatterWindPlacementError::ArithmeticOverflow)?;
        let workgroups = instances_u32.div_ceil(SCATTER_WIND_PLACEMENT_WORKGROUP);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("scatter wind placement"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);
        Ok(())
    }

    /// Encodes a copy of the v2 records into a caller-owned readback buffer.
    pub fn encode_records_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
        instances: usize,
    ) -> Result<(), ScatterWindPlacementError> {
        if instances > self.capacity {
            return Err(ScatterWindPlacementError::InstanceCountExceedsCapacity {
                required: instances,
                capacity: self.capacity,
            });
        }
        let bytes = (instances as u64)
            .checked_mul(SCATTER_WIND_PLACEMENT_RECORD_BYTES)
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        let required = offset
            .checked_add(bytes)
            .ok_or(ScatterWindPlacementError::ArithmeticOverflow)?;
        if destination.size() < required {
            return Err(ScatterWindPlacementError::ReadbackTooSmall {
                required,
                available: destination.size(),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        encoder.copy_buffer_to_buffer(&self.records, 0, destination, offset, bytes);
        Ok(())
    }
}

/// One compute-stage storage binding of exactly `bytes`.
fn storage_entry(binding: u32, bytes: u64, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }
}

/// Fail-closed error of the scatter wind placement stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterWindPlacementError {
    /// A lean component exceeds the residency contract.
    TiltOutOfRange {
        /// Offending lean component in milli-degrees.
        component: i32,
    },
    /// The lean magnitude exceeds the residency contract.
    TiltMagnitudeOutOfRange {
        /// Offending lean magnitude in milli-degrees.
        magnitude: u64,
    },
    /// An integer intermediate does not fit the ABI word width.
    ArithmeticOverflow,
    /// The batch needs more instances than the budget allows.
    InstanceLimitExceeded {
        /// Instances the batch would hold.
        required: usize,
        /// Instances the budget allows.
        limit: usize,
    },
    /// The batch needs more pose bytes than the budget allows.
    PoseByteBudgetExceeded {
        /// Bytes the batch would hold.
        required: u64,
        /// Bytes the budget allows.
        limit: u64,
    },
    /// The device-side stage would exceed the caller's buffer budget.
    BufferBudgetExceeded {
        /// Bytes the stage needs.
        required: u64,
        /// Bytes the caller allows.
        limit: u64,
    },
    /// The producer's record buffer is smaller than `116 * capacity` bytes.
    BaseRecordsTooSmall {
        /// Bytes required.
        required: u64,
        /// Bytes available.
        available: u64,
    },
    /// The upload or dispatch would exceed the fixed instance capacity.
    InstanceCountExceedsCapacity {
        /// Instances requested.
        required: usize,
        /// Instances the stage owns.
        capacity: usize,
    },
    /// The staging buffer holds fewer instances than the upload requests.
    ScratchTooSmall {
        /// Instances requested.
        required: usize,
        /// Instances staged.
        available: usize,
    },
    /// The readback destination cannot hold the requested copy.
    ReadbackTooSmall {
        /// Bytes required.
        required: u64,
        /// Bytes available.
        available: u64,
    },
    /// The residency wind kernel rejected the request.
    Wind(ScatterWindError),
}

impl From<ScatterWindError> for ScatterWindPlacementError {
    fn from(error: ScatterWindError) -> Self {
        Self::Wind(error)
    }
}

impl core::fmt::Display for ScatterWindPlacementError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TiltOutOfRange { component } => write!(
                formatter,
                "scatter wind lean component {component} milli-degrees exceeds the pose contract"
            ),
            Self::TiltMagnitudeOutOfRange { magnitude } => write!(
                formatter,
                "scatter wind lean magnitude {magnitude} milli-degrees exceeds the pose contract"
            ),
            Self::ArithmeticOverflow => {
                write!(formatter, "scatter wind placement arithmetic overflow")
            }
            Self::InstanceLimitExceeded { required, limit } => write!(
                formatter,
                "scatter wind placement needs {required} instances, budget allows {limit}"
            ),
            Self::PoseByteBudgetExceeded { required, limit } => write!(
                formatter,
                "scatter wind placement needs {required} pose bytes, budget allows {limit}"
            ),
            Self::BufferBudgetExceeded { required, limit } => write!(
                formatter,
                "scatter wind placement needs {required} buffer bytes, budget allows {limit}"
            ),
            Self::BaseRecordsTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "scatter wind placement needs {required} base record bytes, buffer has {available}"
            ),
            Self::InstanceCountExceedsCapacity { required, capacity } => write!(
                formatter,
                "scatter wind placement requested {required} instances, capacity is {capacity}"
            ),
            Self::ScratchTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "scatter wind placement needs {required} staged instances, {available} are staged"
            ),
            Self::ReadbackTooSmall {
                required,
                available,
            } => write!(
                formatter,
                "scatter wind placement needs {required} readback bytes, buffer has {available}"
            ),
            Self::Wind(error) => write!(formatter, "scatter wind pose kernel failed: {error}"),
        }
    }
}

impl core::error::Error for ScatterWindPlacementError {}

#[cfg(test)]
#[path = "../text/unit/scatter_wind_placement.rs"]
mod scatter_wind_placement_tests;
