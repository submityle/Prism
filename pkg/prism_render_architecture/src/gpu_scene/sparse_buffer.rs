//! A sparse, growable storage-buffer vector of atomic POD records.
//!
//! The retained GPU scene addresses rows by a stable handle index that can be
//! sparse (a freed slot is simply absent, not compacted away). This type holds
//! those rows on the CPU and uploads them to one storage buffer, growing the
//! buffer as the high-water mark rises.
//!
//! It is a Prism replacement for the equivalent `bevy_render` structure, built
//! directly on the RHI so the retained scene's buffers no longer depend on
//! `bevy_render`. Updates are uploaded with
//! [`RenderQueue::write_buffer`](prism_render_driver::RenderQueue::write_buffer)
//! (a correct full upload of the touched image); a delta-job compute path is a
//! later optimization and is deliberately not attempted here.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use core::fmt;

use prism_render_driver::{BufferDescriptor, BufferId, BufferUsages, RenderDevice, RenderQueue};

use crate::atomic_pod::AtomicPod;
use crate::gpu_scene::{TableUploadPlan, UploadStrategy};

/// The smallest capacity (in rows) a buffer allocates.
const MIN_CAPACITY: u32 = 1;

/// A sparse vector of [`AtomicPod`] rows backed by one RHI storage buffer.
pub struct SparseBufferVec<T: AtomicPod> {
    /// The rows present, keyed by handle index.
    rows: BTreeMap<u32, T>,
    /// The debug label surfaced in GPU tooling.
    label: Arc<str>,
    /// The requested usage of the storage buffer.
    usage: BufferUsages,
    /// The number of rows the GPU buffer can hold.
    capacity: u32,
    /// The live RHI buffer, once uploaded at least once.
    buffer: Option<BufferId>,
    /// The byte size of the live buffer (for growth/recreate decisions).
    uploaded_bytes: u64,
    /// Whether the current allocation contains a complete image of the CPU rows.
    initialized: bool,
}

/// The result of one planned sparse-buffer upload.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SparseBufferUploadReport {
    /// The strategy that was actually applied. A newly-created allocation
    /// necessarily reports UploadStrategy::FullRewrite.
    pub strategy: UploadStrategy,
    /// Bytes passed to the backend queue, excluding driver-side overhead.
    pub bytes_written: u64,
    /// Number of queue write regions issued.
    pub regions: u32,
    /// Whether the GPU allocation was created or resized for this upload.
    pub recreated: bool,
}

/// Why a planned upload could not be applied to this row type or allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseBufferPlanError {
    /// The plan was produced for a different row ABI.
    ElementSize { expected: u32, actual: u32 },
    /// A sparse index is outside the allocated high-water mark.
    IndexOutOfBounds { index: u32, capacity: u32 },
    /// A contiguous range is malformed or outside the allocated high-water
    /// mark. The end is exclusive, matching Range<u32>.
    InvalidRange { start: u32, end: u32, capacity: u32 },
}

impl fmt::Display for SparseBufferPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ElementSize { expected, actual } => write!(
                formatter,
                "sparse-buffer row size mismatch: expected {expected} bytes, plan has {actual}"
            ),
            Self::IndexOutOfBounds { index, capacity } => write!(
                formatter,
                "sparse-buffer index {index} is outside capacity {capacity}"
            ),
            Self::InvalidRange {
                start,
                end,
                capacity,
            } => write!(
                formatter,
                "sparse-buffer range {start}..{end} is invalid for capacity {capacity}"
            ),
        }
    }
}

impl std::error::Error for SparseBufferPlanError {}

impl<T: AtomicPod> SparseBufferVec<T> {
    /// Creates an empty vector that will back `usage` (usually
    /// [`BufferUsages::STORAGE`]).
    #[must_use]
    pub fn new(usage: BufferUsages, label: Arc<str>) -> Self {
        Self {
            rows: BTreeMap::new(),
            label,
            usage,
            capacity: 0,
            buffer: None,
            uploaded_bytes: 0,
            initialized: false,
        }
    }

    /// The number of rows the buffer can currently hold.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Raises the GPU row capacity without inventing a row value.
    ///
    /// A retained scene can have tombstones at the end of its CPU slot range.
    /// Keeping that high-water mark in the GPU allocation is important even
    /// when no live row exists at the final index; shaders must be able to
    /// address every stable handle without relying on an accidental buffer
    /// size derived from only live rows.
    pub fn ensure_capacity(&mut self, capacity: u32) {
        self.capacity = self.capacity.max(capacity);
    }

    /// Whether at least one complete image has been written to the allocation.
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// The live RHI buffer, or `None` before the first upload.
    #[must_use]
    pub fn buffer(&self) -> Option<BufferId> {
        self.buffer
    }

    /// Stores `value` at sparse `index`, growing the capacity if needed.
    pub fn grow_and_set(&mut self, index: u32, value: T) {
        if index >= self.capacity {
            // Double from the current capacity (or start at the floor) until the
            // index fits, so repeated inserts amortize to O(1) growth.
            let mut capacity = self.capacity.max(MIN_CAPACITY);
            while capacity <= index {
                capacity = capacity.saturating_mul(2);
            }
            self.capacity = capacity;
        }
        self.rows.insert(index, value);
    }

    /// The number of present rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether no rows are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Reads back a present row.
    #[must_use]
    pub fn get(&self, index: u32) -> Option<&T> {
        self.rows.get(&index)
    }

    /// (Re)creates the GPU buffer if needed and uploads every present row.
    ///
    /// Absent (sparse) rows are written as zero so the shader sees a defined
    /// value at every allocated index.
    pub fn write_buffer<D: RenderDevice, Q: RenderQueue>(&mut self, device: &D, queue: &Q) {
        let (buffer, _) = self.ensure_buffer(device);
        let image = self.full_image();
        queue.write_buffer(buffer, 0, &image);
        self.initialized = true;
    }

    /// Applies one architecture upload plan without rewriting untouched rows.
    ///
    /// A newly-created or resized allocation is always initialized with one
    /// full zero-filled image first; subsequent frames use the plan's sparse
    /// or contiguous strategy. This makes recovery and high-water growth safe
    /// while keeping steady-state edits proportional to their dirty regions.
    pub fn write_buffer_with_plan<D: RenderDevice, Q: RenderQueue>(
        &mut self,
        device: &D,
        queue: &Q,
        plan: &TableUploadPlan,
    ) -> Result<SparseBufferUploadReport, SparseBufferPlanError> {
        let row_size_u32 = u32::try_from(size_of::<T>()).unwrap_or(u32::MAX);
        if plan.element_size != 0 && plan.element_size != row_size_u32 {
            return Err(SparseBufferPlanError::ElementSize {
                expected: row_size_u32,
                actual: plan.element_size,
            });
        }
        self.validate_plan(plan)?;

        let (buffer, recreated) = self.ensure_buffer(device);
        if recreated || !self.initialized {
            let image = self.full_image();
            queue.write_buffer(buffer, 0, &image);
            self.initialized = true;
            return Ok(SparseBufferUploadReport {
                strategy: UploadStrategy::FullRewrite,
                bytes_written: image.len() as u64,
                regions: 1,
                recreated: true,
            });
        }

        let row_size = size_of::<T>();
        let mut bytes_written = 0_u64;
        let mut regions = 0_u32;
        match plan.strategy {
            UploadStrategy::None | UploadStrategy::Deferred => {}
            UploadStrategy::FullRewrite => {
                let image = self.full_image();
                queue.write_buffer(buffer, 0, &image);
                bytes_written = image.len() as u64;
                regions = 1;
            }
            UploadStrategy::SparseScatter => {
                let mut row_bytes = vec![0_u8; row_size];
                for index in &plan.indices {
                    row_bytes.fill(0);
                    if let Some(row) = self.rows.get(index) {
                        row_bytes.copy_from_slice(bytemuck::bytes_of(row));
                    }
                    queue.write_buffer(buffer, *index as u64 * row_size as u64, &row_bytes);
                    bytes_written = bytes_written.saturating_add(row_bytes.len() as u64);
                    regions = regions.saturating_add(1);
                }
            }
            UploadStrategy::ContiguousRanges => {
                for range in &plan.ranges {
                    let length = (range.end - range.start) as usize;
                    let mut image = vec![0_u8; length * row_size];
                    for (offset, index) in (range.start..range.end).enumerate() {
                        if let Some(row) = self.rows.get(&index) {
                            let begin = offset * row_size;
                            image[begin..begin + row_size].copy_from_slice(bytemuck::bytes_of(row));
                        }
                    }
                    if !image.is_empty() {
                        queue.write_buffer(buffer, range.start as u64 * row_size as u64, &image);
                        bytes_written = bytes_written.saturating_add(image.len() as u64);
                        regions = regions.saturating_add(1);
                    }
                }
            }
        }
        self.initialized = true;
        Ok(SparseBufferUploadReport {
            strategy: plan.strategy,
            bytes_written,
            regions,
            recreated: false,
        })
    }

    fn ensure_buffer<D: RenderDevice>(&mut self, device: &D) -> (BufferId, bool) {
        let row_size = size_of::<T>();
        let capacity = self.capacity.max(MIN_CAPACITY);
        let byte_len = capacity as u64 * row_size as u64;
        if self.buffer.is_none() || self.uploaded_bytes != byte_len {
            if let Some(old) = self.buffer.take() {
                device.destroy_buffer(old);
            }
            let buffer = device.create_buffer(&BufferDescriptor {
                label: Some(self.label.to_string()),
                size: byte_len.max(1),
                // COPY_DST for uploads; COPY_SRC keeps diagnostics and readback
                // paths able to inspect the exact retained image.
                usage: self
                    .usage
                    .union(BufferUsages::COPY_DST)
                    .union(BufferUsages::COPY_SRC),
                mapped_at_creation: false,
            });
            self.buffer = Some(buffer);
            self.uploaded_bytes = byte_len;
            self.initialized = false;
            (buffer, true)
        } else {
            (
                self.buffer.expect("buffer exists after allocation check"),
                false,
            )
        }
    }

    fn full_image(&self) -> Vec<u8> {
        let row_size = size_of::<T>();
        let capacity = self.capacity.max(MIN_CAPACITY) as usize;
        let mut image = vec![0_u8; capacity * row_size];
        for (index, row) in &self.rows {
            let offset = *index as usize * row_size;
            image[offset..offset + row_size].copy_from_slice(bytemuck::bytes_of(row));
        }
        image
    }

    fn validate_plan(&self, plan: &TableUploadPlan) -> Result<(), SparseBufferPlanError> {
        let capacity = self.capacity.max(MIN_CAPACITY);
        for index in &plan.indices {
            if *index >= capacity {
                return Err(SparseBufferPlanError::IndexOutOfBounds {
                    index: *index,
                    capacity,
                });
            }
        }
        for range in &plan.ranges {
            if range.start > range.end || range.end > capacity {
                return Err(SparseBufferPlanError::InvalidRange {
                    start: range.start,
                    end: range.end,
                    capacity,
                });
            }
        }
        Ok(())
    }
}

impl<T: AtomicPod> core::fmt::Debug for SparseBufferVec<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SparseBufferVec")
            .field("label", &self.label)
            .field("rows", &self.rows.len())
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use std::sync::Mutex;

    use super::{SparseBufferPlanError, SparseBufferVec};
    use prism_render_driver::{
        BufferUsages, CommandBuffer, DeviceDescriptor, Instance, RenderQueue,
        RequestAdapterOptions, TextureWrite,
    };
    use prism_render_driver_null::NullInstance;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    struct Row {
        a: u32,
        b: u32,
    }

    crate::impl_atomic_pod!(Row, RowBlob);

    fn vec() -> SparseBufferVec<Row> {
        SparseBufferVec::new(BufferUsages::STORAGE, alloc::sync::Arc::from("test rows"))
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Write {
        offset: u64,
        data: Vec<u8>,
    }

    #[derive(Clone, Default)]
    struct RecordingQueue {
        writes: Arc<Mutex<Vec<Write>>>,
    }

    impl RecordingQueue {
        fn writes(&self) -> Vec<Write> {
            self.writes.lock().expect("recording queue lock").clone()
        }
    }

    impl RenderQueue for RecordingQueue {
        fn write_buffer(&self, _buffer: prism_render_driver::BufferId, offset: u64, data: &[u8]) {
            self.writes
                .lock()
                .expect("recording queue lock")
                .push(Write {
                    offset,
                    data: data.to_vec(),
                });
        }

        fn write_texture(
            &self,
            _destination: TextureWrite,
            _data: &[u8],
            _layout: prism_render_driver::ImageDataLayout,
        ) {
        }

        fn submit(&self, _command_buffers: &[CommandBuffer]) {}
    }

    fn device() -> prism_render_driver_null::NullDevice {
        let instance = NullInstance::new();
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .expect("null adapter");
        instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .expect("null device")
            .0
    }

    fn plan(strategy: super::super::UploadStrategy) -> super::super::TableUploadPlan {
        super::super::TableUploadPlan {
            strategy,
            element_size: 8,
            ..Default::default()
        }
    }

    #[test]
    fn grows_capacity_to_fit_the_highest_index() {
        let mut v = vec();
        v.grow_and_set(0, Row { a: 1, b: 2 });
        assert_eq!(v.capacity(), 1);
        v.grow_and_set(5, Row { a: 3, b: 4 });
        assert!(v.capacity() > 5, "capacity covers the sparse index");
        assert_eq!(v.len(), 2, "only present rows are stored");
        assert_eq!(v.get(5), Some(&Row { a: 3, b: 4 }));
        assert_eq!(v.get(2), None, "an absent slot reads back as missing");
        assert!(!v.is_empty());
    }

    #[test]
    fn stores_rows_sparsely_without_compacting() {
        let mut v = vec();
        v.grow_and_set(100, Row { a: 7, b: 8 });
        assert_eq!(v.len(), 1);
        assert_eq!(v.get(100), Some(&Row { a: 7, b: 8 }));
    }

    #[test]
    fn planned_upload_initializes_a_new_allocation_before_sparse_writes() {
        let device = device();
        let queue = RecordingQueue::default();
        let mut v = vec();
        v.grow_and_set(1, Row { a: 11, b: 12 });

        let first = v
            .write_buffer_with_plan(
                &device,
                &queue,
                &plan(super::super::UploadStrategy::SparseScatter),
            )
            .expect("initial upload");
        assert_eq!(first.strategy, super::super::UploadStrategy::FullRewrite);
        assert!(first.recreated);
        assert_eq!(first.bytes_written, 16);
        assert_eq!(first.regions, 1);

        let writes = queue.writes();
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].offset, 0);
        assert_eq!(&writes[0].data[0..8], &[0; 8]);
        assert_eq!(
            &writes[0].data[8..16],
            bytemuck::bytes_of(&Row { a: 11, b: 12 })
        );
    }

    #[test]
    fn planned_sparse_scatter_writes_only_requested_rows() {
        let device = device();
        let queue = RecordingQueue::default();
        let mut v = vec();
        v.grow_and_set(1, Row { a: 1, b: 2 });
        v.grow_and_set(4, Row { a: 4, b: 5 });
        v.write_buffer(&device, &queue);
        queue.writes.lock().expect("recording queue lock").clear();

        let mut sparse = plan(super::super::UploadStrategy::SparseScatter);
        sparse.indices = vec![1, 4];
        let report = v
            .write_buffer_with_plan(&device, &queue, &sparse)
            .expect("sparse upload");
        assert_eq!(report.strategy, super::super::UploadStrategy::SparseScatter);
        assert_eq!(report.bytes_written, 16);
        assert_eq!(report.regions, 2);
        assert_eq!(
            queue.writes(),
            vec![
                Write {
                    offset: 8,
                    data: bytemuck::bytes_of(&Row { a: 1, b: 2 }).to_vec(),
                },
                Write {
                    offset: 32,
                    data: bytemuck::bytes_of(&Row { a: 4, b: 5 }).to_vec(),
                },
            ]
        );
    }

    #[test]
    fn planned_contiguous_ranges_pack_one_write_with_zero_gaps() {
        let device = device();
        let queue = RecordingQueue::default();
        let mut v = vec();
        v.grow_and_set(2, Row { a: 2, b: 3 });
        v.grow_and_set(4, Row { a: 4, b: 5 });
        v.write_buffer(&device, &queue);
        queue.writes.lock().expect("recording queue lock").clear();

        let mut contiguous = plan(super::super::UploadStrategy::ContiguousRanges);
        contiguous.ranges.push(2..5);
        let report = v
            .write_buffer_with_plan(&device, &queue, &contiguous)
            .expect("contiguous upload");
        assert_eq!(report.bytes_written, 24);
        assert_eq!(report.regions, 1);
        assert_eq!(
            queue.writes(),
            vec![Write {
                offset: 16,
                data: [
                    bytemuck::bytes_of(&Row { a: 2, b: 3 }),
                    &[0; 8],
                    bytemuck::bytes_of(&Row { a: 4, b: 5 }),
                ]
                .concat(),
            }]
        );
    }

    #[test]
    fn capacity_growth_rebuilds_the_entire_new_image() {
        let device = device();
        let queue = RecordingQueue::default();
        let mut v = vec();
        v.grow_and_set(1, Row { a: 1, b: 2 });
        v.write_buffer(&device, &queue);
        queue.writes.lock().expect("recording queue lock").clear();

        v.grow_and_set(5, Row { a: 5, b: 6 });
        let report = v
            .write_buffer_with_plan(
                &device,
                &queue,
                &plan(super::super::UploadStrategy::SparseScatter),
            )
            .expect("growth upload");
        assert!(report.recreated);
        assert_eq!(report.strategy, super::super::UploadStrategy::FullRewrite);
        assert_eq!(report.bytes_written, 64);
        assert_eq!(queue.writes().len(), 1);
        let data = &queue.writes()[0].data;
        assert_eq!(&data[8..16], bytemuck::bytes_of(&Row { a: 1, b: 2 }));
        assert_eq!(&data[40..48], bytemuck::bytes_of(&Row { a: 5, b: 6 }));
        assert_eq!(&data[16..40], &[0; 24]);
    }

    #[test]
    fn planned_upload_rejects_abi_and_range_errors_before_writing() {
        let device = device();
        let queue = RecordingQueue::default();
        let mut v = vec();
        v.grow_and_set(2, Row { a: 2, b: 3 });

        let mut wrong_size = plan(super::super::UploadStrategy::SparseScatter);
        wrong_size.element_size = 4;
        assert_eq!(
            v.write_buffer_with_plan(&device, &queue, &wrong_size),
            Err(SparseBufferPlanError::ElementSize {
                expected: 8,
                actual: 4,
            })
        );

        let mut out_of_bounds = plan(super::super::UploadStrategy::SparseScatter);
        out_of_bounds.indices.push(8);
        assert_eq!(
            v.write_buffer_with_plan(&device, &queue, &out_of_bounds),
            Err(SparseBufferPlanError::IndexOutOfBounds {
                index: 8,
                capacity: 4,
            })
        );

        let mut invalid_range = plan(super::super::UploadStrategy::ContiguousRanges);
        invalid_range.ranges.push(3..5);
        assert_eq!(
            v.write_buffer_with_plan(&device, &queue, &invalid_range),
            Err(SparseBufferPlanError::InvalidRange {
                start: 3,
                end: 5,
                capacity: 4,
            })
        );
        assert!(queue.writes().is_empty());
    }

    /// Whether a missing adapter must fail instead of skipping.
    fn require_gpu() -> bool {
        std::env::var_os("PRISM_REQUIRE_GPU").is_some()
    }

    #[test]
    fn gpu_upload_round_trips_the_sparse_image() {
        use prism_render_driver_wgpu::WgpuInstance;

        let Some((device, queue)) = WgpuInstance::new().request_default_device().ok() else {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU is set but no adapter was found"
            );
            return;
        };

        let mut v = vec();
        v.grow_and_set(
            3,
            Row {
                a: 0x1122_3344,
                b: 0x5566_7788,
            },
        );
        v.write_buffer(&device, &queue);
        assert!(device.poll_wait(), "the device stays healthy");

        let capacity = v.capacity();
        assert_eq!(capacity, 4, "capacity doubles to fit index 3");
        let bytes = queue
            .read_buffer(v.buffer().expect("uploaded"), capacity as u64 * 8)
            .expect("uploaded buffer readback");

        // The gap at row 0 is zero-filled.
        assert_eq!(&bytes[0..8], &[0u8; 8], "an absent row uploads as zeros");
        // Row 3 carries its little-endian words verbatim.
        assert_eq!(
            &bytes[24..32],
            &[0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55],
            "the present row round-trips byte-for-byte"
        );
    }
}
