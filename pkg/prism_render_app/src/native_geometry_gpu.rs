//! GPU residency for the render-side geometry registry.
//!
//! SceneRegistry owns geometry records and their stable generational handles.
//! This module is the device-facing projection: headers are addressed by
//! geometry index and every index owns a fixed 16-row LOD range. Deleted
//! records become zero tombstones, so a stale draw cannot observe the previous
//! geometry after a slot is retired.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use prism_ecs::prelude::{Res, ResMut, Resource};
use prism_render_architecture::geometry::{
    encode_geometry_record, geometry_lod_capacity, GeometryGpuEncodingError, GeometryGpuUploadPlan,
    GeometryUploadPlanner, GpuGeometryHeader, GpuGeometryLod, MAX_GEOMETRY_LODS,
};
use prism_render_architecture::gpu_scene::{
    SparseBufferPlanError, SparseBufferUploadReport, SparseBufferVec, UploadBudget,
};
use prism_render_driver::{BufferId, BufferUsages, FrameSync, Instance, RenderDevice};
use prism_render_runtime::RenderRuntime;

use crate::runtime_resource::RenderRuntimeResource;
use crate::scene::SceneRegistry;

const LOD_COUNT: usize = MAX_GEOMETRY_LODS as usize;

/// One stable geometry slot and its fixed-stride LOD rows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NativeGeometryGpuRow {
    /// Header addressed by the geometry index.
    pub header: GpuGeometryHeader,
    /// Zero-filled rows beyond the live LOD count are deliberate tombstones.
    pub lods: [GpuGeometryLod; LOD_COUNT],
}

/// Device-independent geometry projection produced before GPU preparation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtractedNativeGeometry {
    /// Stable geometry header high-water mark.
    pub capacity: u32,
    /// Fixed-stride LOD table high-water mark.
    pub lod_capacity: u32,
    /// Geometry registry epoch represented by this projection.
    pub geometry_epoch: u64,
    /// Header and LOD upload decisions.
    pub plan: GeometryGpuUploadPlan,
    /// Rows selected by the plan, including zero tombstones.
    pub rows: Vec<(u32, NativeGeometryGpuRow)>,
    /// Whether rows contains the complete slot image.
    pub full_snapshot: bool,
}

impl Resource for ExtractedNativeGeometry {}

/// Why a geometry projection could not be encoded into the fixed ABI.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeGeometryExtractionError {
    /// The LOD table cannot be addressed with the fixed stride.
    LodCapacityOverflow { capacity: u32 },
    /// A live record violates the native geometry ABI.
    Encoding {
        index: u32,
        source: GeometryGpuEncodingError,
    },
}

impl fmt::Display for NativeGeometryExtractionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LodCapacityOverflow { capacity } => write!(
                formatter,
                "native geometry LOD capacity overflows for {capacity} geometry slots"
            ),
            Self::Encoding { index, source } => {
                write!(formatter, "native geometry slot {index}: {source}")
            }
        }
    }
}

impl std::error::Error for NativeGeometryExtractionError {}

/// Result of uploading both native geometry tables for one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeGeometryGpuUploadReport {
    /// Registry epoch prepared for the GPU.
    pub geometry_epoch: u64,
    /// Header table capacity.
    pub capacity: u32,
    /// Fixed-stride LOD table capacity.
    pub lod_capacity: u32,
    /// Runtime device generation owning the buffers.
    pub device_generation: u64,
    /// Header-table upload report.
    pub headers: SparseBufferUploadReport,
    /// LOD-table upload report.
    pub lods: SparseBufferUploadReport,
}

/// Why a geometry table upload could not be applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeGeometryGpuUploadError {
    /// A replacement device requires a complete CPU projection.
    DeviceGenerationRequiresFullSnapshot { device_generation: u64 },
    /// The header table rejected its plan.
    Headers(SparseBufferPlanError),
    /// The LOD table rejected its plan.
    Lods(SparseBufferPlanError),
}

impl fmt::Display for NativeGeometryGpuUploadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceGenerationRequiresFullSnapshot { device_generation } => write!(
                formatter,
                "native geometry device generation {device_generation} requires a full CPU snapshot"
            ),
            Self::Headers(error) => write!(formatter, "native geometry headers: {error}"),
            Self::Lods(error) => write!(formatter, "native geometry LODs: {error}"),
        }
    }
}

impl std::error::Error for NativeGeometryGpuUploadError {}

/// Render-world owner of the native geometry header and LOD buffers.
pub struct NativeGeometryGpuState {
    headers: SparseBufferVec<GpuGeometryHeader>,
    lods: SparseBufferVec<GpuGeometryLod>,
    device_generation: Option<u64>,
    initialized: bool,
    last_report: NativeGeometryGpuUploadReport,
}

impl Resource for NativeGeometryGpuState {}

impl Default for NativeGeometryGpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeGeometryGpuState {
    /// Creates an empty geometry GPU owner; buffers are allocated lazily.
    #[must_use]
    pub fn new() -> Self {
        Self {
            headers: SparseBufferVec::new(
                BufferUsages::STORAGE,
                Arc::from("prism.native_geometry.headers"),
            ),
            lods: SparseBufferVec::new(
                BufferUsages::STORAGE,
                Arc::from("prism.native_geometry.lods"),
            ),
            device_generation: None,
            initialized: false,
            last_report: NativeGeometryGpuUploadReport::default(),
        }
    }

    /// Returns whether the next projection must contain every slot.
    #[must_use]
    pub fn needs_full_snapshot(&self, device_generation: u64) -> bool {
        !self.initialized || self.device_generation != Some(device_generation)
    }

    /// Last successful upload report.
    #[must_use]
    pub fn last_report(&self) -> NativeGeometryGpuUploadReport {
        self.last_report
    }

    /// Header storage buffer, if allocated.
    #[must_use]
    pub fn header_buffer(&self) -> Option<BufferId> {
        self.headers.buffer()
    }

    /// Fixed-stride LOD storage buffer, if allocated.
    #[must_use]
    pub fn lod_buffer(&self) -> Option<BufferId> {
        self.lods.buffer()
    }

    /// Applies one extracted projection to the current device.
    pub fn prepare<I>(
        &mut self,
        runtime: &RenderRuntime<I>,
        extracted: &ExtractedNativeGeometry,
    ) -> Result<NativeGeometryGpuUploadReport, NativeGeometryGpuUploadError>
    where
        I: Instance + 'static,
    {
        let device_generation = runtime.device_generation();
        if self.device_generation != Some(device_generation) {
            if !extracted.full_snapshot {
                return Err(
                    NativeGeometryGpuUploadError::DeviceGenerationRequiresFullSnapshot {
                        device_generation,
                    },
                );
            }
            self.reset_for_device(device_generation);
        }

        self.headers.ensure_capacity(extracted.capacity);
        self.lods.ensure_capacity(extracted.lod_capacity);
        for (index, row) in &extracted.rows {
            self.headers.grow_and_set(*index, row.header);
            let lod_base = index
                .checked_mul(MAX_GEOMETRY_LODS)
                .expect("validated native geometry LOD base");
            for (level, lod) in row.lods.iter().copied().enumerate() {
                self.lods.grow_and_set(lod_base + level as u32, lod);
            }
        }

        let headers = self
            .headers
            .write_buffer_with_plan(runtime.device(), runtime.queue(), &extracted.plan.headers)
            .map_err(NativeGeometryGpuUploadError::Headers)?;
        let lods = self
            .lods
            .write_buffer_with_plan(runtime.device(), runtime.queue(), &extracted.plan.lods)
            .map_err(NativeGeometryGpuUploadError::Lods)?;
        self.initialized = true;
        let report = NativeGeometryGpuUploadReport {
            geometry_epoch: extracted.geometry_epoch,
            capacity: extracted.capacity,
            lod_capacity: extracted.lod_capacity,
            device_generation,
            headers,
            lods,
        };
        self.last_report = report;
        Ok(report)
    }

    /// Destroys both buffers while the owning device is idle.
    pub fn destroy<D: RenderDevice>(&mut self, device: &D) {
        for buffer in [self.headers.buffer(), self.lods.buffer()]
            .into_iter()
            .flatten()
        {
            device.destroy_buffer(buffer);
        }
        *self = Self::new();
    }

    fn reset_for_device(&mut self, device_generation: u64) {
        *self = Self::new();
        self.device_generation = Some(device_generation);
    }
}

/// Builds a device-independent projection from the authoritative registry.
pub fn extract_geometry_projection(
    registry: &SceneRegistry,
    full_snapshot: bool,
) -> Result<ExtractedNativeGeometry, NativeGeometryExtractionError> {
    let capacity = registry.geometry_capacity();
    let lod_capacity = geometry_lod_capacity(capacity)
        .ok_or(NativeGeometryExtractionError::LodCapacityOverflow { capacity })?;
    let mut indices = BTreeSet::new();
    if full_snapshot {
        indices.extend(0..capacity);
    } else {
        indices.extend(registry.geometry_dirty_indices().iter().copied());
    }

    let mut lod_indices = BTreeSet::new();
    let mut rows = Vec::with_capacity(indices.len());
    for index in indices.iter().copied() {
        let mut row = NativeGeometryGpuRow::default();
        if let Some(record) = registry.geometry_at_index(index) {
            let encoded = encode_geometry_record(record)
                .map_err(|source| NativeGeometryExtractionError::Encoding { index, source })?;
            row.header = encoded.header;
            for (level, lod) in encoded.lods.into_iter().enumerate() {
                row.lods[level] = lod;
            }
        }
        let lod_base = index
            .checked_mul(MAX_GEOMETRY_LODS)
            .expect("validated native geometry LOD base");
        lod_indices.extend(lod_base..lod_base + MAX_GEOMETRY_LODS);
        rows.push((index, row));
    }
    let plan =
        GeometryUploadPlanner::new(UploadBudget::default()).plan(capacity, &indices, &lod_indices);
    Ok(ExtractedNativeGeometry {
        capacity,
        lod_capacity,
        geometry_epoch: registry.geometry_epoch(),
        plan,
        rows,
        full_snapshot,
    })
}

/// Render-schedule extraction from the render-side authoritative registry.
pub fn extract_native_geometry<I>(
    registry: ResMut<SceneRegistry>,
    state: Res<NativeGeometryGpuState>,
    runtime: Res<RenderRuntimeResource<I>>,
    mut extracted: ResMut<ExtractedNativeGeometry>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let full_snapshot = state.needs_full_snapshot(runtime.runtime().device_generation());
    let projection = extract_geometry_projection(&registry, full_snapshot)
        .unwrap_or_else(|error| panic!("native geometry extraction failed: {error}"));
    *extracted = projection;
}

/// Render-schedule preparation for the native geometry buffers.
pub fn prepare_native_geometry_gpu<I>(
    mut state: ResMut<NativeGeometryGpuState>,
    mut registry: ResMut<SceneRegistry>,
    runtime: Res<RenderRuntimeResource<I>>,
    extracted: Res<ExtractedNativeGeometry>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let report = state
        .prepare(runtime.runtime(), &extracted)
        .unwrap_or_else(|error| panic!("native geometry GPU preparation failed: {error}"));
    registry.clear_geometry_dirty_if_epoch(report.geometry_epoch);
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::geometry::{
        GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
    };
    use prism_render_architecture::gpu_scene::GeometryHandle;
    use prism_render_driver::Extent3d;
    use prism_render_driver_null::NullInstance;
    use prism_render_runtime::RenderRuntime;

    fn runtime() -> RenderRuntime<NullInstance> {
        RenderRuntime::headless(NullInstance::new(), Extent3d::new_2d(1, 1)).expect("null runtime")
    }

    fn record(index: u32, generation: u32) -> GeometryRecord {
        GeometryRecord {
            handle: GeometryHandle::new(index, generation),
            revision: generation,
            vertex_buffer_class: 4,
            index_buffer_class: 5,
            primitive_start: 6,
            primitive_count: 7,
            lods: vec![GeometryLodRecord {
                level: 0,
                primitive_kind: GeometryPrimitiveKind::Indexed,
                element_count: 12,
                first_element: 8,
                base_vertex: -2,
                vertex_count: 9,
                screen_error: 0.25,
                resident: true,
                fallback: true,
            }],
        }
    }

    #[test]
    fn first_upload_builds_headers_and_fixed_stride_lods() {
        let mut registry = SceneRegistry::new();
        registry.insert_geometry(record(2, 7));
        let projection = extract_geometry_projection(&registry, true).unwrap();
        assert_eq!(projection.capacity, 3);
        assert_eq!(projection.lod_capacity, 3 * MAX_GEOMETRY_LODS);
        assert_eq!(projection.rows.len(), 3);
        let mut state = NativeGeometryGpuState::new();
        let report = state.prepare(&runtime(), &projection).unwrap();
        assert!(report.headers.recreated);
        assert!(report.lods.recreated);
        assert_eq!(
            report.headers.strategy,
            prism_render_architecture::gpu_scene::UploadStrategy::FullRewrite
        );
        assert_eq!(projection.rows[2].1.header.generation, 7);
        assert_eq!(projection.rows[2].1.lods[0].flags, 3);
    }

    #[test]
    fn incremental_replace_and_remove_write_tombstones() {
        let mut registry = SceneRegistry::new();
        registry.insert_geometry(record(2, 1));
        let runtime = runtime();
        let mut state = NativeGeometryGpuState::new();
        let first = extract_geometry_projection(&registry, true).unwrap();
        state.prepare(&runtime, &first).unwrap();
        assert!(registry.clear_geometry_dirty_if_epoch(first.geometry_epoch));

        registry.insert_geometry(record(2, 2));
        let replacement = extract_geometry_projection(&registry, false).unwrap();
        assert_eq!(replacement.rows.len(), 1);
        state.prepare(&runtime, &replacement).unwrap();
        assert!(registry.clear_geometry_dirty_if_epoch(replacement.geometry_epoch));

        let removed = registry.remove_geometry(GeometryHandle::new(2, 2));
        assert!(removed.is_some());
        let tombstone = extract_geometry_projection(&registry, false).unwrap();
        assert_eq!(tombstone.rows[0].1, NativeGeometryGpuRow::default());
        let report = state.prepare(&runtime, &tombstone).unwrap();
        assert!(!report.headers.recreated);
        assert!(!report.lods.recreated);
    }

    #[test]
    fn growth_recreates_and_device_recovery_requires_full_snapshot() {
        let mut registry = SceneRegistry::new();
        registry.insert_geometry(record(1, 1));
        let mut runtime = runtime();
        let mut state = NativeGeometryGpuState::new();
        let first = extract_geometry_projection(&registry, true).unwrap();
        state.prepare(&runtime, &first).unwrap();
        assert!(registry.clear_geometry_dirty_if_epoch(first.geometry_epoch));

        registry.insert_geometry(record(100, 1));
        let growth = extract_geometry_projection(&registry, false).unwrap();
        let growth_report = state.prepare(&runtime, &growth).unwrap();
        assert!(growth_report.headers.recreated);
        assert!(growth_report.lods.recreated);

        let recovery = runtime.recover_device().expect("null recovery");
        assert_eq!(recovery.generation, 1);
        let delta = extract_geometry_projection(&registry, false).unwrap();
        assert!(matches!(
            state.prepare(&runtime, &delta),
            Err(NativeGeometryGpuUploadError::DeviceGenerationRequiresFullSnapshot { .. })
        ));
        assert_eq!(registry.geometry_dirty_indices(), &BTreeSet::from([100]));
        let full = extract_geometry_projection(&registry, true).unwrap();
        let rebuilt = state.prepare(&runtime, &full).unwrap();
        assert_eq!(rebuilt.device_generation, 1);
        assert!(registry.clear_geometry_dirty_if_epoch(full.geometry_epoch));
        assert!(registry.geometry_dirty_indices().is_empty());
    }

    #[test]
    fn newer_geometry_epoch_is_not_cleared_by_an_older_prepare() {
        let mut registry = SceneRegistry::new();
        registry.insert_geometry(record(1, 1));
        let first_epoch = registry.geometry_epoch();
        registry.clear_geometry_dirty_if_epoch(first_epoch);

        registry.insert_geometry(record(2, 1));
        let second_epoch = registry.geometry_epoch();
        assert!(!registry.clear_geometry_dirty_if_epoch(first_epoch));
        assert_eq!(registry.geometry_dirty_indices(), &BTreeSet::from([2]));
        assert!(registry.clear_geometry_dirty_if_epoch(second_epoch));
        assert!(registry.geometry_dirty_indices().is_empty());
    }

    #[test]
    fn abi_errors_are_returned_without_a_fallback_row() {
        let mut invalid = record(1, 1);
        invalid.lods[0].screen_error = f32::NAN;
        let mut registry = SceneRegistry::new();
        registry.insert_geometry(invalid);
        assert!(matches!(
            extract_geometry_projection(&registry, true),
            Err(NativeGeometryExtractionError::Encoding {
                index: 1,
                source: GeometryGpuEncodingError::NonFiniteScreenError { level: 0 }
            })
        ));
    }
}
