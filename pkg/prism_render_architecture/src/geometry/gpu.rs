//! Native GPU ABI rows and bounded upload planning for geometry metadata.
//!
//! Rows are independent of an ECS or graphics API. A backend can place them
//! in storage buffers keyed by stable geometry handle indices while the CPU
//! registry remains the authority for lifetime and LOD policy.

use alloc::{collections::BTreeSet, vec::Vec};
use core::{fmt, ops::Range};

use crate::{
    geometry::{GeometryPrimitiveKind, GeometryRecord, MAX_GEOMETRY_LODS},
    gpu_scene::{TableUploadPlan, UploadBudget, UploadStrategy},
};

/// GPU row for one stable geometry slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGeometryHeader {
    /// Generation checked by consumers before dereferencing the slot.
    pub generation: u32,
    /// Content revision supplied by the geometry owner.
    pub revision: u32,
    /// Vertex buffer class used by the draw pipeline.
    pub vertex_buffer_class: u32,
    /// Index buffer class used by the draw pipeline.
    pub index_buffer_class: u32,
    /// First primitive in the geometry's packed primitive range.
    pub primitive_start: u32,
    /// Number of primitives in the packed primitive range.
    pub primitive_count: u32,
    /// Fixed-stride base of this geometry's LOD rows.
    pub lod_base: u32,
    /// Number of valid LOD rows at lod_base.
    pub lod_count: u32,
    /// One when at least one LOD is resident and drawable.
    pub active: u32,
    /// Reserved ABI words; kept zero for deterministic captures.
    pub _reserved: [u32; 3],
}

crate::impl_atomic_pod!(GpuGeometryHeader, GpuGeometryHeaderBlob);

/// GPU row for one geometry LOD.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGeometryLod {
    /// LOD level, where larger values are coarser.
    pub level: u32,
    /// Primitive kind encoded as zero indexed, one non-indexed.
    pub primitive_kind: u32,
    /// Number of elements issued by the draw.
    pub element_count: u32,
    /// First element in the source index or vertex stream.
    pub first_element: u32,
    /// Base vertex for indexed draws.
    pub base_vertex: i32,
    /// Number of vertices referenced by this LOD.
    pub vertex_count: u32,
    /// Screen-space error used by LOD selection.
    pub screen_error: f32,
    /// Bit 0 resident, bit 1 explicit fallback.
    pub flags: u32,
}

crate::impl_atomic_pod!(GpuGeometryLod, GpuGeometryLodBlob);

/// Encoded geometry rows ready for a backend upload.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedGeometryRecord {
    /// Header row addressed by the geometry slot index.
    pub header: GpuGeometryHeader,
    /// Valid LOD rows in ascending source order.
    pub lods: Vec<GpuGeometryLod>,
}

/// Why a geometry record cannot be represented by the native ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeometryGpuEncodingError {
    /// The record uses the invalid zero handle.
    InvalidHandle,
    /// The fixed-stride LOD row budget was exceeded.
    TooManyLods { count: u32, maximum: u32 },
    /// A screen error is not finite and cannot be used by the shader.
    NonFiniteScreenError { level: u32 },
    /// The stable handle index cannot be multiplied by the fixed LOD stride.
    LodBaseOverflow { index: u32 },
}

impl fmt::Display for GeometryGpuEncodingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => formatter.write_str("geometry record has an invalid handle"),
            Self::TooManyLods { count, maximum } => {
                write!(formatter, "geometry has {count} LODs, maximum is {maximum}")
            }
            Self::NonFiniteScreenError { level } => {
                write!(
                    formatter,
                    "geometry LOD {level} has a non-finite screen error"
                )
            }
            Self::LodBaseOverflow { index } => {
                write!(
                    formatter,
                    "geometry index {index} overflows its LOD row base"
                )
            }
        }
    }
}

impl std::error::Error for GeometryGpuEncodingError {}

/// Converts one architecture record to the fixed-stride native GPU ABI.
pub fn encode_geometry_record(
    record: &GeometryRecord,
) -> Result<EncodedGeometryRecord, GeometryGpuEncodingError> {
    if !record.handle.is_valid() {
        return Err(GeometryGpuEncodingError::InvalidHandle);
    }
    let lod_count = u32::try_from(record.lods.len()).unwrap_or(u32::MAX);
    if lod_count > MAX_GEOMETRY_LODS {
        return Err(GeometryGpuEncodingError::TooManyLods {
            count: lod_count,
            maximum: MAX_GEOMETRY_LODS,
        });
    }
    let lod_base = record.handle.index.checked_mul(MAX_GEOMETRY_LODS).ok_or(
        GeometryGpuEncodingError::LodBaseOverflow {
            index: record.handle.index,
        },
    )?;
    let mut active = 0;
    let mut lods = Vec::with_capacity(record.lods.len());
    for lod in &record.lods {
        if !lod.screen_error.is_finite() {
            return Err(GeometryGpuEncodingError::NonFiniteScreenError { level: lod.level });
        }
        active |= u32::from(lod.resident);
        lods.push(GpuGeometryLod {
            level: lod.level,
            primitive_kind: match lod.primitive_kind {
                GeometryPrimitiveKind::Indexed => 0,
                GeometryPrimitiveKind::NonIndexed => 1,
            },
            element_count: lod.element_count,
            first_element: lod.first_element,
            base_vertex: lod.base_vertex,
            vertex_count: lod.vertex_count,
            screen_error: lod.screen_error,
            flags: u32::from(lod.resident) | (u32::from(lod.fallback) << 1),
        });
    }
    Ok(EncodedGeometryRecord {
        header: GpuGeometryHeader {
            generation: record.handle.generation,
            revision: record.revision,
            vertex_buffer_class: record.vertex_buffer_class,
            index_buffer_class: record.index_buffer_class,
            primitive_start: record.primitive_start,
            primitive_count: record.primitive_count,
            lod_base,
            lod_count,
            active,
            _reserved: [0; 3],
        },
        lods,
    })
}

/// Stable row capacity for a geometry table with fixed-stride LODs.
#[must_use]
pub fn geometry_lod_capacity(geometry_capacity: u32) -> Option<u32> {
    geometry_capacity.checked_mul(MAX_GEOMETRY_LODS)
}

/// Upload plan for the geometry-header and geometry-LOD tables.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GeometryGpuUploadPlan {
    /// Header-table plan.
    pub headers: TableUploadPlan,
    /// Fixed-stride LOD-table plan.
    pub lods: TableUploadPlan,
    /// Estimated bytes written by both tables.
    pub estimated_bytes: u64,
    /// Whether the configured per-frame byte budget is exceeded.
    pub budget_exceeded: bool,
}

/// Deterministically chooses sparse, ranged, or full geometry uploads.
pub struct GeometryUploadPlanner {
    budget: UploadBudget,
}

impl GeometryUploadPlanner {
    /// Creates a planner with the supplied upload budget.
    #[must_use]
    pub fn new(budget: UploadBudget) -> Self {
        assert!((0.0..=1.0).contains(&budget.sparse_fraction_threshold));
        Self { budget }
    }

    /// Plans changed header and LOD row indices.
    #[must_use]
    pub fn plan(
        &self,
        geometry_capacity: u32,
        header_indices: &BTreeSet<u32>,
        lod_indices: &BTreeSet<u32>,
    ) -> GeometryGpuUploadPlan {
        let headers = plan_table(
            geometry_capacity,
            header_indices,
            size_of::<GpuGeometryHeader>() as u32,
            self.budget,
        );
        let lod_capacity = geometry_lod_capacity(geometry_capacity).unwrap_or(u32::MAX);
        let lods = plan_table(
            lod_capacity,
            lod_indices,
            size_of::<GpuGeometryLod>() as u32,
            self.budget,
        );
        let estimated_bytes = headers.estimated_bytes.saturating_add(lods.estimated_bytes);
        GeometryGpuUploadPlan {
            headers,
            lods,
            estimated_bytes,
            budget_exceeded: estimated_bytes > self.budget.max_bytes_per_frame,
        }
    }
}

fn plan_table(
    capacity: u32,
    dirty: &BTreeSet<u32>,
    element_size: u32,
    budget: UploadBudget,
) -> TableUploadPlan {
    if capacity == 0 || dirty.is_empty() {
        return TableUploadPlan {
            element_size,
            ..TableUploadPlan::default()
        };
    }
    let indices: Vec<u32> = dirty.iter().copied().collect();
    let ranges = contiguous_ranges(&indices);
    let fraction = indices.len() as f32 / capacity as f32;
    let (strategy, estimated_bytes) = if fraction > budget.sparse_fraction_threshold {
        (
            UploadStrategy::FullRewrite,
            capacity as u64 * element_size as u64,
        )
    } else if ranges.len() as u32 <= budget.max_copy_regions && ranges.len() * 2 < indices.len() {
        (
            UploadStrategy::ContiguousRanges,
            indices.len() as u64 * element_size as u64,
        )
    } else if indices.len() as u32 <= budget.max_sparse_elements {
        (
            UploadStrategy::SparseScatter,
            indices.len() as u64 * (element_size as u64 + 4),
        )
    } else {
        (
            UploadStrategy::FullRewrite,
            capacity as u64 * element_size as u64,
        )
    };
    TableUploadPlan {
        strategy,
        element_size,
        indices,
        ranges,
        estimated_bytes,
    }
}

fn contiguous_ranges(indices: &[u32]) -> Vec<Range<u32>> {
    let Some(&first) = indices.first() else {
        return Vec::new();
    };
    let mut ranges = Vec::new();
    let mut start = first;
    let mut previous = first;
    for &index in &indices[1..] {
        if index != previous.saturating_add(1) {
            ranges.push(start..previous.saturating_add(1));
            start = index;
        }
        previous = index;
    }
    ranges.push(start..previous.saturating_add(1));
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{GeometryLodRecord, GeometryPrimitiveKind};
    use crate::gpu_scene::GeometryHandle;

    fn record() -> GeometryRecord {
        GeometryRecord {
            handle: GeometryHandle::new(2, 7),
            revision: 3,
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
    fn encoding_preserves_generation_and_fixed_lod_base() {
        let encoded = encode_geometry_record(&record()).unwrap();
        assert_eq!(encoded.header.generation, 7);
        assert_eq!(encoded.header.lod_base, 2 * MAX_GEOMETRY_LODS);
        assert_eq!(encoded.header.active, 1);
        assert_eq!(encoded.lods[0].flags, 3);
    }

    #[test]
    fn encoding_rejects_non_finite_quality_and_oversized_lod_chains() {
        let mut invalid = record();
        invalid.lods[0].screen_error = f32::NAN;
        assert!(matches!(
            encode_geometry_record(&invalid),
            Err(GeometryGpuEncodingError::NonFiniteScreenError { level: 0 })
        ));
        invalid = record();
        invalid.lods = (0..=MAX_GEOMETRY_LODS)
            .map(|level| GeometryLodRecord {
                level,
                screen_error: 1.0,
                ..Default::default()
            })
            .collect();
        assert!(matches!(
            encode_geometry_record(&invalid),
            Err(GeometryGpuEncodingError::TooManyLods { .. })
        ));
    }

    #[test]
    fn planner_coalesces_contiguous_lod_rows() {
        let mut headers = BTreeSet::new();
        headers.insert(2);
        let mut lods = BTreeSet::new();
        lods.extend([32, 33, 34]);
        let plan = GeometryUploadPlanner::new(UploadBudget::default()).plan(16, &headers, &lods);
        assert_eq!(plan.headers.strategy, UploadStrategy::SparseScatter);
        assert_eq!(plan.lods.strategy, UploadStrategy::ContiguousRanges);
        assert_eq!(plan.lods.ranges, vec![32..35]);
    }
}
