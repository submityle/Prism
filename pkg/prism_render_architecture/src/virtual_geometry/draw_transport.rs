//! Versioned, device-independent CLST draw transport shared by geometry
//! planning and render backends.
//!
//! The transport contains logical identities and descriptor ranges only. It
//! deliberately has no ECS or device-resource concepts, so batches can cross
//! world/backend boundaries without leaking entities, buffers, pipelines, or
//! bind groups. Construction canonicalizes record order and rejects ambiguous
//! or stale identities before a batch can be published.

use alloc::vec::Vec;
use core::fmt;

use crate::{abi::GenerationalHandle, virtual_geometry::GeometryPageKey};

/// Current wire-contract version for [`GeometryDrawBatch`].
pub const GEOMETRY_DRAW_TRANSPORT_VERSION: u32 = 1;

/// Current schema version for frame-qualified virtual-geometry messages.
pub const VIRTUAL_GEOMETRY_FRAME_TRANSPORT_VERSION: u32 = 1;

/// Maximum number of input page entries accepted by either frame transport
/// batch, before duplicate coalescing. This bounds sorting, validation, and
/// downstream mailbox work.
pub const MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES: usize = 65_536;

/// Stable CLST asset identity and the generations that qualify its content and
/// current runtime publication.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ClstAssetIdentity {
    /// Stable asset registry index; `u32::MAX` is reserved.
    pub asset_id: u32,
    /// Digest supplied by the content publisher.
    pub content_revision: [u8; 32],
    /// Runtime publication generation containing resident pages. This is the
    /// generation allocated by `VirtualGeometryRuntimeRegistry`.
    pub publication_generation: u64,
}

/// Logical cluster descriptor carried between planning and rendering.
///
/// `payload_offset` and `payload_size` address bytes in the page named by the
/// enclosing record. The indices are asset-local, not GPU addresses.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ClstClusterDescriptor {
    /// Stable CLST descriptor-table index.
    pub cluster_index: u32,
    /// Hierarchy node represented by this descriptor.
    pub node_index: u32,
    /// Byte offset within the logical page payload.
    pub payload_offset: u32,
    /// Byte length of the cluster payload.
    pub payload_size: u32,
    /// Number of vertices decoded from this cluster.
    pub vertex_count: u32,
    /// Number of triangles decoded from this cluster.
    pub triangle_count: u32,
}

/// Common revisions identifying one immutable planning snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GeometryDrawBatchHeader {
    /// Transport schema version. Unsupported versions are rejected.
    pub version: u32,
    /// Monotonic frame revision.
    pub frame_revision: u64,
    /// Monotonic source snapshot revision used to plan this frame.
    pub snapshot_revision: u64,
}

/// Shared frame and device identity for page-demand and residency messages.
///
/// `device_epoch` changes whenever the rendering device is recreated. Frame
/// and snapshot revisions are non-zero monotonic revisions supplied by the
/// producer; consumers must compare them to their current synchronization
/// point before applying a batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VirtualGeometryFrameHeader {
    /// Transport schema version. Unsupported versions are rejected.
    pub schema_version: u32,
    /// Monotonic device incarnation; stale messages from an earlier device
    /// are rejected by [`validate_frame_context`].
    pub device_epoch: u64,
    /// Monotonic frame revision that produced this message.
    pub frame_revision: u64,
    /// Monotonic source snapshot revision used for this message.
    pub snapshot_revision: u64,
}

/// One page requested by a frame's virtual-geometry selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualGeometryPageDemand {
    /// Immutable content and runtime publication identity for this asset.
    pub asset: ClstAssetIdentity,
    /// Logical page addressed within `asset`.
    pub page: GeometryPageKey,
    /// Screen-importance priority. Must be finite and non-negative.
    pub priority: f32,
}

/// A bounded, deterministic set of page demands for one device/frame/snapshot.
///
/// Construction sorts by asset and page, coalesces duplicate requests for the
/// same immutable asset page using the highest priority, and rejects conflicting
/// content/publication identities for one asset ID.
#[derive(Clone, Debug, PartialEq)]
pub struct VirtualGeometryPageDemandBatch {
    header: VirtualGeometryFrameHeader,
    demands: Vec<VirtualGeometryPageDemand>,
}

/// One page's residency state after a render-side publication update.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VirtualGeometryResidencyDelta {
    /// Immutable content and runtime publication identity for this asset.
    pub asset: ClstAssetIdentity,
    /// Logical page addressed within `asset`.
    pub page: GeometryPageKey,
    /// `true` means available to the matching publication generation;
    /// `false` is a retirement/invalidation for that exact identity.
    pub resident: bool,
}

/// A bounded, deterministic set of page-residency changes for one frame.
///
/// Repeated identical states are normalized to one entry. Two different states
/// for the same asset page in one batch are rejected as an ambiguous update.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VirtualGeometryResidencyDeltaBatch {
    header: VirtualGeometryFrameHeader,
    deltas: Vec<VirtualGeometryResidencyDelta>,
}

impl VirtualGeometryPageDemandBatch {
    /// Validates, sorts, and coalesces a page-demand batch.
    pub fn new(
        header: VirtualGeometryFrameHeader,
        mut demands: Vec<VirtualGeometryPageDemand>,
    ) -> Result<Self, VirtualGeometryTransportError> {
        validate_frame_header(header)?;
        validate_transport_count(demands.len())?;
        for (index, demand) in demands.iter_mut().enumerate() {
            validate_transport_asset(demand.asset, index)?;
            validate_transport_page(demand.page, demand.asset, index)?;
            if !demand.priority.is_finite() || demand.priority < 0.0 {
                return Err(VirtualGeometryTransportError::InvalidPriority { index });
            }
            // Canonicalize negative zero so equivalent priorities have one
            // deterministic wire representation regardless of input order.
            if demand.priority == 0.0 {
                demand.priority = 0.0;
            }
        }
        validate_consistent_asset_identities(demands.iter().map(|demand| demand.asset))?;

        demands.sort_unstable_by_key(|demand| (demand.asset, demand.page));
        let mut canonical: Vec<VirtualGeometryPageDemand> = Vec::with_capacity(demands.len());
        for demand in demands {
            if let Some(previous) = canonical.last_mut() {
                if previous.asset == demand.asset && previous.page == demand.page {
                    if demand.priority > previous.priority {
                        previous.priority = demand.priority;
                    }
                    continue;
                }
            }
            canonical.push(demand);
        }

        Ok(Self {
            header,
            demands: canonical,
        })
    }

    /// Checks this batch against the consumer's current device/frame/snapshot.
    pub fn validate_for(
        &self,
        device_epoch: u64,
        frame_revision: u64,
        snapshot_revision: u64,
    ) -> Result<(), VirtualGeometryTransportError> {
        self.validate()?;
        validate_frame_context(self.header, device_epoch, frame_revision, snapshot_revision)
    }

    /// Checks that `expected` is the exact live content/publication identity
    /// carried by this batch for `asset_id`; absent or replaced identities fail.
    pub fn validate_asset_identity(
        &self,
        asset_id: u32,
        expected: ClstAssetIdentity,
    ) -> Result<(), VirtualGeometryTransportError> {
        validate_transport_asset(expected, 0)?;
        let actual = self
            .demands
            .iter()
            .find(|demand| demand.asset.asset_id == asset_id)
            .map(|demand| demand.asset);
        if actual == Some(expected) && expected.asset_id == asset_id {
            Ok(())
        } else {
            Err(VirtualGeometryTransportError::StaleAssetIdentity { asset_id })
        }
    }

    /// Revalidates schema, bounds, asset consistency, and canonical order.
    pub fn validate(&self) -> Result<(), VirtualGeometryTransportError> {
        let rebuilt = Self::new(self.header, self.demands.clone())?;
        if rebuilt.demands != self.demands {
            return Err(VirtualGeometryTransportError::NonCanonicalOrder);
        }
        Ok(())
    }

    /// Frame/device identity shared by all entries.
    #[must_use]
    pub const fn header(&self) -> VirtualGeometryFrameHeader {
        self.header
    }

    /// Entries sorted by immutable asset identity and logical page key.
    #[must_use]
    pub fn demands(&self) -> &[VirtualGeometryPageDemand] {
        &self.demands
    }

    /// Number of unique demanded pages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.demands.len()
    }

    /// Whether this batch contains no page demands.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.demands.is_empty()
    }
}

impl VirtualGeometryResidencyDeltaBatch {
    /// Validates and canonicalizes a residency-delta batch.
    pub fn new(
        header: VirtualGeometryFrameHeader,
        mut deltas: Vec<VirtualGeometryResidencyDelta>,
    ) -> Result<Self, VirtualGeometryTransportError> {
        validate_frame_header(header)?;
        validate_transport_count(deltas.len())?;
        for (index, delta) in deltas.iter().enumerate() {
            validate_transport_asset(delta.asset, index)?;
            validate_transport_page(delta.page, delta.asset, index)?;
        }
        validate_consistent_asset_identities(deltas.iter().map(|delta| delta.asset))?;

        deltas.sort_unstable_by_key(|delta| (delta.asset, delta.page));
        let mut canonical: Vec<VirtualGeometryResidencyDelta> = Vec::with_capacity(deltas.len());
        for delta in deltas {
            if let Some(previous) = canonical.last() {
                if previous.asset == delta.asset && previous.page == delta.page {
                    if previous.resident != delta.resident {
                        return Err(VirtualGeometryTransportError::ConflictingResidencyState {
                            asset_id: delta.asset.asset_id,
                            page: delta.page.page,
                        });
                    }
                    continue;
                }
            }
            canonical.push(delta);
        }

        Ok(Self {
            header,
            deltas: canonical,
        })
    }

    /// Checks this batch against the consumer's current device/frame/snapshot.
    pub fn validate_for(
        &self,
        device_epoch: u64,
        frame_revision: u64,
        snapshot_revision: u64,
    ) -> Result<(), VirtualGeometryTransportError> {
        self.validate()?;
        validate_frame_context(self.header, device_epoch, frame_revision, snapshot_revision)
    }

    /// Checks that `expected` is the exact live content/publication identity
    /// carried by this batch for `asset_id`; absent or replaced identities fail.
    pub fn validate_asset_identity(
        &self,
        asset_id: u32,
        expected: ClstAssetIdentity,
    ) -> Result<(), VirtualGeometryTransportError> {
        validate_transport_asset(expected, 0)?;
        let actual = self
            .deltas
            .iter()
            .find(|delta| delta.asset.asset_id == asset_id)
            .map(|delta| delta.asset);
        if actual == Some(expected) && expected.asset_id == asset_id {
            Ok(())
        } else {
            Err(VirtualGeometryTransportError::StaleAssetIdentity { asset_id })
        }
    }

    /// Revalidates schema, bounds, asset consistency, and canonical order.
    pub fn validate(&self) -> Result<(), VirtualGeometryTransportError> {
        let rebuilt = Self::new(self.header, self.deltas.clone())?;
        if rebuilt.deltas != self.deltas {
            return Err(VirtualGeometryTransportError::NonCanonicalOrder);
        }
        Ok(())
    }

    /// Frame/device identity shared by all entries.
    #[must_use]
    pub const fn header(&self) -> VirtualGeometryFrameHeader {
        self.header
    }

    /// Entries sorted by immutable asset identity and logical page key.
    #[must_use]
    pub fn deltas(&self) -> &[VirtualGeometryResidencyDelta] {
        &self.deltas
    }

    /// Number of unique page state changes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.deltas.len()
    }

    /// Whether this batch contains no residency changes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty()
    }
}

/// Why a frame-qualified virtual-geometry transport batch was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VirtualGeometryTransportError {
    /// The batch schema is unsupported.
    UnknownSchemaVersion(u32),
    /// Device epoch zero is reserved.
    InvalidDeviceEpoch,
    /// Frame revision zero is reserved.
    InvalidFrameRevision,
    /// Snapshot revision zero is reserved.
    InvalidSnapshotRevision,
    /// The raw entry count exceeds the bounded transport capacity.
    CapacityExceeded { count: usize, capacity: usize },
    /// The asset index is reserved or the publication generation is zero.
    InvalidAssetIdentity { index: usize },
    /// The page key names a different asset or a reserved asset index.
    PageAssetMismatch { index: usize },
    /// Priority is negative, NaN, or infinite.
    InvalidPriority { index: usize },
    /// One asset ID carries multiple content revisions or generations.
    ConflictingAssetIdentity { asset_id: u32 },
    /// A same-page residency update has conflicting states.
    ConflictingResidencyState { asset_id: u32, page: u32 },
    /// The message belongs to an earlier/later device incarnation.
    StaleDeviceEpoch { expected: u64, actual: u64 },
    /// The message belongs to a different frame revision.
    StaleFrameRevision { expected: u64, actual: u64 },
    /// The message belongs to a different source snapshot revision.
    StaleSnapshotRevision { expected: u64, actual: u64 },
    /// The asset is absent or its content/publication identity has changed.
    StaleAssetIdentity { asset_id: u32 },
    /// A decoded batch is not already in its canonical order/form.
    NonCanonicalOrder,
}

impl fmt::Display for VirtualGeometryTransportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid virtual-geometry transport batch: {self:?}"
        )
    }
}

fn validate_frame_header(
    header: VirtualGeometryFrameHeader,
) -> Result<(), VirtualGeometryTransportError> {
    if header.schema_version != VIRTUAL_GEOMETRY_FRAME_TRANSPORT_VERSION {
        return Err(VirtualGeometryTransportError::UnknownSchemaVersion(
            header.schema_version,
        ));
    }
    if header.device_epoch == 0 {
        return Err(VirtualGeometryTransportError::InvalidDeviceEpoch);
    }
    if header.frame_revision == 0 {
        return Err(VirtualGeometryTransportError::InvalidFrameRevision);
    }
    if header.snapshot_revision == 0 {
        return Err(VirtualGeometryTransportError::InvalidSnapshotRevision);
    }
    Ok(())
}

fn validate_frame_context(
    header: VirtualGeometryFrameHeader,
    device_epoch: u64,
    frame_revision: u64,
    snapshot_revision: u64,
) -> Result<(), VirtualGeometryTransportError> {
    if header.device_epoch != device_epoch {
        return Err(VirtualGeometryTransportError::StaleDeviceEpoch {
            expected: device_epoch,
            actual: header.device_epoch,
        });
    }
    if header.frame_revision != frame_revision {
        return Err(VirtualGeometryTransportError::StaleFrameRevision {
            expected: frame_revision,
            actual: header.frame_revision,
        });
    }
    if header.snapshot_revision != snapshot_revision {
        return Err(VirtualGeometryTransportError::StaleSnapshotRevision {
            expected: snapshot_revision,
            actual: header.snapshot_revision,
        });
    }
    Ok(())
}

fn validate_transport_count(count: usize) -> Result<(), VirtualGeometryTransportError> {
    if count > MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES {
        return Err(VirtualGeometryTransportError::CapacityExceeded {
            count,
            capacity: MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES,
        });
    }
    Ok(())
}

fn validate_transport_asset(
    asset: ClstAssetIdentity,
    index: usize,
) -> Result<(), VirtualGeometryTransportError> {
    if asset.asset_id == u32::MAX || asset.publication_generation == 0 {
        return Err(VirtualGeometryTransportError::InvalidAssetIdentity { index });
    }
    Ok(())
}

fn validate_transport_page(
    page: GeometryPageKey,
    asset: ClstAssetIdentity,
    index: usize,
) -> Result<(), VirtualGeometryTransportError> {
    if page.asset != asset.asset_id {
        return Err(VirtualGeometryTransportError::PageAssetMismatch { index });
    }
    Ok(())
}

fn validate_consistent_asset_identities(
    identities: impl Iterator<Item = ClstAssetIdentity>,
) -> Result<(), VirtualGeometryTransportError> {
    let mut ordered: Vec<ClstAssetIdentity> = identities.collect();
    ordered.sort_unstable_by_key(|asset| asset.asset_id);
    for pair in ordered.windows(2) {
        if pair[0].asset_id == pair[1].asset_id && pair[0] != pair[1] {
            return Err(VirtualGeometryTransportError::ConflictingAssetIdentity {
                asset_id: pair[0].asset_id,
            });
        }
    }
    Ok(())
}

/// One logical cluster selected for a view in a scene snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GeometryDrawRecord {
    /// Generational view identity.
    pub view: GenerationalHandle,
    /// Generational scene identity.
    pub scene: GenerationalHandle,
    /// Generational geometry identity.
    pub geometry: GenerationalHandle,
    /// Revision of the geometry content/configuration bound to the identity.
    pub geometry_revision: u64,
    /// Revision of the cut/selection that produced this draw.
    pub selection_revision: u64,
    /// CLST content/publication identity.
    pub asset: ClstAssetIdentity,
    /// Logical page containing the cluster payload.
    pub page: GeometryPageKey,
    /// Asset-local CLST cluster descriptor.
    pub cluster: ClstClusterDescriptor,
    /// Generational material identity used to shade the cluster.
    pub material: GenerationalHandle,
}

/// Canonically ordered, validated records for one planning snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeometryDrawBatch {
    header: GeometryDrawBatchHeader,
    records: Vec<GeometryDrawRecord>,
}

impl GeometryDrawBatch {
    /// Validates and constructs a batch, sorting records by their complete
    /// logical draw key for deterministic cross-backend processing.
    pub fn new(
        header: GeometryDrawBatchHeader,
        mut records: Vec<GeometryDrawRecord>,
    ) -> Result<Self, GeometryDrawBatchError> {
        if header.version != GEOMETRY_DRAW_TRANSPORT_VERSION {
            return Err(GeometryDrawBatchError::UnknownVersion(header.version));
        }
        if header.frame_revision == 0 {
            return Err(GeometryDrawBatchError::InvalidFrameRevision);
        }
        if header.snapshot_revision == 0 {
            return Err(GeometryDrawBatchError::InvalidSnapshotRevision);
        }
        u32::try_from(records.len()).map_err(|_| GeometryDrawBatchError::RecordCountOverflow)?;

        for (index, record) in records.iter().enumerate() {
            validate_handle(record.view)?;
            validate_handle(record.scene)?;
            validate_handle(record.geometry)?;
            validate_handle(record.material)?;
            validate_asset(record.asset)?;
            if record.geometry_revision == 0 {
                return Err(GeometryDrawBatchError::InvalidGeometryRevision { index });
            }
            if record.selection_revision == 0 {
                return Err(GeometryDrawBatchError::InvalidSelectionRevision { index });
            }
            if record.page.asset != record.asset.asset_id {
                return Err(GeometryDrawBatchError::PageAssetMismatch { index });
            }
            validate_cluster(record.cluster, index)?;
        }

        records.sort_unstable_by_key(|record| {
            (
                record.view,
                record.scene,
                record.geometry,
                record.geometry_revision,
                record.selection_revision,
                record.asset,
                record.page,
                record.cluster,
                record.material,
            )
        });
        for pair in records.windows(2) {
            if same_draw_key(pair[0], pair[1]) {
                return Err(GeometryDrawBatchError::DuplicateDraw {
                    view: pair[0].view,
                    scene: pair[0].scene,
                    geometry: pair[0].geometry,
                    page: pair[0].page,
                    cluster_index: pair[0].cluster.cluster_index,
                });
            }
        }

        Ok(Self { header, records })
    }

    /// Validates an already materialized batch, including its canonical order.
    /// This is useful at trust boundaries where the value came from decoding.
    pub fn validate(&self) -> Result<(), GeometryDrawBatchError> {
        let rebuilt = Self::new(self.header, self.records.clone())?;
        if rebuilt.records != self.records {
            return Err(GeometryDrawBatchError::NonCanonicalOrder);
        }
        Ok(())
    }

    /// Shared frame and source-snapshot revisions.
    #[must_use]
    pub const fn header(&self) -> GeometryDrawBatchHeader {
        self.header
    }

    /// Canonically sorted logical draw records.
    #[must_use]
    pub fn records(&self) -> &[GeometryDrawRecord] {
        &self.records
    }

    /// Number of records, representable in the transport's `u32` count field.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether this batch contains no cluster draws.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

fn validate_handle(handle: GenerationalHandle) -> Result<(), GeometryDrawBatchError> {
    if !handle.is_valid() {
        return Err(GeometryDrawBatchError::InvalidIdentity);
    }
    if handle.generation == 0 {
        return Err(GeometryDrawBatchError::InvalidGeneration);
    }
    Ok(())
}

fn validate_asset(asset: ClstAssetIdentity) -> Result<(), GeometryDrawBatchError> {
    if asset.asset_id == u32::MAX {
        return Err(GeometryDrawBatchError::InvalidIdentity);
    }
    if asset.publication_generation == 0 {
        return Err(GeometryDrawBatchError::InvalidGeneration);
    }
    Ok(())
}

fn validate_cluster(
    cluster: ClstClusterDescriptor,
    index: usize,
) -> Result<(), GeometryDrawBatchError> {
    if cluster.cluster_index == u32::MAX || cluster.node_index == u32::MAX {
        return Err(GeometryDrawBatchError::InvalidClusterIdentity { index });
    }
    if cluster.payload_size == 0 || cluster.vertex_count == 0 || cluster.triangle_count == 0 {
        return Err(GeometryDrawBatchError::EmptyClusterDescriptor { index });
    }
    cluster
        .payload_offset
        .checked_add(cluster.payload_size)
        .ok_or(GeometryDrawBatchError::ClusterRangeOverflow { index })?;
    cluster
        .triangle_count
        .checked_mul(3)
        .ok_or(GeometryDrawBatchError::ClusterIndexCountOverflow { index })?;
    Ok(())
}

fn same_draw_key(left: GeometryDrawRecord, right: GeometryDrawRecord) -> bool {
    left.view == right.view
        && left.scene == right.scene
        && left.geometry == right.geometry
        && left.geometry_revision == right.geometry_revision
        && left.selection_revision == right.selection_revision
        && left.asset == right.asset
        && left.page == right.page
        && left.cluster.cluster_index == right.cluster.cluster_index
}

/// Why a logical draw batch was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeometryDrawBatchError {
    /// The batch schema is not supported by this implementation.
    UnknownVersion(u32),
    /// Frame revision zero is reserved as invalid.
    InvalidFrameRevision,
    /// Snapshot revision zero is reserved as invalid.
    InvalidSnapshotRevision,
    /// Record count cannot be represented by the transport count field.
    RecordCountOverflow,
    /// An identity uses its reserved invalid index.
    InvalidIdentity,
    /// A generational identity or publication uses generation zero.
    InvalidGeneration,
    /// A geometry revision is zero.
    InvalidGeometryRevision { index: usize },
    /// A cut/selection revision is zero.
    InvalidSelectionRevision { index: usize },
    /// The logical page belongs to a different asset than the descriptor.
    PageAssetMismatch { index: usize },
    /// A cluster index or hierarchy node uses its reserved invalid value.
    InvalidClusterIdentity { index: usize },
    /// A required cluster range/count is empty.
    EmptyClusterDescriptor { index: usize },
    /// Payload offset plus length exceeds the descriptor address space.
    ClusterRangeOverflow { index: usize },
    /// Triangle-to-index expansion overflows `u32`.
    ClusterIndexCountOverflow { index: usize },
    /// Two records name the same logical draw in the same snapshot.
    DuplicateDraw {
        view: GenerationalHandle,
        scene: GenerationalHandle,
        geometry: GenerationalHandle,
        page: GeometryPageKey,
        cluster_index: u32,
    },
    /// Decoded records are valid but not in canonical order.
    NonCanonicalOrder,
}

impl fmt::Display for GeometryDrawBatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid geometry draw batch: {self:?}")
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn handle(index: u32) -> GenerationalHandle {
        GenerationalHandle::new(index, 1)
    }

    fn record(cluster_index: u32) -> GeometryDrawRecord {
        GeometryDrawRecord {
            view: handle(1),
            scene: handle(2),
            geometry: handle(3),
            geometry_revision: 4,
            selection_revision: 5,
            asset: ClstAssetIdentity {
                asset_id: 6,
                content_revision: [8; 32],
                publication_generation: 9,
            },
            page: GeometryPageKey::new(6, 10),
            cluster: ClstClusterDescriptor {
                cluster_index,
                node_index: cluster_index + 20,
                payload_offset: 0,
                payload_size: 64,
                vertex_count: 3,
                triangle_count: 1,
            },
            material: handle(11),
        }
    }

    fn header() -> GeometryDrawBatchHeader {
        GeometryDrawBatchHeader {
            version: GEOMETRY_DRAW_TRANSPORT_VERSION,
            frame_revision: 12,
            snapshot_revision: 13,
        }
    }

    #[test]
    fn sorts_records_deterministically_and_validates() {
        let batch = GeometryDrawBatch::new(header(), vec![record(3), record(1), record(2)])
            .expect("valid draw records");
        assert_eq!(
            batch
                .records()
                .iter()
                .map(|record| record.cluster.cluster_index)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(batch.header(), header());
        assert_eq!(batch.len(), 3);
        batch.validate().expect("canonical validated batch");
    }

    #[test]
    fn rejects_unknown_versions_and_zero_snapshot_revisions() {
        let mut unsupported = header();
        unsupported.version += 1;
        assert_eq!(
            GeometryDrawBatch::new(unsupported, vec![]),
            Err(GeometryDrawBatchError::UnknownVersion(unsupported.version))
        );
        let mut invalid = header();
        invalid.snapshot_revision = 0;
        assert_eq!(
            GeometryDrawBatch::new(invalid, vec![]),
            Err(GeometryDrawBatchError::InvalidSnapshotRevision)
        );
    }

    #[test]
    fn rejects_duplicate_cluster_draws_even_when_material_differs() {
        let mut second = record(4);
        second.material = handle(12);
        let duplicate = record(4);
        assert!(matches!(
            GeometryDrawBatch::new(header(), vec![duplicate, second]),
            Err(GeometryDrawBatchError::DuplicateDraw {
                cluster_index: 4,
                ..
            })
        ));
    }

    #[test]
    fn rejects_invalid_generations_and_reserved_identity_indices() {
        let mut invalid = record(1);
        invalid.geometry.generation = 0;
        assert_eq!(
            GeometryDrawBatch::new(header(), vec![invalid]),
            Err(GeometryDrawBatchError::InvalidGeneration)
        );
        let mut invalid = record(1);
        invalid.material.index = u32::MAX;
        assert_eq!(
            GeometryDrawBatch::new(header(), vec![invalid]),
            Err(GeometryDrawBatchError::InvalidIdentity)
        );
        let mut invalid = record(1);
        invalid.asset.publication_generation = 0;
        assert_eq!(
            GeometryDrawBatch::new(header(), vec![invalid]),
            Err(GeometryDrawBatchError::InvalidGeneration)
        );
    }

    #[test]
    fn rejects_mismatched_page_and_asset_and_overflowing_ranges() {
        let mut mismatch = record(1);
        mismatch.page.asset = 99;
        assert_eq!(
            GeometryDrawBatch::new(header(), vec![mismatch]),
            Err(GeometryDrawBatchError::PageAssetMismatch { index: 0 })
        );
        let mut overflow = record(1);
        overflow.cluster.payload_offset = u32::MAX;
        assert_eq!(
            GeometryDrawBatch::new(header(), vec![overflow]),
            Err(GeometryDrawBatchError::ClusterRangeOverflow { index: 0 })
        );
    }

    #[test]
    fn rejects_empty_descriptors() {
        let mut empty = record(1);
        empty.cluster.triangle_count = 0;
        assert_eq!(
            GeometryDrawBatch::new(header(), vec![empty]),
            Err(GeometryDrawBatchError::EmptyClusterDescriptor { index: 0 })
        );
    }

    fn frame_header() -> VirtualGeometryFrameHeader {
        VirtualGeometryFrameHeader {
            schema_version: VIRTUAL_GEOMETRY_FRAME_TRANSPORT_VERSION,
            device_epoch: 2,
            frame_revision: 12,
            snapshot_revision: 13,
        }
    }

    fn asset_identity(asset_id: u32, content_byte: u8, generation: u64) -> ClstAssetIdentity {
        ClstAssetIdentity {
            asset_id,
            content_revision: [content_byte; 32],
            publication_generation: generation,
        }
    }

    fn demand(asset_id: u32, page: u32, priority: f32) -> VirtualGeometryPageDemand {
        VirtualGeometryPageDemand {
            asset: asset_identity(asset_id, asset_id as u8, 3),
            page: GeometryPageKey::new(asset_id, page),
            priority,
        }
    }

    fn residency(asset_id: u32, page: u32, resident: bool) -> VirtualGeometryResidencyDelta {
        VirtualGeometryResidencyDelta {
            asset: asset_identity(asset_id, asset_id as u8, 3),
            page: GeometryPageKey::new(asset_id, page),
            resident,
        }
    }

    #[test]
    fn page_demand_batch_sorts_and_coalesces_to_highest_priority() {
        let batch = VirtualGeometryPageDemandBatch::new(
            frame_header(),
            vec![
                demand(8, 4, 2.0),
                demand(7, 9, 1.0),
                demand(8, 4, 7.0),
                demand(8, 2, 3.0),
            ],
        )
        .expect("valid coalesced demands");
        assert_eq!(
            batch.demands(),
            &[demand(7, 9, 1.0), demand(8, 2, 3.0), demand(8, 4, 7.0)]
        );
        assert_eq!(batch.len(), 3);
        batch.validate().expect("canonical batch");
    }

    #[test]
    fn demand_merge_is_independent_of_input_order() {
        let first = VirtualGeometryPageDemandBatch::new(
            frame_header(),
            vec![demand(7, 1, 2.0), demand(7, 1, 9.0), demand(8, 1, 4.0)],
        )
        .unwrap();
        let second = VirtualGeometryPageDemandBatch::new(
            frame_header(),
            vec![demand(8, 1, 4.0), demand(7, 1, 9.0), demand(7, 1, 2.0)],
        )
        .unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn normalizes_negative_zero_priority() {
        let batch =
            VirtualGeometryPageDemandBatch::new(frame_header(), vec![demand(7, 1, -0.0)]).unwrap();
        assert_eq!(batch.demands()[0].priority.to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn rejects_bad_schema_zero_revisions_epoch_and_invalid_priorities() {
        let mut header = frame_header();
        header.schema_version += 1;
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(header, vec![]),
            Err(VirtualGeometryTransportError::UnknownSchemaVersion(
                header.schema_version
            ))
        );
        let mut header = frame_header();
        header.device_epoch = 0;
        assert_eq!(
            VirtualGeometryResidencyDeltaBatch::new(header, vec![]),
            Err(VirtualGeometryTransportError::InvalidDeviceEpoch)
        );
        let mut header = frame_header();
        header.frame_revision = 0;
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(header, vec![]),
            Err(VirtualGeometryTransportError::InvalidFrameRevision)
        );
        let mut header = frame_header();
        header.snapshot_revision = 0;
        assert_eq!(
            VirtualGeometryResidencyDeltaBatch::new(header, vec![]),
            Err(VirtualGeometryTransportError::InvalidSnapshotRevision)
        );
        for priority in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                VirtualGeometryPageDemandBatch::new(frame_header(), vec![demand(1, 0, priority)]),
                Err(VirtualGeometryTransportError::InvalidPriority { index: 0 })
            );
        }
    }

    #[test]
    fn rejects_mismatched_page_and_conflicting_asset_publications() {
        let mut bad_page = demand(4, 2, 1.0);
        bad_page.page.asset = 5;
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(frame_header(), vec![bad_page]),
            Err(VirtualGeometryTransportError::PageAssetMismatch { index: 0 })
        );

        let mut replaced = demand(4, 3, 1.0);
        replaced.asset.publication_generation += 1;
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(frame_header(), vec![demand(4, 2, 1.0), replaced]),
            Err(VirtualGeometryTransportError::ConflictingAssetIdentity { asset_id: 4 })
        );
        let mut replaced = demand(4, 3, 1.0);
        replaced.asset.content_revision[0] ^= 1;
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(frame_header(), vec![demand(4, 2, 1.0), replaced]),
            Err(VirtualGeometryTransportError::ConflictingAssetIdentity { asset_id: 4 })
        );
    }

    #[test]
    fn rejects_reserved_asset_and_zero_publication_generation() {
        let mut invalid = demand(1, 2, 1.0);
        invalid.asset.asset_id = u32::MAX;
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(frame_header(), vec![invalid]),
            Err(VirtualGeometryTransportError::InvalidAssetIdentity { index: 0 })
        );
        let mut invalid = residency(1, 2, true);
        invalid.asset.publication_generation = 0;
        assert_eq!(
            VirtualGeometryResidencyDeltaBatch::new(frame_header(), vec![invalid]),
            Err(VirtualGeometryTransportError::InvalidAssetIdentity { index: 0 })
        );
    }

    #[test]
    fn both_batches_enforce_capacity_before_duplicate_coalescing() {
        let too_many_demands = vec![demand(1, 0, 1.0); MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES + 1];
        assert_eq!(
            VirtualGeometryPageDemandBatch::new(frame_header(), too_many_demands),
            Err(VirtualGeometryTransportError::CapacityExceeded {
                count: MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES + 1,
                capacity: MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES,
            })
        );
        let too_many_deltas =
            vec![residency(1, 0, true); MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES + 1];
        assert_eq!(
            VirtualGeometryResidencyDeltaBatch::new(frame_header(), too_many_deltas),
            Err(VirtualGeometryTransportError::CapacityExceeded {
                count: MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES + 1,
                capacity: MAX_VIRTUAL_GEOMETRY_TRANSPORT_ENTRIES,
            })
        );
    }

    #[test]
    fn residency_batch_sorts_and_collapses_only_identical_duplicates() {
        let batch = VirtualGeometryResidencyDeltaBatch::new(
            frame_header(),
            vec![
                residency(8, 2, false),
                residency(7, 4, true),
                residency(8, 2, false),
            ],
        )
        .unwrap();
        assert_eq!(
            batch.deltas(),
            &[residency(7, 4, true), residency(8, 2, false)]
        );
        batch.validate().unwrap();
        assert_eq!(
            VirtualGeometryResidencyDeltaBatch::new(
                frame_header(),
                vec![residency(7, 1, true), residency(7, 1, false)],
            ),
            Err(VirtualGeometryTransportError::ConflictingResidencyState {
                asset_id: 7,
                page: 1
            })
        );
    }

    #[test]
    fn rejects_stale_device_frame_snapshot_and_asset_identity() {
        let demands =
            VirtualGeometryPageDemandBatch::new(frame_header(), vec![demand(7, 3, 1.0)]).unwrap();
        assert_eq!(
            demands.validate_for(1, 12, 13),
            Err(VirtualGeometryTransportError::StaleDeviceEpoch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(
            demands.validate_for(2, 11, 13),
            Err(VirtualGeometryTransportError::StaleFrameRevision {
                expected: 11,
                actual: 12
            })
        );
        assert_eq!(
            demands.validate_for(2, 12, 14),
            Err(VirtualGeometryTransportError::StaleSnapshotRevision {
                expected: 14,
                actual: 13
            })
        );
        assert_eq!(
            demands.validate_asset_identity(7, asset_identity(7, 7, 4)),
            Err(VirtualGeometryTransportError::StaleAssetIdentity { asset_id: 7 })
        );
        demands
            .validate_asset_identity(7, asset_identity(7, 7, 3))
            .unwrap();

        let deltas =
            VirtualGeometryResidencyDeltaBatch::new(frame_header(), vec![residency(7, 3, true)])
                .unwrap();
        assert_eq!(
            deltas.validate_for(2, 12, 12),
            Err(VirtualGeometryTransportError::StaleSnapshotRevision {
                expected: 12,
                actual: 13
            })
        );
        assert_eq!(
            deltas.validate_asset_identity(8, asset_identity(8, 8, 3)),
            Err(VirtualGeometryTransportError::StaleAssetIdentity { asset_id: 8 })
        );
    }

    #[test]
    fn empty_batches_are_valid_and_retain_frame_identity() {
        let demands = VirtualGeometryPageDemandBatch::new(frame_header(), vec![]).unwrap();
        let deltas = VirtualGeometryResidencyDeltaBatch::new(frame_header(), vec![]).unwrap();
        assert!(demands.is_empty());
        assert!(deltas.is_empty());
        assert_eq!(demands.header(), frame_header());
        assert_eq!(deltas.header(), frame_header());
    }
}
