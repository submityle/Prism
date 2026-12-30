//! Shared fixtures of the world-session tests.
//!
//! Every fixture is a pure function of its inputs: the cell provider spawns a
//! deterministic entity per sector, the cell IO completes on the first poll and
//! the HLOD proxy answers from an in-memory table. No thread, timer or entropy
//! source participates, so two runs of the same script must produce the same
//! report chain — the property the determinism tests assert.

#![allow(dead_code)]

use alloc::borrow::Cow;
use alloc::vec::Vec;
use std::collections::BTreeMap;

use prism_asset::StableGuid;
use prism_ecs::component::Component;
use prism_ecs::world::World;
use prism_scene::{
    spawn_typed_plan, ArchetypeGroup, ArchetypeSignature, InstantiationPlan, LocalEntityId,
    NestedProviderError, NestedSceneProvider, ResidencyTier, SceneInstance,
    SceneInstancePersistence, SceneSpawn, SceneTemplate, TypedSpawnPlan,
};
use prism_world::{
    CellPersistenceState, HlodTickConfig, ObserverPose, SceneEcsProvider, ScenePersistenceCapture,
    ScenePersistenceRestoreLayout, StreamingCellCompletion, StreamingCellHandle, StreamingCellIo,
    StreamingCellPayload, StreamingCellRequest, StreamingDemandRules, StreamingTickBudget,
    StreamingTickConfig,
};
use prism_world_persist::PersistentId as WorldPersistentId;
use prism_world_residency::{
    HlodCluster, HlodLevel, HlodStreamingBudget, HlodStreamingCluster, HlodStreamingConfig,
};
use prism_world_stream::SectorId;

use crate::{
    HlodAssetKey, HlodHostConfig, HlodMemoryProxyReader, HlodProviderBudget, HlodResidencyProvider,
    SessionBudgets, SessionCellIo, SessionConfig, SessionMount, StreamingCellIoStats,
};

/// Payload length every fixture read delivers.
pub const PAYLOAD: usize = 16;

/// Failure of a fixture or of an expectation that did not hold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TestError {
    /// The fixture backend was asked for a payload it does not retain.
    Io,
    /// The fixture provider could not spawn the cell.
    Spawn,
}

/// A sector identity derived from `index`.
pub fn sector(index: i64) -> SectorId {
    SectorId::new(0, index, 0, 0)
}

/// A mount of `sector(index)` declaring `io_bytes` of cell content.
pub fn mount(index: i64, io_bytes: u64) -> SessionMount {
    SessionMount::new(sector(index), io_bytes)
}

/// The tick configuration every fixture drives.
pub fn streaming_config(observer: SectorId) -> StreamingTickConfig {
    StreamingTickConfig::new(
        ObserverPose::new(observer),
        StreamingDemandRules::new(1, 4),
        StreamingTickBudget::new(8, 8, 8),
    )
}

/// A session configuration with `mounts` and no HLOD clusters.
pub fn config(mounts: Vec<SessionMount>) -> SessionConfig {
    SessionConfig::new(mounts, streaming_config(sector(0)))
}

/// The four ceilings used by the budget tests.
pub const fn budgets(
    max_cells_per_frame: usize,
    max_bytes_per_frame: u64,
    max_hlod_requests: usize,
    max_handles: usize,
) -> SessionBudgets {
    SessionBudgets::new(
        max_cells_per_frame,
        max_bytes_per_frame,
        max_hlod_requests,
        max_handles,
    )
}

/// Marker component carried by every cell entity of the fixture provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CellMarker(pub u32);

impl Component for CellMarker {}

/// Cell-side fixture provider: one single-entity cell per sector.
pub struct Cells {
    /// Sector whose spawn must fail, for the open-time host-error test.
    pub fail_spawn_for: Option<SectorId>,
    /// Sector whose reload must fail, for the frame-time host-error test.
    pub fail_reload_for: Option<SectorId>,
}

impl Cells {
    /// A provider that spawns every cell.
    pub const fn new() -> Self {
        Self {
            fail_spawn_for: None,
            fail_reload_for: None,
        }
    }

    /// A provider that refuses to spawn `sector`.
    pub const fn failing(sector: SectorId) -> Self {
        Self {
            fail_spawn_for: Some(sector),
            fail_reload_for: None,
        }
    }

    /// A provider that refuses to stage the reload of `sector`.
    pub const fn failing_reload(sector: SectorId) -> Self {
        Self {
            fail_spawn_for: None,
            fail_reload_for: Some(sector),
        }
    }

    /// Plan of one single-entity cell.
    fn cell_plan() -> InstantiationPlan {
        InstantiationPlan {
            entity_count: 1,
            groups: vec![ArchetypeGroup::new(
                ArchetypeSignature::default(),
                vec![LocalEntityId::new(0)].into_boxed_slice(),
                Box::new([]),
            )]
            .into_boxed_slice(),
            entity_valued_fields: Box::new([]),
            hierarchy: Box::new([]),
            reserved_local_base: LocalEntityId::RESERVED_BASE,
        }
    }

    /// Spawns one cell carrying `marker` and attaches its instance anchor.
    fn spawn(world: &mut World, sector: SectorId, marker: u32) -> Result<SceneSpawn, TestError> {
        let spawn = spawn_typed_plan(
            world,
            &Self::cell_plan(),
            TypedSpawnPlan::new().with_bundle(LocalEntityId::new(0), CellMarker(marker)),
        )
        .map_err(|_| TestError::Spawn)?;
        spawn
            .attach_instance(
                world,
                StableGuid::from_u128(sector.morton_hint() as u128 + u128::from(marker)),
                ResidencyTier::Streamed,
            )
            .map_err(|_| TestError::Spawn)?;
        Ok(spawn)
    }
}

impl SceneEcsProvider for Cells {
    type Error = TestError;

    fn spawn_cell(
        &mut self,
        world: &mut World,
        sector: SectorId,
    ) -> Result<SceneSpawn, Self::Error> {
        if self.fail_spawn_for == Some(sector) {
            return Err(TestError::Spawn);
        }
        Self::spawn(world, sector, 7)
    }

    fn stage_cell_reload(
        &mut self,
        world: &mut World,
        sector: SectorId,
        _previous: &SceneSpawn,
        _previous_instance: &SceneInstance,
    ) -> Result<SceneSpawn, Self::Error> {
        if self.fail_reload_for == Some(sector) {
            return Err(TestError::Spawn);
        }
        Self::spawn(world, sector, 70)
    }

    fn transition_residency(
        &mut self,
        _world: &mut World,
        _residency_id: u64,
        _sector: SectorId,
        _local: LocalEntityId,
        _entity: prism_ecs::entity::Entity,
        _from: prism_world_residency::ResidencyState,
        _to: prism_world_residency::ResidencyState,
    ) -> Result<(), Self::Error> {
        Err(TestError::Spawn)
    }

    fn persistence_objects(
        &mut self,
        _sector: SectorId,
    ) -> Result<Vec<WorldPersistentId>, Self::Error> {
        Ok(Vec::new())
    }

    fn scene_persistence_restore_layout(
        &mut self,
        _sector: SectorId,
    ) -> Result<Option<ScenePersistenceRestoreLayout>, Self::Error> {
        Ok(None)
    }

    fn capture_scene_persistence(
        &mut self,
        _world: &World,
        _sector: SectorId,
        _prior: &prism_world_persist::WorldState,
        _next_sequence: u64,
    ) -> Result<ScenePersistenceCapture, Self::Error> {
        // The session never installs a persistence log, so the driver never
        // captures.
        Err(TestError::Spawn)
    }

    fn replay_cell_persistence(
        &mut self,
        _world: &mut World,
        _sector: SectorId,
        _states: &[CellPersistenceState],
        _scene_snapshot: Option<&SceneInstancePersistence>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Tree-side fixture: the scenarios demand no nested candidates.
pub struct Trees;

impl NestedSceneProvider for Trees {
    fn template(&self, _guid: StableGuid) -> Option<&SceneTemplate> {
        None
    }

    fn typed_plan(&self, _guid: StableGuid) -> Result<TypedSpawnPlan, NestedProviderError> {
        Err(NestedProviderError::Unavailable)
    }

    fn replay_instance_overrides(
        &self,
        _world: &mut World,
        _template: StableGuid,
        _previous: &SceneInstance,
        _replacement: &SceneSpawn,
    ) -> Result<(), NestedProviderError> {
        Ok(())
    }
}

/// One submitted but unfinished read.
struct Flight {
    /// Sector the read was submitted for.
    sector: SectorId,
    /// Polls still owed before the read completes.
    remaining: u32,
}

/// Deterministic in-memory cell IO: one poll of latency per read.
pub struct MemoryIo {
    /// Reads whose terminal has not been reported yet.
    inflight: BTreeMap<u64, Flight>,
    /// Delivered payloads the caller still holds.
    completed: BTreeMap<StreamingCellHandle, (SectorId, Vec<u8>)>,
    /// Next request token.
    next_token: u64,
    /// Next payload handle.
    next_handle: u64,
    /// Sector whose submission must be refused.
    pub reject_submit_for: Option<SectorId>,
    /// Tokens handed out.
    submitted: u64,
    /// Tokens whose read completed with bytes.
    completed_tokens: u64,
    /// Tokens retired by the caller.
    cancelled: u64,
    /// Payload slots handed back.
    released: u64,
}

impl MemoryIo {
    /// A backend that accepts every read and completes it on the first poll.
    pub const fn new() -> Self {
        Self {
            inflight: BTreeMap::new(),
            completed: BTreeMap::new(),
            next_token: 0,
            next_handle: 0,
            reject_submit_for: None,
            submitted: 0,
            completed_tokens: 0,
            cancelled: 0,
            released: 0,
        }
    }

    /// A backend that refuses to submit reads for `sector`.
    pub const fn rejecting(sector: SectorId) -> Self {
        Self {
            inflight: BTreeMap::new(),
            completed: BTreeMap::new(),
            next_token: 0,
            next_handle: 0,
            reject_submit_for: Some(sector),
            submitted: 0,
            completed_tokens: 0,
            cancelled: 0,
            released: 0,
        }
    }

    /// Bytes a read of `sector` delivers.
    fn bytes(sector: SectorId) -> Vec<u8> {
        let base = sector.morton_hint() as u8;
        (0..PAYLOAD)
            .map(|index| base.wrapping_add(index as u8))
            .collect()
    }

    /// Number of payloads the caller still holds.
    pub fn retained(&self) -> usize {
        self.completed.len()
    }

    /// Number of reads still in flight.
    pub fn inflight(&self) -> usize {
        self.inflight.len()
    }
}

impl StreamingCellIo for MemoryIo {
    type Error = TestError;

    fn submit(&mut self, request: StreamingCellRequest) -> Result<u64, Self::Error> {
        let sector = request.sector();
        if self.reject_submit_for == Some(sector) {
            return Err(TestError::Io);
        }
        let token = self.next_token;
        self.next_token = self.next_token.saturating_add(1);
        self.submitted = self.submitted.saturating_add(1);
        self.inflight.insert(
            token,
            Flight {
                sector,
                remaining: 1,
            },
        );
        Ok(token)
    }

    fn poll(&mut self, request: u64) -> Option<Result<StreamingCellCompletion, Self::Error>> {
        let flight = self.inflight.get_mut(&request)?;
        if flight.remaining > 1 {
            flight.remaining -= 1;
            return None;
        }
        let flight = self.inflight.remove(&request)?;
        let handle = StreamingCellHandle::new(self.next_handle);
        self.next_handle = self.next_handle.saturating_add(1);
        self.completed_tokens = self.completed_tokens.saturating_add(1);
        self.completed
            .insert(handle, (flight.sector, Self::bytes(flight.sector)));
        Some(Ok(StreamingCellCompletion::new(flight.sector, handle)))
    }

    fn payload(
        &self,
        handle: StreamingCellHandle,
    ) -> Result<StreamingCellPayload<'_>, Self::Error> {
        let (sector, bytes) = self.completed.get(&handle).ok_or(TestError::Io)?;
        Ok(StreamingCellPayload::new(
            *sector,
            Cow::Borrowed(bytes.as_slice()),
        ))
    }

    fn release(&mut self, handle: StreamingCellHandle) -> bool {
        let released = self.completed.remove(&handle).is_some();
        if released {
            self.released = self.released.saturating_add(1);
        }
        released
    }

    fn cancel(&mut self, token: u64) -> bool {
        let cancelled = self.inflight.remove(&token).is_some();
        if cancelled {
            self.cancelled = self.cancelled.saturating_add(1);
        }
        cancelled
    }
}

impl SessionCellIo for MemoryIo {
    fn io_stats(&self) -> Option<StreamingCellIoStats> {
        Some(StreamingCellIoStats {
            submitted: self.submitted,
            completed: self.completed_tokens,
            cancelled: self.cancelled,
            failed: 0,
            delivered: self.completed_tokens,
            payloads_released: self.released,
            pending: self.inflight.len(),
            buffered: 0,
            retained: self.completed.len(),
            ..StreamingCellIoStats::default()
        })
    }

    fn retained_handles(&self) -> Vec<StreamingCellHandle> {
        self.completed.keys().copied().collect()
    }

    fn pending_tokens(&self) -> Vec<u64> {
        self.inflight.keys().copied().collect()
    }
}

/// One HLOD asset identity.
pub fn key(cluster_id: u64, level: u32) -> HlodAssetKey {
    HlodAssetKey::new(cluster_id, level)
}

/// The single fixture cluster: level 0 inside 40 units, level 1 beyond.
pub fn cluster() -> Result<HlodStreamingCluster, TestError> {
    let levels = vec![
        HlodLevel {
            asset_key: 10,
            enter_distance: 0,
            transition_width: 4,
        },
        HlodLevel {
            asset_key: 11,
            enter_distance: 40,
            transition_width: 4,
        },
    ];
    let cluster = HlodCluster::new(1, vec![1], levels).map_err(|_| TestError::Spawn)?;
    HlodStreamingCluster::new(cluster, [0, 0, 0], vec![3, 1]).map_err(|_| TestError::Spawn)
}

/// The HLOD tick configuration every fixture drives.
pub fn hlod_tick() -> HlodTickConfig {
    HlodTickConfig::new(HlodStreamingConfig::new(
        HlodStreamingBudget::new(8, 8, 8, 64),
        0,
        0,
        0,
    ))
}

/// The HLOD host configuration every fixture drives.
pub fn hlod_host_config() -> HlodHostConfig {
    HlodHostConfig::new(2, 0, true)
}

/// An HLOD proxy that serves both levels of [`cluster`].
pub fn reader() -> HlodMemoryProxyReader {
    let mut reader = HlodMemoryProxyReader::new();
    reader.insert(key(1, 0), vec![0x11; 32]);
    reader.insert(key(1, 1), vec![0x22; 32]);
    reader
}

/// An HLOD proxy that serves the base level but not the level a far observer
/// asks for.
pub fn partial_reader() -> HlodMemoryProxyReader {
    let mut reader = HlodMemoryProxyReader::new();
    reader.insert(key(1, 0), vec![0x11; 32]);
    reader
}

/// An HLOD proxy that serves no asset at all: every load is `UnknownAsset`.
pub fn empty_reader() -> HlodMemoryProxyReader {
    HlodMemoryProxyReader::new()
}

/// The residency provider the session loads HLOD levels into.
pub fn hlod_provider(
    reader: HlodMemoryProxyReader,
) -> HlodResidencyProvider<HlodMemoryProxyReader> {
    HlodResidencyProvider::new(reader, HlodProviderBudget::new(4, 4, 1024, 4))
}

/// Observer pose far enough away that the fixture cluster wants level 1.
pub fn far_observer() -> ObserverPose {
    ObserverPose::new(SectorId::new(0, 100, 0, 0))
}

/// The demanded sector list of `indices`.
pub fn demand(indices: &[i64]) -> Vec<SectorId> {
    indices.iter().copied().map(sector).collect()
}

/// `SceneHost` import kept alive for the host-count assertions of callers.
pub fn host_cells(world: &mut World) -> usize {
    use prism_world::SceneEcsHost;
    let host = SceneEcsHost::new(world, Cells::new());
    host.loaded_cell_count()
}
