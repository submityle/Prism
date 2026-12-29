//! ECS-facing bounded GPU SDF sampling.

use std::{
    sync::{mpsc, Arc, RwLock},
    time::Duration,
};

use prism_ecs::prelude::{Component, Entity, World};
use prism_ecs::resource::Resource;
use prism_world_gpu::{GpuAcquireError, GpuContext, GpuSdfQuery};
use prism_world_residency::{BrickCoord, SparseSdfBrickGrid};

use crate::{
    WorldSdfClipmapConfig, WorldSdfClipmapScheduler, WorldSdfFocusConfig, WorldSdfGpuClipmapError,
    WorldSdfGpuFocus, WorldSdfGpuFocusError,
};

/// One ECS-owned integer SDF lookup request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldSdfEcsRequest {
    /// Integer world voxel coordinate.
    pub voxel: [i32; 3],
    /// Clipmap mip level.
    pub mip: u8,
    /// Caller-owned version used to reject stale results.
    pub request_id: u64,
}

impl Component for WorldSdfEcsRequest {}

/// ECS result value with explicit absence semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldSdfEcsSampleValue {
    /// Resident quantized signed-distance sample.
    Value(i16),
    /// Requested brick was not resident.
    Unknown,
}

type SampleRecord = (Entity, u64, WorldSdfEcsSampleValue);

/// Private, world-local commit cell. Its contents have no user-defined drop glue.
#[derive(Clone, Debug, Default)]
struct Publication(Arc<RwLock<Vec<SampleRecord>>>);

impl Resource for Publication {}

/// Entity-bound view of the last completely committed GPU batch.
///
/// Installing this component is preparation, not publication: [`Self::read`]
/// returns the previous committed value (or `None`) until the batch commits.
/// Read the request id and value together; public mutable payload fields would
/// allow lifecycle callbacks to observe partially published batches.
#[derive(Clone, Debug)]
pub struct WorldSdfEcsSample {
    entity: Entity,
    publication: Publication,
}

impl WorldSdfEcsSample {
    /// Atomically reads this entity's committed `(request_id, value)` pair.
    ///
    /// `None` means no committed result, not a GPU `Unknown` result. Across an
    /// ECS query, a shared World borrow excludes `sample_world`, so every read
    /// observes the same batch. A detached clone is a live view, not a snapshot.
    pub fn read(&self) -> Result<Option<(u64, WorldSdfEcsSampleValue)>, WorldSdfEcsGpuError> {
        let records = self
            .publication
            .0
            .read()
            .map_err(|_| WorldSdfEcsGpuError::PublicationPoisoned)?;
        Ok(records
            .binary_search_by_key(&self.entity, |record| record.0)
            .ok()
            .map(|index| (records[index].1, records[index].2)))
    }
}

impl Component for WorldSdfEcsSample {}

/// Fixed construction parameters for the ECS/GPU bridge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldSdfEcsGpuConfig {
    /// World-mm focus mapping.
    pub focus: WorldSdfFocusConfig,
    /// Runtime clipmap and dirty publication budgets.
    pub clipmap: WorldSdfClipmapConfig,
    /// Maximum requests in one GPU batch.
    pub max_queries: usize,
    /// Maximum physical upload bytes per clipmap call.
    pub max_upload_bytes: u64,
}

/// Explicit policy for unavailable GPU hardware.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldSdfEcsGpuPolicy {
    /// Return None when hardware is unavailable.
    SkipUnavailable,
    /// Return the acquisition error.
    Strict,
}

/// Errors that fail the batch before result publication.
#[derive(Debug, PartialEq)]
pub enum WorldSdfEcsGpuError {
    /// Hardware acquisition failed in strict mode.
    Acquire(GpuAcquireError),
    /// Strict mode found no physical adapter.
    NoPhysicalGpu,
    /// Zero query or upload capacity.
    InvalidConfiguration,
    /// Request count exceeds the fixed capacity.
    RequestCapacityExceeded {
        /// Number of requests discovered.
        required: usize,
        /// Maximum requests accepted by the bridge.
        capacity: usize,
    },
    /// Request mip is outside the fixed ring geometry.
    InvalidRequestMip {
        /// Position in the deterministic entity-sorted batch.
        index: usize,
        /// Invalid clipmap mip level.
        mip: u8,
    },
    /// Request entity is no longer live.
    EntityUnavailable(Entity),
    /// A callback changed or removed a request, including its coordinate/mip.
    RequestChanged(Entity),
    /// A callback changed the batch membership (for example, added a request).
    RequestBatchChanged,
    /// A callback removed or replaced a prepared result view.
    ResultTargetChanged(Entity),
    /// A callback replaced the world or its private publication resource.
    PublicationChanged,
    /// A commit/read lock was poisoned; no error is silently converted to absence.
    PublicationPoisoned,
    /// Readback produced a different number of results than requested.
    ResultCountMismatch {
        /// Number of requests.
        expected: usize,
        /// Number of decoded values.
        actual: usize,
    },
    /// Host batch allocation failed before publication.
    AllocationFailed,
    /// Runtime focus/upload/dispatch failed.
    Runtime(WorldSdfGpuFocusError),
    /// Query submission or GPU upload failed.
    Submit(WorldSdfGpuClipmapError),
    /// Device polling failed.
    ReadbackPoll,
    /// Mapping callback did not arrive.
    ReadbackCallback,
    /// Result mapping failed.
    ReadbackMap,
    /// Result ABI was invalid.
    InvalidGpuRecord {
        /// Position of the malformed 16-byte ABI record.
        index: usize,
    },
    /// Readback size overflowed.
    ArithmeticOverflow,
}

impl core::fmt::Display for WorldSdfEcsGpuError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Acquire(e) => write!(f, "SDF ECS GPU acquisition failed: {e}"),
            Self::NoPhysicalGpu => f.write_str("SDF ECS GPU requires a physical GPU"),
            Self::InvalidConfiguration => f.write_str("invalid SDF ECS GPU configuration"),
            Self::RequestCapacityExceeded { required, capacity } => write!(
                f,
                "SDF ECS request batch {required} exceeds capacity {capacity}"
            ),
            Self::InvalidRequestMip { index, mip } => {
                write!(f, "SDF ECS request {index} has invalid mip {mip}")
            }
            Self::EntityUnavailable(entity) => write!(f, "SDF ECS entity unavailable: {entity:?}"),
            Self::RequestChanged(entity) => write!(f, "SDF ECS request changed: {entity:?}"),
            Self::RequestBatchChanged => f.write_str("SDF ECS request batch changed"),
            Self::ResultTargetChanged(entity) => {
                write!(f, "SDF ECS result target changed: {entity:?}")
            }
            Self::PublicationChanged => f.write_str("SDF ECS publication owner changed"),
            Self::PublicationPoisoned => f.write_str("SDF ECS publication lock poisoned"),
            Self::ResultCountMismatch { expected, actual } => {
                write!(f, "SDF ECS result count {actual} differs from {expected}")
            }
            Self::AllocationFailed => f.write_str("SDF ECS host batch allocation failed"),
            Self::Runtime(e) => write!(f, "SDF ECS runtime GPU path: {e}"),
            Self::Submit(e) => write!(f, "SDF ECS GPU submission: {e}"),
            Self::ReadbackPoll => f.write_str("SDF ECS GPU readback poll failed"),
            Self::ReadbackCallback => f.write_str("SDF ECS GPU readback callback failed"),
            Self::ReadbackMap => f.write_str("SDF ECS GPU result mapping failed"),
            Self::InvalidGpuRecord { index } => {
                write!(f, "SDF ECS GPU result record {index} is invalid")
            }
            Self::ArithmeticOverflow => f.write_str("SDF ECS GPU readback size overflowed"),
        }
    }
}

impl std::error::Error for WorldSdfEcsGpuError {}

/// Summary of one successful ECS/GPU transaction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldSdfEcsSampleReport {
    /// Number of request entities dispatched and updated.
    pub sampled_entities: usize,
}

/// Owns the runtime focus/ring and performs bounded ECS sampling.
pub struct WorldSdfEcsGpuBridge {
    context: GpuContext,
    focus: WorldSdfGpuFocus,
    max_queries: usize,
}

impl WorldSdfEcsGpuBridge {
    /// Builds a bridge from an acquired physical GPU context.
    pub fn new(
        context: GpuContext,
        config: WorldSdfEcsGpuConfig,
    ) -> Result<Self, WorldSdfEcsGpuError> {
        validate_config(config)?;
        let focus = WorldSdfGpuFocus::new(
            &context,
            config.focus,
            config.clipmap,
            config.max_queries,
            config.max_upload_bytes,
        )
        .map_err(WorldSdfEcsGpuError::Runtime)?;
        Ok(Self {
            context,
            focus,
            max_queries: config.max_queries,
        })
    }

    /// Acquires a physical GPU under an explicit skip or strict policy.
    pub fn from_headless(
        policy: WorldSdfEcsGpuPolicy,
        required_limits: wgpu::Limits,
        config: WorldSdfEcsGpuConfig,
    ) -> Result<Option<Self>, WorldSdfEcsGpuError> {
        validate_config(config)?;
        match GpuContext::try_headless_with_limits(required_limits) {
            Ok(Some(context)) => Self::new(context, config).map(Some),
            Ok(None) => match policy {
                WorldSdfEcsGpuPolicy::SkipUnavailable => Ok(None),
                WorldSdfEcsGpuPolicy::Strict => Err(WorldSdfEcsGpuError::NoPhysicalGpu),
            },
            Err(GpuAcquireError::NonHardware(_)) => match policy {
                WorldSdfEcsGpuPolicy::SkipUnavailable => Ok(None),
                WorldSdfEcsGpuPolicy::Strict => Err(WorldSdfEcsGpuError::NoPhysicalGpu),
            },
            Err(GpuAcquireError::Adapter(_)) => match policy {
                WorldSdfEcsGpuPolicy::SkipUnavailable => Ok(None),
                WorldSdfEcsGpuPolicy::Strict => Err(WorldSdfEcsGpuError::NoPhysicalGpu),
            },
            Err(error) => Err(WorldSdfEcsGpuError::Acquire(error)),
        }
    }

    /// Returns the paired runtime focus owner.
    pub fn focus(&self) -> &WorldSdfGpuFocus {
        &self.focus
    }

    /// Updates world-mm focus and publishes entering SDF bricks.
    pub fn update_focus(
        &mut self,
        grid: &SparseSdfBrickGrid,
        position_mm: [i64; 3],
    ) -> Result<crate::WorldSdfFocusUpdate<crate::WorldSdfClipmapUploadStats>, WorldSdfEcsGpuError>
    {
        self.focus
            .update_focus(grid, position_mm)
            .map_err(WorldSdfEcsGpuError::Runtime)
    }

    /// Forwards resident-brick edits to the paired GPU dirty fence.
    pub fn mark_dirty(&mut self, coords: &[BrickCoord]) -> Result<usize, WorldSdfEcsGpuError> {
        self.focus
            .mark_dirty(coords)
            .map_err(WorldSdfEcsGpuError::Submit)
    }

    /// Uploads a bounded dirty suffix before queries become consumable.
    pub fn flush_dirty(
        &mut self,
        grid: &SparseSdfBrickGrid,
        max_bricks: usize,
        max_bytes: u64,
    ) -> Result<crate::WorldSdfClipmapUploadStats, WorldSdfEcsGpuError> {
        self.focus
            .flush_dirty(grid, max_bricks, max_bytes)
            .map_err(WorldSdfEcsGpuError::Submit)
    }

    /// Dispatches, decodes, prepares ECS views, and commits the complete batch.
    ///
    /// Structural hooks/observers and required constructors run only when a
    /// result view needs installing. They see the old committed batch. Their
    /// panics propagate, without committing new values; their own side effects
    /// are not rolled back. All targets are revalidated after the last callback.
    pub fn sample_world(
        &mut self,
        world: &mut World,
    ) -> Result<WorldSdfEcsSampleReport, WorldSdfEcsGpuError> {
        let requests = collect_requests(
            world,
            self.max_queries,
            self.focus.ring().scheduler().config().clipmap.mip_levels,
        )?;
        if requests.is_empty() {
            return Ok(WorldSdfEcsSampleReport {
                sampled_entities: 0,
            });
        }
        let bytes = requests
            .len()
            .checked_mul(16)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or(WorldSdfEcsGpuError::ArithmeticOverflow)?;
        let staging = self
            .context
            .device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("world SDF ECS result readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut queries = Vec::new();
        queries
            .try_reserve_exact(requests.len())
            .map_err(|_| WorldSdfEcsGpuError::AllocationFailed)?;
        queries.extend(requests.iter().map(|(_, request)| GpuSdfQuery {
            voxel: request.voxel,
            mip: request.mip,
        }));
        let encoder =
            self.context
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("world SDF ECS dispatch"),
                });
        self.focus
            .submit_queries(&queries, encoder, |results, encoder| {
                encoder.copy_buffer_to_buffer(results, 0, &staging, 0, bytes)
            })
            .map_err(WorldSdfEcsGpuError::Submit)?;
        publish_results(
            world,
            &requests,
            readback_results(&self.context, staging, requests.len()),
            self.max_queries,
            self.focus.ring().scheduler().config().clipmap.mip_levels,
        )
    }
}

/// The only publication path, shared by real readback and CPU failure tests.
fn publish_results(
    world: &mut World,
    requests: &[(Entity, WorldSdfEcsRequest)],
    readback: Result<Vec<WorldSdfEcsSampleValue>, WorldSdfEcsGpuError>,
    capacity: usize,
    mip_levels: u8,
) -> Result<WorldSdfEcsSampleReport, WorldSdfEcsGpuError> {
    let values = readback?;
    if values.len() != requests.len() {
        return Err(WorldSdfEcsGpuError::ResultCountMismatch {
            expected: requests.len(),
            actual: values.len(),
        });
    }
    validate_requests(world, requests, capacity, mip_levels)?;
    if requests.is_empty() {
        return Ok(WorldSdfEcsSampleReport {
            sampled_entities: 0,
        });
    }
    let mut records = Vec::new();
    records
        .try_reserve_exact(requests.len())
        .map_err(|_| WorldSdfEcsGpuError::AllocationFailed)?;
    records.extend(
        requests
            .iter()
            .zip(values)
            .map(|((entity, request), value)| (*entity, request.request_id, value)),
    );
    let publication = match world.get_resource::<Publication>() {
        Some(publication) => publication.clone(),
        None => {
            let publication = Publication::default();
            world.insert_resource(publication.clone());
            publication
        }
    };
    // Do not hold the commit lock across user code. Hooks, observers and
    // required constructors may panic, despawn targets, or replace the World.
    for (entity, _) in requests {
        let ready = world
            .get::<WorldSdfEcsSample>(*entity)
            .is_some_and(|sample| {
                sample.entity == *entity && Arc::ptr_eq(&sample.publication.0, &publication.0)
            });
        if !ready
            && !world.insert(
                *entity,
                WorldSdfEcsSample {
                    entity: *entity,
                    publication: publication.clone(),
                },
            )
        {
            return Err(WorldSdfEcsGpuError::EntityUnavailable(*entity));
        }
    }
    if !world
        .get_resource::<Publication>()
        .is_some_and(|current| Arc::ptr_eq(&current.0, &publication.0))
    {
        return Err(WorldSdfEcsGpuError::PublicationChanged);
    }
    validate_requests(world, requests, capacity, mip_levels)?;
    for (entity, _) in requests {
        if !world
            .get::<WorldSdfEcsSample>(*entity)
            .is_some_and(|sample| {
                sample.entity == *entity && Arc::ptr_eq(&sample.publication.0, &publication.0)
            })
        {
            return Err(WorldSdfEcsGpuError::ResultTargetChanged(*entity));
        }
    }
    // Non-structural change tracking does not invoke lifecycle callbacks.
    // All potentially fallible work, including change-log allocation, precedes
    // the swap. An unwind here still leaves the old GPU result batch intact.
    for (entity, _) in requests {
        world
            .get_mut::<WorldSdfEcsSample>(*entity)
            .ok_or(WorldSdfEcsGpuError::ResultTargetChanged(*entity))?
            .set_changed();
    }
    let mut committed = publication
        .0
        .write()
        .map_err(|_| WorldSdfEcsGpuError::PublicationPoisoned)?;
    // Linearization point: exclusive World ownership, no user code, no
    // allocation, and only plain-data records are moved/dropped from here on.
    *committed = records;
    Ok(WorldSdfEcsSampleReport {
        sampled_entities: requests.len(),
    })
}

fn validate_requests(
    world: &mut World,
    requests: &[(Entity, WorldSdfEcsRequest)],
    capacity: usize,
    mip_levels: u8,
) -> Result<(), WorldSdfEcsGpuError> {
    for (entity, request) in requests {
        if !world.contains(*entity) {
            return Err(WorldSdfEcsGpuError::EntityUnavailable(*entity));
        }
        if world.get::<WorldSdfEcsRequest>(*entity) != Some(request) {
            return Err(WorldSdfEcsGpuError::RequestChanged(*entity));
        }
    }
    if collect_requests(world, capacity, mip_levels)? != requests {
        return Err(WorldSdfEcsGpuError::RequestBatchChanged);
    }
    Ok(())
}

fn collect_requests(
    world: &mut World,
    capacity: usize,
    mip_levels: u8,
) -> Result<Vec<(Entity, WorldSdfEcsRequest)>, WorldSdfEcsGpuError> {
    let query = world.query::<(Entity, &WorldSdfEcsRequest)>();
    let mut requests = Vec::new();
    for (entity, request) in query.iter(world) {
        if requests.len() == capacity {
            return Err(WorldSdfEcsGpuError::RequestCapacityExceeded {
                required: requests.len().saturating_add(1),
                capacity,
            });
        }
        requests
            .try_reserve(1)
            .map_err(|_| WorldSdfEcsGpuError::AllocationFailed)?;
        requests.push((entity, *request));
    }
    requests.sort_unstable_by_key(|(entity, _)| *entity);
    for (index, (_, request)) in requests.iter().enumerate() {
        if request.mip >= mip_levels {
            return Err(WorldSdfEcsGpuError::InvalidRequestMip {
                index,
                mip: request.mip,
            });
        }
    }
    Ok(requests)
}

fn validate_config(config: WorldSdfEcsGpuConfig) -> Result<(), WorldSdfEcsGpuError> {
    if config.max_queries == 0 || config.max_upload_bytes == 0 {
        return Err(WorldSdfEcsGpuError::InvalidConfiguration);
    }
    config
        .focus
        .validate_single_slice_coverage(config.clipmap.clipmap.ring_radius)
        .map_err(|error| WorldSdfEcsGpuError::Runtime(WorldSdfGpuFocusError::Focus(error)))?;
    WorldSdfClipmapScheduler::new(config.clipmap).map_err(|error| {
        WorldSdfEcsGpuError::Runtime(WorldSdfGpuFocusError::Apply(
            WorldSdfGpuClipmapError::Scheduler(error),
        ))
    })?;
    Ok(())
}

fn readback_results(
    context: &GpuContext,
    staging: wgpu::Buffer,
    count: usize,
) -> Result<Vec<WorldSdfEcsSampleValue>, WorldSdfEcsGpuError> {
    let (sender, receiver) = mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = sender.send(result);
    });
    let result = context.device().poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(Duration::from_secs(30)),
    });
    if result.is_err() {
        staging.unmap();
        return Err(WorldSdfEcsGpuError::ReadbackPoll);
    }
    let callback = receiver.recv_timeout(Duration::from_secs(30));
    if !matches!(callback, Ok(Ok(()))) {
        staging.unmap();
        return Err(match callback {
            Err(_) => WorldSdfEcsGpuError::ReadbackCallback,
            Ok(Err(_)) => WorldSdfEcsGpuError::ReadbackMap,
            Ok(Ok(())) => unreachable!(),
        });
    }
    let mapped = match staging.get_mapped_range(..) {
        Ok(mapped) => mapped,
        Err(_) => {
            staging.unmap();
            return Err(WorldSdfEcsGpuError::ReadbackMap);
        }
    };
    let result = decode_gpu_records(&mapped, count);
    drop(mapped);
    staging.unmap();
    result
}

fn decode_gpu_records(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<WorldSdfEcsSampleValue>, WorldSdfEcsGpuError> {
    let expected = count
        .checked_mul(16)
        .ok_or(WorldSdfEcsGpuError::ArithmeticOverflow)?;
    if bytes.len() != expected || !bytes.chunks_exact(16).remainder().is_empty() {
        return Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: count });
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| WorldSdfEcsGpuError::AllocationFailed)?;
    for (index, record) in bytes.chunks_exact(16).enumerate() {
        if record[8..16] != [0; 8] {
            return Err(WorldSdfEcsGpuError::InvalidGpuRecord { index });
        }
        let status = u32::from_le_bytes(record[0..4].try_into().unwrap());
        let value = i32::from_le_bytes(record[4..8].try_into().unwrap());
        values.push(match status {
            0 if value == 0 => WorldSdfEcsSampleValue::Unknown,
            1 if (i16::MIN as i32..=i16::MAX as i32).contains(&value) => {
                WorldSdfEcsSampleValue::Value(value as i16)
            }
            _ => return Err(WorldSdfEcsGpuError::InvalidGpuRecord { index }),
        });
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_ecs::{
        component_hooks::{ComponentHooks, HookContext},
        observer::LifecycleEvent,
    };
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn request(id: u64) -> WorldSdfEcsRequest {
        WorldSdfEcsRequest {
            voxel: [0; 3],
            mip: 0,
            request_id: id,
        }
    }

    fn publish(
        world: &mut World,
        value: i16,
    ) -> Result<WorldSdfEcsSampleReport, WorldSdfEcsGpuError> {
        let requests = collect_requests(world, 8, 2)?;
        let values = vec![WorldSdfEcsSampleValue::Value(value); requests.len()];
        publish_results(world, &requests, Ok(values), 8, 2)
    }

    fn read(world: &World, entity: Entity) -> Option<(u64, WorldSdfEcsSampleValue)> {
        world.get::<WorldSdfEcsSample>(entity)?.read().unwrap()
    }

    #[test]
    fn add_hook_panic_cannot_publish_a_prefix_and_retry_commits_every_value() {
        let mut world = World::new();
        let first = world.spawn(request(1));
        let second = world.spawn(request(2));
        let third = world.spawn(request(3));
        world.register_component_hooks::<WorldSdfEcsSample>(ComponentHooks::new().with_on_add(
            |ctx| {
                let requests = collect_requests(ctx.world, 8, 2).unwrap();
                for (entity, _) in &requests {
                    assert_eq!(read(ctx.world, *entity), None);
                }
                if ctx
                    .world
                    .get::<WorldSdfEcsRequest>(ctx.entity)
                    .unwrap()
                    .request_id
                    == 2
                {
                    panic!("regression: panic after preparing the second target");
                }
            },
        ));
        assert!(catch_unwind(AssertUnwindSafe(|| publish(&mut world, 7))).is_err());
        assert!(world.has::<WorldSdfEcsSample>(first));
        assert!(world.has::<WorldSdfEcsSample>(second));
        assert!(!world.has::<WorldSdfEcsSample>(third));
        for entity in [first, second, third] {
            assert_eq!(read(&world, entity), None);
        }
        world.register_component_hooks::<WorldSdfEcsSample>(ComponentHooks::new());
        assert_eq!(publish(&mut world, 8).unwrap().sampled_entities, 3);
        for (entity, id) in [(first, 1), (second, 2), (third, 3)] {
            assert_eq!(
                read(&world, entity),
                Some((id, WorldSdfEcsSampleValue::Value(8)))
            );
        }
    }

    #[test]
    fn insert_observer_panic_preserves_old_batch_and_never_exposes_new_values() {
        let mut world = World::new();
        let old = world.spawn(request(1));
        publish(&mut world, 11).unwrap();
        let new = world.spawn(request(2));
        world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Insert, move |ctx| {
            assert_eq!(
                read(ctx.world, old),
                Some((1, WorldSdfEcsSampleValue::Value(11)))
            );
            assert_eq!(read(ctx.world, new), None);
            panic!("regression: observer panic after structural insertion");
        });
        assert!(catch_unwind(AssertUnwindSafe(|| publish(&mut world, 22))).is_err());
        assert_eq!(
            read(&world, old),
            Some((1, WorldSdfEcsSampleValue::Value(11)))
        );
        assert_eq!(read(&world, new), None);
        // The view is now resident: later batches are non-structural and do
        // not rerun structural hooks/observers merely because the GPU updated.
        publish(&mut world, 33).unwrap();
        assert_eq!(
            read(&world, old),
            Some((1, WorldSdfEcsSampleValue::Value(33)))
        );
        assert_eq!(
            read(&world, new),
            Some((2, WorldSdfEcsSampleValue::Value(33)))
        );
    }

    #[test]
    fn callback_despawn_and_recycle_of_later_entity_rejects_the_whole_batch() {
        let mut world = World::new();
        let first = world.spawn(request(1));
        let later = world.spawn(request(2));
        world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Add, move |ctx| {
            if ctx.entity == first {
                assert!(ctx.world.despawn(later));
                let recycled = ctx.world.spawn(request(2));
                assert_ne!(recycled, later);
            }
        });
        assert_eq!(
            publish(&mut world, 8),
            Err(WorldSdfEcsGpuError::EntityUnavailable(later))
        );
        assert_eq!(read(&world, first), None);
    }

    fn corrupt_request(ctx: HookContext<'_>) {
        let first = collect_requests(ctx.world, 8, 2).unwrap()[0].0;
        // Keep request_id unchanged: compare the entire request, not just id.
        ctx.world
            .get_mut::<WorldSdfEcsRequest>(first)
            .unwrap()
            .voxel = [7; 3];
    }

    #[test]
    fn last_callback_cannot_change_an_earlier_request_or_result_view() {
        let mut world = World::new();
        let first = world.spawn(request(1));
        publish(&mut world, 11).unwrap();
        world.spawn(request(2));
        world.register_component_hooks::<WorldSdfEcsSample>(
            ComponentHooks::new().with_on_insert(corrupt_request),
        );
        assert_eq!(
            publish(&mut world, 22),
            Err(WorldSdfEcsGpuError::RequestChanged(first))
        );
        assert_eq!(
            read(&world, first),
            Some((1, WorldSdfEcsSampleValue::Value(11)))
        );

        world.register_component_hooks::<WorldSdfEcsSample>(ComponentHooks::new());
        publish(&mut world, 33).unwrap();
        world.spawn(request(3));
        let observer = world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Insert, move |ctx| {
            assert!(ctx.world.remove::<WorldSdfEcsSample>(first));
        });
        assert_eq!(
            publish(&mut world, 44),
            Err(WorldSdfEcsGpuError::ResultTargetChanged(first))
        );
        // The callback's explicit removal remains; the commit cell did not move.
        let publication = world.resource::<Publication>();
        assert!(publication
            .0
            .read()
            .unwrap()
            .iter()
            .all(|record| record.2 == WorldSdfEcsSampleValue::Value(33)));
        world.remove_observer(observer);
        publish(&mut world, 55).unwrap();
        assert_eq!(
            read(&world, first),
            Some((1, WorldSdfEcsSampleValue::Value(55)))
        );
    }

    #[test]
    fn membership_growth_capacity_and_mip_changes_after_hooks_fail_closed() {
        for mode in 0..3 {
            let mut world = World::new();
            let first = world.spawn(request(1));
            publish(&mut world, 11).unwrap();
            world.spawn(request(2));
            world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Add, move |ctx| match mode {
                0 => {
                    ctx.world.spawn(request(3));
                }
                1 => {
                    for id in 3..10 {
                        ctx.world.spawn(request(id));
                    }
                }
                _ => {
                    ctx.world.get_mut::<WorldSdfEcsRequest>(first).unwrap().mip = 2;
                }
            });
            let error = publish(&mut world, 22).unwrap_err();
            assert!(match mode {
                0 => error == WorldSdfEcsGpuError::RequestBatchChanged,
                1 => matches!(error, WorldSdfEcsGpuError::RequestCapacityExceeded { .. }),
                _ => error == WorldSdfEcsGpuError::RequestChanged(first),
            });
            assert_eq!(
                read(&world, first),
                Some((1, WorldSdfEcsSampleValue::Value(11)))
            );
        }
    }

    #[test]
    fn replacing_world_or_private_owner_during_callback_never_commits() {
        for replace_world in [false, true] {
            let mut world = World::new();
            let first = world.spawn(request(1));
            publish(&mut world, 11).unwrap();
            let detached = world.get::<WorldSdfEcsSample>(first).unwrap().clone();
            world.spawn(request(2));
            world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Insert, move |ctx| {
                if replace_world {
                    *ctx.world = World::new();
                } else {
                    ctx.world.insert_resource(Publication::default());
                }
            });
            assert_eq!(
                publish(&mut world, 22),
                Err(WorldSdfEcsGpuError::PublicationChanged)
            );
            assert_eq!(
                detached.read().unwrap(),
                Some((1, WorldSdfEcsSampleValue::Value(11)))
            );
        }
    }

    #[test]
    fn required_component_hook_panic_does_not_publish() {
        #[derive(Default)]
        struct Required;
        impl Component for Required {}
        let mut world = World::new();
        world.spawn(request(1));
        world.register_required_component::<WorldSdfEcsSample, Required>();
        world.register_component_hooks::<Required>(
            ComponentHooks::new().with_on_add(|_| panic!("regression: required hook panic")),
        );
        assert!(catch_unwind(AssertUnwindSafe(|| publish(&mut world, 22))).is_err());
        assert!(world.resource::<Publication>().0.read().unwrap().is_empty());
    }

    #[test]
    fn all_readback_errors_and_late_abi_corruption_preserve_previous_results() {
        let mut world = World::new();
        let first = world.spawn(request(1));
        let second = world.spawn(request(2));
        publish(&mut world, 11).unwrap();
        let requests = collect_requests(&mut world, 8, 2).unwrap();
        for error in [
            WorldSdfEcsGpuError::ReadbackPoll,
            WorldSdfEcsGpuError::ReadbackCallback,
            WorldSdfEcsGpuError::ReadbackMap,
            WorldSdfEcsGpuError::ArithmeticOverflow,
            WorldSdfEcsGpuError::AllocationFailed,
        ] {
            let expected = error.to_string();
            assert_eq!(
                publish_results(&mut world, &requests, Err(error), 8, 2)
                    .unwrap_err()
                    .to_string(),
                expected
            );
            assert_eq!(
                read(&world, first),
                Some((1, WorldSdfEcsSampleValue::Value(11)))
            );
            assert_eq!(
                read(&world, second),
                Some((2, WorldSdfEcsSampleValue::Value(11)))
            );
        }
        let bytes = [record(1, 22, [0; 8]), record(2, 22, [0; 8])].concat();
        assert_eq!(
            publish_results(&mut world, &requests, decode_gpu_records(&bytes, 2), 8, 2),
            Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: 1 })
        );
        for count in [1, 3] {
            assert_eq!(
                publish_results(
                    &mut world,
                    &requests,
                    Ok(vec![WorldSdfEcsSampleValue::Value(22); count]),
                    8,
                    2
                ),
                Err(WorldSdfEcsGpuError::ResultCountMismatch {
                    expected: 2,
                    actual: count
                })
            );
        }
        assert_eq!(
            read(&world, first),
            Some((1, WorldSdfEcsSampleValue::Value(11)))
        );
        assert_eq!(
            read(&world, second),
            Some((2, WorldSdfEcsSampleValue::Value(11)))
        );
    }

    #[test]
    fn preflight_rejects_stale_targets_without_installing_any_views() {
        for mode in 0..4 {
            let mut world = World::new();
            let first = world.spawn(request(1));
            let later = world.spawn(request(2));
            let requests = collect_requests(&mut world, 8, 2).unwrap();
            match mode {
                0 => {
                    world.despawn(later);
                }
                1 => {
                    world.remove::<WorldSdfEcsRequest>(later);
                }
                2 => {
                    world
                        .get_mut::<WorldSdfEcsRequest>(later)
                        .unwrap()
                        .request_id = 3;
                }
                _ => {
                    world.spawn(request(3));
                }
            }
            assert!(publish_results(
                &mut world,
                &requests,
                Ok(vec![WorldSdfEcsSampleValue::Value(22); 2]),
                8,
                2,
            )
            .is_err());
            assert!(!world.has::<WorldSdfEcsSample>(first));
            assert!(world.get_resource::<Publication>().is_none());
        }
    }

    #[test]
    fn cloned_view_with_wrong_entity_cannot_survive_final_validation() {
        let mut world = World::new();
        let first = world.spawn(request(1));
        let second = world.spawn(request(2));
        publish(&mut world, 11).unwrap();
        world.spawn(request(3));
        world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Add, move |ctx| {
            let wrong = ctx.world.get::<WorldSdfEcsSample>(second).unwrap().clone();
            ctx.world.insert(first, wrong);
        });
        assert_eq!(
            publish(&mut world, 22),
            Err(WorldSdfEcsGpuError::ResultTargetChanged(first))
        );
        assert!(world
            .resource::<Publication>()
            .0
            .read()
            .unwrap()
            .iter()
            .all(|record| record.2 == WorldSdfEcsSampleValue::Value(11)));
    }

    #[test]
    fn poisoned_publication_is_an_error_not_unknown_or_partial_success() {
        let mut world = World::new();
        let entity = world.spawn(request(1));
        publish(&mut world, 11).unwrap();
        let publication = world.resource::<Publication>().clone();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let _guard = publication.0.write().unwrap();
            panic!("regression: poison private commit lock");
        }))
        .is_err());
        assert_eq!(
            publish(&mut world, 22),
            Err(WorldSdfEcsGpuError::PublicationPoisoned)
        );
        assert_eq!(
            world.get::<WorldSdfEcsSample>(entity).unwrap().read(),
            Err(WorldSdfEcsGpuError::PublicationPoisoned)
        );
        // Inspect only in the test: production never silently clears poison.
        assert_eq!(
            publication.0.read().unwrap_err().into_inner()[0].2,
            WorldSdfEcsSampleValue::Value(11)
        );
    }

    #[test]
    fn nonstructural_updates_notify_changed_observers_after_complete_commit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut world = World::new();
        let first = world.spawn(request(1));
        let second = world.spawn(request(2));
        publish(&mut world, 11).unwrap();
        // Existing views must not fire structural observers on another batch.
        world.observe::<WorldSdfEcsSample, _>(LifecycleEvent::Insert, |_| {
            panic!("resident result updates must be nonstructural")
        });
        let deliveries = Arc::new(AtomicUsize::new(0));
        let observed = deliveries.clone();
        world.observe_changed::<WorldSdfEcsSample, _>(move |ctx| {
            assert_eq!(ctx.entities, &[first, second]);
            for (entity, id) in [(first, 1), (second, 2)] {
                assert_eq!(
                    read(ctx.world, entity),
                    Some((id, WorldSdfEcsSampleValue::Value(22)))
                );
            }
            observed.fetch_add(1, Ordering::SeqCst);
        });
        publish(&mut world, 22).unwrap();
        assert_eq!(deliveries.load(Ordering::SeqCst), 0);
        assert_eq!(world.flush_changed_observers(), 1);
        assert_eq!(deliveries.load(Ordering::SeqCst), 1);
        assert_eq!(world.flush_changed_observers(), 0);
    }

    fn record(status: u32, value: i32, reserved: [u8; 8]) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[0..4].copy_from_slice(&status.to_le_bytes());
        bytes[4..8].copy_from_slice(&value.to_le_bytes());
        bytes[8..16].copy_from_slice(&reserved);
        bytes
    }

    #[test]
    fn requests_are_collected_in_entity_order() {
        let mut world = World::new();
        let first = world.spawn(WorldSdfEcsRequest {
            voxel: [2, 0, 0],
            mip: 0,
            request_id: 2,
        });
        let second = world.spawn(WorldSdfEcsRequest {
            voxel: [1, 0, 0],
            mip: 0,
            request_id: 1,
        });
        let requests = collect_requests(&mut world, 2, 1).unwrap();
        assert_eq!(requests[0].0, first);
        assert_eq!(requests[1].0, second);
    }

    #[test]
    fn capacity_and_mip_are_rejected_before_dispatch() {
        let mut world = World::new();
        world.spawn(WorldSdfEcsRequest {
            voxel: [0, 0, 0],
            mip: 3,
            request_id: 7,
        });
        assert_eq!(
            collect_requests(&mut world, 1, 2),
            Err(WorldSdfEcsGpuError::InvalidRequestMip { index: 0, mip: 3 })
        );
        let mut world = World::new();
        world.spawn(WorldSdfEcsRequest {
            voxel: [0, 0, 0],
            mip: 0,
            request_id: 1,
        });
        world.spawn(WorldSdfEcsRequest {
            voxel: [1, 0, 0],
            mip: 0,
            request_id: 2,
        });
        assert_eq!(
            collect_requests(&mut world, 1, 1),
            Err(WorldSdfEcsGpuError::RequestCapacityExceeded {
                required: 2,
                capacity: 1
            })
        );
    }

    #[test]
    fn gpu_abi_decodes_extremes_and_unknown_but_rejects_malformed_records() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&record(1, i16::MIN as i32, [0; 8]));
        bytes.extend_from_slice(&record(1, i16::MAX as i32, [0; 8]));
        bytes.extend_from_slice(&record(0, 0, [0; 8]));
        assert_eq!(
            decode_gpu_records(&bytes, 3).unwrap(),
            vec![
                WorldSdfEcsSampleValue::Value(i16::MIN),
                WorldSdfEcsSampleValue::Value(i16::MAX),
                WorldSdfEcsSampleValue::Unknown,
            ]
        );

        let mut bad_status = record(2, 0, [0; 8]);
        assert!(matches!(
            decode_gpu_records(&bad_status, 1),
            Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: 0 })
        ));
        bad_status = record(1, i16::MAX as i32 + 1, [0; 8]);
        assert!(matches!(
            decode_gpu_records(&bad_status, 1),
            Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: 0 })
        ));
        assert!(matches!(
            decode_gpu_records(&record(0, 1, [0; 8]), 1),
            Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: 0 })
        ));
        assert!(matches!(
            decode_gpu_records(&record(1, 1, [1; 8]), 1),
            Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: 0 })
        ));
        assert!(matches!(
            decode_gpu_records(&bytes, 2),
            Err(WorldSdfEcsGpuError::InvalidGpuRecord { index: 2 })
        ));
    }

    #[test]
    fn empty_and_invalid_configurations_fail_before_gpu_creation() {
        let base = WorldSdfEcsGpuConfig {
            focus: WorldSdfFocusConfig::new([0; 3], 1, 1, [0; 3]).unwrap(),
            clipmap: WorldSdfClipmapConfig::new(
                prism_world_residency::SdfClipmapConfig::new(1, 1, 1).unwrap(),
                9,
                1 << 20,
            )
            .unwrap(),
            max_queries: 1,
            max_upload_bytes: 1 << 20,
        };
        assert_eq!(validate_config(base), Ok(()));
        assert_eq!(
            validate_config(WorldSdfEcsGpuConfig {
                max_queries: 0,
                ..base
            }),
            Err(WorldSdfEcsGpuError::InvalidConfiguration)
        );
        assert_eq!(
            validate_config(WorldSdfEcsGpuConfig {
                max_upload_bytes: 0,
                ..base
            }),
            Err(WorldSdfEcsGpuError::InvalidConfiguration)
        );
    }
}
