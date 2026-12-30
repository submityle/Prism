//! Multi-slot decoded-chunk cache: retention, eviction, admission, and join.
//!
//! The tests pin the four properties the cache promises.
//!
//! Retention: chunks accessed interleaved stay warm, so a set of chunks smaller
//! than the slot budget costs one decode each regardless of delivery order.
//!
//! Eviction: once the slot budget is exceeded the least recently used chunk goes
//! first, which makes the retained set a pure function of the access sequence, so
//! two independent runs report identical numbers.
//!
//! Admission: every ceiling — slots, bytes, one decode, waiters — is checked
//! before any state change, so a refused request leaves the cache and the
//! range-read counters exactly as they were.
//!
//! Join: concurrent requests for one chunk perform one decode and observe its
//! identical bytes, or its identical error when that one decode fails.

extern crate alloc;

use alloc::sync::Arc;
use alloc::vec::Vec;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Barrier, Condvar, Mutex};
use std::time::{Duration, Instant};

#[path = "stream_backpressure.rs"]
mod stream_backpressure;

use prism_asset::StableGuid;
use prism_asset_container::{
    BlockCodec, BlockDecodeBackend, BlockDecodePath, BlockDecodeReport, BlockDecodeRequest,
    ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerError, ContainerReadBudget,
    ContainerWriter, CpuBlockDecodeBackend, MmapRangeSource, MmapV2DirectoryView,
    PayloadCacheLimits, PayloadCacheStats, PayloadDeliveryStats, PayloadKind,
};

/// The writer's block granularity for `BlockDeflate` chunks.
const BLOCK: usize = 64 * 1024;

/// Upper bound on any wait inside these tests, so a broken cache fails instead
/// of hanging the suite.
const PATIENCE: Duration = Duration::from_secs(10);

/// Compressible filler, so a `Deflate` or `BlockDeflate` chunk really decodes
/// instead of being borrowed as a raw block.
fn filler(len: usize, byte: u8) -> Vec<u8> {
    vec![byte; len]
}

/// Plans one chunk per entry by capping the chunk size at a single entry.
fn planned_container(entries: &[(StableGuid, Vec<u8>)], codec: Codec) -> Vec<u8> {
    let chunk_size = entries.first().map_or(1, |(_, bytes)| {
        u64::try_from(bytes.len()).unwrap_or(u64::MAX)
    });
    let max_chunks = entries.len();
    let policy = ChunkPolicy {
        max_chunk_size: chunk_size,
        chunk_alignment: 64,
        max_chunks,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(entries.iter().map(|(guid, bytes)| ChunkInput {
            guid: *guid,
            size: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            alignment: 1,
            dependencies: vec![],
            priority: 0,
        }))
        .expect("one chunk per entry");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(*guid, bytes.clone()).expect("raw entry");
    }
    writer
        .finish_with_chunk_compression(&plan, policy.chunk_alignment, codec)
        .expect("v2 container")
}

/// Removes the temporary container on drop so a failed assertion cannot leak
/// files between runs.
struct TempContainer {
    path: PathBuf,
}

impl TempContainer {
    fn write(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "prism-payload-cache-{}-{}.prism",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).expect("write temporary container");
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempContainer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Opens the validated directory view over a read-only mapping.
fn open_view(path: &std::path::Path, budget: &ContainerReadBudget) -> MmapV2DirectoryView {
    MmapV2DirectoryView::from_source(
        Arc::new(MmapRangeSource::open(path).expect("read-only mapping")),
        budget.clone(),
    )
    .expect("validated directory view")
}

/// A `Deflate` container of `count` chunks, one entry each.
///
/// Returns the container, the GUIDs in chunk order, and the expected body of
/// each chunk.
fn deflate_chunks(
    prefix: &str,
    count: usize,
    body_len: usize,
) -> (TempContainer, Vec<StableGuid>, Vec<Vec<u8>>) {
    let guids: Vec<StableGuid> = (0..count)
        .map(|index| StableGuid::from_path(&format!("{prefix}/{index}.bin")))
        .collect();
    let bodies: Vec<Vec<u8>> = (0..count)
        .map(|index| {
            filler(
                body_len,
                0x11_u8.saturating_mul(u8::try_from(index + 1).unwrap_or(1)),
            )
        })
        .collect();
    let entries: Vec<(StableGuid, Vec<u8>)> =
        guids.iter().copied().zip(bodies.iter().cloned()).collect();
    let file = TempContainer::write(&planned_container(&entries, Codec::Deflate));
    (file, guids, bodies)
}

/// Delivers every index in `order`, checking each payload is the shared bytes of
/// its own chunk.
fn deliver_all(
    view: &MmapV2DirectoryView,
    guids: &[StableGuid],
    bodies: &[Vec<u8>],
    order: &[usize],
) {
    for index in order {
        let payload = view.entry_payload(guids[*index]).expect("shared delivery");
        assert_eq!(
            payload.kind(),
            PayloadKind::Shared,
            "a compressed entry must be served from a decoded chunk"
        );
        assert_eq!(
            payload.as_bytes(),
            bodies[*index].as_slice(),
            "chunk {index} must deliver its own bytes"
        );
    }
}

/// Waits until `predicate` holds, polling for at most `timeout`.
fn wait_for<F: FnMut() -> bool>(mut predicate: F, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if predicate() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Names the `Result` of one delivery without borrowing the payload bytes.
type Delivery = Result<Vec<u8>, ContainerError>;

/// Chunks accessed interleaved stay warm while the slot budget holds them.
#[test]
fn interleaved_chunks_stay_cached_within_the_slot_budget() {
    let (file, guids, bodies) = deflate_chunks("cache/warm", 3, 4096);
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view")
        .with_payload_cache_limits(PayloadCacheLimits::new(4, 1 << 20, 1 << 20, 8));

    // One chunk per entry, so three distinct chunks are in play. The planner
    // assigns chunk ordinals in its own order, so the mapping is read back
    // instead of assumed.
    assert_eq!(view.info().chunk_count, 3);
    let chunks = chunk_ids(&view, &guids);
    assert_eq!(
        unique(&chunks),
        3,
        "each entry must live in its own chunk: {chunks:?}"
    );

    deliver_all(&view, &guids, &bodies, &[0, 1, 2]);
    let first = view.payload_delivery_stats();
    assert_eq!(first.chunk_decodes, 3, "one decode per distinct chunk");
    assert_eq!(first.chunk_cache_hits, 0);
    assert_eq!(first.shared_slices, 3);

    let reads_after_first = source.range_read_count();
    let bytes_after_first = source.range_read_bytes();

    // Second pass in a different order: every chunk is still resident, so no
    // decode and no mapping read may happen.
    deliver_all(&view, &guids, &bodies, &[2, 0, 1]);
    let second = view.payload_delivery_stats();
    assert_eq!(second.chunk_decodes, 3, "no chunk is decoded twice");
    assert_eq!(
        second.chunk_cache_hits, 3,
        "the second pass hits every slot"
    );
    assert_eq!(second.shared_slices, 6);
    assert_eq!(
        source.range_read_count(),
        reads_after_first,
        "a cache hit must not read the mapping"
    );
    assert_eq!(source.range_read_bytes(), bytes_after_first);

    let cache = view.payload_cache_stats();
    assert_eq!(cache.cached_chunks, 3);
    assert_eq!(cache.cached_bytes, 3 * 4096);
    assert_eq!(cache.evictions, 0);
    assert_eq!(cache.waiters, 0);
    // Least recently used first: the second pass ended on the chunk of entry 1.
    assert_eq!(
        cache.cached_chunk_ids,
        vec![chunks[2], chunks[0], chunks[1]]
    );
    assert_eq!(
        view.payload_cache_limits(),
        PayloadCacheLimits::new(4, 1 << 20, 1 << 20, 8)
    );
}

/// One run of a fixed access sequence over a fresh view.
fn lru_run(
    file: &std::path::Path,
    guids: &[StableGuid],
    bodies: &[Vec<u8>],
) -> (PayloadDeliveryStats, PayloadCacheStats, Vec<u32>) {
    let budget = ContainerReadBudget::default();
    let view = open_view(file, &budget).with_payload_cache_limits(PayloadCacheLimits::new(
        2,
        1 << 20,
        1 << 20,
        8,
    ));
    let chunks = chunk_ids(&view, guids);
    deliver_all(&view, guids, bodies, &[0, 1, 2, 0, 3]);
    (
        view.payload_delivery_stats(),
        view.payload_cache_stats(),
        chunks,
    )
}

/// Returns the chunk ordinal that owns each GUID, in `guids` order.
fn chunk_ids(view: &MmapV2DirectoryView, guids: &[StableGuid]) -> Vec<u32> {
    guids
        .iter()
        .map(|guid| view.entry(*guid).expect("entry metadata").chunk_id)
        .collect()
}

/// Counts the distinct values in `ids`.
fn unique(ids: &[u32]) -> usize {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    sorted.len()
}

/// Exceeding the slot budget evicts the least recently used chunk, always.
#[test]
fn slot_budget_evicts_the_least_recently_used_chunk() {
    let (file, guids, bodies) = deflate_chunks("cache/lru", 4, 4096);
    assert_eq!(view_chunk_count(&file), 4);

    // 0 and 1 fill both slots, 2 evicts 0, the second touch of 0 evicts 1, and 3
    // evicts 2, so the survivors are the two most recently used chunks.
    let (first_delivery, first_cache, chunks) = lru_run(file.path(), &guids, &bodies);
    assert_eq!(
        unique(&chunks),
        4,
        "each entry must own a chunk: {chunks:?}"
    );
    assert_eq!(
        first_delivery.chunk_decodes, 5,
        "every evicted chunk decodes again"
    );
    assert_eq!(first_delivery.chunk_cache_hits, 0);
    assert_eq!(first_cache.cached_chunk_ids, vec![chunks[0], chunks[3]]);
    assert_eq!(first_cache.cached_chunks, 2);
    assert_eq!(first_cache.cached_bytes, 2 * 4096);
    assert_eq!(first_cache.evictions, 3);

    // The same sequence over another fresh view must report the same numbers:
    // that is what deterministic eviction means, since no hash order, timing, or
    // thread identity can influence which chunks survive.
    let (second_delivery, second_cache, second_chunks) = lru_run(file.path(), &guids, &bodies);
    assert_eq!(chunks, second_chunks);
    assert_eq!(first_delivery, second_delivery);
    assert_eq!(first_cache, second_cache);
}

/// Returns the chunk count of the container at `file`.
fn view_chunk_count(file: &TempContainer) -> u32 {
    let budget = ContainerReadBudget::default();
    open_view(file.path(), &budget).info().chunk_count
}

/// Every ceiling refuses one unit below its requirement without touching state.
#[test]
fn each_cache_ceiling_fails_closed() {
    let body_len = 4096;
    let (file, guids, _bodies) = deflate_chunks("cache/budget", 1, body_len);
    let guid = guids[0];
    let body = u64::try_from(body_len).unwrap_or(u64::MAX);
    let cases = [
        // Slot budget one below the one chunk this delivery needs.
        (
            PayloadCacheLimits::new(0, 1 << 20, 1 << 20, 8),
            "payload cache chunks",
        ),
        // Byte budget one below the one chunk this delivery needs.
        (
            PayloadCacheLimits::new(4, body - 1, 1 << 20, 8),
            "payload cache bytes",
        ),
        // Single-decode budget one below the one chunk this delivery needs.
        (
            PayloadCacheLimits::new(4, 1 << 20, body - 1, 8),
            "payload decode bytes",
        ),
    ];
    for (limits, expected) in cases {
        let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
        let budget = ContainerReadBudget::default();
        let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
            .expect("validated directory view")
            .with_payload_cache_limits(limits);
        let reads_before = source.range_read_count();
        let bytes_before = source.range_read_bytes();

        let refused = view.entry_payload(guid);
        assert!(
            matches!(&refused, Err(ContainerError::ResourceLimit { .. })),
            "expected a resource limit, got {refused:?}"
        );
        if let Err(ContainerError::ResourceLimit {
            resource,
            requested,
            limit,
        }) = refused
        {
            assert_eq!(resource, expected);
            assert!(requested > limit, "{requested} must exceed {limit}");
        }

        // Nothing was evicted, nothing was partially installed, nothing was read.
        assert_eq!(
            view.payload_delivery_stats(),
            PayloadDeliveryStats::default()
        );
        assert_eq!(view.payload_cache_stats(), PayloadCacheStats::default());
        assert_eq!(
            source.range_read_count(),
            reads_before,
            "a refused request must not read the mapping"
        );
        assert_eq!(source.range_read_bytes(), bytes_before);
    }
}

/// Backend that holds its block decode until the test releases it, and can
/// return a well-formed report over bytes it never wrote.
struct GateBackend {
    entered: Mutex<u32>,
    entered_signal: Condvar,
    release: Mutex<bool>,
    released_signal: Condvar,
    corrupt: bool,
}

impl GateBackend {
    fn new(corrupt: bool) -> Self {
        Self {
            entered: Mutex::new(0),
            entered_signal: Condvar::new(),
            release: Mutex::new(false),
            released_signal: Condvar::new(),
            corrupt,
        }
    }

    /// Locks `mutex`, recovering from a poisoned lock instead of panicking.
    fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        match mutex.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Waits until at least `expected` block decodes have entered.
    fn wait_until_entered(&self, expected: u32, timeout: Duration) -> bool {
        let mut entered = Self::lock(&self.entered);
        let deadline = Instant::now() + timeout;
        loop {
            if *entered >= expected {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            entered = match self.entered_signal.wait_timeout(entered, remaining) {
                Ok((guard, _)) => guard,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }

    /// Lets every blocked block decode proceed.
    fn release(&self) {
        *Self::lock(&self.release) = true;
        self.released_signal.notify_all();
    }
}

impl BlockDecodeBackend for GateBackend {
    fn decode_block(
        &self,
        request: BlockDecodeRequest<'_>,
        output: &mut [u8],
    ) -> Result<BlockDecodeReport, ContainerError> {
        {
            let mut entered = Self::lock(&self.entered);
            *entered = entered.saturating_add(1);
            self.entered_signal.notify_all();
        }
        {
            let mut released = Self::lock(&self.release);
            let deadline = Instant::now() + PATIENCE;
            while !*released {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let remaining = deadline.saturating_duration_since(now);
                released = match self.released_signal.wait_timeout(released, remaining) {
                    Ok((guard, _)) => guard,
                    Err(poisoned) => poisoned.into_inner().0,
                };
            }
        }
        let stored = u64::try_from(request.stored.len()).unwrap_or(u64::MAX);
        if self.corrupt {
            // A valid report over bytes that were never written: the chunk
            // checksum must reject the result.
            let path = match request.codec {
                BlockCodec::Raw => BlockDecodePath::Raw,
                BlockCodec::Deflate => BlockDecodePath::CpuDeflate,
            };
            return Ok(BlockDecodeReport {
                path,
                gpu_attempted: false,
                compressed_bytes: stored,
                uncompressed_bytes: request.raw_len,
            });
        }
        CpuBlockDecodeBackend.decode_block(request, output)
    }
}

/// Opens a gated single-block `BlockDeflate` container.
fn gated_container(prefix: &str, byte: u8) -> (TempContainer, StableGuid, Vec<u8>) {
    let guid = StableGuid::from_path(prefix);
    let body = filler(BLOCK, byte);
    let file = TempContainer::write(&planned_container(
        &[(guid, body.clone())],
        Codec::BlockDeflate,
    ));
    (file, guid, body)
}

/// Runs `threads` deliveries of one GUID after a common start barrier.
fn race_deliveries(
    view: Arc<MmapV2DirectoryView>,
    backend: Arc<GateBackend>,
    guid: StableGuid,
    threads: usize,
) -> Vec<Delivery> {
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::new();
    for _ in 0..threads {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            view.entry_payload_with_backend(guid, backend.as_ref())
                .map(|payload| payload.as_bytes().to_vec())
        }));
    }
    let mut deliveries = Vec::new();
    for handle in handles {
        deliveries.push(handle.join().expect("thread finished"));
    }
    deliveries
}

/// Concurrent requests for one chunk perform one decode and share its bytes.
#[test]
fn concurrent_requests_join_one_decode() {
    let (file, guid, body) = gated_container("cache/join.bin", 0x00);
    let budget = ContainerReadBudget::default();
    let view = Arc::new(open_view(file.path(), &budget));
    let backend = Arc::new(GateBackend::new(false));
    let threads = 4;

    let race = {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        std::thread::spawn(move || race_deliveries(view, backend, guid, threads))
    };

    // Every request but the leader must be parked on the one in-flight decode.
    let joined = wait_for(
        || view.payload_cache_stats().waiters == threads as u32 - 1,
        PATIENCE,
    );
    let entered = backend.wait_until_entered(1, PATIENCE);
    backend.release();
    assert!(
        joined,
        "the peers must join the in-flight decode, saw {:?}",
        view.payload_cache_stats()
    );
    assert!(entered, "the leader must decode at least one block");

    let deliveries = race.join().expect("race finished");
    assert_eq!(deliveries.len(), threads);
    for delivery in &deliveries {
        let bytes = delivery.as_ref().expect("shared delivery");
        assert_eq!(bytes.as_slice(), body.as_slice());
    }
    let stats = view.payload_delivery_stats();
    assert_eq!(
        stats.chunk_decodes, 1,
        "one decode serves every concurrent request"
    );
    assert_eq!(stats.chunk_cache_hits, threads as u64 - 1);
    assert_eq!(stats.shared_slices, threads as u64);
    let cache = view.payload_cache_stats();
    assert_eq!(cache.waiters, 0);
    assert_eq!(cache.cached_chunks, 1);
    assert_eq!(cache.cached_bytes, BLOCK as u64);
    assert_eq!(cache.evictions, 0);
}

/// A failed decode fails every waiting request with that same error, once.
#[test]
fn concurrent_requests_share_one_failed_decode() {
    // A non-zero body cannot match the untouched output buffer, so the failure
    // is the chunk checksum rather than a decode-report rejection.
    let (file, guid, _body) = gated_container("cache/join-fail.bin", 0xAA);
    let budget = ContainerReadBudget::default();
    let view = Arc::new(open_view(file.path(), &budget));
    let backend = Arc::new(GateBackend::new(true));
    let threads = 4;

    let race = {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        std::thread::spawn(move || race_deliveries(view, backend, guid, threads))
    };

    let joined = wait_for(
        || view.payload_cache_stats().waiters == threads as u32 - 1,
        PATIENCE,
    );
    backend.release();
    assert!(
        joined,
        "the peers must join the in-flight decode, saw {:?}",
        view.payload_cache_stats()
    );

    let deliveries = race.join().expect("race finished");
    assert_eq!(deliveries.len(), threads);
    for delivery in &deliveries {
        assert!(
            matches!(delivery, Err(ContainerError::HashMismatch)),
            "every request must inherit the one failure, got {delivery:?}"
        );
    }
    let stats = view.payload_delivery_stats();
    assert_eq!(stats.chunk_decodes, 1, "a failure is still one attempt");
    assert_eq!(stats.chunk_cache_hits, 0);
    assert_eq!(stats.shared_slices, 0);
    let cache = view.payload_cache_stats();
    assert_eq!(cache.waiters, 0);
    assert_eq!(cache.cached_bytes, 0, "a failed chunk retains no bytes");
    assert_eq!(cache.evictions, 0);
}

/// A request that would exceed the waiter budget is refused, not queued.
#[test]
fn waiter_budget_fails_closed() {
    let (file, guid, body) = gated_container("cache/waiters.bin", 0x00);
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = Arc::new(
        MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
            .expect("validated directory view")
            .with_payload_cache_limits(PayloadCacheLimits::new(4, 1 << 20, 1 << 20, 0)),
    );
    let backend = Arc::new(GateBackend::new(false));

    let leader = {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        std::thread::spawn(move || {
            view.entry_payload_with_backend(guid, backend.as_ref())
                .map(|payload| payload.as_bytes().to_vec())
        })
    };
    assert!(
        backend.wait_until_entered(1, PATIENCE),
        "the leader must reach its block decode"
    );

    // The leader already read the mapping, so any further read is the refused
    // request's doing and would show up below.
    let reads_before = source.range_read_count();
    let bytes_before = source.range_read_bytes();
    let refused = view.entry_payload_with_backend(guid, backend.as_ref());
    let reads_after = source.range_read_count();
    let bytes_after = source.range_read_bytes();
    backend.release();

    let delivered = leader
        .join()
        .expect("leader finished")
        .expect("shared delivery");
    assert_eq!(delivered.as_slice(), body.as_slice());

    assert!(
        matches!(&refused, Err(ContainerError::ResourceLimit { .. })),
        "expected a resource limit, got {refused:?}"
    );
    if let Err(ContainerError::ResourceLimit {
        resource,
        requested,
        limit,
    }) = refused
    {
        assert_eq!(resource, "payload cache waiters");
        assert_eq!(requested, 1, "one waiter was requested");
        assert_eq!(limit, 0, "the waiter ceiling admits none");
    }
    assert_eq!(reads_after, reads_before, "a refused waiter must not read");
    assert_eq!(bytes_after, bytes_before);

    let stats = view.payload_delivery_stats();
    assert_eq!(stats.chunk_decodes, 1);
    assert_eq!(stats.shared_slices, 1);
    let cache = view.payload_cache_stats();
    assert_eq!(
        cache.waiters, 0,
        "the refused waiter leaves no waiter behind"
    );
    assert_eq!(cache.cached_chunks, 1);
    assert_eq!(cache.cached_bytes, BLOCK as u64);
}
