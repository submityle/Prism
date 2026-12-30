//! Entry-level streaming decode: equivalence, incrementality, and backpressure.
//!
//! The tests pin five properties of the streaming path.
//!
//! Equivalence: for every codec the container actually stores, the delivered
//! bytes are byte-for-byte those of the whole-chunk path, so streaming is an
//! optimisation and never a second delivery semantics.
//!
//! Incrementality: the work is bounded by the requested window. A `Deflate` entry
//! inflates only as far as its own last byte, never the chunk tail, and a
//! `BlockDeflate` entry decodes only the blocks that cover it. Both facts are
//! asserted through the reported decode cost, not through timing.
//!
//! Backpressure: the concurrency ceiling, the waiter ceiling, the per-decode byte
//! ceiling, and the cumulative byte ceiling each refuse one request too many with
//! an explicit [`ContainerError::ResourceLimit`], leave every counter as it was,
//! and are visible through [`MmapV2DirectoryView::stream_decode_stats`] before the
//! next request arrives.
//!
//! Classification: a codec and backend combination that cannot decode a window on
//! its own answers [`IncrementalDelivery::NotStreamable`] and is counted, instead
//! of decoding a whole chunk behind the caller's back.
//!
//! Composition: the window cache and the decoded-chunk cache of
//! [`MmapV2DirectoryView`] stay independent and both keep their own hit and decode
//! counts, so streaming one entry does not disturb the shared-chunk path.

use prism_asset_container::{
    classify_stream_codec, IncrementalDelivery, IncrementalPath, IncrementalReport,
    StreamDecodeLimits, StreamSupport,
};

use super::*;

/// The outcome of one incremental delivery, owned so it can cross a thread.
///
/// `Ok(None)` is the explicit "cannot stream" answer, kept distinct from an error
/// so a test can assert that classification instead of a failure.
type Streamed = Result<Option<(Vec<u8>, IncrementalReport)>, ContainerError>;

/// Delivers one entry incrementally through an explicit backend.
fn streamed_with(
    view: &MmapV2DirectoryView,
    guid: StableGuid,
    backend: &dyn BlockDecodeBackend,
) -> Streamed {
    match view.entry_payload_incremental_with_backend(guid, backend)? {
        IncrementalDelivery::Delivered { payload, report } => {
            Ok(Some((payload.as_bytes().to_vec(), report)))
        }
        IncrementalDelivery::NotStreamable { .. } => Ok(None),
    }
}

/// Delivers one entry incrementally through the CPU backend.
fn streamed(view: &MmapV2DirectoryView, guid: StableGuid) -> (Vec<u8>, IncrementalReport) {
    streamed_with(view, guid, &CpuBlockDecodeBackend)
        .expect("incremental delivery")
        .expect("the CPU backend must stream every codec")
}

/// Plans every entry into exactly one chunk.
///
/// The shared [`planned_container`] fixture caps the chunk at one entry, which is
/// the opposite of what a multi-entry chunk test needs, so this variant sizes the
/// chunk to the whole entry set.
fn single_chunk_container(entries: &[(StableGuid, Vec<u8>)], codec: Codec) -> Vec<u8> {
    let total = entries
        .iter()
        .map(|(_, bytes)| u64::try_from(bytes.len()).unwrap_or(u64::MAX))
        .sum::<u64>();
    let policy = ChunkPolicy {
        max_chunk_size: total,
        chunk_alignment: 64,
        max_chunks: 1,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(entries.iter().map(|(guid, bytes)| ChunkInput {
            guid: *guid,
            size: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            alignment: 1,
            dependencies: vec![],
            priority: 0,
        }))
        .expect("one chunk for the whole entry set");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(*guid, bytes.clone()).expect("raw entry");
    }
    writer
        .finish_with_chunk_compression(&plan, policy.chunk_alignment, codec)
        .expect("v2 container")
}

/// Runs one incremental delivery per GUID after a common start barrier.
fn race_incremental(
    view: Arc<MmapV2DirectoryView>,
    backend: Arc<GateBackend>,
    guids: Vec<StableGuid>,
) -> Vec<Streamed> {
    let barrier = Arc::new(Barrier::new(guids.len()));
    let mut handles = Vec::new();
    for guid in guids {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            streamed_with(view.as_ref(), guid, backend.as_ref())
        }));
    }
    handles
        .into_iter()
        .map(|handle| handle.join().expect("thread finished"))
        .collect()
}

/// A backend that can only decode a whole payload, never one window of it.
struct WholeChunkOnlyBackend;

impl BlockDecodeBackend for WholeChunkOnlyBackend {
    fn decode_block(
        &self,
        request: BlockDecodeRequest<'_>,
        output: &mut [u8],
    ) -> Result<BlockDecodeReport, ContainerError> {
        CpuBlockDecodeBackend.decode_block(request, output)
    }

    fn supports_incremental_windows(&self) -> bool {
        false
    }
}

/// Streamed and whole-chunk deliveries agree byte for byte, for every codec.
#[test]
fn streaming_matches_the_whole_chunk_path_for_every_codec() {
    for codec in [Codec::Raw, Codec::Deflate, Codec::BlockDeflate] {
        let guids: Vec<StableGuid> = (0..3)
            .map(|index| StableGuid::from_path(&format!("stream/equiv/{codec:?}/{index}.bin")))
            .collect();
        let bodies: Vec<Vec<u8>> = (0..3)
            .map(|index| filler(4096, 0x40 + u8::try_from(index).unwrap_or(0)))
            .collect();
        let entries: Vec<(StableGuid, Vec<u8>)> =
            guids.iter().copied().zip(bodies.iter().cloned()).collect();
        let file = TempContainer::write(&planned_container(&entries, codec));
        let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
        let budget = ContainerReadBudget::default();
        let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
            .expect("validated directory view");

        for (guid, body) in guids.iter().zip(bodies.iter()) {
            let whole = view
                .entry_payload(*guid)
                .expect("whole-chunk delivery")
                .as_bytes()
                .to_vec();
            let (streamed_bytes, report) = streamed(&view, *guid);
            assert_eq!(
                streamed_bytes, whole,
                "{codec:?}: streaming must not change the delivered bytes"
            );
            assert_eq!(streamed_bytes, *body, "{codec:?}: body mismatch");
            assert_eq!(report.delivered_bytes, body.len() as u64);
            assert!(
                report.decoded_bytes <= report.chunk_raw_bytes,
                "{codec:?}: a window can never cost more than its chunk: {report:?}"
            );
            match codec {
                Codec::Raw => {
                    assert_eq!(report.path, IncrementalPath::Mapped);
                    assert_eq!(report.decoded_bytes, 0);
                }
                Codec::Deflate | Codec::BlockDeflate => {
                    assert_eq!(report.path, IncrementalPath::Windowed);
                }
            }
        }

        let stats = view.stream_decode_stats();
        if codec == Codec::Raw {
            assert_eq!(stats.window_decodes, 0, "a raw entry is never decoded");
            assert_eq!(stats.pressure.rejected, 0);
        }
        assert_eq!(stats.pressure.in_flight, 0);
        assert_eq!(stats.pressure.in_flight_bytes, 0);
        assert_eq!(stats.not_streamable, 0);
    }
}

/// A `Deflate` window stops at the entry's last byte, not at the chunk end.
#[test]
fn deflate_window_inflates_only_up_to_the_requested_end() {
    let first = StableGuid::from_path("stream/deflate/window/first.bin");
    let second = StableGuid::from_path("stream/deflate/window/second.bin");
    let first_body = filler(1024, 0x31);
    let second_body = filler(64 * 1024, 0x32);
    let entries = vec![(first, first_body.clone()), (second, second_body.clone())];
    let file = TempContainer::write(&single_chunk_container(&entries, Codec::Deflate));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view");

    assert_eq!(view.info().chunk_count, 1, "both entries share one chunk");
    let first_entry = view.entry(first).expect("first entry");
    let second_entry = view.entry(second).expect("second entry");
    assert_eq!((first_entry.raw_offset, first_entry.raw_len), (0, 1024));
    assert_eq!(
        (second_entry.raw_offset, second_entry.raw_len),
        (1024, 64 * 1024)
    );
    let chunk_raw = first_entry.raw_len + second_entry.raw_len;

    // The whole-chunk path is the cost baseline: one decode of the full chunk.
    let whole = view.entry_payload(first).expect("whole-chunk delivery");
    assert_eq!(whole.kind(), PayloadKind::Shared);
    assert_eq!(view.payload_delivery_stats().chunk_decodes, 1);

    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes, first_body);
    assert_eq!(report.path, IncrementalPath::Windowed);
    assert_eq!(report.chunk_raw_bytes, chunk_raw);
    assert_eq!(
        report.decoded_bytes, 1024,
        "the inflater must stop at the end of the first entry"
    );
    assert!(
        report.decoded_bytes < chunk_raw,
        "inflating the whole chunk would be {chunk_raw} bytes"
    );

    // The tail entry necessarily costs the whole prefix plus itself, and that is
    // the maximum any window of this chunk may cost.
    let (bytes, report) = streamed(&view, second);
    assert_eq!(bytes, second_body);
    assert_eq!(report.decoded_bytes, chunk_raw);
    assert_eq!(
        view.stream_decode_stats().decoded_bytes,
        1024 + chunk_raw,
        "cumulative decode work is reported, not inferred"
    );
    assert_eq!(view.stream_decode_stats().window_decodes, 2);
}

/// A `BlockDeflate` window decodes only the blocks covering the entry.
#[test]
fn block_window_decodes_only_covering_blocks() {
    let first = StableGuid::from_path("stream/block/window/first.bin");
    let second = StableGuid::from_path("stream/block/window/second.bin");
    let first_body = filler(BLOCK, 0x51);
    let second_body = filler(BLOCK, 0x52);
    let entries = vec![(first, first_body.clone()), (second, second_body.clone())];
    let file = TempContainer::write(&single_chunk_container(&entries, Codec::BlockDeflate));
    let budget = ContainerReadBudget::default();
    let view = open_view(file.path(), &budget);

    assert_eq!(view.info().chunk_count, 1);
    let chunk_raw = view.entry(second).expect("second entry").raw_len + BLOCK as u64;

    let (bytes, report) = streamed(&view, second);
    assert_eq!(bytes, second_body);
    assert_eq!(report.path, IncrementalPath::Windowed);
    assert_eq!(report.chunk_raw_bytes, chunk_raw);
    assert_eq!(report.blocks, 1, "only the covering block may be decoded");
    assert_eq!(report.decoded_bytes, BLOCK as u64);

    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes, first_body);
    assert_eq!(report.blocks, 1);
    assert_eq!(report.decoded_bytes, BLOCK as u64);
    assert_eq!(
        view.stream_decode_stats().window_decodes,
        2,
        "each distinct window is one decode"
    );
}

/// The concurrency ceiling refuses the excess and exposes the pressure.
#[test]
fn concurrency_ceiling_refuses_the_excess_and_reports_pressure() {
    let guids: Vec<StableGuid> = (0..4)
        .map(|index| StableGuid::from_path(&format!("stream/limit/{index}.bin")))
        .collect();
    let bodies: Vec<Vec<u8>> = (0..4)
        .map(|index| filler(BLOCK, 0x60 + u8::try_from(index).unwrap_or(0)))
        .collect();
    let entries: Vec<(StableGuid, Vec<u8>)> =
        guids.iter().copied().zip(bodies.iter().cloned()).collect();
    let file = TempContainer::write(&planned_container(&entries, Codec::BlockDeflate));
    let limits = StreamDecodeLimits::new(2, 8, 1 << 20, 1 << 28);
    let budget = ContainerReadBudget::default();
    let view = Arc::new(open_view(file.path(), &budget).with_stream_decode_limits(limits));
    assert_eq!(view.stream_decode_limits(), limits);
    assert_eq!(view.info().chunk_count, 4, "one chunk per entry");
    let backend = Arc::new(GateBackend::new(false));

    let race = {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        let guids = guids.clone();
        std::thread::spawn(move || race_incremental(view, backend, guids))
    };
    let saturated = wait_for(
        || {
            let stats = view.stream_decode_stats();
            stats.pressure.in_flight == 2 && stats.pressure.rejected == 2
        },
        PATIENCE,
    );
    let blocked = view.stream_decode_stats();
    backend.release();
    let outcomes = race.join().expect("race finished");

    assert!(
        saturated,
        "two decodes must be in flight while the other two are refused: {blocked:?}"
    );
    assert_eq!(blocked.pressure.peak_in_flight, 2);
    assert_eq!(blocked.pressure.in_flight_bytes, 2 * BLOCK as u64);

    let mut delivered = 0_usize;
    let mut refused = 0_usize;
    let mut classified = 0_usize;
    for outcome in &outcomes {
        match outcome {
            Ok(Some((bytes, report))) => {
                delivered += 1;
                assert_eq!(report.blocks, 1);
                assert!(
                    bodies.contains(bytes),
                    "a delivered window must be one of the bodies"
                );
            }
            Ok(None) => classified += 1,
            Err(error) => {
                refused += 1;
                assert_eq!(
                    error,
                    &ContainerError::ResourceLimit {
                        resource: "stream decodes",
                        requested: 3,
                        limit: 2,
                    }
                );
            }
        }
    }
    assert_eq!((delivered, refused, classified), (2, 2, 0));

    let stats = view.stream_decode_stats();
    assert_eq!(stats.window_decodes, 4, "every attempt is counted");
    assert_eq!(stats.window_cache_hits, 0);
    assert_eq!(stats.cached_windows, 2);
    assert_eq!(stats.pressure.rejected, 2);
    assert_eq!(stats.pressure.in_flight, 0);
    assert_eq!(stats.pressure.in_flight_bytes, 0);
    assert_eq!(stats.pressure.peak_in_flight, 2);
}

/// The waiter ceiling refuses one request too many with an explicit error.
#[test]
fn waiter_ceiling_refuses_the_excess_crowd() {
    let guid = StableGuid::from_path("stream/waiters/only.bin");
    let body = filler(BLOCK, 0x71);
    let file = TempContainer::write(&planned_container(
        &[(guid, body.clone())],
        Codec::BlockDeflate,
    ));
    let limits = StreamDecodeLimits::new(1, 1, 1 << 20, 1 << 28);
    let budget = ContainerReadBudget::default();
    let view = Arc::new(open_view(file.path(), &budget).with_stream_decode_limits(limits));
    let backend = Arc::new(GateBackend::new(false));

    let race = {
        let view = Arc::clone(&view);
        let backend = Arc::clone(&backend);
        let guids: Vec<StableGuid> = [guid; 3].to_vec();
        std::thread::spawn(move || race_incremental(view, backend, guids))
    };
    let crowded = wait_for(
        || {
            let stats = view.stream_decode_stats();
            stats.pressure.waiting == 1 && stats.pressure.rejected == 1
        },
        PATIENCE,
    );
    let blocked = view.stream_decode_stats();
    backend.release();
    let outcomes = race.join().expect("race finished");

    assert!(
        crowded,
        "one waiter must be parked and the third request refused: {blocked:?}"
    );
    assert_eq!(blocked.pressure.peak_waiting, 1);
    assert_eq!(blocked.pressure.in_flight, 1);

    let mut delivered = 0_usize;
    let mut refused = 0_usize;
    let mut classified = 0_usize;
    for outcome in &outcomes {
        match outcome {
            Ok(Some((bytes, _report))) => {
                delivered += 1;
                assert_eq!(bytes, body.as_slice());
            }
            Ok(None) => classified += 1,
            Err(error) => {
                refused += 1;
                assert_eq!(
                    error,
                    &ContainerError::ResourceLimit {
                        resource: "stream decode waiters",
                        requested: 2,
                        limit: 1,
                    }
                );
            }
        }
    }
    assert_eq!((delivered, refused, classified), (2, 1, 0));

    let stats = view.stream_decode_stats();
    assert_eq!(stats.window_decodes, 1, "one leader decodes for the crowd");
    assert_eq!(stats.window_cache_hits, 1, "the waiter observes the leader");
    assert_eq!(stats.waiters, 0);
    assert_eq!(stats.pressure.waiting, 0);
    assert_eq!(stats.pressure.in_flight, 0);
    assert_eq!(stats.pressure.rejected, 1);
}

/// The per-decode byte ceiling refuses one byte short and writes nothing.
#[test]
fn single_decode_budget_refuses_one_byte_short_without_side_effects() {
    let guid = StableGuid::from_path("stream/budget/single.bin");
    let body = filler(4096, 0x81);
    let file = TempContainer::write(&planned_container(&[(guid, body)], Codec::Deflate));
    let limits = StreamDecodeLimits::new(4, 32, 4095, 1 << 28);
    let budget = ContainerReadBudget::default();
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view")
        .with_stream_decode_limits(limits);
    let reads_before = source.range_read_count();
    let bytes_before = source.range_read_bytes();

    let error = view
        .entry_payload_incremental(guid)
        .expect_err("4096 bytes may not pass a 4095 byte ceiling");
    assert_eq!(
        error,
        ContainerError::ResourceLimit {
            resource: "stream decode bytes",
            requested: 4096,
            limit: 4095,
        }
    );
    assert_eq!(
        source.range_read_count(),
        reads_before,
        "a refused request must not read the source"
    );
    assert_eq!(source.range_read_bytes(), bytes_before);
    let stats = view.stream_decode_stats();
    assert_eq!(stats.pressure.rejected, 1);
    assert_eq!(stats.pressure.in_flight, 0);
    assert_eq!(stats.pressure.in_flight_bytes, 0);
    assert_eq!(stats.decoded_bytes, 0);
    assert_eq!(stats.cached_windows, 0);
    assert_eq!(stats.cached_bytes, 0);
    assert_eq!(view.payload_cache_stats().cached_chunks, 0);
}

/// The cumulative byte ceiling refuses the decode that would exceed it.
#[test]
fn total_decode_budget_refuses_the_cumulative_overflow() {
    let first = StableGuid::from_path("stream/budget/total/first.bin");
    let second = StableGuid::from_path("stream/budget/total/second.bin");
    let entries = vec![(first, filler(4096, 0x91)), (second, filler(4096, 0x92))];
    let file = TempContainer::write(&planned_container(&entries, Codec::Deflate));
    let limits = StreamDecodeLimits::new(4, 32, 1 << 20, 8191);
    let budget = ContainerReadBudget::default();
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view")
        .with_stream_decode_limits(limits);

    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes.len(), 4096);
    assert_eq!(report.decoded_bytes, 4096);

    let reads_before = source.range_read_count();
    let error = view
        .entry_payload_incremental(second)
        .expect_err("the second 4096 byte decode would pass 8191 cumulative bytes");
    assert_eq!(
        error,
        ContainerError::ResourceLimit {
            resource: "stream decode total bytes",
            requested: 8192,
            limit: 8191,
        }
    );
    let stats = view.stream_decode_stats();
    assert_eq!(stats.pressure.rejected, 1);
    assert_eq!(stats.pressure.in_flight, 0);
    assert_eq!(stats.pressure.in_flight_bytes, 0);
    assert_eq!(stats.decoded_bytes, 4096, "the refusal produced no bytes");
    assert_eq!(stats.cached_windows, 1);
    assert_eq!(
        source.range_read_count(),
        reads_before,
        "a refused cumulative decode must not read the source"
    );

    // The retained window still serves, so the refusal did not damage the cache.
    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes.len(), 4096);
    assert_eq!(report.decoded_bytes, 0);
}

/// A backend without incremental windows is classified and counted, never decoded.
#[test]
fn non_incremental_backend_is_classified_instead_of_whole_chunk_decoded() {
    let guid = StableGuid::from_path("stream/not-streamable/only.bin");
    let body = filler(BLOCK, 0xa1);
    let file = TempContainer::write(&planned_container(
        &[(guid, body.clone())],
        Codec::BlockDeflate,
    ));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view");
    let backend = WholeChunkOnlyBackend;

    assert_eq!(
        classify_stream_codec(Codec::BlockDeflate, &backend),
        StreamSupport::NotStreamable {
            codec: Codec::BlockDeflate
        }
    );
    assert_eq!(
        classify_stream_codec(Codec::Deflate, &backend),
        StreamSupport::Incremental
    );
    assert_eq!(
        classify_stream_codec(Codec::Raw, &backend),
        StreamSupport::Incremental
    );

    let reads_before = source.range_read_count();
    let delivery = view
        .entry_payload_incremental_with_backend(guid, &backend)
        .expect("classification is not an error");
    assert!(
        matches!(
            delivery,
            IncrementalDelivery::NotStreamable {
                codec: Codec::BlockDeflate
            }
        ),
        "the request must be classified, not delivered"
    );
    let stats = view.stream_decode_stats();
    assert_eq!(stats.not_streamable, 1);
    assert_eq!(stats.window_decodes, 0, "no window decode was attempted");
    assert_eq!(stats.decoded_bytes, 0);
    assert_eq!(stats.cached_windows, 0);
    assert_eq!(
        source.range_read_count(),
        reads_before,
        "a classified request must not read the source"
    );

    // The whole-chunk path still works with the same backend: the streaming API
    // refused loudly rather than silently doing this behind the caller's back.
    let whole = view
        .entry_payload_with_backend(guid, &backend)
        .expect("whole-chunk delivery");
    assert_eq!(whole.as_bytes(), body.as_slice());
    assert_eq!(view.payload_delivery_stats().chunk_decodes, 1);
}

/// The window cache and the decoded-chunk cache stay independent and compose.
#[test]
fn window_cache_and_delivery_cache_compose() {
    let first = StableGuid::from_path("stream/compose/first.bin");
    let second = StableGuid::from_path("stream/compose/second.bin");
    let first_body = filler(1024, 0xb1);
    let second_body = filler(4096, 0xb2);
    let entries = vec![(first, first_body.clone()), (second, second_body.clone())];
    let file = TempContainer::write(&single_chunk_container(&entries, Codec::Deflate));
    let source = Arc::new(MmapRangeSource::open(file.path()).expect("mapping"));
    let budget = ContainerReadBudget::default();
    let view = MmapV2DirectoryView::from_source(Arc::clone(&source), budget.clone())
        .expect("validated directory view")
        .with_payload_cache_limits(PayloadCacheLimits::new(2, 1 << 20, 1 << 20, 8));

    let chunk_raw = 1024 + 4096;
    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes, first_body);
    assert_eq!(report.decoded_bytes, 1024);
    let (bytes, report) = streamed(&view, second);
    assert_eq!(bytes, second_body);
    assert_eq!(report.decoded_bytes, chunk_raw as u64);

    let warm = view.stream_decode_stats();
    assert_eq!(warm.window_decodes, 2, "one decode per distinct window");
    assert_eq!(warm.window_cache_hits, 0);
    assert_eq!(warm.decoded_bytes, 1024 + chunk_raw as u64);
    assert_eq!(warm.cached_windows, 2);
    // Retained windows hold delivered bytes only, while `decoded_bytes` counts
    // the prefix each window had to inflate through.
    assert_eq!(warm.cached_bytes, chunk_raw as u64);
    assert_eq!(warm.evictions, 0);
    let reads_after_first_pass = source.range_read_count();
    let bytes_after_first_pass = source.range_read_bytes();

    // The second pass is served entirely from retained windows.
    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes, first_body);
    assert_eq!(report.decoded_bytes, 0);
    let (bytes, report) = streamed(&view, second);
    assert_eq!(bytes, second_body);
    assert_eq!(report.decoded_bytes, 0);
    let repeated = view.stream_decode_stats();
    assert_eq!(repeated.window_decodes, 2);
    assert_eq!(repeated.window_cache_hits, 2);
    assert_eq!(repeated.decoded_bytes, warm.decoded_bytes);
    assert_eq!(source.range_read_count(), reads_after_first_pass);
    assert_eq!(source.range_read_bytes(), bytes_after_first_pass);

    // The streaming path never populated the decoded-chunk cache, so the
    // shared-chunk path still pays its own single decode and then hits.
    assert_eq!(view.payload_delivery_stats().chunk_decodes, 0);
    let whole = view.entry_payload(first).expect("shared delivery");
    assert_eq!(whole.kind(), PayloadKind::Shared);
    assert_eq!(whole.as_bytes(), first_body.as_slice());
    let whole = view.entry_payload(second).expect("shared delivery");
    assert_eq!(whole.as_bytes(), second_body.as_slice());
    let delivery = view.payload_delivery_stats();
    assert_eq!(delivery.chunk_decodes, 1, "one chunk, one whole decode");
    assert_eq!(delivery.chunk_cache_hits, 1);
    assert_eq!(
        view.stream_decode_stats().window_decodes,
        2,
        "the whole-chunk path must not touch the window cache"
    );

    // Clearing the payload cache drops retained windows too, and the window cache
    // still enforces its own capacity: one slot forces one eviction.
    view.clear_payload_cache();
    assert_eq!(view.stream_decode_stats().cached_windows, 0);
    assert_eq!(view.stream_decode_stats().cached_bytes, 0);
    let (bytes, report) = streamed(&view, first);
    assert_eq!(bytes, first_body);
    assert_eq!(report.decoded_bytes, 1024);
    assert_eq!(view.stream_decode_stats().window_decodes, 3);

    let tight = open_view(file.path(), &budget).with_payload_cache_limits(PayloadCacheLimits::new(
        1,
        1 << 20,
        1 << 20,
        8,
    ));
    streamed(&tight, first);
    streamed(&tight, second);
    let tight_stats = tight.stream_decode_stats();
    assert_eq!(tight_stats.cached_windows, 1);
    assert_eq!(tight_stats.evictions, 1);
    assert_eq!(tight_stats.cached_bytes, second_body.len() as u64);
}
