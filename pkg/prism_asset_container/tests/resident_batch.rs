//! Full-batch resident admission and shared GPU outputs. Readback is test-only.
#![cfg(feature = "gpu")]

use std::ops::Range;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use prism_asset::StableGuid;
use prism_asset_container::{
    BlockDecodeBackend, BlockDecodeReport, BlockDecodeRequest, ChunkInput, ChunkPlanner,
    ChunkPolicy, Codec, ContainerError, ContainerIdentity, ContainerReadBudget,
    ContainerReadLimits, ContainerReader, ContainerWriter, CpuBlockDecodeBackend,
    GpuBlockDecodeBackend, GpuResidentBlockSlice, ManifestReadError, ManifestRoute, OverlaySet,
    RuntimeManifest,
};
use prism_gdeflate_gpu::{buffer, DeflateBatchLimits, GpuContext};

const BLOCK: u64 = 65536;
const PREFIX: StableGuid = StableGuid::from_u128(1);
const LOCAL: StableGuid = StableGuid::from_u128(2);
const LOGICAL: StableGuid = StableGuid::from_u128(3);
const NAME: &str = "resident-batch";
const PRIORITY: i32 = 7;

fn context() -> Option<Arc<GpuContext>> {
    let context = GpuContext::try_headless();
    assert!(
        context.is_some() || std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
        "PRISM_REQUIRE_GPU requires a real device",
    );
    context.map(Arc::new)
}

fn admission() -> DeflateBatchLimits {
    DeflateBatchLimits {
        max_tiles: 16,
        max_device_bytes: 4 * 1024 * 1024,
    }
}

fn zero_admission() -> DeflateBatchLimits {
    DeflateBatchLimits {
        max_tiles: 0,
        max_device_bytes: 0,
    }
}

fn mixed_payload() -> Vec<u8> {
    let mut raw = vec![0xA5; BLOCK as usize];
    let mut state = 0x3141_5926u32;
    for _ in 0..BLOCK {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        raw.push((state >> 24) as u8);
    }
    raw.extend_from_slice(b"Prism-resident-17");
    raw
}

fn container(raw: &[u8], with_prefix: bool) -> Arc<[u8]> {
    let mut writer = ContainerWriter::new();
    writer.add_aligned(LOCAL, raw.to_vec(), 32).unwrap();
    let mut inputs = vec![ChunkInput {
        guid: LOCAL,
        size: raw.len() as u64,
        alignment: 64,
        dependencies: if with_prefix { vec![PREFIX] } else { vec![] },
        priority: 99,
    }];
    if with_prefix {
        writer.add_aligned(PREFIX, vec![0x31; 137], 16).unwrap();
        inputs.push(ChunkInput {
            guid: PREFIX,
            size: 137,
            alignment: 16,
            dependencies: vec![],
            priority: 0,
        });
    }
    let plan = ChunkPlanner::new(ChunkPolicy {
        max_chunk_size: raw.len() as u64 + 1024,
        chunk_alignment: 64,
        max_chunks: 1,
    })
    .plan(inputs)
    .unwrap();
    if with_prefix {
        assert_eq!(plan.chunks[0].placements[1].offset, 192);
    }
    writer
        .finish_with_chunk_compression(&plan, 64, Codec::BlockDeflate)
        .unwrap()
        .into()
}

struct CountBackend(AtomicUsize);

impl BlockDecodeBackend for CountBackend {
    fn decode_block(
        &self,
        request: BlockDecodeRequest<'_>,
        output: &mut [u8],
    ) -> Result<BlockDecodeReport, ContainerError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        CpuBlockDecodeBackend.decode_block(request, output)
    }
}

// A downstream consumer may read back for verification; production must not.
fn readback(context: &GpuContext, range: Range<u64>, slices: &[GpuResidentBlockSlice]) -> Vec<u8> {
    let mut received = vec![0; (range.end - range.start) as usize];
    let mut covered = 0u64;
    for slice in slices {
        assert_eq!(slice.output_offset(), covered);
        let tile = slice.tile();
        assert!(tile.is_on_context(context));
        let selected = slice.buffer_range();
        assert!(selected.end <= tile.byte_len());
        let copy_len = tile.byte_len().div_ceil(4) * 4;
        let stage = buffer::staging(context.device(), "resident_batch_test", copy_len);
        let mut encoder = context.device().create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(tile.buffer(), 0, &stage, 0, copy_len);
        let submission = context.queue().submit([encoder.finish()]);
        let words = buffer::read_back::<u32>(context, &stage, submission).unwrap();
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let end = covered + selected.end - selected.start;
        received[covered as usize..end as usize]
            .copy_from_slice(&bytes[selected.start as usize..selected.end as usize]);
        covered = end;
    }
    assert_eq!(covered as usize, received.len());
    received
}

#[test]
fn batch_preserves_odd_disjoint_overlap_duplicate_empty_order_and_shared_ownership() {
    let Some(context) = context() else { return };
    let raw = mixed_payload();
    let calls = Arc::new(CountBackend(AtomicUsize::new(0)));
    let budget = ContainerReadBudget::default();
    let reader = ContainerReader::with_budget_and_block_decode_backend(
        container(&raw, false),
        budget.clone(),
        calls.clone(),
    )
    .unwrap();
    let validated_calls = calls.0.load(Ordering::Relaxed);
    let backend = GpuBlockDecodeBackend::new(context.clone());
    let payload = backend.bind_validated_reader_chunk(&reader, 0).unwrap();
    let baseline = budget.in_flight_bytes();
    let end = raw.len() as u64;
    let ranges = [
        2 * BLOCK + 1..2 * BLOCK + 9,
        BLOCK + 7..BLOCK + 27,
        BLOCK - 3..BLOCK + 5,
        1..8,
        BLOCK + 7..BLOCK + 27,
        BLOCK + 13..BLOCK + 19,
        0..0,
        end..end,
        3..3,
    ];
    let results = payload
        .read_ranges_resident(
            &ranges,
            DeflateBatchLimits {
                max_tiles: 3,
                ..admission()
            },
        )
        .unwrap();
    assert_eq!(results.len(), ranges.len());
    assert_eq!(calls.0.load(Ordering::Relaxed), validated_calls);
    assert_eq!(budget.in_flight_bytes(), baseline);
    assert!(std::ptr::eq(
        results[1].slices()[0].tile(),
        results[4].slices()[0].tile()
    ));
    assert!(std::ptr::eq(
        results[1].slices()[0].tile(),
        results[5].slices()[0].tile()
    ));
    assert!(std::ptr::eq(
        results[1].slices()[0].tile(),
        results[2].slices()[1].tile()
    ));
    assert!(std::ptr::eq(
        results[3].slices()[0].tile(),
        results[2].slices()[0].tile()
    ));
    assert!(!std::ptr::eq(
        results[0].slices()[0].tile(),
        results[1].slices()[0].tile()
    ));
    // The tile has no Clone implementation: into_parts transfers a shared Arc.
    let cloned = results[1].slices()[0].clone();
    let (first, _, _) = cloned.into_parts();
    let (duplicate, _, _) = results[4].slices()[0].clone().into_parts();
    assert!(Arc::ptr_eq(&first, &duplicate));
    if let Some(foreign) = GpuContext::try_headless() {
        assert!(!first.is_on_context(&foreign));
    }
    assert!(payload
        .read_ranges_resident(&[], zero_admission())
        .unwrap()
        .is_empty());
    let empties = payload
        .read_ranges_resident(&[end..end, 0..0, 3..3], zero_admission())
        .unwrap();
    assert_eq!(empties.len(), 3);
    assert!(empties.iter().all(|range| range.slices().is_empty()));
    // Nonadjacent intervals must not decode the intervening incompressible
    // block. It alone would exceed this complete batch's device budget.
    let separated_ranges = [2 * BLOCK + 1..2 * BLOCK + 9, 1..8];
    let separated = payload
        .read_ranges_resident(
            &separated_ranges,
            DeflateBatchLimits {
                max_tiles: 2,
                max_device_bytes: 80_000,
            },
        )
        .unwrap();
    assert_eq!(separated[0].slices()[0].block_index(), 2);
    assert_eq!(separated[1].slices()[0].block_index(), 0);
    for (result, range) in separated.iter().zip(separated_ranges) {
        assert_eq!(result.range(), range);
        assert_eq!(
            readback(&context, range.clone(), result.slices()),
            raw[range.start as usize..range.end as usize]
        );
    }
    drop(payload);
    drop(backend);
    drop(reader);
    assert_eq!(budget.in_flight_bytes(), 0);
    for (result, range) in results.iter().zip(ranges) {
        assert_eq!(result.range(), range);
        assert_eq!(
            readback(&context, range.clone(), result.slices()),
            raw[range.start as usize..range.end as usize]
        );
    }
}

#[test]
fn batch_admission_is_global_and_failures_release_all_reservations() {
    let Some(context) = context() else { return };
    let raw = mixed_payload();
    let bytes = container(&raw, false);
    let backend = GpuBlockDecodeBackend::new(context);
    let budget = ContainerReadBudget::default();
    let reader = ContainerReader::with_budget(bytes.clone(), budget.clone()).unwrap();
    let payload = backend.bind_validated_reader_chunk(&reader, 0).unwrap();
    let baseline = budget.in_flight_bytes();
    assert_eq!(
        payload
            .read_ranges_resident(
                &[1..2, BLOCK + 1..BLOCK + 2, 2 * BLOCK + 1..2 * BLOCK + 2],
                DeflateBatchLimits {
                    max_tiles: 2,
                    ..admission()
                }
            )
            .unwrap_err(),
        ContainerError::ResourceLimit {
            resource: "resident tiles",
            requested: 3,
            limit: 2
        }
    );
    // Raw block: two DEFLATE frames, lane padding, output and status/uniforms.
    let raw_device_bytes = 65664 + 65536 + 48;
    let tight = DeflateBatchLimits {
        max_tiles: 1,
        max_device_bytes: raw_device_bytes,
    };
    let duplicates = [BLOCK + 1..BLOCK + 2, BLOCK + 1..BLOCK + 2];
    let shared = payload.read_ranges_resident(&duplicates, tight).unwrap();
    assert!(std::ptr::eq(
        shared[0].slices()[0].tile(),
        shared[1].slices()[0].tile()
    ));
    let disjoint = [BLOCK + 1..BLOCK + 2, 2 * BLOCK + 1..2 * BLOCK + 2];
    for range in &disjoint {
        payload
            .read_ranges_resident(std::slice::from_ref(range), tight)
            .unwrap();
    }
    assert!(
        matches!(payload.read_ranges_resident(&disjoint, DeflateBatchLimits {
        max_tiles: 2, max_device_bytes: raw_device_bytes,
    }), Err(ContainerError::ResourceLimit { resource: "resident device bytes", requested, limit })
        if requested > limit && limit == raw_device_bytes)
    );
    let end = raw.len() as u64;
    for invalid in [
        Range { start: 9, end: 3 },
        end..end + 1,
        end + 1..end + 1,
        u64::MAX..u64::MAX,
    ] {
        assert_eq!(
            payload
                .read_ranges_resident(&[1..2, invalid], zero_admission())
                .unwrap_err(),
            ContainerError::InvalidRange
        );
    }
    assert_eq!(
        payload
            .read_range_resident(u64::MAX, 1, admission())
            .unwrap_err(),
        ContainerError::IntegerOverflow
    );
    assert_eq!(budget.in_flight_bytes(), baseline);

    let limited_budget = ContainerReadBudget::new(ContainerReadLimits {
        max_output_bytes: 3,
        ..Default::default()
    });
    let limited_reader =
        ContainerReader::with_budget(bytes.clone(), limited_budget.clone()).unwrap();
    let limited = backend
        .bind_validated_reader_chunk(&limited_reader, 0)
        .unwrap();
    let limited_baseline = limited_budget.in_flight_bytes();
    limited.read_range_resident(1, 2, admission()).unwrap();
    assert_eq!(
        limited
            .read_ranges_resident(&[1..3, 1..3], admission())
            .unwrap_err(),
        ContainerError::ResourceLimit {
            resource: "output bytes",
            requested: 4,
            limit: 3,
        }
    );
    assert_eq!(limited_budget.in_flight_bytes(), limited_baseline);

    let host_budget = ContainerReadBudget::new(ContainerReadLimits {
        max_in_flight_bytes: 270_000,
        ..Default::default()
    });
    let host_reader = ContainerReader::with_budget(bytes, host_budget.clone()).unwrap();
    let host = backend
        .bind_validated_reader_chunk(&host_reader, 0)
        .unwrap();
    let host_baseline = host_budget.in_flight_bytes();
    host.read_ranges_resident(&[0..0], zero_admission())
        .unwrap();
    // Zero decoded/GPU bytes still require aggregate host result descriptors.
    assert!(matches!(
        host.read_ranges_resident(&vec![0..0; 6000], zero_admission()),
        Err(ContainerError::ResourceLimit {
            resource: "in-flight bytes",
            ..
        })
    ));
    assert!(matches!(
        host.read_ranges_resident(&vec![1..2; 6000], admission()),
        Err(ContainerError::ResourceLimit {
            resource: "in-flight bytes",
            ..
        })
    ));
    assert_eq!(host_budget.in_flight_bytes(), host_baseline);
    host.read_range_resident(1, 1, admission()).unwrap();
    assert_eq!(host_budget.in_flight_bytes(), host_baseline);
}

fn manifest(reader: &ContainerReader) -> RuntimeManifest {
    let mut manifest = RuntimeManifest::new();
    manifest
        .insert(ManifestRoute {
            guid: LOGICAL,
            container_name: NAME.into(),
            priority: PRIORITY,
            container_guid: LOCAL,
        })
        .unwrap();
    let info = reader.info();
    manifest
        .bind_container(
            NAME,
            ContainerIdentity {
                byte_len: info.total_len,
                content_hash: info.content_hash,
                generation: info.generation,
            },
        )
        .unwrap();
    manifest
}

#[test]
fn manifest_batch_is_asset_relative_and_uses_one_admission_for_all_ranges() {
    let Some(context) = context() else { return };
    let raw = mixed_payload();
    let bytes = container(&raw, true);
    let backend = GpuBlockDecodeBackend::new(context.clone());
    let budget = ContainerReadBudget::default();
    let reader = ContainerReader::with_budget(bytes.clone(), budget.clone()).unwrap();
    let manifest = manifest(&reader);
    let mut overlays = OverlaySet::new();
    overlays.mount(NAME, PRIORITY, reader.clone());
    let asset = manifest
        .bind(&overlays)
        .unwrap()
        .bind_gpu_resident_asset(LOGICAL, &backend)
        .unwrap();
    assert_eq!(asset.entry().raw_offset, 192);
    let baseline = budget.in_flight_bytes();
    let end = raw.len() as u64;
    let ranges = [
        end - 7..end,
        1..4,
        BLOCK - 195..BLOCK - 187,
        1..4,
        BLOCK + 3..BLOCK + 9,
        end..end,
        0..0,
    ];
    let results = asset
        .read_ranges_resident(
            &ranges,
            DeflateBatchLimits {
                max_tiles: 3,
                ..admission()
            },
        )
        .unwrap();
    assert_eq!(results.len(), ranges.len());
    assert!(std::ptr::eq(
        results[1].slices()[0].tile(),
        results[3].slices()[0].tile()
    ));
    assert_eq!(results[2].slices().len(), 2);
    assert_eq!(results[2].slices()[0].buffer_range(), BLOCK - 3..BLOCK);
    assert_eq!(results[2].slices()[1].buffer_range(), 0..5);
    assert_eq!(results[2].slices()[1].output_offset(), 3);
    for (result, range) in results.iter().zip(&ranges) {
        assert_eq!(result.logical_guid(), LOGICAL);
        assert_eq!(result.range(), *range);
        assert_eq!(
            readback(&context, range.clone(), result.slices()),
            raw[range.start as usize..range.end as usize]
        );
    }
    for invalid in [end..end + 1, end + 1..end + 1, Range { start: 9, end: 3 }] {
        assert!(matches!(
            asset.read_ranges_resident(&[0..1, invalid], zero_admission()),
            Err(ManifestReadError::InvalidRange {
                logical_guid: LOGICAL,
                ..
            })
        ));
    }
    assert!(asset
        .read_ranges_resident(&[], zero_admission())
        .unwrap()
        .is_empty());
    let empty = asset
        .read_ranges_resident(&[0..0, end..end, 0..0], zero_admission())
        .unwrap();
    assert_eq!(empty.len(), 3);
    assert!(empty.iter().all(|range| range.slices().is_empty()));
    let single = asset
        .read_range_resident(BLOCK - 195, 8, admission())
        .unwrap();
    assert_eq!(
        readback(&context, single.range(), single.slices()),
        raw[(BLOCK - 195) as usize..(BLOCK - 187) as usize]
    );
    assert_eq!(budget.in_flight_bytes(), baseline);

    let limited_budget = ContainerReadBudget::new(ContainerReadLimits {
        max_output_bytes: 3,
        max_in_flight_bytes: 270_000,
        ..Default::default()
    });
    let limited_reader = ContainerReader::with_budget(bytes, limited_budget.clone()).unwrap();
    let mut limited_overlays = OverlaySet::new();
    limited_overlays.mount(NAME, PRIORITY, limited_reader.clone());
    let limited = manifest
        .bind(&limited_overlays)
        .unwrap()
        .bind_gpu_resident_asset(LOGICAL, &backend)
        .unwrap();
    let limited_baseline = limited_budget.in_flight_bytes();
    limited.read_range_resident(0, 2, admission()).unwrap();
    assert_eq!(
        limited
            .read_ranges_resident(&[0..2, 0..2], admission())
            .unwrap_err(),
        ManifestReadError::Container(ContainerError::ResourceLimit {
            resource: "output bytes",
            requested: 4,
            limit: 3,
        })
    );
    assert!(matches!(
        limited.read_ranges_resident(&vec![0..0; 6000], zero_admission()),
        Err(ManifestReadError::Container(
            ContainerError::ResourceLimit {
                resource: "in-flight bytes",
                ..
            }
        ))
    ));
    assert_eq!(limited_budget.in_flight_bytes(), limited_baseline);
}
