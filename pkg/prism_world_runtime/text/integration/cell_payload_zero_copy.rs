//! Mapped and owned cell payloads decode identically, and the mapped path
//! aliases one validated mapping instead of reassembling a cell-sized copy.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use prism_asset::StableGuid;
use prism_asset_container::{
    ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerReader, ContainerWriter,
    ManifestReadError, OverlaySet, RuntimeManifest,
};
use prism_world_runtime::{
    AssetContainerCellProvider, AssetContainerProviderError, CancellationToken, CellDecodeLimits,
    CellPayload, CellPayloadDecoder, CellProvider, CellReadRequest, DecodedCell, DecodedCellHost,
    DecodedSceneHost, ManifestHeader, SceneHost, CELL_HEADER_SIZE,
};
use prism_world_stream::{AabbI64, CellManifest, DataLayerMask, GlobalPos, SectorId};

/// Body size large enough that a reassembled copy is unmistakable.
const BODY: usize = 8 * 1024;

fn body(seed: u8) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(BODY);
    let mut state = 0x0100_0000u32 | u32::from(seed);
    for _ in 0..BODY {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state >> 16) as u8);
    }
    bytes
}

fn scene_manifest(scene_key: u128, sector: SectorId, io_bytes: u64) -> CellManifest {
    CellManifest {
        sector,
        bounds: AabbI64::new(GlobalPos::new(0, 0, 0), GlobalPos::new(1, 1, 1))
            .expect("valid bounds"),
        scene_key,
        content_version: 9,
        derived_hash: 11,
        io_bytes,
        data_layers: DataLayerMask::EMPTY,
    }
}

fn cell_stream(manifest: CellManifest, payload: &[u8]) -> Vec<u8> {
    let mut stream = ManifestHeader::from_manifest(manifest).encode();
    stream.extend_from_slice(payload);
    stream
}

fn v2_container(entries: &[(StableGuid, &[u8])], codec: Codec) -> Vec<u8> {
    let total = entries
        .iter()
        .map(|(_, bytes)| bytes.len() as u64)
        .sum::<u64>()
        .max(1);
    let policy = ChunkPolicy {
        max_chunk_size: total.next_multiple_of(64),
        chunk_alignment: 64,
        max_chunks: 2,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(
            entries
                .iter()
                .enumerate()
                .map(|(index, (guid, bytes))| ChunkInput {
                    guid: *guid,
                    size: bytes.len() as u64,
                    alignment: 1,
                    dependencies: vec![],
                    priority: u32::try_from(index).expect("entry index fits u32"),
                }),
        )
        .expect("single-chunk plan");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(*guid, bytes.to_vec()).expect("raw entry");
    }
    writer
        .finish_with_chunk_compression(&plan, policy.chunk_alignment, codec)
        .expect("v2 container")
}

/// Removes the temporary container on drop.
struct TempContainer {
    path: PathBuf,
}

impl TempContainer {
    fn write(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "prism-cell-payload-{}-{}.prism",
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

fn mount(reader: ContainerReader) -> (RuntimeManifest, OverlaySet) {
    let mut overlays = OverlaySet::new();
    overlays.mount("world", 7, reader);
    let manifest = overlays.runtime_manifest().expect("runtime manifest");
    (manifest, overlays)
}

fn make_provider(manifest: RuntimeManifest, overlays: OverlaySet) -> AssetContainerCellProvider {
    AssetContainerCellProvider::new(manifest, overlays)
}

fn request(manifest: CellManifest) -> CellReadRequest {
    CellReadRequest::new(manifest, 0)
}

/// Decodes the cell body and accounts it as resident bytes.
struct BodyDecoder {
    decode_calls: Arc<AtomicU64>,
}

impl CellPayloadDecoder for BodyDecoder {
    type Cell = Vec<u8>;
    type Error = &'static str;

    fn preflight(&mut self, _: &CellManifest, payload: &[u8]) -> Result<u64, Self::Error> {
        Ok(payload.len() as u64)
    }

    fn decode(
        &mut self,
        manifest: &CellManifest,
        payload: &[u8],
    ) -> Result<DecodedCell<Self::Cell>, Self::Error> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        let body = payload
            .get(CELL_HEADER_SIZE..)
            .ok_or("cell stream too short")?;
        let expected_header = ManifestHeader::from_manifest(*manifest).encode();
        if payload.get(..CELL_HEADER_SIZE) != Some(expected_header.as_slice()) {
            return Err("cell header mismatch");
        }
        Ok(DecodedCell::new(body.to_vec(), body.len() as u64))
    }
}

/// Owns decoded cells by sector, like an application scene store.
#[derive(Default)]
struct SceneCells {
    cells: BTreeMap<SectorId, Vec<u8>>,
}

impl DecodedCellHost for SceneCells {
    type Cell = Vec<u8>;
    type Prepared = (SectorId, Vec<u8>);
    type Error = &'static str;

    fn prepare(
        &mut self,
        manifest: &CellManifest,
        cell: Self::Cell,
    ) -> Result<Self::Prepared, Self::Error> {
        Ok((manifest.sector, cell))
    }

    fn commit(&mut self, (sector, cell): Self::Prepared) {
        self.cells.insert(sector, cell);
    }

    fn evict(&mut self, sector: SectorId) -> Result<(), Self::Error> {
        self.cells.remove(&sector);
        Ok(())
    }
}

fn decode_host() -> (DecodedSceneHost<BodyDecoder, SceneCells>, Arc<AtomicU64>) {
    let decode_calls = Arc::new(AtomicU64::new(0));
    (
        DecodedSceneHost::new(
            BodyDecoder {
                decode_calls: Arc::clone(&decode_calls),
            },
            SceneCells::default(),
            CellDecodeLimits::new(1024 * 1024, 1024 * 1024, 4),
        ),
        decode_calls,
    )
}

fn decode(payload: &CellPayload, manifest: CellManifest) -> Vec<u8> {
    let (mut host, decode_calls) = decode_host();
    host.load_cell(&manifest, payload.as_bytes())
        .expect("payload decodes");
    assert_eq!(decode_calls.load(Ordering::Relaxed), 1);
    assert_eq!(host.resident_cells(), 1);
    host.host()
        .cells
        .get(&manifest.sector)
        .expect("committed cell")
        .clone()
}

/// A mapped payload and an owned payload decode to the identical scene.
#[test]
fn mapped_and_owned_payloads_decode_to_identical_scenes() {
    let expected_body = body(0x11);
    let manifest = scene_manifest(
        0xA11C_E001,
        SectorId::new(0, 3, 4, 5),
        (CELL_HEADER_SIZE + expected_body.len()) as u64,
    );
    let stream = cell_stream(manifest, &expected_body);
    let guid = StableGuid::from_u128(manifest.scene_key);

    let raw_file = TempContainer::write(&v2_container(&[(guid, &stream)], Codec::Raw));
    let (runtime, overlays) =
        mount(ContainerReader::from_mmap_file(raw_file.path()).expect("validated mapping"));
    let mapped_provider = make_provider(runtime, overlays);
    let mapped = mapped_provider
        .open_cell(&request(manifest), CancellationToken::new(false))
        .expect("mapped cell delivery");
    assert!(mapped.is_mapped(), "{mapped:?}");
    assert_eq!(mapped.as_bytes(), stream.as_slice());

    // The same cell stored as a compressed entry is delivered as owned bytes.
    let deflate_file = TempContainer::write(&v2_container(&[(guid, &stream)], Codec::Deflate));
    let (runtime, overlays) =
        mount(ContainerReader::from_mmap_file(deflate_file.path()).expect("validated mapping"));
    let owned_provider = make_provider(runtime, overlays);
    let owned = owned_provider
        .open_cell(&request(manifest), CancellationToken::new(false))
        .expect("owned cell delivery");
    assert!(!owned.is_mapped(), "{owned:?}");
    assert_eq!(owned.as_bytes(), stream.as_slice());

    let mapped_scene = decode(&mapped, manifest);
    let owned_scene = decode(&owned, manifest);
    assert_eq!(mapped_scene, owned_scene);
    assert_eq!(mapped_scene, expected_body);
    assert_eq!(mapped.len(), owned.len());
}

/// Provider-owned compatibility reads return the same bytes as the payload.
#[test]
fn owned_read_and_mapped_delivery_agree_byte_for_byte() {
    let expected_body = body(0x22);
    let manifest = scene_manifest(
        0xA11C_E002,
        SectorId::new(0, 4, 5, 6),
        (CELL_HEADER_SIZE + expected_body.len()) as u64,
    );
    let stream = cell_stream(manifest, &expected_body);
    let guid = StableGuid::from_u128(manifest.scene_key);
    let file = TempContainer::write(&v2_container(&[(guid, &stream)], Codec::Raw));
    let (runtime, overlays) =
        mount(ContainerReader::from_mmap_file(file.path()).expect("validated mapping"));
    let provider = make_provider(runtime, overlays);

    let mapped = provider
        .open_cell(&request(manifest), CancellationToken::new(false))
        .expect("mapped delivery");
    let read = provider
        .read_cell(&request(manifest), CancellationToken::new(false))
        .expect("owned read");

    assert!(mapped.is_mapped());
    assert_eq!(mapped.as_bytes(), read.as_slice());
    assert_eq!(
        decode(&mapped, manifest),
        decode(&CellPayload::owned(read), manifest)
    );
}

/// Two mapped deliveries are windows into one mapping: their pointer distance
/// equals their in-chunk byte distance, which a copying path cannot reproduce.
#[test]
fn mapped_deliveries_alias_one_mapping() {
    let first_body = body(0x33);
    let second_body = body(0x44);
    let first_manifest = scene_manifest(
        0xA11C_E101,
        SectorId::new(0, 5, 6, 7),
        (CELL_HEADER_SIZE + first_body.len()) as u64,
    );
    let second_manifest = scene_manifest(
        0xA11C_E102,
        SectorId::new(0, 6, 7, 8),
        (CELL_HEADER_SIZE + second_body.len()) as u64,
    );
    let first_stream = cell_stream(first_manifest, &first_body);
    let second_stream = cell_stream(second_manifest, &second_body);
    let first_guid = StableGuid::from_u128(first_manifest.scene_key);
    let second_guid = StableGuid::from_u128(second_manifest.scene_key);
    let file = TempContainer::write(&v2_container(
        &[(first_guid, &first_stream), (second_guid, &second_stream)],
        Codec::Raw,
    ));
    let reader = ContainerReader::from_mmap_file(file.path()).expect("validated mapping");
    let first_entry = reader.entry(first_guid).expect("first entry metadata");
    let second_entry = reader.entry(second_guid).expect("second entry metadata");
    assert_eq!(first_entry.chunk_id, second_entry.chunk_id);
    let first_physical = first_entry.offset + first_entry.raw_offset;
    let second_physical = second_entry.offset + second_entry.raw_offset;
    let expected_distance = first_physical.abs_diff(second_physical) as usize;
    assert!(expected_distance >= first_stream.len());
    let (runtime, overlays) = mount(reader);
    let provider = make_provider(runtime, overlays);

    let first = provider
        .open_cell(&request(first_manifest), CancellationToken::new(false))
        .expect("first delivery");
    let second = provider
        .open_cell(&request(second_manifest), CancellationToken::new(false))
        .expect("second delivery");
    assert!(first.is_mapped() && second.is_mapped());
    assert_eq!(first.as_bytes(), first_stream.as_slice());
    assert_eq!(second.as_bytes(), second_stream.as_slice());

    let actual_distance =
        (second.as_bytes().as_ptr() as usize).abs_diff(first.as_bytes().as_ptr() as usize);
    assert_eq!(actual_distance, expected_distance);
}

/// Provider admission rejects a shifted request, a short entry, and a wrong
/// checksum with explicit variants and without panicking.
#[test]
fn provider_fails_closed_on_offset_length_and_checksum() {
    let expected_body = body(0x55);
    let manifest = scene_manifest(
        0xA11C_E201,
        SectorId::new(0, 7, 8, 9),
        (CELL_HEADER_SIZE + expected_body.len()) as u64,
    );
    let stream = cell_stream(manifest, &expected_body);
    let guid = StableGuid::from_u128(manifest.scene_key);
    let file = TempContainer::write(&v2_container(&[(guid, &stream)], Codec::Raw));
    let (runtime, overlays) =
        mount(ContainerReader::from_mmap_file(file.path()).expect("validated mapping"));
    let provider = make_provider(runtime, overlays);
    let token = CancellationToken::new(false);

    let shifted = provider.open_cell(&request(manifest).with_byte_offset(1), token);
    assert!(
        matches!(
            shifted,
            Err(AssetContainerProviderError::InvalidByteOffset { byte_offset: 1 })
        ),
        "{shifted:?}"
    );

    let longer = scene_manifest(manifest.scene_key, manifest.sector, manifest.io_bytes + 1);
    let short = provider.open_cell(&request(longer), token);
    assert!(
        matches!(
            short,
            Err(AssetContainerProviderError::PayloadLengthMismatch { .. })
        ),
        "{short:?}"
    );

    let bad_checksum = provider.open_cell(
        &request(manifest).with_expected_checksum(0xDEAD_BEEF),
        token,
    );
    assert!(
        matches!(
            bad_checksum,
            Err(AssetContainerProviderError::ChecksumMismatch { .. })
        ),
        "{bad_checksum:?}"
    );

    let unknown = scene_manifest(0xA11C_FFFF, SectorId::new(0, 9, 9, 9), manifest.io_bytes);
    let missing = provider.open_cell(&request(unknown), token);
    assert!(
        matches!(
            &missing,
            Err(AssetContainerProviderError::Manifest(error))
                if matches!(**error, ManifestReadError::MissingRoute { .. })
        ),
        "{missing:?}"
    );
}

/// A cancelled request is rejected before any mapping is touched.
#[test]
fn cancelled_request_is_rejected() {
    let expected_body = body(0x66);
    let manifest = scene_manifest(
        0xA11C_E301,
        SectorId::new(0, 1, 2, 3),
        (CELL_HEADER_SIZE + expected_body.len()) as u64,
    );
    let stream = cell_stream(manifest, &expected_body);
    let guid = StableGuid::from_u128(manifest.scene_key);
    let file = TempContainer::write(&v2_container(&[(guid, &stream)], Codec::Raw));
    let (runtime, overlays) =
        mount(ContainerReader::from_mmap_file(file.path()).expect("validated mapping"));
    let provider = make_provider(runtime, overlays);
    let rejected = provider.open_cell(&request(manifest), CancellationToken::new(true));
    assert!(
        matches!(rejected, Err(AssetContainerProviderError::Cancelled)),
        "{rejected:?}"
    );
}
