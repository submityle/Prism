//! Adversarial parse hardening: every parsed wire field is driven to a hostile
//! value, and a legal three-codec container is corrupted byte by byte.
//!
//! The tests prove three properties for attacker-controlled bytes. First, each
//! individually crafted field violation (length, count, offset, alignment,
//! aliasing, declared-versus-actual size, self/cyclic dependency, duplicate
//! identity, `offset + len` overflow) is refused with the specific
//! [`ContainerError`] variant that names the violated invariant, and the memory
//! parser and the independent mapping parser agree on that verdict. Second,
//! corrupting a legal container — every truncation prefix, every single bit
//! flip, every single-byte `0x00`/`0xFF` replacement, and seeded random
//! mutation — never panics, never asks a source for bytes outside the buffer,
//! and never returns a silently wrong payload: whatever is accepted re-hashes
//! against the directory checksum and delivers the same bytes through both
//! parsers. Third, the same contract holds for manifest decoding, where an
//! accepted manifest must re-encode to the exact input bytes.
//!
//! The corpus container holds one raw chunk, one whole-chunk `Deflate` chunk,
//! and one `BlockDeflate` chunk mixing raw and deflated blocks, so every decode
//! path is exercised by the same mutation.

extern crate alloc;

use alloc::sync::Arc;
use alloc::vec::Vec;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::write::DeflateEncoder;
use flate2::Compression;
use prism_asset::StableGuid;
use prism_asset_container::{
    block, Codec, ContainerError, ContainerReadBudget, ContainerReadLimits, ContainerReader,
    ContainerWriter, ManifestError, MemoryRangeSource, MmapRangeSource, MmapV2DirectoryView,
    RuntimeManifest, CHUNK_FORMAT_VERSION, MAGIC, MANIFEST_MAGIC, MANIFEST_VERSION,
};

/// Version-2 container header size.
const V2_HEADER: usize = 160;

/// Version-2 directory record size.
const V2_ENTRY: usize = 80;

/// Version-2 chunk table record size.
const V2_CHUNK: usize = 64;

/// Version-1 directory record size.
const V1_ENTRY: usize = 80;

/// Block-format header size.
const BLOCK_HEADER: usize = 144;

/// Documented block-format magic; the crate keeps its copy private, so the test
/// pins the wire bytes it must accept.
const BLOCK_MAGIC: [u8; 8] = *b"PRBLKDF2";

/// Block-format index record size.
const BLOCK_RECORD: usize = 80;

/// Physical alignment of every chunk start in the corpus layout.
const CHUNK_ALIGN: usize = 64;

/// Deterministic non-repeating bytes, so a delivered payload cannot be
/// confused with a zero-filled or neighbouring window.
fn payload(len: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    let mut state = 0x9E37_79B9u32;
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state >> 24) as u8);
    }
    bytes
}

/// Deterministic adversarial selector. The generator is seeded per test, so a
/// failure is always reproducible without a captured corpus.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Returns a value in `0..bound`; `bound` must be positive.
    fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "bound must be positive");
        self.next_u64() % bound
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

fn put_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_u128(bytes: &mut [u8], at: usize, value: u128) {
    bytes[at..at + 16].copy_from_slice(&value.to_le_bytes());
}

fn get_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

fn raw_deflate(raw: &[u8]) -> Vec<u8> {
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(raw).expect("encode deflate stream");
    encoder.finish().expect("finish deflate stream")
}

/// Encodes one block-format chunk, choosing the codec of every block.
///
/// A `BlockDeflate` chunk whose blocks disagree is exactly what the container
/// `BlockDeflate` codec is meant to absorb, so this builder is the only way to
/// produce the mixed corpus case.
fn block_chunk(raw: &[u8], block_size: u32, compressed: &[bool]) -> Vec<u8> {
    let block_size = usize::try_from(block_size).expect("block size fits usize");
    assert!(block_size > 0, "block size must be positive");
    let blocks: Vec<&[u8]> = raw.chunks(block_size).collect();
    assert_eq!(blocks.len(), compressed.len(), "one codec flag per block");

    let mut index = Vec::new();
    let mut data = Vec::new();
    let mut raw_offset = 0_u64;
    for (block, deflate) in blocks.iter().zip(compressed) {
        let stored = if *deflate {
            raw_deflate(block)
        } else {
            block.to_vec()
        };
        index.extend_from_slice(&raw_offset.to_le_bytes());
        index.extend_from_slice(
            &u64::try_from(block.len())
                .expect("block length")
                .to_le_bytes(),
        );
        index.extend_from_slice(
            &u64::try_from(data.len())
                .expect("stored offset")
                .to_le_bytes(),
        );
        index.extend_from_slice(
            &u64::try_from(stored.len())
                .expect("stored length")
                .to_le_bytes(),
        );
        index.push(u8::from(*deflate));
        index.extend_from_slice(&[0; 3]);
        index.extend_from_slice(blake3::hash(block).as_bytes());
        index.extend_from_slice(&[0; 12]);
        data.extend_from_slice(&stored);
        raw_offset += u64::try_from(block.len()).expect("block length");
    }

    let raw_len = u64::try_from(raw.len()).expect("raw length");
    let mut bytes = vec![0_u8; BLOCK_HEADER];
    bytes[0..8].copy_from_slice(&BLOCK_MAGIC);
    put_u16(&mut bytes, 8, block::BLOCK_FORMAT_VERSION);
    put_u16(
        &mut bytes,
        10,
        u16::try_from(BLOCK_HEADER).expect("header size"),
    );
    put_u32(
        &mut bytes,
        16,
        u32::try_from(block_size).expect("block size"),
    );
    put_u32(
        &mut bytes,
        20,
        u32::try_from(blocks.len()).expect("block count"),
    );
    put_u64(&mut bytes, 24, raw_len);
    put_u64(
        &mut bytes,
        32,
        u64::try_from(BLOCK_HEADER + index.len() + data.len()).expect("total length"),
    );
    put_u64(
        &mut bytes,
        40,
        u64::try_from(BLOCK_HEADER).expect("index offset"),
    );
    put_u64(
        &mut bytes,
        48,
        u64::try_from(index.len()).expect("index length"),
    );
    put_u64(
        &mut bytes,
        56,
        u64::try_from(BLOCK_HEADER + index.len()).expect("data offset"),
    );
    put_u64(
        &mut bytes,
        64,
        u64::try_from(data.len()).expect("data length"),
    );
    bytes[72..104].copy_from_slice(blake3::hash(raw).as_bytes());
    bytes[104..136].copy_from_slice(blake3::hash(&index).as_bytes());
    bytes.extend_from_slice(&index);
    bytes.extend_from_slice(&data);
    bytes
}

/// One entry of a chunk: a decoded sub-range plus its absolute alignment.
struct EntrySpec {
    guid: u128,
    raw_offset: u64,
    raw_len: u64,
    alignment: u32,
}

/// One chunk of the hand-built container.
///
/// The `declared_*` fields let a test publish a table value that disagrees with
/// the physical bytes, which isolates a declared-versus-actual check from the
/// overlap checks.
struct ChunkSpec {
    codec: Codec,
    raw: Vec<u8>,
    blocks: Option<(u32, Vec<bool>)>,
    entries: Vec<EntrySpec>,
    declared_offset: Option<u64>,
    declared_stored_len: Option<u64>,
    declared_raw_len: Option<u64>,
    declared_codec: Option<Codec>,
}

impl ChunkSpec {
    fn new(codec: Codec, raw: Vec<u8>, entries: Vec<EntrySpec>) -> Self {
        Self {
            codec,
            raw,
            blocks: None,
            entries,
            declared_offset: None,
            declared_stored_len: None,
            declared_raw_len: None,
            declared_codec: None,
        }
    }

    fn stored(&self) -> Vec<u8> {
        match self.codec {
            Codec::Raw => self.raw.clone(),
            Codec::Deflate => raw_deflate(&self.raw),
            Codec::BlockDeflate => {
                let (block_size, compressed) = self.blocks.clone().expect("block layout");
                block_chunk(&self.raw, block_size, &compressed)
            }
        }
    }
}

/// A version-2 container built from explicit chunk specifications.
///
/// The builder owns the canonical layout invariants (contiguous aligned chunks,
/// zero gaps, sealed hashes) so a test can state exactly one hostile fact and
/// attribute the rejection to it.
struct Container {
    bytes: Vec<u8>,
    dir_off: usize,
    dir_len: usize,
    table_off: usize,
    table_len: usize,
    payload_off: usize,
    chunk_starts: Vec<u64>,
    stored_lens: Vec<u64>,
    raw_lens: Vec<u64>,
    entry_count: usize,
}

impl Container {
    fn build(specs: &[ChunkSpec]) -> Self {
        let entry_count: usize = specs.iter().map(|spec| spec.entries.len()).sum();
        let dir_len = entry_count * V2_ENTRY;
        let table_len = specs.len() * V2_CHUNK;
        let dir_off = V2_HEADER;
        let table_off = align_up(dir_off + dir_len, 8);
        let payload_off = align_up(table_off + table_len, CHUNK_ALIGN);

        let mut bytes = vec![0_u8; payload_off];
        let mut chunk_starts = Vec::with_capacity(specs.len());
        let mut stored_lens = Vec::with_capacity(specs.len());
        let mut raw_lens = Vec::with_capacity(specs.len());
        for spec in specs {
            let stored = spec.stored();
            let start = align_up(bytes.len(), CHUNK_ALIGN);
            bytes.resize(start, 0);
            bytes.extend_from_slice(&stored);
            let declared_raw = spec
                .declared_raw_len
                .unwrap_or(u64::try_from(spec.raw.len()).expect("raw length"));
            let declared_stored = spec
                .declared_stored_len
                .unwrap_or(u64::try_from(stored.len()).expect("stored length"));
            let extent = usize::try_from(declared_raw.max(declared_stored)).expect("extent");
            bytes.resize(start + extent, 0);
            chunk_starts.push(u64::try_from(start).expect("chunk offset"));
            stored_lens.push(declared_stored);
            raw_lens.push(declared_raw);
        }

        let mut container = Self {
            bytes,
            dir_off,
            dir_len,
            table_off,
            table_len,
            payload_off,
            chunk_starts,
            stored_lens,
            raw_lens,
            entry_count,
        };
        container.write_directory(specs);
        container.write_table(specs);
        container.write_header(specs.len());
        container.seal();
        container
    }

    fn write_header(&mut self, chunk_count: usize) {
        let total = u64::try_from(self.bytes.len()).expect("total length");
        let bytes = &mut self.bytes;
        bytes[0..8].copy_from_slice(&MAGIC);
        put_u16(bytes, 8, CHUNK_FORMAT_VERSION);
        put_u16(bytes, 10, u16::try_from(V2_HEADER).expect("header size"));
        put_u32(
            bytes,
            16,
            u32::try_from(self.entry_count).expect("entry count"),
        );
        put_u32(bytes, 20, u32::try_from(chunk_count).expect("chunk count"));
        put_u64(bytes, 24, u64::try_from(self.dir_off).expect("dir offset"));
        put_u64(bytes, 32, u64::try_from(self.dir_len).expect("dir length"));
        put_u64(
            bytes,
            40,
            u64::try_from(self.table_off).expect("table offset"),
        );
        put_u64(
            bytes,
            48,
            u64::try_from(self.table_len).expect("table length"),
        );
        put_u64(
            bytes,
            56,
            u64::try_from(self.payload_off).expect("payload offset"),
        );
        put_u64(bytes, 64, total);
    }

    fn write_directory(&mut self, specs: &[ChunkSpec]) {
        let mut cursor = self.dir_off;
        for (chunk_index, spec) in specs.iter().enumerate() {
            for entry in &spec.entries {
                let hash = usize::try_from(entry.raw_offset)
                    .ok()
                    .zip(usize::try_from(entry.raw_offset + entry.raw_len).ok())
                    .and_then(|(start, end)| spec.raw.get(start..end))
                    .map_or_else(
                        || *blake3::hash(b"hostile entry range").as_bytes(),
                        |slice| *blake3::hash(slice).as_bytes(),
                    );
                let record = &mut self.bytes[cursor..cursor + V2_ENTRY];
                put_u128(record, 0, entry.guid);
                put_u32(record, 16, u32::try_from(chunk_index).expect("chunk index"));
                put_u64(record, 24, entry.raw_offset);
                put_u64(record, 32, entry.raw_len);
                record[40..72].copy_from_slice(&hash);
                put_u32(record, 72, entry.alignment);
                cursor += V2_ENTRY;
            }
        }
    }

    fn write_table(&mut self, specs: &[ChunkSpec]) {
        for (index, spec) in specs.iter().enumerate() {
            let offset = spec.declared_offset.unwrap_or(self.chunk_starts[index]);
            let stored_len = self.stored_lens[index];
            let raw_len = self.raw_lens[index];
            let codec = spec.declared_codec.unwrap_or(spec.codec) as u8;
            let hash = *blake3::hash(&spec.raw).as_bytes();
            let at = self.table_off + index * V2_CHUNK;
            let record = &mut self.bytes[at..at + V2_CHUNK];
            put_u64(record, 0, offset);
            put_u64(record, 8, stored_len);
            put_u64(record, 16, raw_len);
            record[24] = codec;
            record[28..60].copy_from_slice(&hash);
        }
    }

    /// Recomputes the two metadata digests after a directory/table mutation so
    /// only the intended invariant is left violated.
    fn seal(&mut self) {
        let directory = blake3::hash(&self.bytes[self.dir_off..self.dir_off + self.dir_len]);
        self.bytes[72..104].copy_from_slice(directory.as_bytes());
        let table = blake3::hash(&self.bytes[self.table_off..self.table_off + self.table_len]);
        self.bytes[104..136].copy_from_slice(table.as_bytes());
    }

    fn entry_record(&mut self, index: usize) -> &mut [u8] {
        let at = self.dir_off + index * V2_ENTRY;
        &mut self.bytes[at..at + V2_ENTRY]
    }

    fn chunk_record(&mut self, index: usize) -> &mut [u8] {
        let at = self.table_off + index * V2_CHUNK;
        &mut self.bytes[at..at + V2_CHUNK]
    }

    fn set_entry_u32(&mut self, index: usize, field: usize, value: u32) {
        put_u32(self.entry_record(index), field, value);
        self.seal();
    }

    fn set_entry_u64(&mut self, index: usize, field: usize, value: u64) {
        put_u64(self.entry_record(index), field, value);
        self.seal();
    }

    fn set_entry_guid(&mut self, index: usize, value: u128) {
        put_u128(self.entry_record(index), 0, value);
        self.seal();
    }

    fn set_entry_hash(&mut self, index: usize, hash: [u8; 32]) {
        self.entry_record(index)[40..72].copy_from_slice(&hash);
        self.seal();
    }

    /// Copies the range and digest of one entry onto another without touching
    /// the identity, which is the only way to declare the same interval twice
    /// while every digest still matches its bytes.
    fn copy_entry_range(&mut self, from: usize, to: usize) {
        let source = self.dir_off + from * V2_ENTRY + 24;
        let destination = self.dir_off + to * V2_ENTRY + 24;
        let record = self.bytes[source..source + 48].to_vec();
        self.bytes[destination..destination + 48].copy_from_slice(&record);
        self.seal();
    }

    fn set_chunk_u8(&mut self, index: usize, field: usize, value: u8) {
        self.chunk_record(index)[field] = value;
        self.seal();
    }

    fn set_chunk_u64(&mut self, index: usize, field: usize, value: u64) {
        put_u64(self.chunk_record(index), field, value);
        self.seal();
    }

    fn chunk_start(&self, index: usize) -> usize {
        usize::try_from(self.chunk_starts[index]).expect("chunk offset")
    }
}

/// The corpus container: one raw chunk, one whole-chunk `Deflate` chunk, and
/// one mixed `BlockDeflate` chunk.
fn three_codec_container() -> Container {
    let specs = vec![
        ChunkSpec::new(
            Codec::Raw,
            payload(96),
            vec![EntrySpec {
                guid: 0x0101,
                raw_offset: 0,
                raw_len: 96,
                alignment: 8,
            }],
        ),
        ChunkSpec::new(
            Codec::Deflate,
            payload(120),
            vec![
                EntrySpec {
                    guid: 0x0102,
                    raw_offset: 0,
                    raw_len: 64,
                    alignment: 1,
                },
                EntrySpec {
                    guid: 0x0103,
                    raw_offset: 64,
                    raw_len: 56,
                    alignment: 1,
                },
            ],
        ),
        ChunkSpec {
            blocks: Some((64, vec![false, true, false])),
            ..ChunkSpec::new(
                Codec::BlockDeflate,
                payload(160),
                vec![
                    EntrySpec {
                        guid: 0x0104,
                        raw_offset: 0,
                        raw_len: 64,
                        alignment: 1,
                    },
                    EntrySpec {
                        guid: 0x0105,
                        raw_offset: 64,
                        raw_len: 96,
                        alignment: 1,
                    },
                ],
            )
        },
    ];
    Container::build(&specs)
}

/// Removes the temporary container on drop so a failed assertion cannot leak
/// files between runs.
struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "prism-adversarial-{tag}-{}-{}.prism",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        Self { path }
    }

    fn write(&self, bytes: &[u8]) {
        std::fs::write(&self.path, bytes).expect("write temporary container");
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Why a byte vector was refused by the mapping path: either the mapping could
/// not be created at all, or the validated directory view rejected the bytes.
#[derive(Debug)]
enum Refusal {
    Mapping(String),
    Parsed(ContainerError),
}

fn map_container(temp: &TempFile, bytes: &[u8]) -> Result<MmapV2DirectoryView, Refusal> {
    temp.write(bytes);
    let source =
        MmapRangeSource::open(temp.path()).map_err(|error| Refusal::Mapping(error.to_string()))?;
    MmapV2DirectoryView::from_source(Arc::new(source), ContainerReadBudget::default())
        .map_err(Refusal::Parsed)
}

/// A container is self-consistent only if every entry re-hashes to its declared
/// directory checksum and the declared totals match the accepted bytes.
fn assert_self_consistent(reader: &ContainerReader, source_len: usize, label: &str) {
    let info = reader.info();
    assert_eq!(
        info.total_len as usize, source_len,
        "{label}: accepted bytes disagree with the declared length"
    );
    assert_eq!(
        info.entry_count as usize,
        reader.guids().count(),
        "{label}: declared entry count"
    );
    for guid in reader.guids() {
        let entry = reader.entry(guid).expect("indexed entry is present");
        let delivered = reader
            .read_all(guid)
            .unwrap_or_else(|error| panic!("{label}: accepted entry failed to deliver: {error}"));
        assert_eq!(
            delivered.len() as u64,
            entry.raw_len,
            "{label}: entry length"
        );
        assert_eq!(
            blake3::hash(&delivered).as_bytes(),
            &entry.hash,
            "{label}: silently wrong bytes for {guid:?}"
        );
    }
}

/// Hostile bytes must fail with a parse-class error. A `Source` error would mean
/// the parser asked for bytes outside the buffer it was handed, and a backend or
/// decode-report error would mean it blamed its own plumbing for bad input.
fn assert_explicit_rejection(error: &ContainerError, label: &str) {
    let classified = matches!(
        error,
        ContainerError::Truncated
            | ContainerError::BadMagic
            | ContainerError::UnsupportedVersion(_)
            | ContainerError::InvalidHeader
            | ContainerError::InvalidDirectory
            | ContainerError::IntegerOverflow
            | ContainerError::OutOfBounds
            | ContainerError::DuplicateGuid(_)
            | ContainerError::UnsupportedCodec(_)
            | ContainerError::CodecNotSupportedForLayout(_)
            | ContainerError::HashMismatch
            | ContainerError::CompressionFailed
            | ContainerError::InvalidRange
            | ContainerError::InvalidAlignment
            | ContainerError::LengthMismatch
            | ContainerError::ResourceLimit { .. }
            | ContainerError::AllocationFailed { .. }
            | ContainerError::MissingAsset(_)
    );
    assert!(classified, "{label}: unclassified rejection {error:?}");
}

/// Accept-or-reject with self-consistency on acceptance.
fn check_bytes(bytes: &[u8], label: &str) {
    match ContainerReader::new(bytes.to_vec()) {
        Ok(reader) => assert_self_consistent(&reader, bytes.len(), label),
        Err(error) => assert_explicit_rejection(&error, label),
    }
}

/// Both independent version-2 parsers must agree on acceptance, and when they
/// accept they must expose the same directory and the same payload bytes.
fn assert_parsers_agree(bytes: &[u8], temp: &TempFile, label: &str) {
    let memory = ContainerReader::new(bytes.to_vec());
    let mapped = map_container(temp, bytes);
    match (memory, mapped) {
        (Ok(reader), Ok(view)) => {
            assert_eq!(
                reader.info().total_len,
                view.info().total_len,
                "{label}: total length"
            );
            let memory_guids: Vec<_> = reader.guids().collect();
            let view_guids: Vec<_> = view.guids().collect();
            assert_eq!(memory_guids, view_guids, "{label}: directory");
            for guid in view.guids() {
                let from_memory = reader
                    .read_all(guid)
                    .unwrap_or_else(|error| panic!("{label}: {guid:?} via memory: {error}"));
                let from_view = view
                    .entry_payload(guid)
                    .unwrap_or_else(|error| panic!("{label}: {guid:?} via mapping: {error}"));
                assert_eq!(
                    from_memory,
                    from_view.as_bytes(),
                    "{label}: parsers disagree on {guid:?}"
                );
            }
        }
        (Err(_), Err(_)) => {}
        (Ok(_), Err(reason)) => {
            panic!("{label}: mapping rejected a container the memory parser accepted: {reason:?}")
        }
        (Err(error), Ok(_)) => {
            panic!("{label}: mapping accepted a container the memory parser rejected: {error:?}")
        }
    }
}

/// One hostile container mutation plus the single error class it must produce.
struct Case {
    what: &'static str,
    patch: fn(&mut Container),
    expected: ContainerError,
}

/// Applies every case to a fresh corpus container and checks that the memory
/// parser and the independent mapping parser both refuse it with the same
/// variant.
fn run_cases(cases: &[Case]) {
    let temp = TempFile::new("cases");
    for case in cases {
        let mut container = three_codec_container();
        (case.patch)(&mut container);
        let Err(error) = ContainerReader::new(container.bytes.clone()) else {
            panic!("{}: hostile container was accepted", case.what);
        };
        assert_eq!(&error, &case.expected, "{}: memory parser", case.what);
        match map_container(&temp, &container.bytes) {
            Err(Refusal::Parsed(mapped)) => assert_eq!(
                &mapped, &case.expected,
                "{}: mapping parser disagrees",
                case.what
            ),
            Err(Refusal::Mapping(reason)) => {
                panic!("{}: mapping failed unexpectedly: {reason}", case.what)
            }
            Ok(_) => panic!("{}: mapping parser accepted a hostile container", case.what),
        }
    }
}

/// The corpus container is legal and every codec is served byte-exactly.
#[test]
fn legal_container_with_all_three_codecs_is_served_exactly() {
    let container = three_codec_container();
    let temp = TempFile::new("legal");
    let reader = ContainerReader::new(container.bytes.clone()).expect("legal container");
    assert_self_consistent(&reader, container.bytes.len(), "corpus");

    let view = map_container(&temp, &container.bytes).expect("mapped corpus");
    for codec in [Codec::Raw, Codec::BlockDeflate, Codec::Deflate] {
        let guids: Vec<_> = reader
            .guids()
            .filter(|guid| reader.entry(*guid).expect("entry").codec == codec)
            .collect();
        assert!(!guids.is_empty(), "corpus must cover {codec:?}");
        for guid in guids {
            let entry = reader.entry(guid).expect("entry");
            let expected = reader.read_all(guid).expect("payload");
            assert_eq!(
                view.entry_payload(guid).expect("mapped payload").as_bytes(),
                expected.as_slice()
            );
            assert_eq!(expected.len() as u64, entry.raw_len);
        }
    }
}

/// Every header field is refused by name.
#[test]
fn v2_header_field_matrix_is_rejected() {
    let cases = [
        Case {
            what: "magic",
            patch: |container| container.bytes[0] ^= 0xFF,
            expected: ContainerError::BadMagic,
        },
        Case {
            what: "version",
            patch: |container| put_u16(&mut container.bytes, 8, 3),
            expected: ContainerError::UnsupportedVersion(3),
        },
        Case {
            what: "header size",
            patch: |container| put_u16(&mut container.bytes, 10, 159),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "reserved word",
            patch: |container| put_u32(&mut container.bytes, 12, 1),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "reserved tail",
            patch: |container| container.bytes[136] = 1,
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "directory offset",
            patch: |container| put_u64(&mut container.bytes, 24, 161),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "directory length",
            patch: |container| put_u64(&mut container.bytes, 32, 0),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "table offset unaligned",
            patch: |container| {
                let offset = u64::try_from(container.table_off).expect("table offset") + 4;
                put_u64(&mut container.bytes, 40, offset);
            },
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "table offset before the directory end",
            patch: |container| put_u64(&mut container.bytes, 40, 160),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "table length",
            patch: |container| {
                let length = u64::try_from(container.table_len).expect("table length") + 64;
                put_u64(&mut container.bytes, 48, length);
            },
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "payload offset before the table end",
            patch: |container| {
                let offset = u64::try_from(container.table_off).expect("table offset");
                put_u64(&mut container.bytes, 56, offset);
            },
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "total length short",
            patch: |container| {
                let total = u64::try_from(container.bytes.len()).expect("total") - 1;
                put_u64(&mut container.bytes, 64, total);
            },
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "total length long",
            patch: |container| {
                let total = u64::try_from(container.bytes.len()).expect("total") + 1;
                put_u64(&mut container.bytes, 64, total);
            },
            expected: ContainerError::Truncated,
        },
        Case {
            what: "entry count",
            patch: |container| put_u32(&mut container.bytes, 16, 6),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "chunk count",
            patch: |container| put_u32(&mut container.bytes, 20, 4),
            expected: ContainerError::InvalidHeader,
        },
        Case {
            what: "directory hash",
            patch: |container| container.bytes[72] ^= 0x01,
            expected: ContainerError::HashMismatch,
        },
        Case {
            what: "table hash",
            patch: |container| container.bytes[104] ^= 0x01,
            expected: ContainerError::HashMismatch,
        },
        Case {
            what: "table to payload gap",
            patch: |container| {
                let at = container.payload_off - 1;
                container.bytes[at] = 1;
            },
            expected: ContainerError::InvalidHeader,
        },
    ];
    run_cases(&cases);
}

/// Every chunk table field is refused by name.
#[test]
fn v2_chunk_record_field_matrix_is_rejected() {
    let cases = [
        Case {
            what: "chunk offset below the payload",
            patch: |container| {
                let offset = u64::try_from(container.payload_off).expect("payload offset") - 64;
                container.set_chunk_u64(0, 0, offset);
            },
            expected: ContainerError::OutOfBounds,
        },
        Case {
            what: "chunk offset plus stored length overflow",
            patch: |container| container.set_chunk_u64(0, 0, u64::MAX - 8),
            expected: ContainerError::IntegerOverflow,
        },
        Case {
            what: "raw chunk stored length",
            patch: |container| container.set_chunk_u64(0, 8, 95),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "raw chunk raw length",
            patch: |container| container.set_chunk_u64(0, 16, 97),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "chunk codec",
            patch: |container| container.set_chunk_u8(0, 24, 7),
            expected: ContainerError::UnsupportedCodec(7),
        },
        Case {
            what: "chunk reserved low",
            patch: |container| container.set_chunk_u8(0, 25, 1),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "chunk reserved high",
            patch: |container| container.set_chunk_u8(0, 60, 1),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "chunk overlap",
            patch: |container| {
                let offset = container.chunk_starts[0];
                container.set_chunk_u64(1, 0, offset);
            },
            expected: ContainerError::OutOfBounds,
        },
        Case {
            what: "chunk stored length past the end",
            patch: |container| {
                let stored = container.stored_lens[2] + 1;
                container.set_chunk_u64(2, 8, stored);
            },
            expected: ContainerError::OutOfBounds,
        },
        Case {
            what: "last chunk ends early",
            patch: |container| {
                let stored = container.stored_lens[2] - 1;
                container.set_chunk_u64(2, 8, stored);
            },
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "nonzero padding between chunks",
            patch: |container| {
                let at = container.chunk_start(1) - 1;
                container.bytes[at] = 1;
            },
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "chunk payload",
            patch: |container| {
                let at = container.chunk_start(0);
                container.bytes[at] ^= 0x01;
            },
            expected: ContainerError::HashMismatch,
        },
    ];
    run_cases(&cases);
}

/// Every directory record field is refused by name, including aliasing.
#[test]
fn v2_directory_record_field_matrix_is_rejected() {
    let cases = [
        Case {
            what: "duplicate guid",
            patch: |container| container.set_entry_guid(1, 0x0101),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "descending guid",
            patch: |container| container.set_entry_guid(0, 0x0200),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "chunk id",
            patch: |container| container.set_entry_u32(0, 16, 3),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "entry reserved low",
            patch: |container| container.set_entry_u32(0, 20, 1),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "entry reserved high",
            patch: |container| container.set_entry_u32(0, 76, 1),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "entry past the chunk end",
            patch: |container| container.set_entry_u64(0, 32, 97),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "entry aliases a preceding range",
            patch: |container| container.copy_entry_range(1, 2),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "entry nests inside a preceding range",
            patch: |container| {
                let chunk = payload(160);
                container.set_entry_u64(4, 24, 0);
                container.set_entry_u64(4, 32, 56);
                container.set_entry_hash(4, *blake3::hash(&chunk[0..56]).as_bytes());
            },
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "zero alignment",
            patch: |container| container.set_entry_u32(0, 72, 0),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "alignment not a power of two",
            patch: |container| container.set_entry_u32(0, 72, 3),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "alignment stricter than the absolute offset",
            patch: |container| container.set_entry_u32(1, 72, 4096),
            expected: ContainerError::InvalidDirectory,
        },
        Case {
            what: "entry offset plus length overflow",
            patch: |container| container.set_entry_u64(0, 24, u64::MAX - 4),
            expected: ContainerError::IntegerOverflow,
        },
        Case {
            what: "entry hash",
            patch: |container| {
                let record = container.entry_record(0);
                record[40] ^= 0x01;
                container.seal();
            },
            expected: ContainerError::HashMismatch,
        },
    ];
    run_cases(&cases);
}

/// A table length that disagrees with the decoded payload is refused, and the
/// refusal comes from the decoder rather than from a layout accident.
#[test]
fn v2_declared_chunk_lengths_must_match_decoded_payload() {
    // The last chunk is `BlockDeflate`, so its stored length exceeds its raw
    // length by the block header alone and a raw-length change cannot disturb
    // the `offset + max(raw, stored) == total_len` layout invariant.
    let mut container = three_codec_container();
    assert!(
        container.stored_lens[2] > container.raw_lens[2],
        "the corpus block chunk must store wider than it decodes"
    );
    let wider = container.raw_lens[2] + 1;
    container.set_chunk_u64(2, 16, wider);
    let error = ContainerReader::new(container.bytes.clone()).expect_err("declared too wide");
    assert_eq!(error, ContainerError::InvalidDirectory);

    let mut container = three_codec_container();
    let narrower = container.raw_lens[2] - 1;
    container.set_chunk_u64(2, 16, narrower);
    // Shrink the final entry too, so the directory gate does not fire first.
    container.set_entry_u64(4, 32, 95);
    let error = ContainerReader::new(container.bytes.clone()).expect_err("declared too narrow");
    assert_eq!(error, ContainerError::InvalidDirectory);

    // A whole-chunk `Deflate` chunk must declare exactly its decoded length.
    let mut container = three_codec_container();
    let wider = container.raw_lens[1] + 1;
    container.set_chunk_u64(1, 16, wider);
    let error = ContainerReader::new(container.bytes.clone()).expect_err("deflate too wide");
    assert_eq!(error, ContainerError::CompressionFailed);

    let mut container = three_codec_container();
    let narrower = container.raw_lens[1] - 1;
    container.set_chunk_u64(1, 16, narrower);
    container.set_entry_u64(2, 32, 55);
    let error = ContainerReader::new(container.bytes.clone()).expect_err("deflate too narrow");
    assert_eq!(error, ContainerError::CompressionFailed);
}

/// A zero-length entry is legal at a chunk boundary and must deliver empty
/// bytes, not a borrowed window of its neighbours.
#[test]
fn v2_zero_length_entry_is_accepted_and_delivers_empty_bytes() {
    let raw = payload(64);
    let specs = vec![ChunkSpec::new(
        Codec::Raw,
        raw.clone(),
        vec![
            EntrySpec {
                guid: 0x0301,
                raw_offset: 0,
                raw_len: 64,
                alignment: 1,
            },
            EntrySpec {
                guid: 0x0302,
                raw_offset: 64,
                raw_len: 0,
                alignment: 1,
            },
        ],
    )];
    let container = Container::build(&specs);
    let reader = ContainerReader::new(container.bytes.clone()).expect("zero-length entry");
    let empty = reader
        .read_all(StableGuid::from_u128(0x0302))
        .expect("empty payload");
    assert!(empty.is_empty());
    assert_eq!(
        reader
            .read_all(StableGuid::from_u128(0x0301))
            .expect("first payload"),
        raw
    );

    // The same empty entry one byte past the chunk end is not a legal boundary.
    let specs = vec![ChunkSpec::new(
        Codec::Raw,
        payload(64),
        vec![EntrySpec {
            guid: 0x0303,
            raw_offset: 65,
            raw_len: 0,
            alignment: 1,
        }],
    )];
    let container = Container::build(&specs);
    let error = ContainerReader::new(container.bytes.clone()).expect_err("offset past the chunk");
    assert_eq!(error, ContainerError::InvalidDirectory);

    // A declared chunk that no entry references is a directory defect even when
    // every byte range is individually well formed.
    let specs = vec![ChunkSpec::new(Codec::Raw, Vec::new(), Vec::new())];
    let container = Container::build(&specs);
    let error = ContainerReader::new(container.bytes.clone()).expect_err("unreferenced chunk");
    assert_eq!(error, ContainerError::InvalidDirectory);
}

/// Record and byte ceilings are enforced before any allocation or decode.
#[test]
fn v2_record_and_byte_limits_are_enforced() {
    let container = three_codec_container();
    let mount = |limits: ContainerReadLimits| {
        ContainerReader::with_budget(container.bytes.clone(), ContainerReadBudget::new(limits))
    };

    assert_eq!(
        mount(ContainerReadLimits {
            max_records: 4,
            ..ContainerReadLimits::default()
        })
        .expect_err("entry count"),
        ContainerError::ResourceLimit {
            resource: "entry count",
            requested: 5,
            limit: 4,
        }
    );

    for (limits, resource) in [
        (
            ContainerReadLimits {
                max_metadata_bytes: 100,
                ..ContainerReadLimits::default()
            },
            "metadata bytes",
        ),
        (
            ContainerReadLimits {
                max_stored_unit_bytes: 10,
                ..ContainerReadLimits::default()
            },
            "stored unit bytes",
        ),
        (
            ContainerReadLimits {
                max_decoded_unit_bytes: 100,
                ..ContainerReadLimits::default()
            },
            "decoded unit bytes",
        ),
        (
            ContainerReadLimits {
                max_in_flight_bytes: 8,
                ..ContainerReadLimits::default()
            },
            "in-flight bytes",
        ),
        (
            ContainerReadLimits {
                max_container_bytes: 8,
                ..ContainerReadLimits::default()
            },
            "container bytes",
        ),
    ] {
        let error = mount(limits).expect_err(resource);
        assert!(
            matches!(&error, ContainerError::ResourceLimit { resource: name, .. } if *name == resource),
            "{resource}: {error:?}"
        );
    }
}

/// Read-path limits and out-of-range requests are classified, never clamped.
#[test]
fn read_path_limits_and_range_requests_are_classified() {
    let container = three_codec_container();
    let reader = ContainerReader::new(container.bytes.clone()).expect("legal container");
    let first = StableGuid::from_u128(0x0101);

    let narrow = ContainerReader::with_budget(
        container.bytes.clone(),
        ContainerReadBudget::new(ContainerReadLimits {
            max_output_bytes: 10,
            ..ContainerReadLimits::default()
        }),
    )
    .expect("mount does not need output bytes");
    assert_eq!(
        narrow.read_all(first).expect_err("output bytes"),
        ContainerError::ResourceLimit {
            resource: "output bytes",
            requested: 96,
            limit: 10,
        }
    );

    assert_eq!(
        reader
            .read_range_owned(first, 0, 97)
            .expect_err("past the end"),
        ContainerError::InvalidRange
    );
    assert_eq!(
        reader
            .read_range(first, 92, &mut [0_u8; 8])
            .expect_err("straddles the end"),
        ContainerError::InvalidRange
    );
    let missing = StableGuid::from_u128(0x9999);
    assert_eq!(
        reader
            .read_range(missing, 0, &mut [0_u8; 1])
            .expect_err("missing asset"),
        ContainerError::MissingAsset(missing)
    );

    let expected = reader.read_all(first).expect("payload");
    let tail = reader.read_range_owned(first, 90, 6).expect("tail range");
    assert_eq!(tail.as_slice(), &expected[90..96]);
}

/// Every block index field is refused by name through the block parser.
#[test]
fn block_index_field_matrix_is_rejected() {
    let raw = payload(160);
    let legal = block_chunk(&raw, 64, &[false, true, false]);
    let budget = ContainerReadBudget::default();
    let memory = MemoryRangeSource::new(legal.clone());
    assert!(
        block::parse_index(&memory, 0, legal.len() as u64, 0, &budget).is_ok(),
        "the mixed block chunk must be legal"
    );

    struct BlockCase {
        what: &'static str,
        patch: fn(&mut Vec<u8>),
        expected: ContainerError,
    }

    fn seal_index(bytes: &mut [u8]) {
        let index_len = usize::try_from(get_u64(bytes, 48)).expect("index length");
        let digest = *blake3::hash(&bytes[BLOCK_HEADER..BLOCK_HEADER + index_len]).as_bytes();
        bytes[104..136].copy_from_slice(&digest);
    }

    let cases = [
        BlockCase {
            what: "magic",
            patch: |bytes| bytes[0] ^= 0xFF,
            expected: ContainerError::BadMagic,
        },
        BlockCase {
            what: "version",
            patch: |bytes| put_u16(bytes, 8, 3),
            expected: ContainerError::UnsupportedVersion(3),
        },
        BlockCase {
            what: "header size",
            patch: |bytes| put_u16(bytes, 10, 143),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "reserved word",
            patch: |bytes| put_u32(bytes, 12, 1),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "reserved tail",
            patch: |bytes| bytes[136] = 1,
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "block size zero",
            patch: |bytes| put_u32(bytes, 16, 0),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "block size above the ceiling",
            patch: |bytes| put_u32(bytes, 16, 16 * 1024 * 1024 + 1),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "block count",
            patch: |bytes| put_u32(bytes, 20, 4),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "index offset",
            patch: |bytes| put_u64(bytes, 40, 145),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "index length",
            patch: |bytes| put_u64(bytes, 48, 0),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "data offset",
            patch: |bytes| put_u64(bytes, 56, 145),
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "total length",
            patch: |bytes| {
                let total = get_u64(bytes, 32) + 1;
                put_u64(bytes, 32, total);
            },
            expected: ContainerError::InvalidHeader,
        },
        BlockCase {
            what: "index hash",
            patch: |bytes| bytes[104] ^= 0x01,
            expected: ContainerError::HashMismatch,
        },
        BlockCase {
            what: "record raw offset",
            patch: |bytes| {
                put_u64(bytes, BLOCK_HEADER, 1);
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record raw length zero",
            patch: |bytes| {
                put_u64(bytes, BLOCK_HEADER + 8, 0);
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record raw length past the block size",
            patch: |bytes| {
                put_u64(bytes, BLOCK_HEADER + 8, 65);
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record stored offset",
            patch: |bytes| {
                put_u64(bytes, BLOCK_HEADER + 16, 1);
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record stored length zero",
            patch: |bytes| {
                put_u64(bytes, BLOCK_HEADER + 24, 0);
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record codec",
            patch: |bytes| {
                bytes[BLOCK_HEADER + 32] = 2;
                seal_index(bytes);
            },
            expected: ContainerError::UnsupportedCodec(2),
        },
        BlockCase {
            what: "raw block stored length",
            patch: |bytes| {
                put_u64(bytes, BLOCK_HEADER + 24, 65);
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record reserved low",
            patch: |bytes| {
                bytes[BLOCK_HEADER + 33] = 1;
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "record reserved high",
            patch: |bytes| {
                bytes[BLOCK_HEADER + 68] = 1;
                seal_index(bytes);
            },
            expected: ContainerError::InvalidDirectory,
        },
        BlockCase {
            what: "deflate block stored length past the data region",
            patch: |bytes| {
                let data_len = get_u64(bytes, 64);
                put_u64(bytes, BLOCK_HEADER + BLOCK_RECORD + 24, data_len + 1);
                seal_index(bytes);
            },
            expected: ContainerError::OutOfBounds,
        },
    ];

    for case in cases {
        let mut bytes = legal.clone();
        (case.patch)(&mut bytes);
        let source = MemoryRangeSource::new(bytes.clone());
        let error = block::parse_index(&source, 0, bytes.len() as u64, 0, &budget)
            .err()
            .unwrap_or_else(|| panic!("{}: hostile block index was accepted", case.what));
        assert_eq!(error, case.expected, "{}", case.what);
    }

    // A record-level digest is checked when the block is decoded, not when the
    // index is parsed: the index is structurally valid but the payload lies.
    let mut bytes = legal;
    bytes[BLOCK_HEADER + 36] ^= 0x01;
    seal_index(&mut bytes);
    let source = MemoryRangeSource::new(bytes.clone());
    let index =
        block::parse_index(&source, 0, bytes.len() as u64, 0, &budget).expect("valid index");
    assert_eq!(
        index
            .validate_all(&source, &budget)
            .expect_err("block digest"),
        ContainerError::HashMismatch
    );

    let mut bytes = block_chunk(&raw, 64, &[false, true, false]);
    bytes[72] ^= 0x01;
    let source = MemoryRangeSource::new(bytes.clone());
    let index =
        block::parse_index(&source, 0, bytes.len() as u64, 0, &budget).expect("valid index");
    assert_eq!(
        index
            .validate_all(&source, &budget)
            .expect_err("chunk digest"),
        ContainerError::HashMismatch
    );
}

/// The version-1 layout keeps its own stricter classifications.
#[test]
fn v1_layout_matrix_is_rejected() {
    let first = StableGuid::from_u128(0x0501);
    let second = StableGuid::from_u128(0x0502);
    let build = || {
        let mut writer = ContainerWriter::new();
        writer.add(first, payload(96)).expect("v1 first entry");
        writer
            .add_aligned(second, payload(64), 8)
            .expect("v1 second entry");
        writer.finish().expect("v1 container")
    };
    assert!(
        ContainerReader::new(build()).is_ok(),
        "the v1 corpus is legal"
    );

    let base = build();
    let record = |index: usize| 96 + index * V1_ENTRY;

    fn seal_v1(bytes: &mut [u8]) {
        let dir_len = usize::try_from(get_u64(bytes, 28)).expect("directory length");
        let digest = *blake3::hash(&bytes[96..96 + dir_len]).as_bytes();
        bytes[52..84].copy_from_slice(&digest);
    }

    struct V1Case {
        what: &'static str,
        patch: fn(&mut Vec<u8>, usize),
        expected: ContainerError,
    }

    let cases = [
        V1Case {
            what: "magic",
            patch: |bytes, _| bytes[0] ^= 0xFF,
            expected: ContainerError::BadMagic,
        },
        V1Case {
            what: "version",
            patch: |bytes, _| put_u16(bytes, 8, 3),
            expected: ContainerError::UnsupportedVersion(3),
        },
        V1Case {
            what: "header size",
            patch: |bytes, _| put_u16(bytes, 10, 95),
            expected: ContainerError::InvalidHeader,
        },
        V1Case {
            what: "reserved word",
            patch: |bytes, _| put_u32(bytes, 12, 1),
            expected: ContainerError::InvalidHeader,
        },
        V1Case {
            what: "reserved tail",
            patch: |bytes, _| bytes[84] = 1,
            expected: ContainerError::InvalidHeader,
        },
        V1Case {
            what: "entry count",
            patch: |bytes, _| put_u32(bytes, 16, 3),
            expected: ContainerError::InvalidHeader,
        },
        V1Case {
            what: "directory offset",
            patch: |bytes, _| put_u64(bytes, 20, 97),
            expected: ContainerError::InvalidHeader,
        },
        V1Case {
            what: "total length long",
            patch: |bytes, _| {
                let total = u64::try_from(bytes.len()).expect("total") + 1;
                put_u64(bytes, 44, total);
            },
            expected: ContainerError::Truncated,
        },
        V1Case {
            what: "directory hash",
            patch: |bytes, _| bytes[52] ^= 0x01,
            expected: ContainerError::HashMismatch,
        },
        V1Case {
            what: "codec",
            patch: |bytes, base| bytes[base + 40] = 7,
            expected: ContainerError::UnsupportedCodec(7),
        },
        V1Case {
            what: "block deflate is not a v1 codec",
            patch: |bytes, base| bytes[base + 40] = 2,
            expected: ContainerError::CodecNotSupportedForLayout(Codec::BlockDeflate),
        },
        V1Case {
            what: "record reserved",
            patch: |bytes, base| bytes[base + 41] = 1,
            expected: ContainerError::InvalidDirectory,
        },
        V1Case {
            what: "raw stored length",
            patch: |bytes, base| put_u64(bytes, base + 24, 95),
            expected: ContainerError::InvalidDirectory,
        },
        V1Case {
            what: "zero alignment",
            patch: |bytes, base| put_u32(bytes, base + 76, 0),
            expected: ContainerError::InvalidAlignment,
        },
        V1Case {
            what: "alignment not a power of two",
            patch: |bytes, base| put_u32(bytes, base + 76, 3),
            expected: ContainerError::InvalidAlignment,
        },
        V1Case {
            what: "alignment stricter than the offset",
            patch: |bytes, base| put_u32(bytes, base + 76, 512),
            expected: ContainerError::InvalidDirectory,
        },
        V1Case {
            what: "offset plus stored length overflow",
            patch: |bytes, base| put_u64(bytes, base + 16, u64::MAX - 8),
            expected: ContainerError::IntegerOverflow,
        },
        V1Case {
            what: "offset below the payload",
            patch: |bytes, base| put_u64(bytes, base + 16, 96),
            expected: ContainerError::OutOfBounds,
        },
        V1Case {
            what: "overlapping ranges",
            patch: |bytes, base| {
                let offset = get_u64(bytes, base + 16);
                put_u64(bytes, base + V1_ENTRY + 16, offset);
            },
            expected: ContainerError::OutOfBounds,
        },
        V1Case {
            what: "duplicate guid",
            patch: |bytes, base| {
                let guid = bytes[base..base + 16].to_vec();
                bytes[base + V1_ENTRY..base + V1_ENTRY + 16].copy_from_slice(&guid);
            },
            expected: ContainerError::DuplicateGuid(first),
        },
        V1Case {
            what: "entry hash",
            patch: |bytes, base| bytes[base + 44] ^= 0x01,
            expected: ContainerError::HashMismatch,
        },
    ];

    for case in cases {
        let mut bytes = base.clone();
        (case.patch)(&mut bytes, record(0));
        if case.what != "directory hash" {
            seal_v1(&mut bytes);
        }
        let error = ContainerReader::new(bytes)
            .err()
            .unwrap_or_else(|| panic!("{}: hostile v1 container was accepted", case.what));
        assert_eq!(error, case.expected, "{}", case.what);
    }
}

/// Every truncation prefix of the corpus is refused as `Truncated`.
#[test]
fn every_prefix_of_the_legal_container_is_truncated() {
    let container = three_codec_container();
    let temp = TempFile::new("prefix");
    let total = container.bytes.len();
    let boundaries = [
        1,
        7,
        8,
        11,
        12,
        159,
        160,
        168,
        559,
        560,
        751,
        752,
        767,
        768,
        total - 1,
    ];
    for length in 0..total {
        let prefix = &container.bytes[..length];
        let Some(error) = ContainerReader::new(prefix.to_vec()).err() else {
            panic!("prefix {length}: accepted a truncated container");
        };
        assert_eq!(error, ContainerError::Truncated, "prefix {length}");

        if length % 61 == 0 || boundaries.contains(&length) {
            match map_container(&temp, prefix) {
                Err(Refusal::Parsed(error)) => {
                    assert_eq!(error, ContainerError::Truncated, "mapped prefix {length}");
                }
                Err(Refusal::Mapping(reason)) => {
                    assert_eq!(length, 0, "only an empty file may fail to map: {reason}");
                }
                Ok(_) => panic!("mapped prefix {length}: accepted a truncated container"),
            }
        }
    }
}

/// Every single bit flip of the corpus is either refused or self-consistent.
#[test]
fn every_single_bit_flip_is_rejected_or_self_consistent() {
    let container = three_codec_container();
    let mut mutated = container.bytes.clone();
    for index in 0..mutated.len() {
        for bit in 0..8 {
            mutated[index] ^= 1_u8 << bit;
            check_bytes(&mutated, &format!("bit {bit} of byte {index}"));
            mutated[index] ^= 1_u8 << bit;
        }
    }
}

/// Every single-byte `0x00`/`0xFF` replacement is refused or self-consistent.
#[test]
fn every_byte_zero_or_ff_substitution_is_rejected_or_self_consistent() {
    let container = three_codec_container();
    for index in 0..container.bytes.len() {
        for replacement in [0x00_u8, 0xFF] {
            if container.bytes[index] == replacement {
                continue;
            }
            let mut mutated = container.bytes.clone();
            mutated[index] = replacement;
            check_bytes(&mutated, &format!("byte {index} -> {replacement:#04x}"));
        }
    }
}

/// Corrupting the mapped file agrees with the memory parser and never panics.
#[test]
fn sampled_mapping_corruption_agrees_with_the_memory_parser() {
    let container = three_codec_container();
    let temp = TempFile::new("mapping");
    for index in (0..container.bytes.len()).step_by(41) {
        for bit in [0x01_u8, 0x80] {
            let mut mutated = container.bytes.clone();
            mutated[index] ^= bit;
            check_bytes(&mutated, &format!("mapped bit {bit:#04x} of byte {index}"));
            assert_parsers_agree(&mutated, &temp, &format!("byte {index} bit {bit:#04x}"));
        }
    }

    // A file that is not a container at all must also be refused cleanly.
    temp.write(&vec![0xAB_u8; 512]);
    let error = MmapV2DirectoryView::from_source(
        Arc::new(MmapRangeSource::open(temp.path()).expect("mapping")),
        ContainerReadBudget::default(),
    )
    .expect_err("random file");
    assert_eq!(error, ContainerError::BadMagic);
}

/// Seeded random mutation never panics and never yields an inconsistent
/// product, through either parser.
#[test]
fn randomized_hostile_mutations_never_panic() {
    let container = three_codec_container();
    let mut rng = Rng::new(0x5EED_1234_ABCD_9876);
    let temp = TempFile::new("soup");
    let total = u64::try_from(container.bytes.len()).expect("total length");
    for round in 0..400_u32 {
        let mut mutated = container.bytes.clone();
        let mutations = 1 + rng.below(6);
        for _ in 0..mutations {
            let index = usize::try_from(rng.below(total)).expect("index");
            mutated[index] = rng.next_u64() as u8;
        }
        check_bytes(&mutated, &format!("soup round {round}"));
        if round % 8 == 0 {
            assert_parsers_agree(&mutated, &temp, &format!("soup round {round}"));
        }
    }
}

/// One manifest route in the hand-built manifest corpus.
struct RouteSpec {
    guid: u128,
    container: &'static str,
    container_guid: u128,
    priority: i32,
    hard: Vec<u128>,
    optional: Vec<u128>,
    codec: u8,
}

fn route(guid: u128, container: &'static str, hard: Vec<u128>, optional: Vec<u128>) -> RouteSpec {
    RouteSpec {
        guid,
        container,
        container_guid: guid + 0x1000,
        priority: 0,
        hard,
        optional,
        codec: Codec::Raw as u8,
    }
}

/// Byte length of one encoded container record with the given name.
fn container_record_len(name: &str) -> usize {
    assert!(name.is_ascii(), "the corpus uses ASCII names");
    50 + name.len()
}

/// Encodes one manifest with the exact wire layout of [`RuntimeManifest`], then
/// seals it with the trailing digest.
fn manifest_bytes(containers: &[(&str, u64)], routes: &[RouteSpec]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&MANIFEST_MAGIC);
    bytes.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(
        &u32::try_from(containers.len())
            .expect("container count")
            .to_le_bytes(),
    );
    bytes.extend_from_slice(
        &u32::try_from(routes.len())
            .expect("route count")
            .to_le_bytes(),
    );
    for (name, byte_len) in containers {
        let name = name.as_bytes();
        bytes.extend_from_slice(&u16::try_from(name.len()).expect("name").to_le_bytes());
        bytes.extend_from_slice(&byte_len.to_le_bytes());
        bytes.extend_from_slice(&[0x11; 32]);
        bytes.extend_from_slice(&7_u64.to_le_bytes());
        bytes.extend_from_slice(name);
    }
    for route in routes {
        bytes.extend_from_slice(&route.guid.to_le_bytes());
        bytes.extend_from_slice(&route.container_guid.to_le_bytes());
        bytes.extend_from_slice(&route.priority.to_le_bytes());
        let name = route.container.as_bytes();
        bytes.extend_from_slice(&u16::try_from(name.len()).expect("name").to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(
            &u32::try_from(route.hard.len())
                .expect("hard count")
                .to_le_bytes(),
        );
        bytes.extend_from_slice(
            &u32::try_from(route.optional.len())
                .expect("optional count")
                .to_le_bytes(),
        );
        bytes.push(0);
        bytes.push(0);
        bytes.push(route.codec);
        bytes.push(0);
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&0_u128.to_le_bytes());
        for dependency in route.hard.iter().chain(&route.optional) {
            bytes.extend_from_slice(&dependency.to_le_bytes());
        }
    }
    let digest = *blake3::hash(&bytes).as_bytes();
    bytes.extend_from_slice(&digest);
    bytes
}

fn seal_manifest(bytes: &mut [u8]) {
    let body_end = bytes.len() - 32;
    let digest = *blake3::hash(&bytes[..body_end]).as_bytes();
    bytes[body_end..].copy_from_slice(&digest);
}

fn legal_manifest() -> Vec<u8> {
    manifest_bytes(
        &[("alpha", 4096), ("beta", 8192)],
        &[
            // An optional self-reference is legal: only hard dependencies are
            // required to be acyclic.
            route(0x2001, "alpha", vec![], vec![0x2001]),
            route(0x2002, "beta", vec![0x2001], vec![]),
        ],
    )
}

/// A manifest is accepted only when every identity, dependency, and hash is
/// canonical.
#[test]
fn manifest_hostile_matrix_is_rejected() {
    let build = legal_manifest;
    let mut cases: Vec<(&str, Vec<u8>, ManifestError)> = Vec::new();

    let mut bytes = build();
    bytes[0] ^= 0xFF;
    cases.push(("magic", bytes, ManifestError::BadMagic));

    let mut bytes = build();
    put_u16(&mut bytes, 8, 5);
    cases.push(("version", bytes, ManifestError::UnsupportedVersion(5)));

    let mut bytes = build();
    bytes[10] = 1;
    cases.push(("reserved", bytes, ManifestError::InvalidFormat));

    // A declared record count with no record bytes behind it must truncate on
    // the very first record rather than read the trailing digest.
    let mut bytes = manifest_bytes(&[], &[]);
    put_u32(&mut bytes, 12, 1);
    seal_manifest(&mut bytes);
    cases.push(("container count", bytes, ManifestError::Truncated));

    let mut bytes = manifest_bytes(&[], &[]);
    put_u32(&mut bytes, 16, 1);
    seal_manifest(&mut bytes);
    cases.push(("route count", bytes, ManifestError::Truncated));

    let mut bytes = build();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    cases.push(("digest", bytes, ManifestError::HashMismatch));

    cases.push((
        "duplicate guid",
        manifest_bytes(
            &[("alpha", 1), ("beta", 2)],
            &[
                route(0x2001, "alpha", vec![], vec![]),
                route(0x2001, "beta", vec![], vec![]),
            ],
        ),
        ManifestError::DuplicateGuid(StableGuid::from_u128(0x2001)),
    ));

    cases.push((
        "descending guid",
        manifest_bytes(
            &[("alpha", 1), ("beta", 2)],
            &[
                route(0x2002, "alpha", vec![], vec![]),
                route(0x2001, "beta", vec![], vec![]),
            ],
        ),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "descending container name",
        manifest_bytes(&[("beta", 1), ("alpha", 2)], &[]),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "duplicate container name",
        manifest_bytes(
            &[("alpha", 1), ("alpha", 2)],
            &[route(0x2001, "alpha", vec![], vec![])],
        ),
        ManifestError::InvalidFormat,
    ));

    for (what, name) in [
        ("empty container name", ""),
        ("container name with a separator", "a/b"),
        ("container name with a backslash", "a\\b"),
        ("container name with a parent segment", ".."),
        ("container name with a current segment", "."),
    ] {
        cases.push((
            what,
            manifest_bytes(&[(name, 1)], &[route(0x2001, name, vec![], vec![])]),
            ManifestError::InvalidName,
        ));
    }

    cases.push((
        "self hard dependency",
        manifest_bytes(
            &[("alpha", 1)],
            &[route(0x2001, "alpha", vec![0x2001], vec![])],
        ),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "hard dependency cycle",
        manifest_bytes(
            &[("alpha", 1)],
            &[
                route(0x2001, "alpha", vec![0x2002], vec![]),
                route(0x2002, "alpha", vec![0x2001], vec![]),
            ],
        ),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "hard dependency on an absent route",
        manifest_bytes(
            &[("alpha", 1)],
            &[route(0x2001, "alpha", vec![0x9999], vec![])],
        ),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "duplicate hard dependency",
        manifest_bytes(
            &[("alpha", 1)],
            &[
                route(0x2001, "alpha", vec![], vec![]),
                route(0x2002, "alpha", vec![0x2001, 0x2001], vec![]),
            ],
        ),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "nil dependency",
        manifest_bytes(&[("alpha", 1)], &[route(0x2001, "alpha", vec![0], vec![])]),
        ManifestError::InvalidFormat,
    ));

    cases.push((
        "missing container identity",
        manifest_bytes(
            &[("alpha", 1), ("beta", 2)],
            &[
                route(0x2001, "alpha", vec![], vec![]),
                route(0x2002, "beta-missing", vec![], vec![]),
            ],
        ),
        ManifestError::MissingContainerIdentity("beta-missing".to_owned()),
    ));

    cases.push((
        "unreferenced container identity",
        manifest_bytes(
            &[("alpha", 1), ("beta", 2)],
            &[route(0x2001, "alpha", vec![], vec![])],
        ),
        ManifestError::UnreferencedContainerIdentity("beta".to_owned()),
    ));

    // Layout offsets of the first route in the two-container corpus.
    let routes_start = 20 + container_record_len("alpha") + container_record_len("beta");
    let name_len_at = routes_start + 16 + 16 + 4;
    let codec_at = name_len_at + 2 + "alpha".len() + 10;

    let mut bytes = build();
    bytes[codec_at] = 7;
    seal_manifest(&mut bytes);
    cases.push(("route codec", bytes, ManifestError::UnsupportedCodec(7)));

    let mut bytes = build();
    put_u16(&mut bytes, name_len_at, u16::MAX);
    seal_manifest(&mut bytes);
    cases.push((
        "route name beyond the body",
        bytes,
        ManifestError::Truncated,
    ));

    let mut bytes = build();
    let insert_at = bytes.len() - 32;
    bytes.insert(insert_at, 0x5A);
    seal_manifest(&mut bytes);
    cases.push((
        "trailing byte before the digest",
        bytes,
        ManifestError::InvalidFormat,
    ));

    for (what, bytes, expected) in cases {
        let error = RuntimeManifest::decode(&bytes)
            .err()
            .unwrap_or_else(|| panic!("{what}: hostile manifest was accepted"));
        assert_eq!(error, expected, "{what}");
    }

    // The corpus itself decodes and re-encodes to the exact input bytes, which
    // proves the optional self-reference survived canonicalization.
    let manifest = RuntimeManifest::decode(&legal_manifest()).expect("legal manifest");
    assert_eq!(
        manifest.encode().expect("re-encode"),
        legal_manifest(),
        "the legal corpus must survive a canonical round trip"
    );
}

/// Manifest truncation and bit flips never panic; an accepted manifest always
/// re-encodes to the exact input bytes.
#[test]
fn manifest_corruption_is_rejected_or_canonical() {
    let legal = legal_manifest();
    for length in 0..legal.len() {
        let error = RuntimeManifest::decode(&legal[..length])
            .err()
            .unwrap_or_else(|| panic!("prefix {length}: accepted a truncated manifest"));
        assert!(
            matches!(
                error,
                ManifestError::Truncated
                    | ManifestError::InvalidFormat
                    | ManifestError::HashMismatch
                    | ManifestError::UnsupportedVersion(_)
                    | ManifestError::InvalidName
            ),
            "prefix {length}: {error:?}"
        );
    }

    for index in 0..legal.len() {
        for bit in 0..8 {
            let mut mutated = legal.clone();
            mutated[index] ^= 1_u8 << bit;
            if let Ok(manifest) = RuntimeManifest::decode(&mutated) {
                assert_eq!(
                    manifest.encode().expect("re-encode"),
                    mutated,
                    "bit {bit} of byte {index}: accepted but not canonical"
                );
            }
        }
    }

    let mut rng = Rng::new(0x0BAD_C0DE_1234_5678);
    let total = u64::try_from(legal.len()).expect("manifest length");
    for round in 0..300_u32 {
        let mut mutated = legal.clone();
        for _ in 0..1 + rng.below(5) {
            let index = usize::try_from(rng.below(total)).expect("index");
            mutated[index] = rng.next_u64() as u8;
        }
        if let Ok(manifest) = RuntimeManifest::decode(&mutated) {
            assert_eq!(
                manifest.encode().expect("re-encode"),
                mutated,
                "round {round}: accepted but not canonical"
            );
        }
    }
}

/// Version-2 header failures are classified like every other layout: a bad
/// discriminator is `BadMagic`, an unknown version is `UnsupportedVersion`, and
/// only a structurally invalid header is `InvalidHeader`.
#[test]
fn v2_header_failures_are_classified_like_the_mapping_parser() {
    let container = three_codec_container();
    let temp = TempFile::new("classify");

    let mut magic = container.bytes.clone();
    magic[0] ^= 0xFF;
    assert_eq!(
        ContainerReader::new(magic.clone()).expect_err("bad magic"),
        ContainerError::BadMagic
    );
    match map_container(&temp, &magic) {
        Err(Refusal::Parsed(mapped)) => assert_eq!(mapped, ContainerError::BadMagic),
        other => panic!("mapping parser disagreed: {other:?}"),
    }

    let mut version = container.bytes.clone();
    put_u16(&mut version, 8, 9);
    assert_eq!(
        ContainerReader::new(version.clone()).expect_err("bad version"),
        ContainerError::UnsupportedVersion(9)
    );
    match map_container(&temp, &version) {
        Err(Refusal::Parsed(mapped)) => assert_eq!(mapped, ContainerError::UnsupportedVersion(9)),
        other => panic!("mapping parser disagreed: {other:?}"),
    }
}
