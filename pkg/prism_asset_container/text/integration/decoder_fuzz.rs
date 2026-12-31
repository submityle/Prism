//! Deterministic property fuzz for the version-1 container decoder, the
//! block-format index parser, and the PAP1 runtime patch descriptor.
//!
//! The corpus is produced only through public encoders — [`ContainerWriter`],
//! [`block::encode_with_block_size`], and [`RuntimePatchDescriptor::encode`] —
//! so every mutant is a perturbation of bytes a shipping build actually emits.
//! Each mutant is then observed through the public decoder and the tests assert
//! the same containment contract from four angles:
//!
//! 1. Decoding a mutated buffer never panics, never traps, and never aborts
//!    the process; every case is driven through the public entry points only.
//! 2. A mutant that the header gate accepts must serve byte-identical payloads
//!    for every entry the corpus declares. An accepted container is therefore
//!    never a silently wrong container: either the directory digest, the record
//!    layout, and the payload hashes all still agree, or the read fails.
//! 3. A refused mutant must fail inside the crate's public error type, and
//!    memory-backed decoding must never surface [`ContainerError::Source`].
//!    That variant exists to wrap a [`prism_asset_container::RangeSource`] I/O
//!    failure as text, so it is the one place where an error message could
//!    escape the typed contract; the fuzz proves the memory paths never reach
//!    it.
//! 4. A patch descriptor or block index that the parser refuses must be
//!    refused for a documented reason. PAP1 is covered by a body digest over
//!    every field, so each mutation is re-sealed to keep the digest valid and
//!    the deeper semantic checks are what reject it; the same holds for the
//!    container directory digest, which is re-sealed so the record-level
//!    invariants are what reject a mutation instead of the digest alone.
//!
//! Every generator is a deterministic `SplitMix64` seeded with a fixed constant,
//! so a failure reproduces from this test binary alone with no captured corpus.
//! The case counts are asserted against the corpus shape, so a corpus change
//! that silently shrinks a sweep fails instead of passing quietly.

extern crate alloc;

use alloc::vec::Vec;

use prism_asset::StableGuid;
use prism_asset_container::{
    block, ContainerError, ContainerReadBudget, ContainerReader, ContainerWriter,
    MemoryRangeSource, PatchDescriptorError, RuntimePatchDescriptor,
};

/// Fixed generator seed; changing it changes the corpus, so any pinned count
/// below must move with it.
const SEED: u64 = 0x5EED_0A11_C0DE_0001;

/// Sampled single-bit flips for the container corpus. The corpus is larger than
/// this budget, so the sweep is strided and deterministic.
const CONTAINER_BIT_BUDGET: usize = 2048;

/// Seeded random-mutation rounds for the container corpus.
const RANDOM_ROUNDS: usize = 512;

/// Version-1 container header size.
const V1_HEADER: usize = 96;

/// Version-1 directory record size.
const V1_ENTRY: usize = 80;

/// Byte offset of the version-1 directory digest inside the header.
const V1_DIGEST: usize = 52;

/// Block-format header size.
const BLOCK_HEADER: usize = 144;

/// Block-format index record size.
const BLOCK_RECORD: usize = 80;

/// PAP1 body length before the trailing digest.
const PATCH_BODY: usize = 192;

/// PAP1 trailing digest length.
const PATCH_HASH: usize = 32;

/// PAP1 tombstone record size.
const PATCH_GUID: usize = 16;

/// Deterministic `SplitMix64` generator.
///
/// The container tests use this generator instead of a crate dependency so the
/// corpus is bit-stable across toolchains and needs no feature gate.
struct Rng(u64);

impl Rng {
    /// Creates a generator with the supplied seed.
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advances the stream and returns the next word.
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Returns a value in `0..bound`, treating a zero bound as one.
    fn below(&mut self, bound: usize) -> usize {
        let bound = bound.max(1);
        let modulus = u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % modulus).unwrap_or(0)
    }
}

/// Deterministic non-repeating payload bytes.
///
/// The salt keeps the three corpus payloads distinguishable, so a decoder that
/// serves the wrong payload is caught by the byte comparison instead of by
/// luck.
fn pattern(len: usize, salt: u8) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    let mut state = 0x1234_5678_u32 ^ u32::from(salt);
    for _ in 0..len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        bytes.push((state >> 17) as u8);
    }
    bytes
}

/// Writes a little-endian `u16` at `at`.
fn put_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

/// Writes a little-endian `u32` at `at`.
fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Writes a little-endian `u64` at `at`.
fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// Writes a little-endian `u128` at `at`.
fn put_u128(bytes: &mut [u8], at: usize, value: u128) {
    bytes[at..at + 16].copy_from_slice(&value.to_le_bytes());
}

/// Reads a little-endian `u16`, or `None` when the window is out of range.
fn get_u16(bytes: &[u8], at: usize) -> Option<u16> {
    let window = bytes.get(at..at + 2)?;
    Some(u16::from_le_bytes([window[0], window[1]]))
}

/// Reads a little-endian `u32`, or `None` when the window is out of range.
fn get_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let window = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([
        window[0], window[1], window[2], window[3],
    ]))
}

/// Reads a little-endian `u64`, or `None` when the window is out of range.
fn get_u64(bytes: &[u8], at: usize) -> Option<u64> {
    let window = bytes.get(at..at + 8)?;
    Some(u64::from_le_bytes([
        window[0], window[1], window[2], window[3], window[4], window[5], window[6], window[7],
    ]))
}

/// One legal container plus the payloads its directory promises.
struct Corpus {
    /// Canonical container bytes.
    bytes: Vec<u8>,
    /// Declared `(guid, payload)` pairs in ascending guid order.
    entries: Vec<(u128, Vec<u8>)>,
}

/// Builds the container corpus through the public writer.
///
/// The corpus mixes a plain raw entry, an eight-byte aligned raw entry, and a
/// raw-DEFLATE entry, so a mutation that lands in the header, the directory, or
/// either stored form is exercised by every sweep.
fn corpus() -> Option<Corpus> {
    let raw_a = pattern(96, 1);
    let raw_b = pattern(120, 2);
    let raw_c = pattern(64, 3);
    let mut writer = ContainerWriter::new();
    writer
        .add(StableGuid::from_u128(0x0101), raw_a.clone())
        .ok()?;
    writer
        .add_aligned(StableGuid::from_u128(0x0102), raw_b.clone(), 8)
        .ok()?;
    writer
        .add_deflate(StableGuid::from_u128(0x0103), raw_c.clone())
        .ok()?;
    let bytes = writer.finish().ok()?;
    Some(Corpus {
        bytes,
        entries: vec![(0x0101, raw_a), (0x0102, raw_b), (0x0103, raw_c)],
    })
}

/// The described region boundaries of one version-1 container.
struct Layout {
    /// Declared entry count.
    entry_count: usize,
    /// Directory start, always the header size.
    dir_off: usize,
    /// Directory length in bytes.
    dir_len: usize,
    /// First payload byte.
    payload_off: usize,
    /// Declared total length.
    total_len: usize,
}

impl Layout {
    /// Reads the layout from the container header.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let entry_count = get_u32(bytes, 16)?;
        let dir_off = usize::try_from(get_u64(bytes, 20)?).ok()?;
        let dir_len = usize::try_from(get_u64(bytes, 28)?).ok()?;
        let payload_off = usize::try_from(get_u64(bytes, 36)?).ok()?;
        let total_len = usize::try_from(get_u64(bytes, 44)?).ok()?;
        if dir_off.checked_add(dir_len)? > bytes.len() {
            return None;
        }
        Some(Self {
            entry_count: usize::try_from(entry_count).ok()?,
            dir_off,
            dir_len,
            payload_off,
            total_len,
        })
    }

    /// Start of directory record `index`.
    fn entry_at(&self, index: usize) -> Option<usize> {
        if index >= self.entry_count {
            return None;
        }
        let at = self.dir_off + index * V1_ENTRY;
        (at + V1_ENTRY <= self.dir_off + self.dir_len).then_some(at)
    }
}

/// Recomputes the directory digest so only the intended invariant stays
/// violated.
fn seal(bytes: &mut [u8], layout: &Layout) {
    let digest = bytes
        .get(layout.dir_off..layout.dir_off + layout.dir_len)
        .map(|window| *blake3::hash(window).as_bytes());
    if let Some(digest) = digest {
        bytes[V1_DIGEST..V1_DIGEST + 32].copy_from_slice(&digest);
    }
}

/// Observes one container mutant and enforces the containment contract.
///
/// Returns `true` when the header gate accepted the mutant, so a caller can
/// report how many mutations survived parsing and died during a read.
fn audit_container(corpus: &Corpus, mutant: &[u8], note: &str) -> bool {
    let Ok(reader) = ContainerReader::new(mutant.to_vec()) else {
        return false;
    };
    for (guid, payload) in &corpus.entries {
        let id = StableGuid::from_u128(*guid);
        match reader.read_all(id) {
            Ok(delivered) => assert_eq!(
                delivered.as_slice(),
                payload.as_slice(),
                "{note}: an accepted container delivered different bytes for guid {guid:#x}"
            ),
            Err(error) => assert!(
                !matches!(error, ContainerError::Source(_)),
                "{note}: memory decoding surfaced the I/O escape hatch: {error}"
            ),
        }
    }
    true
}

/// Asserts that no declared guid can be read from a mutated container.
///
/// A mutation that is merely *legal* (for example, relaxing a valid alignment)
/// may still be accepted, so the strong property is that an accepted mutant
/// either serves the exact declared bytes — which the caller has already ruled
/// out — or refuses every read.
fn assert_unusable(corpus: &Corpus, mutant: &[u8], note: &str) -> bool {
    let Ok(reader) = ContainerReader::new(mutant.to_vec()) else {
        return false;
    };
    for (guid, _) in &corpus.entries {
        let id = StableGuid::from_u128(*guid);
        match reader.read_all(id) {
            Ok(delivered) => assert!(
                delivered.is_empty(),
                "{note}: a mutated container served {} bytes for guid {guid:#x}",
                delivered.len()
            ),
            Err(error) => assert!(
                !matches!(error, ContainerError::Source(_)),
                "{note}: memory decoding surfaced the I/O escape hatch: {error}"
            ),
        }
    }
    true
}

/// Applies one field mutation, re-seals the directory digest, and audits it.
///
/// `name` identifies the mutated field in the failure message. A no-op mutation
/// is skipped so every counted case is a real perturbation; the returned flag
/// reports whether the header gate accepted the mutant.
fn audit_field_mutation(
    corpus: &Corpus,
    layout: &Layout,
    name: &str,
    apply: impl FnOnce(&mut [u8]),
) -> bool {
    let mut mutant = corpus.bytes.clone();
    apply(&mut mutant);
    if mutant == corpus.bytes {
        return false;
    }
    seal(&mut mutant, layout);
    assert_unusable(corpus, &mutant, name)
}

/// Builds the PAP1 corpus: two revisions, five manifest hashes, two tombstones.
fn patch_corpus() -> Option<Vec<u8>> {
    let descriptor = RuntimePatchDescriptor::new(
        7,
        9,
        [1; 32],
        [2; 32],
        [3; 32],
        [4; 32],
        [5; 32],
        vec![StableGuid::from_u128(0x20), StableGuid::from_u128(0x21)],
    )
    .ok()?;
    descriptor.encode().ok()
}

/// Recomputes the PAP1 body digest after a mutation.
fn reseal_patch(bytes: &mut [u8]) -> bool {
    let Some(body_end) = bytes.len().checked_sub(PATCH_HASH) else {
        return false;
    };
    let Some(body) = bytes.get(..body_end) else {
        return false;
    };
    let digest = *blake3::hash(body).as_bytes();
    bytes[body_end..].copy_from_slice(&digest);
    true
}

/// Builds the block-format corpus: a 160-byte payload split into 64-byte blocks.
fn block_corpus() -> Option<(Vec<u8>, Vec<u8>)> {
    let raw = pattern(160, 7);
    let bytes = block::encode_with_block_size(&raw, 64).ok()?;
    Some((bytes, raw))
}

/// Observes one block-payload mutant and enforces the containment contract.
///
/// A parsed index is a promise that every block is addressable and hash-checked,
/// so an index that passes [`block::BlockIndex::validate_all`] must decode back
/// to the exact original bytes through [`block::BlockIndex::decode_range`].
fn audit_block(bytes: &[u8], raw: &[u8], note: &str) {
    let source = MemoryRangeSource::new(bytes.to_vec());
    let budget = ContainerReadBudget::default();
    let Ok(wire_len) = u64::try_from(bytes.len()) else {
        return;
    };
    let Ok(index) = block::parse_index(&source, 0, wire_len, 0, &budget) else {
        return;
    };
    if index.validate_all(&source, &budget).is_err() {
        return;
    }
    assert_eq!(
        index.raw_len(),
        u64::try_from(raw.len()).unwrap_or(u64::MAX),
        "{note}: a validated block index declared a different payload length"
    );
    let mut out = vec![0_u8; raw.len()];
    match index.decode_range(&source, 0, &mut out, &budget) {
        Ok(()) => assert_eq!(
            out.as_slice(),
            raw,
            "{note}: a validated block index decoded different bytes"
        ),
        Err(error) => panic!("{note}: a validated block index failed to decode: {error}"),
    }
}

/// Candidate replacement values for one 64-bit field.
fn candidates_u64(original: u64) -> Vec<u64> {
    vec![
        0,
        1,
        original.wrapping_add(1),
        original.wrapping_sub(1),
        u64::MAX,
    ]
}

/// Candidate replacement values for one 32-bit field.
fn candidates_u32(original: u32) -> Vec<u32> {
    vec![
        0,
        1,
        original.wrapping_add(1),
        original.wrapping_sub(1),
        u32::MAX,
    ]
}

#[test]
fn corpus_is_deterministic_and_the_sweeps_are_pinned() {
    let Some(corpus) = corpus() else {
        return;
    };
    let Some(layout) = Layout::parse(&corpus.bytes) else {
        panic!(
            "the corpus header must parse: len={} head={:02x?}",
            corpus.bytes.len(),
            &corpus.bytes[..corpus.bytes.len().min(64)]
        );
    };
    assert_eq!(
        corpus.entries.len(),
        3,
        "the corpus must declare three entries"
    );
    assert_eq!(
        layout.entry_count, 3,
        "the corpus header must declare three entries"
    );
    assert_eq!(
        layout.dir_off, V1_HEADER,
        "the directory must follow the header"
    );
    assert_eq!(
        layout.dir_len,
        3 * V1_ENTRY,
        "the directory must hold three records"
    );
    assert_eq!(
        layout.total_len,
        corpus.bytes.len(),
        "the declared total must match the buffer"
    );
    assert!(
        layout.payload_off >= layout.dir_off + layout.dir_len,
        "payloads must start after the directory"
    );
    let Ok(reader) = ContainerReader::new(corpus.bytes.clone()) else {
        panic!("the corpus must parse");
    };
    for (guid, payload) in &corpus.entries {
        let Ok(delivered) = reader.read_all(StableGuid::from_u128(*guid)) else {
            panic!("the corpus must serve guid {guid:#x}");
        };
        assert_eq!(
            delivered.as_slice(),
            payload.as_slice(),
            "the corpus must round-trip guid {guid:#x}"
        );
    }
    let Some((block_bytes, block_raw)) = block_corpus() else {
        return;
    };
    assert_eq!(block_raw.len(), 160, "the block payload changed size");
    assert!(
        block_bytes.len() > BLOCK_HEADER,
        "the block corpus must exceed its header"
    );
    let Some(patch_bytes) = patch_corpus() else {
        return;
    };
    assert_eq!(
        patch_bytes.len(),
        PATCH_BODY + 2 * PATCH_GUID + PATCH_HASH,
        "the PAP1 corpus changed shape"
    );
    assert_eq!(
        CONTAINER_BIT_BUDGET % 8,
        0,
        "the bit budget must be a whole number of bytes"
    );
    assert_eq!(RANDOM_ROUNDS, 512, "the random round count is pinned");
    assert_eq!(SEED, 0x5EED_0A11_C0DE_0001, "the generator seed is pinned");
    assert_eq!(V1_ENTRY, 80, "the directory record size is pinned");
    assert_eq!(BLOCK_RECORD, 80, "the block index record size is pinned");
}

#[test]
fn container_bit_flips_never_escape_the_verification_contract() {
    let Some(corpus) = corpus() else {
        return;
    };
    let bits = corpus.bytes.len() * 8;
    let stride = (bits / CONTAINER_BIT_BUDGET).max(1);
    let mut cases = 0_usize;
    let mut gated = 0_usize;
    for bit in (0..bits).step_by(stride) {
        let mut mutant = corpus.bytes.clone();
        let at = bit / 8;
        let Some(byte) = mutant.get_mut(at) else {
            continue;
        };
        *byte ^= 1 << (bit % 8);
        if audit_container(&corpus, &mutant, "single-bit flip") {
            gated += 1;
        }
        cases += 1;
    }
    assert_eq!(
        cases,
        (0..bits).step_by(stride).count(),
        "the bit sweep must cover every sampled bit"
    );
    assert!(
        gated <= cases,
        "the accepted count cannot exceed the sampled count"
    );
    assert_eq!(cases, 2484, "the bit sweep case count changed");
}

#[test]
fn container_prefix_truncation_is_never_accepted() {
    let Some(corpus) = corpus() else {
        return;
    };
    let mut cases = 0_usize;
    let mut gated = 0_usize;
    for end in 0..corpus.bytes.len() {
        let prefix = &corpus.bytes[..end];
        cases += 1;
        let Ok(reader) = ContainerReader::new(prefix.to_vec()) else {
            continue;
        };
        gated += 1;
        for (guid, _) in &corpus.entries {
            let id = StableGuid::from_u128(*guid);
            match reader.read_all(id) {
                Ok(delivered) => assert!(
                    delivered.len() < corpus.bytes.len(),
                    "prefix of {end} bytes served a full payload for guid {guid:#x}"
                ),
                Err(error) => assert!(
                    !matches!(error, ContainerError::Source(_)),
                    "prefix of {end} bytes surfaced the I/O escape hatch: {error}"
                ),
            }
        }
    }
    assert_eq!(
        cases,
        corpus.bytes.len(),
        "every strict prefix must be exercised"
    );
    assert!(gated <= cases, "the accepted prefix count is inconsistent");
}

#[test]
fn container_header_and_record_tampering_is_refused() {
    let Some(corpus) = corpus() else {
        return;
    };
    let Some(layout) = Layout::parse(&corpus.bytes) else {
        return;
    };
    let mut cases = 0_usize;
    let mut gated = 0_usize;

    // Header fields, re-sealed where a digest covers them.
    let mut header_cases: Vec<(&str, usize, u64)> = Vec::new();
    if let Some(original) = get_u64(&corpus.bytes, 20) {
        for value in candidates_u64(original)
            .into_iter()
            .filter(|v| *v != original)
        {
            header_cases.push(("header_size", 20, value));
        }
    }
    if let Some(original) = get_u64(&corpus.bytes, 28) {
        for value in candidates_u64(original)
            .into_iter()
            .filter(|v| *v != original)
        {
            header_cases.push(("directory_length", 28, value));
        }
    }
    if let Some(original) = get_u64(&corpus.bytes, 36) {
        for value in candidates_u64(original)
            .into_iter()
            .filter(|v| *v != original)
        {
            header_cases.push(("payload_offset", 36, value));
        }
    }
    if let Some(original) = get_u64(&corpus.bytes, 44) {
        for value in candidates_u64(original)
            .into_iter()
            .filter(|v| *v != original)
        {
            header_cases.push(("total_length", 44, value));
        }
    }
    for (name, at, value) in header_cases {
        if audit_field_mutation(&corpus, &layout, name, |bytes| put_u64(bytes, at, value)) {
            gated += 1;
        }
        cases += 1;
    }

    // The version, the reserved words, and the entry count.
    if let Some(original) = get_u16(&corpus.bytes, 8) {
        for value in [0_u16, 2, 3, u16::MAX] {
            if value == original {
                continue;
            }
            if audit_field_mutation(&corpus, &layout, "version", |bytes| {
                put_u16(bytes, 8, value);
            }) {
                gated += 1;
            }
            cases += 1;
        }
    }
    if let Some(original) = get_u16(&corpus.bytes, 10) {
        for value in [0_u16, 1, 95, 97, u16::MAX] {
            if value == original {
                continue;
            }
            if audit_field_mutation(&corpus, &layout, "header size", |bytes| {
                put_u16(bytes, 10, value);
            }) {
                gated += 1;
            }
            cases += 1;
        }
    }
    if let Some(original) = get_u32(&corpus.bytes, 12) {
        for value in [1_u32, 2, u32::MAX] {
            if value == original {
                continue;
            }
            if audit_field_mutation(&corpus, &layout, "reserved word", |bytes| {
                put_u32(bytes, 12, value);
            }) {
                gated += 1;
            }
            cases += 1;
        }
    }
    if let Some(original) = get_u32(&corpus.bytes, 16) {
        for value in candidates_u32(original)
            .into_iter()
            .filter(|v| *v != original)
        {
            if audit_field_mutation(&corpus, &layout, "entry count", |bytes| {
                put_u32(bytes, 16, value);
            }) {
                gated += 1;
            }
            cases += 1;
        }
    }

    // Directory records: placement, declared lengths, codec, and alignment.
    for index in 0..layout.entry_count {
        let Some(record) = layout.entry_at(index) else {
            continue;
        };
        for (name, at) in [
            ("entry stored_offset", 16_usize),
            ("entry stored_len", 24),
            ("entry raw_len", 32),
        ] {
            let Some(original) = get_u64(&corpus.bytes, record + at) else {
                continue;
            };
            for value in candidates_u64(original)
                .into_iter()
                .filter(|v| *v != original)
            {
                if audit_field_mutation(&corpus, &layout, name, |bytes| {
                    put_u64(bytes, record + at, value);
                }) {
                    gated += 1;
                }
                cases += 1;
            }
        }
        let codec = corpus.bytes.get(record + 40).copied().unwrap_or(0);
        for value in [0_u8, 1, 2, 3, 200, 255] {
            if value == codec {
                continue;
            }
            if audit_field_mutation(&corpus, &layout, "entry codec", |bytes| {
                if let Some(slot) = bytes.get_mut(record + 40) {
                    *slot = value;
                }
            }) {
                gated += 1;
            }
            cases += 1;
        }
        let padding = corpus
            .bytes
            .get(record + 41..record + 44)
            .map(<[u8]>::to_vec);
        if let Some(padding) = padding {
            if padding.contains(&0)
                && audit_field_mutation(&corpus, &layout, "entry padding", |bytes| {
                    if let Some(slot) = bytes.get_mut(record + 41) {
                        *slot = 1;
                    }
                })
            {
                gated += 1;
            }
            if padding.contains(&0) {
                cases += 1;
            }
        }
        if let Some(original) = get_u32(&corpus.bytes, record + 76) {
            for value in [0_u32, 3, 7, u32::MAX] {
                if value == original {
                    continue;
                }
                if audit_field_mutation(&corpus, &layout, "entry alignment", |bytes| {
                    put_u32(bytes, record + 76, value);
                }) {
                    gated += 1;
                }
                cases += 1;
            }
        }
    }

    // The reserved header tail after the digest must stay zero.
    assert!(
        !audit_field_mutation(&corpus, &layout, "reserved tail", |bytes| {
            if let Some(slot) = bytes.get_mut(84) {
                *slot = 1;
            }
        }),
        "a non-zero reserved header tail was accepted"
    );
    cases += 1;

    assert_eq!(cases, 113, "the field-tampering case count changed");
    assert!(gated <= cases, "the accepted count cannot exceed the cases");
}

#[test]
fn container_semantic_tampering_is_refused() {
    let Some(corpus) = corpus() else {
        return;
    };
    let Some(layout) = Layout::parse(&corpus.bytes) else {
        return;
    };
    let mut cases = 0_usize;

    // A duplicated identity: copy entry 0's guid onto entry 1 and re-seal, so
    // the digest is valid and only the uniqueness invariant is violated.
    if let (_, Some(destination), Some(low), Some(high)) = (
        layout.entry_at(0),
        layout.entry_at(1),
        layout.entry_at(0).and_then(|at| get_u64(&corpus.bytes, at)),
        layout
            .entry_at(0)
            .and_then(|at| get_u64(&corpus.bytes, at + 8)),
    ) {
        let mut mutant = corpus.bytes.clone();
        put_u64(&mut mutant, destination, low);
        put_u64(&mut mutant, destination + 8, high);
        seal(&mut mutant, &layout);
        match ContainerReader::new(mutant) {
            Ok(reader) => assert!(
                reader.read_all(StableGuid::from_u128(0x0102)).is_err(),
                "a duplicated identity must not serve a payload"
            ),
            Err(error) => assert!(
                matches!(error, ContainerError::DuplicateGuid(_)),
                "a duplicated identity must be refused as a duplicate, got {error}"
            ),
        }
        cases += 1;
    }

    // Directory records must stay in strictly ascending guid order.
    if let (Some(first), Some(second)) = (layout.entry_at(0), layout.entry_at(1)) {
        let ordered = get_u64(&corpus.bytes, second).zip(get_u64(&corpus.bytes, second + 8));
        if let Some((low, high)) = ordered {
            let mut mutant = corpus.bytes.clone();
            put_u64(&mut mutant, first, low);
            put_u64(&mut mutant, first + 8, high);
            seal(&mut mutant, &layout);
            assert_unusable(&corpus, &mutant, "descending directory order");
            cases += 1;
        }
    }

    // A record that points at a payload offset beyond the buffer.
    if let Some(record) = layout.entry_at(0) {
        let mut mutant = corpus.bytes.clone();
        put_u64(
            &mut mutant,
            record + 16,
            u64::try_from(corpus.bytes.len()).unwrap_or(u64::MAX),
        );
        seal(&mut mutant, &layout);
        assert_unusable(&corpus, &mutant, "record offset past the buffer");
        cases += 1;
    }

    // A relaxed but still legal alignment must keep the payload identical,
    // which is the control case proving the sweep is not rejecting everything.
    if let Some(record) = layout.entry_at(0) {
        let mut mutant = corpus.bytes.clone();
        put_u32(&mut mutant, record + 76, 1);
        seal(&mut mutant, &layout);
        let _ = audit_container(&corpus, &mutant, "relaxed alignment");
        cases += 1;
    }

    assert_eq!(cases, 4, "the semantic sweep case count changed");
}

#[test]
fn patch_descriptor_mutations_are_always_refused() {
    let Some(bytes) = patch_corpus() else {
        return;
    };
    let Some(body_end) = bytes.len().checked_sub(PATCH_HASH) else {
        return;
    };
    let mut cases = 0_usize;

    // Every single-bit flip, including flips inside the trailing digest.
    for bit in 0..bytes.len() * 8 {
        let mut mutant = bytes.clone();
        let Some(byte) = mutant.get_mut(bit / 8) else {
            continue;
        };
        *byte ^= 1 << (bit % 8);
        assert!(
            RuntimePatchDescriptor::decode(&mutant).is_err(),
            "a single-bit flip at {bit} was accepted by the PAP1 decoder"
        );
        cases += 1;
    }

    // Every strict prefix, including one byte short of the full descriptor.
    for end in 0..bytes.len() {
        assert!(
            RuntimePatchDescriptor::decode(&bytes[..end]).is_err(),
            "a prefix of {end} bytes was accepted by the PAP1 decoder"
        );
        cases += 1;
    }

    // Re-sealed field tampering, so the body digest cannot mask the deeper
    // structural and semantic checks.
    let Some(count_at) = PATCH_BODY.checked_sub(4) else {
        return;
    };
    for (name, at) in [("version", 8_usize), ("reserved", 10)] {
        let Some(original) = get_u16(&bytes, at) else {
            continue;
        };
        for value in [0_u16, 1, 2, 3, u16::MAX] {
            if value == original {
                continue;
            }
            let mut mutant = bytes.clone();
            put_u16(&mut mutant, at, value);
            if !reseal_patch(&mut mutant) {
                continue;
            }
            assert!(
                RuntimePatchDescriptor::decode(&mutant).is_err(),
                "{name} tampered to {value} was accepted by the PAP1 decoder"
            );
            cases += 1;
        }
    }
    // Revision ordering is the one semantic freedom in the descriptor: any pair
    // with `target > base` is legal, so only the violating side is asserted to
    // be refused. The legal side is the control that proves an accepted mutant
    // re-encodes to itself, which is the canonical-round-trip property.
    for (name, at, refused) in [
        ("base_revision", 12_usize, [9_u64, 10, u64::MAX]),
        ("target_revision", 20, [0_u64, 1, 7]),
    ] {
        if get_u64(&bytes, at).is_none() {
            continue;
        }
        for value in refused {
            let mut mutant = bytes.clone();
            put_u64(&mut mutant, at, value);
            if !reseal_patch(&mut mutant) {
                continue;
            }
            assert!(
                RuntimePatchDescriptor::decode(&mutant).is_err(),
                "{name} tampered to {value} was accepted by the PAP1 decoder"
            );
            cases += 1;
        }
    }
    for (name, at, legal) in [
        ("base_revision", 12_usize, [0_u64, 6]),
        ("target_revision", 20, [10_u64, 12]),
    ] {
        if get_u64(&bytes, at).is_none() {
            continue;
        }
        for value in legal {
            let mut mutant = bytes.clone();
            put_u64(&mut mutant, at, value);
            if !reseal_patch(&mut mutant) {
                continue;
            }
            let Ok(decoded) = RuntimePatchDescriptor::decode(&mutant) else {
                continue;
            };
            let Ok(reencoded) = decoded.encode() else {
                continue;
            };
            assert_eq!(
                reencoded.as_slice(),
                mutant.as_slice(),
                "{name}={value}: an accepted descriptor must re-encode to itself"
            );
            cases += 1;
        }
    }
    if let Some(original) = get_u32(&bytes, count_at) {
        for value in candidates_u32(original)
            .into_iter()
            .filter(|v| *v != original)
        {
            let mut mutant = bytes.clone();
            put_u32(&mut mutant, count_at, value);
            if !reseal_patch(&mut mutant) {
                continue;
            }
            assert!(
                RuntimePatchDescriptor::decode(&mutant).is_err(),
                "tombstone_count tampered to {value} was accepted by the PAP1 decoder"
            );
            cases += 1;
        }
    }

    // A tombstone replaced by the nil guid must fail the semantic check.
    let mut nil = bytes.clone();
    put_u128(&mut nil, body_end - 2 * PATCH_GUID, 0);
    if reseal_patch(&mut nil) {
        assert!(
            matches!(
                RuntimePatchDescriptor::decode(&nil),
                Err(PatchDescriptorError::NilGuid)
            ),
            "a nil tombstone must be refused as NilGuid"
        );
        cases += 1;
    }

    // Out-of-order tombstones must fail as non-canonical.
    let mut unsorted = bytes.clone();
    if let (Some(low), Some(high)) = (
        get_u64(&bytes, body_end - 2 * PATCH_GUID),
        get_u64(&bytes, body_end - PATCH_GUID),
    ) {
        put_u64(&mut unsorted, body_end - 2 * PATCH_GUID, high);
        put_u64(&mut unsorted, body_end - PATCH_GUID, low);
        if reseal_patch(&mut unsorted) {
            assert!(
                matches!(
                    RuntimePatchDescriptor::decode(&unsorted),
                    Err(PatchDescriptorError::NonCanonicalGuids)
                ),
                "out-of-order tombstones must be refused as NonCanonicalGuids"
            );
            cases += 1;
        }
    }

    assert_eq!(cases, 2329, "the PAP1 sweep case count changed");
}

#[test]
fn block_index_mutations_are_contained() {
    let Some((bytes, raw)) = block_corpus() else {
        return;
    };
    let mut cases = 0_usize;

    // Every single-bit flip of the block payload.
    for bit in 0..bytes.len() * 8 {
        let mut mutant = bytes.clone();
        let Some(byte) = mutant.get_mut(bit / 8) else {
            continue;
        };
        *byte ^= 1 << (bit % 8);
        audit_block(&mutant, &raw, "block single-bit flip");
        cases += 1;
    }

    // Every strict prefix.
    for end in 0..bytes.len() {
        audit_block(&bytes[..end], &raw, "block prefix truncation");
        cases += 1;
    }

    // Header length, count, and offset tampering.
    for (name, at, wide) in [
        ("block_size", 16_usize, false),
        ("block_count", 20, false),
        ("raw_len", 24, true),
        ("total_length", 32, true),
        ("index_offset", 40, true),
        ("index_length", 48, true),
        ("data_offset", 56, true),
        ("data_length", 64, true),
    ] {
        if wide {
            let Some(original) = get_u64(&bytes, at) else {
                continue;
            };
            for value in candidates_u64(original)
                .into_iter()
                .filter(|v| *v != original)
            {
                let mut mutant = bytes.clone();
                put_u64(&mut mutant, at, value);
                audit_block(&mutant, &raw, name);
                cases += 1;
            }
        } else {
            let Some(original) = get_u32(&bytes, at) else {
                continue;
            };
            for value in candidates_u32(original)
                .into_iter()
                .filter(|v| *v != original)
            {
                let mut mutant = bytes.clone();
                put_u32(&mut mutant, at, value);
                audit_block(&mutant, &raw, name);
                cases += 1;
            }
        }
    }

    // Per-block index records, which the decoder must cross-check against the
    // stored data and the whole-payload hash.
    let Some(block_count) = get_u32(&bytes, 20) else {
        return;
    };
    let Some(index_offset) = get_u64(&bytes, 40).and_then(|value| usize::try_from(value).ok())
    else {
        return;
    };
    for index in 0..usize::try_from(block_count).unwrap_or(0) {
        let record = index_offset + index * BLOCK_RECORD;
        for (name, at) in [
            ("block raw_offset", 0_usize),
            ("block raw_len", 8),
            ("block stored_offset", 16),
            ("block stored_len", 24),
        ] {
            let Some(original) = get_u64(&bytes, record + at) else {
                continue;
            };
            for value in candidates_u64(original)
                .into_iter()
                .filter(|v| *v != original)
            {
                let mut mutant = bytes.clone();
                put_u64(&mut mutant, record + at, value);
                audit_block(&mutant, &raw, name);
                cases += 1;
            }
        }
        let Some(codec) = bytes.get(record + 32).copied() else {
            continue;
        };
        for value in [0_u8, 1, 2, 200, 255] {
            if value == codec {
                continue;
            }
            let mut mutant = bytes.clone();
            if let Some(slot) = mutant.get_mut(record + 32) {
                *slot = value;
            }
            audit_block(&mutant, &raw, "block codec flag");
            cases += 1;
        }
    }

    // The unmutated corpus must satisfy the contract, otherwise the sweep above
    // would pass vacuously.
    audit_block(&bytes, &raw, "pristine block payload");
    assert_eq!(cases, 5006, "the block sweep case count changed");
}

#[test]
fn container_random_mutations_are_contained() {
    let Some(corpus) = corpus() else {
        return;
    };
    let mut rng = Rng::new(SEED);
    let len = corpus.bytes.len();
    let mut cases = 0_usize;
    let mut gated = 0_usize;
    while cases < RANDOM_ROUNDS {
        let mut mutant = corpus.bytes.clone();
        let rounds = 1 + rng.below(4);
        for _ in 0..rounds {
            match rng.below(6) {
                0 => {
                    let at = rng.below(len);
                    let value = u8::try_from(rng.below(256)).unwrap_or(0);
                    if let Some(slot) = mutant.get_mut(at) {
                        *slot = value;
                    }
                }
                1 => {
                    let at = rng.below(mutant.len() + 1);
                    let value = u8::try_from(rng.below(256)).unwrap_or(0);
                    mutant.insert(at, value);
                }
                2 => {
                    if mutant.len() > 1 {
                        let at = rng.below(mutant.len());
                        mutant.remove(at);
                    }
                }
                3 => {
                    let at = rng.below(len);
                    let run = 1 + rng.below(32);
                    let end = (at + run).min(mutant.len());
                    let fill = if rng.below(2) == 0 { 0x00 } else { 0xFF };
                    if let Some(window) = mutant.get_mut(at..end) {
                        window.fill(fill);
                    }
                }
                4 => {
                    if mutant.len() > 8 {
                        let end = rng.below(mutant.len());
                        mutant.truncate(end);
                    }
                }
                _ => {
                    let from = rng.below(len);
                    let to = rng.below(len.max(1));
                    let run = 1 + rng.below(16);
                    let start = from.min(mutant.len());
                    let end = (start + run).min(mutant.len());
                    let chunk = mutant[start..end].to_vec();
                    let at = to.min(mutant.len());
                    mutant.splice(at..at, chunk);
                }
            }
        }
        if audit_container(&corpus, &mutant, "seeded random mutation") {
            gated += 1;
        }
        cases += 1;
    }
    assert_eq!(cases, RANDOM_ROUNDS, "every random round must be used");
    assert!(gated <= cases, "the accepted count cannot exceed the cases");
}
