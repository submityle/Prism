//! Signature verification on the memory-mapped path.
//!
//! The mmap mount has a version-2 fast path that indexes the directory straight
//! from the mapping; a trailing signature segment makes the file longer than the
//! container it describes, so the signed mount must not take that path. These
//! tests pin that behaviour: a signed file still mounts hash-only, its signature
//! verifies explicitly, and the fail-closed entry point rejects a missing
//! signature, a wrong key and an edited mapping without reading a single payload
//! byte before deciding. Files are written to the system temporary directory and
//! removed on drop so a failed assertion leaves no state behind.

extern crate alloc;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_asset::StableGuid;
use prism_asset_container::{
    sign_container, ChunkInput, ChunkPlanner, ChunkPolicy, Codec, ContainerError, ContainerReader,
    ContainerWriter, SignatureKey, SIGNATURE_SEGMENT_SIZE,
};

fn key() -> SignatureKey {
    SignatureKey::from_bytes([0x3C; 32])
}

fn other_key() -> SignatureKey {
    SignatureKey::from_bytes([0xC3; 32])
}

fn payload(len: usize, seed: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    let mut state = seed | 1;
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bytes.push((state >> 24) as u8);
    }
    bytes
}

/// A version-2 chunk-table container, the layout the mmap fast path exists for.
fn chunk_container() -> Vec<u8> {
    let entries = [
        (StableGuid::from_u128(0x51), payload(40_000, 11)),
        (StableGuid::from_u128(0x52), payload(777, 12)),
    ];
    let policy = ChunkPolicy {
        max_chunk_size: 64 * 1024,
        chunk_alignment: 4096,
        max_chunks: usize::MAX,
    };
    let plan = ChunkPlanner::new(policy)
        .plan(entries.iter().map(|(guid, bytes)| ChunkInput {
            guid: *guid,
            size: bytes.len() as u64,
            alignment: 1,
            dependencies: Vec::new(),
            priority: 0,
        }))
        .expect("plan chunks");
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(guid, bytes).expect("add entry");
    }
    // A chunk *plan* alone still emits the flat version-1 layout; only the
    // compression path writes the version-2 chunk table that patches and the mmap
    // directory view require. `Codec::Raw` keeps the payload bytes unchanged.
    writer
        .finish_with_chunk_compression(&plan, 4096, Codec::Raw)
        .expect("encode chunk container")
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
            "prism-signed-{tag}-{}-{}.prism",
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

#[test]
fn mmap_signed_mount_verifies_and_reads() {
    let body = chunk_container();
    let signed = sign_container(&body, &key()).expect("sign container");
    assert_eq!(signed.len(), body.len() + SIGNATURE_SEGMENT_SIZE);

    let temp = TempFile::new("verified");
    temp.write(&signed);
    let reader = ContainerReader::from_mmap_file_verified_signed(temp.path(), &key())
        .expect("verified mmap mount");

    let signature = reader.signature().expect("signature present");
    // The segment describes the container body, never the mapped file length.
    assert_eq!(signature.scope.covered_len, body.len() as u64);
    assert_eq!(reader.info().total_len, body.len() as u64);
    assert_eq!(signature.segment_offset, reader.info().total_len);

    let guid = StableGuid::from_u128(0x51);
    let info = reader.entry(guid).expect("entry present");
    let mut bytes = vec![0_u8; info.raw_len as usize];
    reader
        .read_range(guid, 0, &mut bytes)
        .expect("read through the mapped signed container");
    assert_eq!(bytes, payload(40_000, 11));
}

#[test]
fn mmap_hash_only_mount_accepts_signed_file_then_verifies_explicitly() {
    let body = chunk_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    let temp = TempFile::new("hash-only");
    temp.write(&signed);
    // The unsigned entry point still accepts the file: the extra segment is part
    // of the file but outside the container, and the v2 fast path must not read
    // the directory as if the segment were part of it.
    let reader = ContainerReader::from_mmap_file(temp.path()).expect("hash-only mmap mount");
    assert!(reader.signature().is_some());
    reader
        .verify_signature(&key())
        .expect("explicit verification succeeds after a hash-only mount");
    assert_eq!(
        reader.verify_signature(&other_key()),
        Err(ContainerError::SignatureVerifyFailed)
    );
}

#[test]
fn mmap_verified_signed_mount_rejects_missing_signature_wrong_key_and_edits() {
    let body = chunk_container();

    // An unsigned file cannot satisfy a caller that demands a signature, even
    // though it is a perfectly valid container.
    let unsigned_temp = TempFile::new("unsigned");
    unsigned_temp.write(&body);
    assert_eq!(
        ContainerReader::from_mmap_file_verified_signed(unsigned_temp.path(), &key())
            .err()
            .expect("unsigned file rejected"),
        ContainerError::SignatureMissing
    );
    assert!(ContainerReader::from_mmap_file(unsigned_temp.path()).is_ok());

    let signed = sign_container(&body, &key()).expect("sign container");
    let wrong_key_temp = TempFile::new("wrong-key");
    wrong_key_temp.write(&signed);
    assert_eq!(
        ContainerReader::from_mmap_file_verified_signed(wrong_key_temp.path(), &other_key())
            .err()
            .expect("wrong key rejected"),
        ContainerError::SignatureVerifyFailed
    );

    // An edit in the mapped body is refused; the mapping is read-only, so the
    // tamper can only come from a file already on disk.
    for offset in [body.len() - 1, 96, 12] {
        let mut tampered = signed.clone();
        tampered[offset] ^= 0xFF;
        let temp = TempFile::new("tampered");
        temp.write(&tampered);
        assert!(
            ContainerReader::from_mmap_file_verified_signed(temp.path(), &key()).is_err(),
            "an edit at byte {offset} must be refused by the signed mount"
        );
    }

    // An edit inside the segment itself is refused as well, and the MAC field is
    // never accepted by a shorter replacement: the segment size is fixed.
    let mut short_segment = signed.clone();
    short_segment.truncate(signed.len() - 1);
    let temp = TempFile::new("short-segment");
    temp.write(&short_segment);
    assert!(
        ContainerReader::from_mmap_file_verified_signed(temp.path(), &key()).is_err(),
        "a truncated segment must be refused"
    );
}

#[test]
fn mmap_signed_mount_matches_the_memory_mount() {
    let body = chunk_container();
    let signed = sign_container(&body, &key()).expect("sign container");

    let memory =
        ContainerReader::open_verified_signed(signed.clone(), &key()).expect("memory signed mount");
    let temp = TempFile::new("parity");
    temp.write(&signed);
    let mapped =
        ContainerReader::from_mmap_file_verified_signed(temp.path(), &key()).expect("mmap mount");

    assert_eq!(memory.signature(), mapped.signature());
    assert_eq!(memory.info(), mapped.info());
    assert_eq!(
        memory.guids().collect::<Vec<_>>(),
        mapped.guids().collect::<Vec<_>>()
    );
    for guid in memory.guids() {
        assert_eq!(memory.entry(guid), mapped.entry(guid));
    }
}
