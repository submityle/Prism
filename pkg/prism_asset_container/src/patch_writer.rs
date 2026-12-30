//! Incremental patch construction: build, apply, and compact `PAP1` segments.
//!
//! Building a patch never rewrites the base container. [`IncrementalPatch::apply`]
//! concatenates the base bytes with the segment, which reuses every untouched
//! entry byte for byte, and [`compact`] folds a base plus its segments back into
//! one canonical base container.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::io::Write;

use flate2::write::DeflateEncoder;
use flate2::Compression;
use prism_asset::StableGuid;

use crate::chunk::{ChunkInput, ChunkPlanner, ChunkPolicy};
use crate::format::{Codec, ContainerError, CHUNK_FORMAT_VERSION};
use crate::patch_apply::{
    PatchKind, PatchLimits, PatchRecord, INCREMENTAL_PATCH_HEADER_SIZE, INCREMENTAL_PATCH_MAGIC,
    INCREMENTAL_PATCH_RECORD_SIZE, INCREMENTAL_PATCH_VERSION,
};
use crate::reader::ContainerReader;
use crate::writer::ContainerWriter;

const KIND_UPSERT: u8 = 1;
const KIND_DELETE: u8 = 2;

/// Largest chunk the canonical compacted layout may produce.
const CANONICAL_MAX_CHUNK_SIZE: u64 = 64 * 1024 * 1024;
/// Alignment of every chunk in the canonical compacted layout.
const CANONICAL_CHUNK_ALIGNMENT: u64 = 4096;

/// Stored encoding a patch record may use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PatchCodec {
    /// The segment stores the payload verbatim.
    Raw,
    /// The segment stores the payload as a raw DEFLATE stream.
    Deflate,
}

impl PatchCodec {
    fn codec(self) -> Codec {
        match self {
            Self::Raw => Codec::Raw,
            Self::Deflate => Codec::Deflate,
        }
    }
}

/// One requested incremental change against a base container.
#[derive(Clone, Copy, Debug)]
pub enum PatchUpdate<'a> {
    /// Replaces or adds the payload of `guid`.
    Upsert {
        /// Asset identity to write.
        guid: StableGuid,
        /// Decoded payload bytes.
        bytes: &'a [u8],
        /// Stored encoding of the payload inside the segment.
        codec: PatchCodec,
    },
    /// Removes `guid` from the patched view.
    Delete {
        /// Asset identity to remove.
        guid: StableGuid,
    },
}

impl<'a> PatchUpdate<'a> {
    /// Builds a raw upsert.
    pub fn upsert(guid: StableGuid, bytes: &'a [u8]) -> Self {
        Self::Upsert {
            guid,
            bytes,
            codec: PatchCodec::Raw,
        }
    }

    /// Builds a raw-DEFLATE upsert.
    pub fn upsert_deflate(guid: StableGuid, bytes: &'a [u8]) -> Self {
        Self::Upsert {
            guid,
            bytes,
            codec: PatchCodec::Deflate,
        }
    }

    /// Builds a delete.
    pub fn delete(guid: StableGuid) -> Self {
        Self::Delete { guid }
    }
}

/// One record carried by an [`IncrementalPatch`], with its decoded payload.
#[derive(Clone, Debug)]
pub struct PatchSegmentRecord {
    /// Validated record metadata; `segment_offset` is zero until applied.
    pub record: PatchRecord,
    /// Decoded payload of an upsert; empty for a delete.
    pub payload: Arc<[u8]>,
}

/// A built patch segment bound to the exact base bytes it targets.
#[derive(Clone, Debug)]
pub struct IncrementalPatch {
    segment: Vec<u8>,
    records: Vec<PatchSegmentRecord>,
    base_content_hash: [u8; 32],
    base_total_len: u64,
}

impl IncrementalPatch {
    /// Builds one patch segment from `updates` against `base`.
    ///
    /// Every limit in `limits` is checked before the segment is materialized, so
    /// a rejected build produces no partial patch.
    pub fn build(
        base: &ContainerReader,
        updates: &[PatchUpdate<'_>],
        limits: PatchLimits,
    ) -> Result<Self, ContainerError> {
        let info = base.info();
        if info.version != CHUNK_FORMAT_VERSION {
            return Err(ContainerError::PatchBaseVersionUnsupported(info.version));
        }
        limits.check("patch base bytes", info.total_len, limits.max_base_bytes)?;
        let count = u32::try_from(updates.len()).map_err(|_| ContainerError::IntegerOverflow)?;
        limits.check(
            "patch record count",
            u64::from(count),
            u64::from(limits.max_record_count),
        )?;

        let mut records: Vec<PatchSegmentRecord> = Vec::with_capacity(updates.len());
        for update in updates {
            match *update {
                PatchUpdate::Upsert { guid, bytes, codec } => {
                    let stored = encode(bytes, codec)?;
                    records.push(PatchSegmentRecord {
                        record: PatchRecord {
                            guid,
                            kind: PatchKind::Upsert,
                            codec: codec.codec(),
                            raw_len: bytes.len() as u64,
                            stored_len: stored.len() as u64,
                            hash: *blake3::hash(bytes).as_bytes(),
                            alignment: 1,
                            segment_offset: 0,
                            payload_offset: 0,
                        },
                        payload: Arc::from(stored),
                    });
                }
                PatchUpdate::Delete { guid } => {
                    if !base.contains(guid) {
                        return Err(ContainerError::PatchDeleteMissing(guid));
                    }
                    records.push(PatchSegmentRecord {
                        record: PatchRecord {
                            guid,
                            kind: PatchKind::Delete,
                            codec: Codec::Raw,
                            raw_len: 0,
                            stored_len: 0,
                            hash: [0u8; 32],
                            alignment: 1,
                            segment_offset: 0,
                            payload_offset: 0,
                        },
                        payload: Arc::from(Vec::new()),
                    });
                }
            }
        }
        records.sort_by_key(|record| record.record.guid);
        for pair in records.windows(2) {
            if pair[0].record.guid == pair[1].record.guid {
                return Err(ContainerError::PatchDuplicateGuid(pair[0].record.guid));
            }
        }

        let mut cursor = INCREMENTAL_PATCH_HEADER_SIZE as u64
            + u64::from(count)
                .checked_mul(INCREMENTAL_PATCH_RECORD_SIZE as u64)
                .ok_or(ContainerError::IntegerOverflow)?;
        let mut decoded_bytes = 0u64;
        for entry in &mut records {
            match entry.record.kind {
                PatchKind::Upsert => {
                    entry.record.payload_offset = cursor;
                    cursor = cursor
                        .checked_add(entry.record.stored_len)
                        .ok_or(ContainerError::IntegerOverflow)?;
                    decoded_bytes = decoded_bytes
                        .checked_add(entry.record.raw_len)
                        .ok_or(ContainerError::IntegerOverflow)?;
                }
                PatchKind::Delete => entry.record.payload_offset = 0,
            }
        }
        // The work estimate counts the written segment plus every byte a
        // reader must decode from it, matching the accounting in `absorb`.
        let work = cursor
            .checked_add(decoded_bytes)
            .ok_or(ContainerError::IntegerOverflow)?;
        limits.check("patch segment bytes", cursor, limits.max_segment_bytes)?;
        limits.check("patch work bytes", work, limits.max_work_bytes)?;

        let segment_len = usize::try_from(cursor).map_err(|_| ContainerError::IntegerOverflow)?;
        let mut segment = Vec::new();
        segment
            .try_reserve_exact(segment_len)
            .map_err(|_| ContainerError::AllocationFailed { bytes: cursor })?;
        segment.resize(segment_len, 0);

        segment[0..4].copy_from_slice(&INCREMENTAL_PATCH_MAGIC);
        segment[4..6].copy_from_slice(&INCREMENTAL_PATCH_VERSION.to_le_bytes());
        segment[6..8].copy_from_slice(&(INCREMENTAL_PATCH_HEADER_SIZE as u16).to_le_bytes());
        segment[12..16].copy_from_slice(&count.to_le_bytes());
        segment[16..24].copy_from_slice(&cursor.to_le_bytes());
        segment[24..32].copy_from_slice(&info.total_len.to_le_bytes());
        segment[32..64].copy_from_slice(&info.content_hash);

        for (index, entry) in records.iter().enumerate() {
            let record = &entry.record;
            let at = INCREMENTAL_PATCH_HEADER_SIZE + index * INCREMENTAL_PATCH_RECORD_SIZE;
            segment[at..at + 16].copy_from_slice(&record.guid.to_u128().to_le_bytes());
            segment[at + 16] = match record.kind {
                PatchKind::Upsert => KIND_UPSERT,
                PatchKind::Delete => KIND_DELETE,
            };
            segment[at + 17] = record.codec as u8;
            segment[at + 24..at + 32].copy_from_slice(&record.raw_len.to_le_bytes());
            segment[at + 32..at + 40].copy_from_slice(&record.stored_len.to_le_bytes());
            segment[at + 40..at + 72].copy_from_slice(&record.hash);
            segment[at + 72..at + 76].copy_from_slice(&record.alignment.to_le_bytes());
            segment[at + 80..at + 88].copy_from_slice(&record.payload_offset.to_le_bytes());
            if record.kind == PatchKind::Upsert {
                let start = usize::try_from(record.payload_offset)
                    .map_err(|_| ContainerError::IntegerOverflow)?;
                segment[start..start + entry.payload.len()].copy_from_slice(&entry.payload);
            }
        }
        let header_hash = *blake3::hash(&segment[..64]).as_bytes();
        segment[64..96].copy_from_slice(&header_hash);

        Ok(Self {
            segment,
            records,
            base_content_hash: info.content_hash,
            base_total_len: info.total_len,
        })
    }

    /// The encoded `PAP1` segment this patch publishes.
    pub fn segment(&self) -> &[u8] {
        &self.segment
    }

    /// Encoded length of the segment in bytes.
    pub fn segment_len(&self) -> u64 {
        self.segment.len() as u64
    }

    /// Number of records in the segment.
    pub fn record_count(&self) -> u32 {
        u32::try_from(self.records.len()).unwrap_or(u32::MAX)
    }

    /// Records in ascending GUID order.
    pub fn records(&self) -> &[PatchSegmentRecord] {
        &self.records
    }

    /// Digest of the base container this patch was built against.
    pub fn base_content_hash(&self) -> [u8; 32] {
        self.base_content_hash
    }

    /// Total length of the base container this patch was built against.
    pub fn base_total_len(&self) -> u64 {
        self.base_total_len
    }

    /// Appends this segment to a byte-identical copy of `base`.
    ///
    /// The returned container keeps every base byte and offset unchanged and
    /// becomes readable as soon as it is mounted.
    pub fn apply(&self, base: &ContainerReader) -> Result<Vec<u8>, ContainerError> {
        let info = base.info();
        if info.total_len != self.base_total_len || info.content_hash != self.base_content_hash {
            return Err(ContainerError::PatchBaseMismatch {
                expected: self.base_content_hash,
                found: info.content_hash,
            });
        }
        let mut out = base.container_snapshot()?;
        out.extend_from_slice(&self.segment);
        Ok(out)
    }
}

/// Folds `base` plus every patch in `patches` into one canonical base container.
///
/// Entries are gathered in ascending GUID order and written with the canonical
/// chunk layout, so the result is byte-identical to rebuilding the final entry
/// set directly. The compacted container carries no patch segment.
pub fn compact(
    base: &ContainerReader,
    patches: &[IncrementalPatch],
    limits: PatchLimits,
) -> Result<Vec<u8>, ContainerError> {
    let info = base.info();
    if info.version != CHUNK_FORMAT_VERSION {
        return Err(ContainerError::PatchBaseVersionUnsupported(info.version));
    }
    limits.check("patch base bytes", info.total_len, limits.max_base_bytes)?;

    let mut record_count = 0u64;
    let mut work = info.total_len;
    for patch in patches {
        if patch.base_content_hash != info.content_hash || patch.base_total_len != info.total_len {
            return Err(ContainerError::PatchBaseMismatch {
                expected: patch.base_content_hash,
                found: info.content_hash,
            });
        }
        record_count = record_count
            .checked_add(u64::from(patch.record_count()))
            .ok_or(ContainerError::IntegerOverflow)?;
        work = work
            .checked_add(patch.segment_len())
            .ok_or(ContainerError::IntegerOverflow)?;
        for entry in patch.records() {
            work = work
                .checked_add(entry.record.raw_len)
                .ok_or(ContainerError::IntegerOverflow)?;
        }
    }
    limits.check(
        "patch record count",
        record_count,
        u64::from(limits.max_record_count),
    )?;

    let mut entries: BTreeMap<StableGuid, Vec<u8>> = BTreeMap::new();
    for guid in base.guids() {
        let entry = base.entry(guid).ok_or(ContainerError::InvalidDirectory)?;
        work = work
            .checked_add(entry.raw_len)
            .ok_or(ContainerError::IntegerOverflow)?;
        entries.insert(guid, base.read_all(guid)?);
    }
    limits.check("patch work bytes", work, limits.max_work_bytes)?;

    for patch in patches {
        for entry in patch.records() {
            match entry.record.kind {
                PatchKind::Upsert => {
                    entries.insert(entry.record.guid, entry.payload.to_vec());
                }
                PatchKind::Delete => {
                    if entries.remove(&entry.record.guid).is_none() {
                        return Err(ContainerError::PatchDeleteMissing(entry.record.guid));
                    }
                }
            }
        }
    }
    canonical_container(entries)
}

/// Writes one base container holding exactly `entries`, in canonical layout.
///
/// Entries are ordered by ascending GUID, packed by the canonical chunk policy,
/// and stored raw, which is the layout [`compact`] must reproduce byte for byte.
pub fn canonical_container(
    entries: impl IntoIterator<Item = (StableGuid, Vec<u8>)>,
) -> Result<Vec<u8>, ContainerError> {
    let entries: BTreeMap<StableGuid, Vec<u8>> = entries.into_iter().collect();
    let policy = ChunkPolicy {
        max_chunk_size: CANONICAL_MAX_CHUNK_SIZE,
        chunk_alignment: CANONICAL_CHUNK_ALIGNMENT,
        max_chunks: usize::MAX,
    };
    let inputs: Vec<ChunkInput> = entries
        .iter()
        .map(|(guid, bytes)| {
            Ok(ChunkInput {
                guid: *guid,
                size: u64::try_from(bytes.len()).map_err(|_| ContainerError::IntegerOverflow)?,
                alignment: 1,
                dependencies: Vec::new(),
                priority: 0,
            })
        })
        .collect::<Result<_, ContainerError>>()?;
    let plan = ChunkPlanner::new(policy)
        .plan(inputs)
        .map_err(|error| ContainerError::ChunkPlan(error.to_string()))?;
    let mut writer = ContainerWriter::new();
    for (guid, bytes) in entries {
        writer.add(guid, bytes)?;
    }
    writer.finish_with_chunk_compression(&plan, CANONICAL_CHUNK_ALIGNMENT, Codec::Raw)
}

fn encode(bytes: &[u8], codec: PatchCodec) -> Result<Vec<u8>, ContainerError> {
    match codec {
        PatchCodec::Raw => Ok(bytes.to_vec()),
        PatchCodec::Deflate => {
            let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
            encoder
                .write_all(bytes)
                .map_err(|_| ContainerError::CompressionFailed)?;
            encoder
                .finish()
                .map_err(|_| ContainerError::CompressionFailed)
        }
    }
}
