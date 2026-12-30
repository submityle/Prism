//! Incremental patch segments: parsing, validation, and logical-view lookup.
//!
//! A patched container is byte-identical to its base container up to the base
//! header's `total_len`, followed by one or more `PAP1` patch segments. Because
//! the base bytes never move, every entry a patch does not mention keeps its
//! original stored bytes and physical offset; the segment only carries records
//! for upserts and deletes. This module turns those segments into a [`PatchView`]
//! that the readers consult before the base directory.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;

use prism_asset::StableGuid;

use crate::budget::ContainerReadBudget;
use crate::format::{
    read_u16, read_u32, read_u64, Codec, ContainerError, ContainerInfo, EntryInfo,
    CHUNK_FORMAT_VERSION,
};
use crate::{reader, RangeSource};

/// Four-byte discriminator of an incremental patch segment.
pub const INCREMENTAL_PATCH_MAGIC: [u8; 4] = *b"PAP1";
/// On-disk version of the incremental patch segment layout.
pub const INCREMENTAL_PATCH_VERSION: u16 = 1;
/// Size of an incremental patch segment header in bytes.
pub const INCREMENTAL_PATCH_HEADER_SIZE: usize = 96;
/// Size of one incremental patch record in bytes.
pub const INCREMENTAL_PATCH_RECORD_SIZE: usize = 88;
/// Synthetic chunk id reported for entries served from a patch record.
pub const PATCH_CHUNK_ID: u32 = u32::MAX;

const KIND_UPSERT: u8 = 1;
const KIND_DELETE: u8 = 2;

/// Operation carried by one incremental patch record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PatchKind {
    /// The record replaces or adds the GUID payload.
    Upsert,
    /// The record removes the GUID from the patched view.
    Delete,
}

/// One validated incremental patch record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PatchRecord {
    /// Asset identity the record applies to.
    pub guid: StableGuid,
    /// Operation performed by this record.
    pub kind: PatchKind,
    /// Stored encoding of the record payload.
    pub codec: Codec,
    /// Decoded payload length in bytes.
    pub raw_len: u64,
    /// Stored payload length in bytes.
    pub stored_len: u64,
    /// BLAKE3 digest of the decoded payload.
    pub hash: [u8; 32],
    /// Required payload alignment, as a power of two.
    pub alignment: u32,
    /// Absolute physical offset of this record's segment.
    pub segment_offset: u64,
    /// Payload offset relative to the start of its patch segment.
    pub payload_offset: u64,
}

/// Explicit resource policy for building, parsing, and compacting patches.
///
/// A request is accepted when its declared amount is less than or equal to the
/// configured maximum; one byte or record less than the request is rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PatchLimits {
    /// Maximum number of records in one patch segment.
    pub max_record_count: u32,
    /// Maximum encoded length of one patch segment.
    pub max_segment_bytes: u64,
    /// Maximum base container length a patch may be built against.
    pub max_base_bytes: u64,
    /// Maximum patch work, defined as stored patch bytes plus decoded bytes.
    pub max_work_bytes: u64,
}

impl Default for PatchLimits {
    fn default() -> Self {
        Self {
            max_record_count: 65_536,
            max_segment_bytes: 256 * 1024 * 1024,
            max_base_bytes: 1024 * 1024 * 1024,
            max_work_bytes: 512 * 1024 * 1024,
        }
    }
}

impl PatchLimits {
    /// Rejects `requested` when it exceeds `limit` before any allocation.
    pub(crate) fn check(
        self,
        resource: &'static str,
        requested: u64,
        limit: u64,
    ) -> Result<(), ContainerError> {
        if requested > limit {
            return Err(ContainerError::ResourceLimit {
                resource,
                requested,
                limit,
            });
        }
        Ok(())
    }
}

/// Validated patch state layered over one base container.
#[derive(Clone, Debug, Default)]
pub struct PatchView {
    records: BTreeMap<StableGuid, PatchRecord>,
    payloads: BTreeMap<StableGuid, Arc<[u8]>>,
    segments: Vec<(u64, u64)>,
    work_bytes: u64,
}

impl PatchView {
    /// Parses one complete patch segment positioned at `segment_offset`.
    ///
    /// `base_contains` reports whether a GUID belongs to the unpatched base
    /// directory, which is required to reject deletes of absent GUIDs.
    pub fn parse(
        segment: &[u8],
        segment_offset: u64,
        base: &ContainerInfo,
        limits: PatchLimits,
        base_contains: &dyn Fn(StableGuid) -> bool,
        budget: &ContainerReadBudget,
    ) -> Result<Self, ContainerError> {
        let mut view = Self::default();
        view.absorb(segment, segment_offset, base, limits, budget, base_contains)?;
        Ok(view)
    }

    /// Parses every patch segment trailing `base` inside `source`.
    ///
    /// Returns `Ok(None)` when the source ends exactly at the base container, so
    /// a container without a patch segment keeps a patch-free reader.
    pub(crate) fn parse_from_source(
        source: &dyn RangeSource,
        base: &ContainerInfo,
        limits: PatchLimits,
        budget: &ContainerReadBudget,
        base_contains: &dyn Fn(StableGuid) -> bool,
    ) -> Result<Option<Self>, ContainerError> {
        if base.version != CHUNK_FORMAT_VERSION {
            return Err(ContainerError::PatchBaseVersionUnsupported(base.version));
        }
        let source_len = source.len();
        let mut offset = base.total_len;
        if offset == source_len {
            return Ok(None);
        }
        if offset > source_len {
            return Err(ContainerError::Truncated);
        }
        limits.check("patch base bytes", base.total_len, limits.max_base_bytes)?;

        let mut view = Self::default();
        while offset < source_len {
            let remaining = source_len - offset;
            if remaining < INCREMENTAL_PATCH_HEADER_SIZE as u64 {
                return Err(ContainerError::Truncated);
            }
            let mut header = [0u8; INCREMENTAL_PATCH_HEADER_SIZE];
            reader::read_from_source(source, offset, &mut header)?;
            if header[0..4] != INCREMENTAL_PATCH_MAGIC {
                return Err(ContainerError::NotAPatchSegment);
            }
            let version = read_u16(&header, 4)?;
            if version != INCREMENTAL_PATCH_VERSION {
                return Err(ContainerError::PatchUnsupportedVersion(version));
            }
            let segment_len = read_u64(&header, 16)?;
            if segment_len < INCREMENTAL_PATCH_HEADER_SIZE as u64 || segment_len > remaining {
                return Err(ContainerError::Truncated);
            }
            limits.check("patch segment bytes", segment_len, limits.max_segment_bytes)?;

            let mut segment = budget.buffer(segment_len)?;
            reader::read_from_source(source, offset, &mut segment)?;
            view.absorb(&segment, offset, base, limits, budget, base_contains)?;
            offset = offset
                .checked_add(segment_len)
                .ok_or(ContainerError::IntegerOverflow)?;
        }
        if view.records.is_empty() {
            return Ok(None);
        }
        Ok(Some(view))
    }

    fn absorb(
        &mut self,
        segment: &[u8],
        segment_offset: u64,
        base: &ContainerInfo,
        limits: PatchLimits,
        budget: &ContainerReadBudget,
        base_contains: &dyn Fn(StableGuid) -> bool,
    ) -> Result<(), ContainerError> {
        let header = segment
            .get(..INCREMENTAL_PATCH_HEADER_SIZE)
            .ok_or(ContainerError::Truncated)?;
        if header[0..4] != INCREMENTAL_PATCH_MAGIC {
            return Err(ContainerError::NotAPatchSegment);
        }
        let version = read_u16(header, 4)?;
        if version != INCREMENTAL_PATCH_VERSION {
            return Err(ContainerError::PatchUnsupportedVersion(version));
        }
        let header_hash: [u8; 32] = header
            .get(64..INCREMENTAL_PATCH_HEADER_SIZE)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or(ContainerError::Truncated)?;
        if blake3::hash(&header[..64]).as_bytes() != &header_hash {
            return Err(ContainerError::PatchHashMismatch);
        }
        if usize::from(read_u16(header, 6)?) != INCREMENTAL_PATCH_HEADER_SIZE
            || read_u32(header, 8)? != 0
        {
            return Err(ContainerError::InvalidHeader);
        }

        let record_count = read_u32(header, 12)?;
        let segment_len = read_u64(header, 16)?;
        if usize::try_from(segment_len).ok() != Some(segment.len()) {
            return Err(ContainerError::InvalidHeader);
        }
        if read_u64(header, 24)? != base.total_len {
            return Err(ContainerError::InvalidHeader);
        }
        let base_hash: [u8; 32] = header
            .get(32..64)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or(ContainerError::Truncated)?;
        if base_hash != base.content_hash {
            return Err(ContainerError::PatchBaseMismatch {
                expected: base_hash,
                found: base.content_hash,
            });
        }

        limits.check(
            "patch record count",
            u64::from(record_count),
            u64::from(limits.max_record_count),
        )?;
        limits.check("patch segment bytes", segment_len, limits.max_segment_bytes)?;
        limits.check("patch base bytes", base.total_len, limits.max_base_bytes)?;

        let records_len = u64::from(record_count)
            .checked_mul(INCREMENTAL_PATCH_RECORD_SIZE as u64)
            .ok_or(ContainerError::IntegerOverflow)?;
        let records_end = (INCREMENTAL_PATCH_HEADER_SIZE as u64)
            .checked_add(records_len)
            .ok_or(ContainerError::IntegerOverflow)?;
        if records_end > segment_len {
            return Err(ContainerError::InvalidDirectory);
        }

        let mut parsed: Vec<(PatchRecord, usize)> = Vec::with_capacity(record_count as usize);
        let mut cursor = records_end;
        for index in 0..record_count as usize {
            let at = INCREMENTAL_PATCH_HEADER_SIZE + index * INCREMENTAL_PATCH_RECORD_SIZE;
            let record = segment
                .get(at..at + INCREMENTAL_PATCH_RECORD_SIZE)
                .ok_or(ContainerError::Truncated)?;
            let guid = read_guid(record)?;
            let kind = match record[16] {
                KIND_UPSERT => PatchKind::Upsert,
                KIND_DELETE => PatchKind::Delete,
                _ => return Err(ContainerError::InvalidDirectory),
            };
            let codec = Codec::decode(record[17])?;
            if read_u16(record, 18)? != 0
                || read_u32(record, 20)? != 0
                || read_u32(record, 76)? != 0
            {
                return Err(ContainerError::InvalidDirectory);
            }
            let record = PatchRecord {
                guid,
                kind,
                codec,
                raw_len: read_u64(record, 24)?,
                stored_len: read_u64(record, 32)?,
                hash: record
                    .get(40..72)
                    .and_then(|bytes| bytes.try_into().ok())
                    .ok_or(ContainerError::Truncated)?,
                alignment: read_u32(record, 72)?,
                segment_offset,
                payload_offset: read_u64(record, 80)?,
            };
            if !record.alignment.is_power_of_two() {
                return Err(ContainerError::InvalidAlignment);
            }
            let stored_start = match record.kind {
                PatchKind::Delete => {
                    if record.codec != Codec::Raw
                        || record.raw_len != 0
                        || record.stored_len != 0
                        || record.payload_offset != 0
                        || record.alignment != 1
                        || record.hash != [0u8; 32]
                    {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    usize::try_from(cursor).map_err(|_| ContainerError::OutOfBounds)?
                }
                PatchKind::Upsert => {
                    if record.stored_len == 0 && record.raw_len != 0 {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    if record.codec != Codec::Raw && record.stored_len == 0 {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    if record.codec == Codec::Raw && record.stored_len != record.raw_len {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    if record.codec == Codec::BlockDeflate {
                        return Err(ContainerError::CodecNotSupportedForLayout(codec));
                    }
                    if record.payload_offset != cursor {
                        return Err(ContainerError::InvalidDirectory);
                    }
                    cursor = cursor
                        .checked_add(record.stored_len)
                        .ok_or(ContainerError::IntegerOverflow)?;
                    usize::try_from(record.payload_offset)
                        .map_err(|_| ContainerError::OutOfBounds)?
                }
            };
            if index > 0 && parsed.last().map(|(previous, _)| previous.guid) >= Some(guid) {
                return Err(ContainerError::PatchDuplicateGuid(guid));
            }
            parsed.push((record, stored_start));
        }
        if cursor != segment_len {
            return Err(ContainerError::InvalidDirectory);
        }

        let mut work = segment_len;
        for (record, _) in &parsed {
            if record.kind == PatchKind::Upsert {
                work = work
                    .checked_add(record.raw_len)
                    .ok_or(ContainerError::IntegerOverflow)?;
            }
        }
        self.work_bytes = self
            .work_bytes
            .checked_add(work)
            .ok_or(ContainerError::IntegerOverflow)?;
        limits.check("patch work bytes", self.work_bytes, limits.max_work_bytes)?;

        let mut seen: BTreeSet<StableGuid> = BTreeSet::new();
        for (record, stored_start) in parsed {
            if !seen.insert(record.guid) {
                return Err(ContainerError::PatchDuplicateGuid(record.guid));
            }
            match record.kind {
                PatchKind::Delete => {
                    if !self.logical_contains(record.guid, base_contains) {
                        return Err(ContainerError::PatchDeleteMissing(record.guid));
                    }
                }
                PatchKind::Upsert => {
                    let stored = segment
                        .get(stored_start..stored_start + record.stored_len as usize)
                        .ok_or(ContainerError::OutOfBounds)?;
                    let payload = match record.codec {
                        Codec::Raw => {
                            let mut buffer = budget.buffer(record.raw_len)?;
                            buffer.copy_from_slice(stored);
                            buffer.into_vec()
                        }
                        Codec::Deflate => {
                            reader::decode_deflate(stored, record.raw_len, budget)?.into_vec()
                        }
                        Codec::BlockDeflate => {
                            return Err(ContainerError::CodecNotSupportedForLayout(record.codec));
                        }
                    };
                    if payload.len() as u64 != record.raw_len {
                        return Err(ContainerError::LengthMismatch);
                    }
                    if blake3::hash(&payload).as_bytes() != &record.hash {
                        return Err(ContainerError::PatchHashMismatch);
                    }
                    self.payloads.insert(record.guid, Arc::from(payload));
                }
            }
            self.records.insert(record.guid, record);
        }
        self.segments.push((segment_offset, segment_len));
        Ok(())
    }

    /// Logical membership of `guid`, consulting `base_contains` when neither a
    /// prior patch record nor `self` decides it.
    pub(crate) fn logical_contains(
        &self,
        guid: StableGuid,
        base_contains: &dyn Fn(StableGuid) -> bool,
    ) -> bool {
        match self.records.get(&guid).map(|record| record.kind) {
            Some(PatchKind::Upsert) => true,
            Some(PatchKind::Delete) => false,
            None => base_contains(guid),
        }
    }

    /// Returns the record for `guid`, if a patch mentions it.
    pub fn record(&self, guid: StableGuid) -> Option<PatchRecord> {
        self.records.get(&guid).copied()
    }

    /// Returns the operation a patch applies to `guid`.
    pub fn kind(&self, guid: StableGuid) -> Option<PatchKind> {
        self.records.get(&guid).map(|record| record.kind)
    }

    /// Reports whether a patch removed `guid` from the logical view.
    pub fn is_deleted(&self, guid: StableGuid) -> bool {
        matches!(self.kind(guid), Some(PatchKind::Delete))
    }

    /// Reports whether a patch supplies the payload of `guid`.
    pub fn contains(&self, guid: StableGuid) -> bool {
        self.payloads.contains_key(&guid)
    }

    /// Synthesizes the directory entry of a patched `guid`.
    ///
    /// The reported `offset` is absolute inside the patched container and the
    /// chunk id is [`PATCH_CHUNK_ID`], which no base directory can assign.
    pub fn entry(&self, guid: StableGuid) -> Option<EntryInfo> {
        let record = self.records.get(&guid)?;
        if record.kind == PatchKind::Delete {
            return None;
        }
        Some(EntryInfo {
            guid,
            chunk_id: PATCH_CHUNK_ID,
            raw_offset: 0,
            offset: record.segment_offset.checked_add(record.payload_offset)?,
            stored_len: record.stored_len,
            raw_len: record.raw_len,
            codec: record.codec,
            hash: record.hash,
            alignment: record.alignment,
        })
    }

    /// Returns the validated payload bytes of a patched `guid`.
    pub fn payload(&self, guid: StableGuid) -> Option<Arc<[u8]>> {
        self.payloads.get(&guid).cloned()
    }

    /// Number of records across every parsed segment.
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// `(offset, length)` of every parsed patch segment, in file order.
    pub fn segments(&self) -> &[(u64, u64)] {
        &self.segments
    }

    /// Bytes read to validate this view, used against [`PatchLimits`].
    pub fn work_bytes(&self) -> u64 {
        self.work_bytes
    }

    /// GUIDs a patch upserts, in ascending order.
    pub fn upsert_guids(&self) -> impl Iterator<Item = StableGuid> + '_ {
        self.records
            .iter()
            .filter(|(_, record)| record.kind == PatchKind::Upsert)
            .map(|(guid, _)| *guid)
    }

    /// Merges `base` with the patch into one ascending logical GUID sequence.
    pub fn merged_guids<I>(&self, base: I) -> Vec<StableGuid>
    where
        I: Iterator<Item = StableGuid>,
    {
        let mut merged: Vec<StableGuid> = base.filter(|guid| !self.is_deleted(*guid)).collect();
        for guid in self.upsert_guids() {
            match merged.binary_search(&guid) {
                Ok(_) => {}
                Err(index) => merged.insert(index, guid),
            }
        }
        merged
    }
}

fn read_guid(record: &[u8]) -> Result<StableGuid, ContainerError> {
    let bytes: [u8; 16] = record
        .get(..16)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(ContainerError::Truncated)?;
    Ok(StableGuid::from_u128(u128::from_le_bytes(bytes)))
}
