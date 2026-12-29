//! Durable, append-only publication journal.
//!
//! The journal is deliberately small and local.  It records the publication
//! boundary, not every CAS write: CAS blobs are immutable and an interrupted
//! transaction may safely leave unreachable blobs for a later GC pass.  A
//! journal record is framed, checksummed, and synced before the next
//! publication step is allowed to proceed.

use crate::types::{BuildRevision, ContentHash, TransactionId};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const FILE_MAGIC: &[u8] = b"PRISM-TXN-JNL\0\x02";
const FRAME_MAGIC: &[u8; 4] = b"TXN1";
pub(crate) const FRAME_HEADER_LEN: usize = 8;
const CHECKSUM_LEN: usize = 32;
const LEGACY_PAYLOAD_LEN: usize = 1 + 8 + 1 + 8 + 32 + 1 + 32;
const PAYLOAD_LEN: usize = 1 + 16 + 8 + 1 + 8 + 32 + 1 + 32;
#[cfg(test)]
pub(crate) const FILE_HEADER_LEN: usize = FILE_MAGIC.len();
pub(crate) const FRAME_SIZE: usize = FRAME_HEADER_LEN + PAYLOAD_LEN + CHECKSUM_LEN;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum JournalRecord {
    Prepare {
        transaction_id: TransactionId,
        revision: BuildRevision,
        expected_current: Option<BuildRevision>,
        manifest_hash: ContentHash,
        publication_hash: Option<ContentHash>,
    },
    Commit {
        transaction_id: TransactionId,
        revision: BuildRevision,
        manifest_hash: ContentHash,
        publication_hash: Option<ContentHash>,
    },
    Abort {
        transaction_id: TransactionId,
        revision: BuildRevision,
        manifest_hash: ContentHash,
        publication_hash: Option<ContentHash>,
    },
}

/// Maximum frozen journal prefix admitted by read-only evidence queries.
const MAX_QUERY_JOURNAL_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CommittedBinding {
    pub id: TransactionId,
    pub manifest_hash: ContentHash,
    pub previous_revision: Option<BuildRevision>,
    pub publication_hash: Option<ContentHash>,
}

/// Reads existing transaction evidence without initialization or recovery.
/// Memory is constant and the frozen prefix bounds work even during appends.
/// An incomplete final frame cannot establish commitment and is never repaired.
/// Legacy records have no reliable transaction pairing and are rejected.
pub(crate) fn read_committed_binding(
    root: &Path,
    target: BuildRevision,
) -> io::Result<Option<CommittedBinding>> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    let file = File::open(root.join("transactions/journal.bin"))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > MAX_QUERY_JOURNAL_BYTES {
        return Err(invalid(
            "journal is not a regular file or exceeds 256 MiB admission limit",
        ));
    }
    read_committed_binding_prefix(file, metadata.len(), target)
}

fn read_committed_binding_prefix(
    reader: impl Read,
    frozen_len: u64,
    target: BuildRevision,
) -> io::Result<Option<CommittedBinding>> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    if frozen_len < FILE_MAGIC.len() as u64 {
        return Err(invalid("invalid transaction journal header"));
    }
    let mut reader = io::BufReader::new(reader.take(frozen_len));
    let mut header = [0; FILE_MAGIC.len()];
    reader.read_exact(&mut header)?;
    if header != FILE_MAGIC {
        return Err(invalid("invalid transaction journal header"));
    }
    let mut prepared: Option<CommittedBinding> = None;
    let mut committed = None;
    let mut offset = FILE_MAGIC.len() as u64;
    while offset < frozen_len {
        let remaining = frozen_len - offset;
        // Match scan_prefix: only the admitted length can identify an
        // interrupted append. EOF inside an admitted complete header/frame
        // instead means the reader lost bytes and must not certify evidence.
        if remaining < FRAME_HEADER_LEN as u64 {
            break;
        }
        let mut header = [0; FRAME_HEADER_LEN];
        reader.read_exact(&mut header)?;
        if &header[..4] != FRAME_MAGIC
            || u32::from_le_bytes(header[4..].try_into().unwrap()) as usize != PAYLOAD_LEN
        {
            return Err(invalid(
                "journal record has no supported transaction binding",
            ));
        }
        if remaining < FRAME_SIZE as u64 {
            break;
        }
        let mut frame = [0; PAYLOAD_LEN + CHECKSUM_LEN];
        reader.read_exact(&mut frame)?;
        let payload = &frame[..PAYLOAD_LEN];
        if ContentHash::digest(payload).0 != frame[PAYLOAD_LEN..] {
            return Err(invalid("transaction journal checksum mismatch"));
        }
        let record = decode_payload(payload)?;
        if encode_payload(record) != payload {
            return Err(invalid("noncanonical transaction journal record"));
        }
        offset += FRAME_SIZE as u64;
        let (revision, binding, terminal) = match record {
            JournalRecord::Prepare {
                transaction_id,
                revision,
                expected_current,
                manifest_hash,
                publication_hash,
            } => {
                if expected_current.map_or(revision.0 != 0, |previous| {
                    previous.0.checked_add(1) != Some(revision.0)
                }) {
                    return Err(invalid("invalid journal baseline revision"));
                }
                (
                    revision,
                    CommittedBinding {
                        id: transaction_id,
                        manifest_hash,
                        previous_revision: expected_current,
                        publication_hash,
                    },
                    None,
                )
            }
            JournalRecord::Commit {
                transaction_id,
                revision,
                manifest_hash,
                publication_hash,
            } => (
                revision,
                CommittedBinding {
                    id: transaction_id,
                    manifest_hash,
                    previous_revision: None,
                    publication_hash,
                },
                Some(true),
            ),
            JournalRecord::Abort {
                transaction_id,
                revision,
                manifest_hash,
                publication_hash,
            } => (
                revision,
                CommittedBinding {
                    id: transaction_id,
                    manifest_hash,
                    previous_revision: None,
                    publication_hash,
                },
                Some(false),
            ),
        };
        if revision != target {
            continue;
        }
        if committed.is_some() {
            return Err(invalid("journal changes an already committed revision"));
        }
        match terminal {
            None if prepared.is_none() => prepared = Some(binding),
            Some(commit) => {
                let baseline = prepared
                    .take()
                    .ok_or_else(|| invalid("journal terminal record has no prepare"))?;
                if baseline.id != binding.id
                    || baseline.manifest_hash != binding.manifest_hash
                    || baseline.publication_hash != binding.publication_hash
                {
                    return Err(invalid("journal terminal record differs from prepare"));
                }
                if commit {
                    committed = Some(baseline);
                }
            }
            _ => return Err(invalid("duplicate journal prepare")),
        }
    }
    Ok(committed)
}

#[derive(Clone, Debug)]
pub(crate) struct TransactionJournal {
    path: PathBuf,
}

impl TransactionJournal {
    pub(crate) fn open(path: impl Into<PathBuf>) -> Result<Self, io::Error> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if !path.exists() {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.write_all(FILE_MAGIC)?;
            file.sync_all()?;
            sync_parent(&path)?;
        } else if fs::metadata(&path)?.len() == 0 {
            // A process can be killed after create_new succeeds but before the
            // header reaches stable storage.  An empty journal is still
            // uninitialized, not a valid empty history.
            let mut file = OpenOptions::new().write(true).open(&path)?;
            file.write_all(FILE_MAGIC)?;
            file.sync_all()?;
            sync_parent(&path)?;
        }
        Ok(Self { path })
    }

    pub(crate) fn scan(&self) -> Result<Vec<JournalRecord>, io::Error> {
        self.scan_prefix(false)
    }

    /// Repairs interrupted appends only while the caller holds the exclusive
    /// publication lock. Ordinary queries must never truncate a live append.
    pub(crate) fn scan_recover(&self) -> Result<Vec<JournalRecord>, io::Error> {
        self.scan_prefix(true)
    }

    fn scan_prefix(&self, repair_tail: bool) -> Result<Vec<JournalRecord>, io::Error> {
        let file = File::open(&self.path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "asset transaction journal is not a regular file",
            ));
        }
        // Freeze work at admission even if a publisher keeps appending. Keep
        // only decoded history plus one fixed frame, not a second full byte copy.
        let (records, incomplete_tail) = read_records(file, metadata.len())?;
        if repair_tail && let Some(offset) = incomplete_tail {
            self.truncate_tail(offset)?;
        }
        Ok(records)
    }

    pub(crate) fn append(&self, record: JournalRecord) -> Result<(), io::Error> {
        let payload = encode_payload(record);
        debug_assert_eq!(payload.len(), PAYLOAD_LEN);
        let checksum = blake3::hash(&payload);
        let mut frame = Vec::with_capacity(FRAME_SIZE);
        frame.extend_from_slice(FRAME_MAGIC);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&payload);
        frame.extend_from_slice(checksum.as_bytes());

        let mut file = OpenOptions::new().append(true).open(&self.path)?;
        #[cfg(test)]
        crate::transaction::faults::check(
            &self.path,
            crate::transaction::faults::Point::JournalWrite,
        )?;
        #[cfg(test)]
        if let Err(error) = crate::transaction::faults::check(
            &self.path,
            crate::transaction::faults::Point::JournalPartialWrite,
        ) {
            file.write_all(&frame[..frame.len() / 2])?;
            return Err(error);
        }
        file.write_all(&frame)?;
        #[cfg(test)]
        crate::transaction::faults::check(
            &self.path,
            crate::transaction::faults::Point::JournalSync,
        )?;
        file.sync_all()?;
        Ok(())
    }

    /// Recovery must not infer durability from a complete readable frame. A
    /// failed sync can leave precisely those bytes in the OS page cache.
    pub(crate) fn sync(&self) -> io::Result<()> {
        let file = OpenOptions::new().write(true).open(&self.path)?;
        #[cfg(test)]
        crate::transaction::faults::check(
            &self.path,
            crate::transaction::faults::Point::JournalSync,
        )?;
        file.sync_all()?;
        sync_parent(&self.path)
    }

    fn truncate_tail(&self, length: u64) -> Result<(), io::Error> {
        let file = OpenOptions::new().write(true).open(&self.path)?;
        file.set_len(length)?;
        file.sync_all()?;
        Ok(())
    }
}

/// The record vector is required by recovery's history validation. Raw byte
/// buffering is constant; a short physical read of a previously complete frame
/// is an error, not permission to truncate a concurrently changed journal.
fn read_records(
    reader: impl Read,
    frozen_len: u64,
) -> io::Result<(Vec<JournalRecord>, Option<u64>)> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    if frozen_len < FILE_MAGIC.len() as u64 {
        return Err(invalid("asset transaction journal has invalid header"));
    }
    let mut reader = io::BufReader::new(reader.take(frozen_len));
    let mut magic = [0; FILE_MAGIC.len()];
    reader.read_exact(&mut magic)?;
    if magic != FILE_MAGIC {
        return Err(invalid("asset transaction journal has invalid header"));
    }
    let mut offset = FILE_MAGIC.len() as u64;
    let mut records = Vec::new();
    while offset < frozen_len {
        let remaining = frozen_len - offset;
        if remaining < FRAME_HEADER_LEN as u64 {
            return Ok((records, Some(offset)));
        }
        let mut header = [0; FRAME_HEADER_LEN];
        reader.read_exact(&mut header)?;
        if &header[..4] != FRAME_MAGIC {
            return Err(invalid("asset transaction journal has an invalid frame"));
        }
        let payload_len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        if payload_len != PAYLOAD_LEN && payload_len != LEGACY_PAYLOAD_LEN {
            return Err(invalid(
                "asset transaction journal has an invalid record length",
            ));
        }
        let frame_len = FRAME_HEADER_LEN + payload_len + CHECKSUM_LEN;
        if remaining < frame_len as u64 {
            return Ok((records, Some(offset)));
        }
        let mut frame = [0; PAYLOAD_LEN + CHECKSUM_LEN];
        reader.read_exact(&mut frame[..payload_len + CHECKSUM_LEN])?;
        let payload = &frame[..payload_len];
        if blake3::hash(payload).as_bytes() != &frame[payload_len..payload_len + CHECKSUM_LEN] {
            return Err(invalid("asset transaction journal checksum mismatch"));
        }
        let record = decode_payload(payload)?;
        records.try_reserve(1).map_err(io::Error::other)?;
        records.push(record);
        offset += frame_len as u64;
    }
    Ok((records, None))
}

fn encode_payload(record: JournalRecord) -> Vec<u8> {
    let (kind, transaction_id, revision, expected_current, manifest_hash, publication_hash) =
        match record {
            JournalRecord::Prepare {
                transaction_id,
                revision,
                expected_current,
                manifest_hash,
                publication_hash,
            } => (
                1u8,
                transaction_id,
                revision,
                expected_current,
                manifest_hash,
                publication_hash,
            ),
            JournalRecord::Commit {
                transaction_id,
                revision,
                manifest_hash,
                publication_hash,
            } => (
                2u8,
                transaction_id,
                revision,
                None,
                manifest_hash,
                publication_hash,
            ),
            JournalRecord::Abort {
                transaction_id,
                revision,
                manifest_hash,
                publication_hash,
            } => (
                3u8,
                transaction_id,
                revision,
                None,
                manifest_hash,
                publication_hash,
            ),
        };
    let mut payload = Vec::with_capacity(PAYLOAD_LEN);
    payload.push(kind);
    payload.extend_from_slice(&transaction_id.0);
    payload.extend_from_slice(&revision.0.to_le_bytes());
    match expected_current {
        Some(current) => {
            payload.push(1);
            payload.extend_from_slice(&current.0.to_le_bytes());
        }
        None => {
            payload.push(0);
            payload.extend_from_slice(&0u64.to_le_bytes());
        }
    }
    payload.extend_from_slice(&manifest_hash.0);
    match publication_hash {
        Some(hash) => {
            payload.push(1);
            payload.extend_from_slice(&hash.0);
        }
        None => {
            payload.push(0);
            payload.extend_from_slice(&[0; 32]);
        }
    }
    payload
}

fn decode_payload(payload: &[u8]) -> Result<JournalRecord, io::Error> {
    if payload.len() == LEGACY_PAYLOAD_LEN {
        return decode_legacy_payload(payload);
    }
    if payload.len() != PAYLOAD_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "asset transaction journal record is truncated",
        ));
    }
    let kind = payload[0];
    let transaction_id = TransactionId(
        payload[1..17]
            .try_into()
            .expect("journal transaction id has sixteen bytes"),
    );
    let revision = BuildRevision(u64::from_le_bytes(
        payload[17..25]
            .try_into()
            .expect("journal revision has eight bytes"),
    ));
    let expected_current = match payload[25] {
        0 => None,
        1 => Some(BuildRevision(u64::from_le_bytes(
            payload[26..34]
                .try_into()
                .expect("journal expected revision has eight bytes"),
        ))),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "asset transaction journal has an invalid optional revision",
            ))
        }
    };
    let manifest_hash = ContentHash(
        payload[34..66]
            .try_into()
            .expect("journal manifest hash has 32 bytes"),
    );
    let publication_hash = match payload[66] {
        0 => None,
        1 => Some(ContentHash(
            payload[67..99]
                .try_into()
                .expect("journal publication hash has 32 bytes"),
        )),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "asset transaction journal has an invalid publication hash marker",
            ))
        }
    };
    match kind {
        1 => Ok(JournalRecord::Prepare {
            transaction_id,
            revision,
            expected_current,
            manifest_hash,
            publication_hash,
        }),
        2 if expected_current.is_none() => Ok(JournalRecord::Commit {
            transaction_id,
            revision,
            manifest_hash,
            publication_hash,
        }),
        3 if expected_current.is_none() => Ok(JournalRecord::Abort {
            transaction_id,
            revision,
            manifest_hash,
            publication_hash,
        }),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "asset transaction journal has an invalid record kind",
        )),
    }
}

fn decode_legacy_payload(payload: &[u8]) -> Result<JournalRecord, io::Error> {
    let kind = payload[0];
    let revision = BuildRevision(u64::from_le_bytes(
        payload[1..9]
            .try_into()
            .expect("legacy journal revision has eight bytes"),
    ));
    let expected_current = match payload[9] {
        0 => None,
        1 => Some(BuildRevision(u64::from_le_bytes(
            payload[10..18]
                .try_into()
                .expect("legacy journal expected revision has eight bytes"),
        ))),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "asset transaction journal has an invalid optional revision",
            ))
        }
    };
    let manifest_hash = ContentHash(
        payload[18..50]
            .try_into()
            .expect("legacy journal manifest hash has 32 bytes"),
    );
    let publication_hash = match payload[50] {
        0 => None,
        1 => Some(ContentHash(
            payload[51..83]
                .try_into()
                .expect("legacy journal publication hash has 32 bytes"),
        )),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "asset transaction journal has an invalid publication hash marker",
            ))
        }
    };
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"PRISM-LEGACY-TXN");
    hasher.update(&[kind]);
    hasher.update(&revision.0.to_le_bytes());
    hasher.update(&manifest_hash.0);
    if let Some(hash) = publication_hash {
        hasher.update(&hash.0);
    }
    let transaction_id = TransactionId(hasher.finalize().as_bytes()[..16].try_into().unwrap());
    match kind {
        1 => Ok(JournalRecord::Prepare {
            transaction_id,
            revision,
            expected_current,
            manifest_hash,
            publication_hash,
        }),
        2 if expected_current.is_none() => Ok(JournalRecord::Commit {
            transaction_id,
            revision,
            manifest_hash,
            publication_hash,
        }),
        3 if expected_current.is_none() => Ok(JournalRecord::Abort {
            transaction_id,
            revision,
            manifest_hash,
            publication_hash,
        }),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "asset transaction journal has an invalid record kind",
        )),
    }
}

fn sync_parent(path: &Path) -> Result<(), io::Error> {
    #[cfg(test)]
    if let Some(parent) = path.parent() {
        crate::transaction::faults::check(
            parent,
            crate::transaction::faults::Point::DirectorySync,
        )?;
    }
    #[cfg(unix)]
    {
        if let Some(parent) = path.parent() {
            File::open(parent)?.sync_all()?;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

#[cfg(test)]
mod streaming_tests {
    use super::*;

    fn record() -> JournalRecord {
        JournalRecord::Prepare {
            transaction_id: TransactionId([7; 16]),
            revision: BuildRevision(1),
            expected_current: Some(BuildRevision(0)),
            manifest_hash: ContentHash([9; 32]),
            publication_hash: None,
        }
    }

    fn frame(record: JournalRecord) -> Vec<u8> {
        let payload = encode_payload(record);
        let mut bytes = Vec::with_capacity(FRAME_SIZE);
        bytes.extend_from_slice(FRAME_MAGIC);
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&payload);
        bytes.extend_from_slice(blake3::hash(&payload).as_bytes());
        bytes
    }

    fn prefix() -> Vec<u8> {
        let mut bytes = FILE_MAGIC.to_vec();
        bytes.extend(frame(record()));
        bytes
    }

    fn committed_prefix() -> Vec<u8> {
        let mut bytes = prefix();
        bytes.extend(frame(JournalRecord::Commit {
            transaction_id: TransactionId([7; 16]),
            revision: BuildRevision(1),
            manifest_hash: ContentHash([9; 32]),
            publication_hash: None,
        }));
        bytes
    }

    fn binding() -> CommittedBinding {
        CommittedBinding {
            id: TransactionId([7; 16]),
            manifest_hash: ContentHash([9; 32]),
            previous_revision: Some(BuildRevision(0)),
            publication_hash: None,
        }
    }

    #[test]
    fn binding_query_physical_short_reads_never_become_absent_or_committed_evidence() {
        let mut later = committed_prefix();
        later.extend(frame(JournalRecord::Prepare {
            transaction_id: TransactionId([8; 16]),
            revision: BuildRevision(2),
            expected_current: Some(BuildRevision(1)),
            manifest_hash: ContentHash([10; 32]),
            publication_hash: None,
        }));
        for (case, bytes) in [
            ("prepare", prefix()),
            ("commit", committed_prefix()),
            ("later revision", later),
        ] {
            for available in 0..bytes.len() {
                // Admission claimed every frame was complete; the reader
                // deterministically loses bytes afterward, including at exact
                // header/frame boundaries and after a valid target Commit.
                for target in [BuildRevision(1), BuildRevision(99)] {
                    let error = read_committed_binding_prefix(
                        io::Cursor::new(&bytes[..available]),
                        bytes.len() as u64,
                        target,
                    )
                    .unwrap_err();
                    assert_eq!(
                        error.kind(),
                        io::ErrorKind::UnexpectedEof,
                        "{case}: available {available}, target {target:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn binding_query_admitted_partial_frame_still_requires_its_complete_header() {
        let complete = committed_prefix();
        let tail = frame(record());
        for admitted_tail in FRAME_HEADER_LEN..FRAME_SIZE {
            for available_header in 0..FRAME_HEADER_LEN {
                let mut bytes = complete.clone();
                bytes.extend_from_slice(&tail[..available_header]);
                assert_eq!(
                    read_committed_binding_prefix(
                        io::Cursor::new(bytes),
                        (complete.len() + admitted_tail) as u64,
                        BuildRevision(1),
                    )
                    .unwrap_err()
                    .kind(),
                    io::ErrorKind::UnexpectedEof,
                    "admitted tail {admitted_tail}, available header {available_header}"
                );
            }
        }
    }

    #[test]
    fn binding_query_ignores_admitted_incomplete_tails_without_repair() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("transactions/journal.bin");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let tail = frame(record());
        for (complete, expected) in [
            (FILE_MAGIC.to_vec(), None),
            (prefix(), None),
            (committed_prefix(), Some(binding())),
        ] {
            for length in 0..FRAME_SIZE {
                let mut bytes = complete.clone();
                bytes.extend_from_slice(&tail[..length]);
                fs::write(&path, &bytes).unwrap();
                assert_eq!(
                    read_committed_binding(directory.path(), BuildRevision(1)).unwrap(),
                    expected,
                    "prefix {}, tail {length}",
                    complete.len()
                );
                assert_eq!(fs::read(&path).unwrap(), bytes);
            }
        }
    }

    #[test]
    fn binding_query_accepts_fragmented_reads_but_never_reads_beyond_admission() {
        struct OneByte<R>(R);
        impl<R: Read> Read for OneByte<R> {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                let length = output.len().min(1);
                self.0.read(&mut output[..length])
            }
        }
        let mut bytes = committed_prefix();
        let admitted = bytes.len() as u64;
        bytes.extend(vec![0xff; FRAME_SIZE]);
        let mut reader = io::Cursor::new(bytes);
        assert_eq!(
            read_committed_binding_prefix(OneByte(&mut reader), admitted, BuildRevision(1))
                .unwrap(),
            Some(binding())
        );
        assert_eq!(reader.position(), admitted);
        let full_len = reader.get_ref().len() as u64;
        reader.set_position(0);
        assert_eq!(
            read_committed_binding_prefix(OneByte(&mut reader), full_len, BuildRevision(1))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn binding_query_rejects_corrupt_complete_tail_even_after_target_commit() {
        for position in [0, 4, FRAME_HEADER_LEN, FRAME_SIZE - 1] {
            let mut bytes = committed_prefix();
            let mut corrupt = frame(record());
            corrupt[position] ^= 0xff;
            bytes.extend(corrupt);
            assert_eq!(
                read_committed_binding_prefix(
                    io::Cursor::new(&bytes),
                    bytes.len() as u64,
                    BuildRevision(1),
                )
                .unwrap_err()
                .kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn admitted_prefix_is_frozen_even_when_the_reader_appends() {
        struct AppendingReader {
            file: File,
            path: PathBuf,
            append: Option<Vec<u8>>,
            consumed: u64,
        }
        impl Read for AppendingReader {
            fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
                if let Some(bytes) = self.append.take() {
                    OpenOptions::new()
                        .append(true)
                        .open(&self.path)?
                        .write_all(&bytes)?;
                }
                let count = self.file.read(output)?;
                self.consumed += count as u64;
                Ok(count)
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("journal.bin");
        let bytes = prefix();
        fs::write(&path, &bytes).unwrap();
        let mut reader = AppendingReader {
            file: File::open(&path).unwrap(),
            path: path.clone(),
            append: Some(frame(record())),
            consumed: 0,
        };
        let (records, incomplete) = read_records(&mut reader, bytes.len() as u64).unwrap();
        assert_eq!(records, [record()]);
        assert_eq!(incomplete, None);
        assert_eq!(reader.consumed, bytes.len() as u64);
        let journal = TransactionJournal { path };
        assert_eq!(journal.scan().unwrap(), [record(), record()]);
    }

    #[test]
    fn every_incomplete_tail_is_read_only_until_explicit_recovery() {
        let directory = tempfile::tempdir().unwrap();
        let journal = TransactionJournal::open(directory.path().join("journal.bin")).unwrap();
        let complete = prefix();
        let tail = frame(record());
        for length in 1..tail.len() {
            let mut bytes = complete.clone();
            bytes.extend_from_slice(&tail[..length]);
            fs::write(&journal.path, &bytes).unwrap();
            assert_eq!(journal.scan().unwrap(), [record()], "tail length {length}");
            assert_eq!(fs::read(&journal.path).unwrap(), bytes);
            assert_eq!(journal.scan_recover().unwrap(), [record()]);
            assert_eq!(fs::read(&journal.path).unwrap(), complete);
        }
    }

    #[test]
    fn complete_corruption_never_authorizes_tail_truncation() {
        let directory = tempfile::tempdir().unwrap();
        let journal = TransactionJournal::open(directory.path().join("journal.bin")).unwrap();
        for position in [0, 4, FRAME_HEADER_LEN, FRAME_SIZE - 1] {
            let mut corrupt = frame(record());
            corrupt[position] ^= 0xff;
            let mut bytes = prefix();
            bytes.extend(corrupt);
            fs::write(&journal.path, &bytes).unwrap();
            assert_eq!(
                journal.scan().unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(
                journal.scan_recover().unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(fs::read(&journal.path).unwrap(), bytes);
        }
    }

    #[test]
    fn physical_short_read_of_admitted_complete_frame_is_an_error() {
        let complete = prefix();
        for missing in [1, CHECKSUM_LEN, FRAME_SIZE] {
            let reader = io::Cursor::new(&complete[..complete.len() - missing]);
            assert_eq!(
                read_records(reader, complete.len() as u64)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn invalid_declared_lengths_fail_before_reading_payload() {
        for length in [0, 1, PAYLOAD_LEN as u32 + 1, u32::MAX] {
            let mut bytes = FILE_MAGIC.to_vec();
            bytes.extend_from_slice(FRAME_MAGIC);
            bytes.extend_from_slice(&length.to_le_bytes());
            let admitted = bytes.len() as u64;
            assert_eq!(
                read_records(io::Cursor::new(bytes), admitted)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn empty_history_and_invalid_file_headers_are_distinct() {
        assert_eq!(
            read_records(io::Cursor::new(FILE_MAGIC), FILE_MAGIC.len() as u64).unwrap(),
            (Vec::new(), None)
        );
        for length in 0..FILE_MAGIC.len() {
            assert_eq!(
                read_records(io::Cursor::new(FILE_MAGIC), length as u64)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidData
            );
        }
        assert_eq!(
            read_records(
                io::Cursor::new(vec![0; FILE_MAGIC.len()]),
                FILE_MAGIC.len() as u64
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
    }
}
