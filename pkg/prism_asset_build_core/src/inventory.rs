//! Deterministic byte inventory of one local build-output directory.
//!
//! A build output directory is the on-disk layout owned by [`RevisionStore`]:
//!
//! * `cas/<2 hex>/<62 hex>` — immutable content-addressed blobs,
//! * `revisions/<revision>.manifest` and `revisions/<revision>.publication` —
//!   per-revision metadata,
//! * `runtime/<revision>/**` — packaged runtime containers of one revision,
//! * `CURRENT` — the visible revision pointer,
//! * `transactions/journal.bin` — the publication journal,
//! * `gc/quarantine/**`, `gc/markers/**`, `gc/access.log` — cache-maintenance
//!   state owned by [`crate::gc`].
//!
//! [`AssetInventory::scan`] is a pure read: it creates no directory, repairs
//! nothing, recovers nothing and deletes nothing. Every collection is sorted by
//! content identity (BLAKE3 digest, revision number) rather than by directory
//! iteration order, and no absolute path enters the report, so two scans of the
//! same state produce the same report and the same fingerprint even when the
//! tree is mounted somewhere else.
//!
//! Reachability is derived from committed revision metadata only. A manifest
//! file that the journal does not bind to a committed transaction is reported
//! as a pending publication; [`crate::gc`] refuses to collect such a directory
//! rather than guessing which unreferenced blobs that publication still needs.
//!
//! # Last access
//!
//! Local file systems do not reliably maintain access times (macOS and Linux
//! commonly mount with `noatime` or `relatime`), so the inventory records the
//! modification time *and* an explicit access log written by
//! [`record_access`]. The later of the two wins and [`BlobRecord`] reports
//! which source supplied it, so a collection decision is always explainable.

use crate::transaction::RevisionStore;
use crate::types::{BuildRevision, ContentHash};
use alloc::collections::{BTreeMap, BTreeSet};
use fs4::fs_std::FileExt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Length of one CAS shard directory name in hexadecimal digits.
const SHARD_NAME_LEN: usize = 2;
/// Length of one CAS blob file name below its shard.
const BLOB_NAME_LEN: usize = 62;
/// Length of one hexadecimal BLAKE3-256 digest.
const HASH_NAME_LEN: usize = SHARD_NAME_LEN + BLOB_NAME_LEN;
/// Directory, below the cache root, holding cache-maintenance state.
const GC_DIRECTORY: &str = "gc";
/// Directory, below [`GC_DIRECTORY`], holding quarantined deletions.
const QUARANTINE_DIRECTORY: &str = "quarantine";
/// Directory, below [`GC_DIRECTORY`], holding in-progress build markers.
const MARKER_DIRECTORY: &str = "markers";
/// File, below [`GC_DIRECTORY`], recording explicit blob access.
const ACCESS_LOG: &str = "access.log";
/// Suffix of an in-progress build marker file.
const MARKER_SUFFIX: &str = ".in-progress";
/// Magic prefix of the canonical inventory encoding.
const INVENTORY_MAGIC: &[u8] = b"PRISM-CACHE-INVENTORY\0\x01";
/// Directories directly below the cache root that the inventory understands.
const KNOWN_ROOT_ENTRIES: [&str; 8] = [
    "CURRENT",
    "cas",
    "ddc",
    "gc",
    "revisions",
    "runtime",
    "transactions",
    ".publish.lock",
];

/// Bounds applied to one inventory scan.
///
/// The scan is fail-closed: a directory with more entries than the bound is
/// reported as an error instead of being truncated, so a report never claims to
/// describe a tree it only partially read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InventoryPolicy {
    /// Maximum entries read from any single directory.
    pub max_entries_per_directory: u64,
    /// Maximum directory depth walked below `runtime/<revision>` and
    /// `gc/quarantine`.
    pub max_depth: u32,
}

impl Default for InventoryPolicy {
    fn default() -> Self {
        Self {
            max_entries_per_directory: 1_000_000,
            max_depth: 8,
        }
    }
}

/// A rejection or I/O failure raised while reading a cache directory.
#[derive(Debug)]
pub enum InventoryError {
    /// The directory could not be read.
    ///
    /// Paths are deliberately absent from the report; they are still available
    /// from the operating-system error for diagnostics.
    Io(io::Error),
    /// The directory does not satisfy the layout the inventory describes.
    Invalid(&'static str),
    /// One directory holds more entries than [`InventoryPolicy`] admits.
    ExceededDirectoryEntries {
        /// Configured bound.
        limit: u64,
        /// Entries observed before the scan stopped counting.
        observed: u64,
    },
}

impl std::fmt::Display for InventoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "cache inventory I/O error: {error}"),
            Self::Invalid(message) => write!(f, "cache inventory rejected the directory: {message}"),
            Self::ExceededDirectoryEntries { limit, observed } => write!(
                f,
                "cache inventory found {observed} entries in one directory, exceeding the bound {limit}"
            ),
        }
    }
}

impl std::error::Error for InventoryError {}

impl From<io::Error> for InventoryError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Which source supplied a blob's last-access stamp.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum AccessSource {
    /// The explicit access log written by [`record_access`].
    Recorded,
    /// The file system modification time, used because no newer access record
    /// exists.
    Modified,
}

/// One immutable CAS blob observed in the shard layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlobRecord {
    /// Content digest naming the blob.
    pub hash: ContentHash,
    /// Exact stored byte length.
    pub byte_len: u64,
    /// Last access, as a duration since the Unix epoch.
    pub last_access: Duration,
    /// Which source supplied [`Self::last_access`].
    pub access_source: AccessSource,
    /// Committed revisions whose manifest references this blob, ascending.
    pub referenced_by: Vec<BuildRevision>,
}

impl BlobRecord {
    /// True when no committed revision references this blob.
    #[must_use]
    pub fn is_orphan(&self) -> bool {
        self.referenced_by.is_empty()
    }
}

/// One committed revision and the metadata it owns on disk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RevisionRecord {
    /// Revision number.
    pub revision: BuildRevision,
    /// Exact byte length of `<revision>.manifest`.
    pub manifest_bytes: u64,
    /// Exact byte length of `<revision>.publication`, when the revision was
    /// published as a runtime package.
    pub publication_bytes: Option<u64>,
    /// Files below `runtime/<revision>/`.
    pub runtime_files: u64,
    /// Bytes below `runtime/<revision>/`.
    pub runtime_bytes: u64,
    /// Distinct CAS digests the manifest references, ascending.
    pub referenced: Vec<ContentHash>,
}

impl RevisionRecord {
    /// Metadata bytes owned by this revision, excluding the blobs it shares.
    #[must_use]
    pub fn metadata_bytes(&self) -> u64 {
        self.manifest_bytes
            .saturating_add(self.publication_bytes.unwrap_or(0))
            .saturating_add(self.runtime_bytes)
    }

    /// Files owned by this revision's metadata.
    #[must_use]
    pub fn metadata_files(&self) -> u64 {
        let publication = u64::from(self.publication_bytes.is_some());
        1_u64
            .saturating_add(publication)
            .saturating_add(self.runtime_files)
    }
}

/// One in-progress build marker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MarkerRecord {
    /// Revision the marker protects.
    pub revision: BuildRevision,
    /// True when a live process still holds the marker's advisory lock.
    pub live: bool,
}

impl MarkerRecord {
    /// True when the marker outlived the process that created it.
    #[must_use]
    pub fn is_stale(&self) -> bool {
        !self.live
    }
}

/// Aggregate counters describing one scanned directory.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InventoryTotals {
    /// Directory entries the scan visited.
    pub scanned_entries: u64,
    /// CAS blob files.
    pub blob_files: u64,
    /// Total CAS blob bytes.
    pub blob_bytes: u64,
    /// Blobs referenced by at least one committed revision.
    pub referenced_blobs: u64,
    /// Bytes of referenced blobs.
    pub referenced_blob_bytes: u64,
    /// Blobs referenced by no committed revision.
    pub orphan_blobs: u64,
    /// Bytes of orphan blobs.
    pub orphan_blob_bytes: u64,
    /// Revision metadata files (`manifest` plus `publication`).
    pub revision_files: u64,
    /// Revision metadata bytes.
    pub revision_bytes: u64,
    /// Files below `runtime/`.
    pub runtime_files: u64,
    /// Bytes below `runtime/`.
    pub runtime_bytes: u64,
    /// Files quarantined by an interrupted collection.
    pub quarantined_files: u64,
    /// Bytes quarantined by an interrupted collection.
    pub quarantined_bytes: u64,
    /// Live or stale in-progress markers.
    pub markers: u64,
    /// Manifest files the journal does not bind to a committed transaction.
    pub pending_publications: u64,
    /// Manifest references with no backing blob file.
    pub missing_references: u64,
    /// Entries the inventory does not manage (and never deletes).
    pub unrecognized_entries: u64,
    /// Access-log lines that could not be decoded.
    pub malformed_access_records: u64,
}

impl InventoryTotals {
    /// Files this inventory is allowed to propose for deletion.
    #[must_use]
    pub fn managed_files(&self) -> u64 {
        self.blob_files
            .saturating_add(self.revision_files)
            .saturating_add(self.runtime_files)
    }

    /// Bytes of the files this inventory is allowed to propose for deletion.
    #[must_use]
    pub fn managed_bytes(&self) -> u64 {
        self.blob_bytes
            .saturating_add(self.revision_bytes)
            .saturating_add(self.runtime_bytes)
    }
}

/// A deterministic snapshot of one build-output directory.
///
/// A snapshot is not a lock: another process may publish while it is being
/// read. [`crate::gc`] therefore re-reads and compares fingerprints before it
/// deletes anything.
#[derive(Clone, Debug)]
pub struct AssetInventory {
    current: Option<BuildRevision>,
    revisions: Vec<RevisionRecord>,
    blobs: Vec<BlobRecord>,
    markers: Vec<MarkerRecord>,
    pending: Vec<BuildRevision>,
    orphan_runtime: Vec<BuildRevision>,
    quarantined_files: u64,
    quarantined_bytes: u64,
    totals: InventoryTotals,
}

impl AssetInventory {
    /// Reads one cache directory without modifying it.
    ///
    /// # Errors
    ///
    /// Returns [`InventoryError::Io`] when the tree cannot be read,
    /// [`InventoryError::Invalid`] when it is not a cache directory, and
    /// [`InventoryError::ExceededDirectoryEntries`] when a bound would have to
    /// be exceeded to produce a complete answer.
    pub fn scan(root: impl AsRef<Path>, policy: &InventoryPolicy) -> Result<Self, InventoryError> {
        let root = root.as_ref();
        let metadata = fs::symlink_metadata(root)?;
        if !metadata.is_dir() {
            return Err(InventoryError::Invalid(
                "cache root is not a regular directory",
            ));
        }
        let mut totals = InventoryTotals::default();
        let current = read_current_pointer(root)?;
        let access = AccessLog::read(&root.join(GC_DIRECTORY).join(ACCESS_LOG))?;
        totals.malformed_access_records = access.malformed;
        let markers = read_markers(root, policy, &mut totals)?;
        let (quarantined_files, quarantined_bytes) = read_quarantine(root, policy, &mut totals)?;
        let (revisions, pending, orphan_runtime) = read_revisions(root, policy, &mut totals)?;
        let blobs = read_blobs(root, policy, &access, &revisions, &mut totals)?;
        totals.unrecognized_entries = count_unrecognized(root, policy)?;
        Ok(Self {
            current,
            revisions,
            blobs,
            markers,
            pending,
            orphan_runtime,
            quarantined_files,
            quarantined_bytes,
            totals,
        })
    }

    /// The revision named by `CURRENT`, if the pointer is readable.
    #[must_use]
    pub fn current(&self) -> Option<BuildRevision> {
        self.current
    }

    /// Committed revisions with readable, journal-bound metadata, ascending.
    #[must_use]
    pub fn revisions(&self) -> &[RevisionRecord] {
        &self.revisions
    }

    /// CAS blobs sorted by digest.
    #[must_use]
    pub fn blobs(&self) -> &[BlobRecord] {
        &self.blobs
    }

    /// In-progress build markers sorted by revision.
    #[must_use]
    pub fn markers(&self) -> &[MarkerRecord] {
        &self.markers
    }

    /// Manifest files that exist without a committed journal binding.
    #[must_use]
    pub fn pending_publications(&self) -> &[BuildRevision] {
        &self.pending
    }

    /// `runtime/<revision>` directories whose revision metadata is absent.
    #[must_use]
    pub fn orphan_runtime(&self) -> &[BuildRevision] {
        &self.orphan_runtime
    }

    /// Files left in the quarantine directory by an interrupted collection.
    #[must_use]
    pub fn quarantined(&self) -> (u64, u64) {
        (self.quarantined_files, self.quarantined_bytes)
    }

    /// Aggregate counters for this snapshot.
    #[must_use]
    pub fn totals(&self) -> InventoryTotals {
        self.totals
    }

    /// Finds one blob by digest.
    #[must_use]
    pub fn blob(&self, hash: ContentHash) -> Option<&BlobRecord> {
        self.blobs
            .binary_search_by(|candidate| candidate.hash.cmp(&hash))
            .ok()
            .and_then(|index| self.blobs.get(index))
    }

    /// Finds one committed revision by number.
    #[must_use]
    pub fn revision(&self, revision: BuildRevision) -> Option<&RevisionRecord> {
        self.revisions
            .binary_search_by(|candidate| candidate.revision.cmp(&revision))
            .ok()
            .and_then(|index| self.revisions.get(index))
    }

    /// Bytes owned by one revision and the blobs only it references.
    ///
    /// Blobs shared with another retained revision are not counted, so a set of
    /// revisions accumulates bytes without double counting.
    #[must_use]
    pub fn exclusive_bytes(&self, revision: BuildRevision) -> u64 {
        let Some(record) = self.revision(revision) else {
            return 0;
        };
        let mut bytes = record.metadata_bytes();
        for hash in &record.referenced {
            let shared = self
                .blob(*hash)
                .is_some_and(|blob| blob.referenced_by.iter().any(|owner| *owner != revision));
            if !shared {
                bytes = bytes.saturating_add(self.blob(*hash).map_or(0, |blob| blob.byte_len));
            }
        }
        bytes
    }

    /// Bytes owned by a retained revision set, counting shared blobs once.
    #[must_use]
    pub fn retained_bytes(&self, retained: &BTreeSet<BuildRevision>) -> u64 {
        let mut seen = BTreeSet::new();
        let mut bytes = 0_u64;
        for revision in retained {
            let Some(record) = self.revision(*revision) else {
                continue;
            };
            bytes = bytes.saturating_add(record.metadata_bytes());
            for hash in &record.referenced {
                if seen.insert(*hash)
                    && let Some(blob) = self.blob(*hash)
                {
                    bytes = bytes.saturating_add(blob.byte_len);
                }
            }
        }
        bytes
    }

    /// Canonical report bytes, including access stamps and scan counters.
    ///
    /// No absolute path is encoded, so a report is independent of where the
    /// tree is mounted.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        self.encode(true)
    }

    /// Canonical content-identity bytes: identical for two trees that hold the
    /// same blobs, revisions and markers regardless of access times.
    #[must_use]
    pub fn identity_bytes(&self) -> Vec<u8> {
        self.encode(false)
    }

    /// BLAKE3 digest of [`Self::canonical_bytes`].
    #[must_use]
    pub fn fingerprint(&self) -> ContentHash {
        ContentHash::digest(&self.canonical_bytes())
    }

    /// BLAKE3 digest of [`Self::identity_bytes`].
    #[must_use]
    pub fn identity_fingerprint(&self) -> ContentHash {
        ContentHash::digest(&self.identity_bytes())
    }

    /// Manifest references with no backing blob, ascending.
    ///
    /// A consistent directory reports an empty set. A collection that
    /// interrupted itself must never produce a non-empty set for a retained
    /// revision, which is what makes this the post-collection invariant.
    #[must_use]
    pub fn missing_references(&self) -> Vec<ContentHash> {
        let mut missing = BTreeSet::new();
        for record in &self.revisions {
            for hash in &record.referenced {
                if self.blob(*hash).is_none() {
                    missing.insert(*hash);
                }
            }
        }
        missing.into_iter().collect()
    }

    fn encode(&self, access: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(INVENTORY_MAGIC);
        out.push(u8::from(access));
        match self.current {
            Some(revision) => {
                out.push(1);
                out.extend_from_slice(&revision.0.to_le_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&count(self.revisions.len()).to_le_bytes());
        for record in &self.revisions {
            out.extend_from_slice(&record.revision.0.to_le_bytes());
            out.extend_from_slice(&record.manifest_bytes.to_le_bytes());
            match record.publication_bytes {
                Some(bytes) => {
                    out.push(1);
                    out.extend_from_slice(&bytes.to_le_bytes());
                }
                None => out.push(0),
            }
            out.extend_from_slice(&record.runtime_files.to_le_bytes());
            out.extend_from_slice(&record.runtime_bytes.to_le_bytes());
            out.extend_from_slice(&count(record.referenced.len()).to_le_bytes());
            for hash in &record.referenced {
                out.extend_from_slice(&hash.0);
            }
        }
        out.extend_from_slice(&count(self.blobs.len()).to_le_bytes());
        for blob in &self.blobs {
            out.extend_from_slice(&blob.hash.0);
            out.extend_from_slice(&blob.byte_len.to_le_bytes());
            if access {
                out.extend_from_slice(&blob.last_access.as_nanos().to_le_bytes());
                out.push(match blob.access_source {
                    AccessSource::Recorded => 1,
                    AccessSource::Modified => 2,
                });
            }
            out.extend_from_slice(&count(blob.referenced_by.len()).to_le_bytes());
            for revision in &blob.referenced_by {
                out.extend_from_slice(&revision.0.to_le_bytes());
            }
        }
        out.extend_from_slice(&count(self.markers.len()).to_le_bytes());
        for marker in &self.markers {
            out.extend_from_slice(&marker.revision.0.to_le_bytes());
            out.push(u8::from(marker.live));
        }
        out.extend_from_slice(&count(self.pending.len()).to_le_bytes());
        for revision in &self.pending {
            out.extend_from_slice(&revision.0.to_le_bytes());
        }
        out.extend_from_slice(&count(self.orphan_runtime.len()).to_le_bytes());
        for revision in &self.orphan_runtime {
            out.extend_from_slice(&revision.0.to_le_bytes());
        }
        out.extend_from_slice(&self.quarantined_files.to_le_bytes());
        out.extend_from_slice(&self.quarantined_bytes.to_le_bytes());
        out.extend_from_slice(&self.totals.unrecognized_entries.to_le_bytes());
        out.extend_from_slice(&self.totals.missing_references.to_le_bytes());
        if access {
            out.extend_from_slice(&self.totals.scanned_entries.to_le_bytes());
        }
        out
    }
}

/// Appends explicit access records for `hashes`.
///
/// The file system does not reliably report access times, so a caller that
/// reads a blob through the cache records the access here. Records are
/// append-only and never rewritten; a torn trailing line is ignored by
/// [`AssetInventory::scan`] and counted as malformed.
///
/// # Errors
///
/// Returns [`InventoryError::Io`] when the log cannot be created or written.
pub fn record_access(
    root: impl AsRef<Path>,
    hashes: impl IntoIterator<Item = ContentHash>,
) -> Result<(), InventoryError> {
    let directory = root.as_ref().join(GC_DIRECTORY);
    fs::create_dir_all(&directory)?;
    let mut buffer = Vec::new();
    for hash in hashes {
        let nanos = now_nanos();
        buffer.extend_from_slice(hash.to_hex().as_bytes());
        buffer.push(b' ');
        buffer.extend_from_slice(nanos.to_string().as_bytes());
        buffer.push(b'\n');
    }
    if buffer.is_empty() {
        return Ok(());
    }
    use std::io::Write as _;
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(directory.join(ACCESS_LOG))?;
    file.write_all(&buffer)?;
    file.sync_all()?;
    Ok(())
}

/// Explicitly recorded access times, decoded from the append log.
struct AccessLog {
    entries: BTreeMap<ContentHash, Duration>,
    malformed: u64,
}

impl AccessLog {
    fn read(path: &Path) -> Result<Self, InventoryError> {
        let mut entries = BTreeMap::new();
        let mut malformed = 0_u64;
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Self { entries, malformed });
            }
            Err(error) => return Err(InventoryError::Io(error)),
        };
        for line in bytes.split(|byte| *byte == b'\n') {
            if line.is_empty() {
                continue;
            }
            let Some(decoded) = decode_access_line(line) else {
                malformed += 1;
                continue;
            };
            entries
                .entry(decoded.0)
                .and_modify(|current| {
                    if decoded.1 > *current {
                        *current = decoded.1;
                    }
                })
                .or_insert(decoded.1);
        }
        Ok(Self { entries, malformed })
    }

    fn latest(&self, hash: ContentHash) -> Option<Duration> {
        self.entries.get(&hash).copied()
    }
}

fn decode_access_line(line: &[u8]) -> Option<(ContentHash, Duration)> {
    let separator = line.iter().position(|byte| *byte == b' ')?;
    let (hex, rest) = line.split_at(separator);
    if hex.len() != HASH_NAME_LEN {
        return None;
    }
    let hash = decode_hex_hash(hex)?;
    let nanos = std::str::from_utf8(rest.get(1..)?)
        .ok()?
        .parse::<u64>()
        .ok()?;
    Some((hash, Duration::from_nanos(nanos)))
}

fn now_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
        })
}

fn count(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn read_current_pointer(root: &Path) -> Result<Option<BuildRevision>, InventoryError> {
    match fs::read(root.join("CURRENT")) {
        Ok(bytes) if bytes.len() == 8 => {
            let mut raw = [0_u8; 8];
            raw.copy_from_slice(&bytes);
            Ok(Some(BuildRevision(u64::from_le_bytes(raw))))
        }
        Ok(_) => Err(InventoryError::Invalid(
            "CURRENT pointer has invalid length",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(InventoryError::Io(error)),
    }
}

/// Reads one directory, fail-closed on the entry bound, without following
/// symbolic links.
fn read_directory(
    path: &Path,
    policy: &InventoryPolicy,
) -> Result<Vec<fs::DirEntry>, InventoryError> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(InventoryError::Io(error)),
    };
    let mut collected = Vec::new();
    let mut observed = 0_u64;
    for entry in entries {
        observed = observed.saturating_add(1);
        if observed > policy.max_entries_per_directory {
            return Err(InventoryError::ExceededDirectoryEntries {
                limit: policy.max_entries_per_directory,
                observed,
            });
        }
        collected.push(entry?);
    }
    collected.sort_by_key(fs::DirEntry::file_name);
    Ok(collected)
}

fn read_markers(
    root: &Path,
    policy: &InventoryPolicy,
    totals: &mut InventoryTotals,
) -> Result<Vec<MarkerRecord>, InventoryError> {
    let directory = root.join(GC_DIRECTORY).join(MARKER_DIRECTORY);
    let mut markers = Vec::new();
    for entry in read_directory(&directory, policy)? {
        totals.scanned_entries = totals.scanned_entries.saturating_add(1);
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        };
        let Some(revision) = parse_marker_name(name) else {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        };
        if !entry.file_type()?.is_file() {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        }
        // Opening without creation keeps a scan free of side effects. A marker
        // whose advisory lock can be taken exclusively has no live holder.
        let live = match fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(entry.path())
        {
            Ok(file) => match FileExt::try_lock_exclusive(&file) {
                Ok(acquired) => {
                    if acquired {
                        let _ = FileExt::unlock(&file);
                    }
                    !acquired
                }
                // A platform that cannot answer is treated as a live holder:
                // refusing to collect is the safe direction.
                Err(_) => true,
            },
            Err(_) => true,
        };
        markers.push(MarkerRecord { revision, live });
        totals.markers = totals.markers.saturating_add(1);
    }
    markers.sort_by_key(|marker| marker.revision);
    Ok(markers)
}

fn parse_marker_name(name: &str) -> Option<BuildRevision> {
    let digits = name.strip_suffix(MARKER_SUFFIX)?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok().map(BuildRevision)
}

fn read_quarantine(
    root: &Path,
    policy: &InventoryPolicy,
    totals: &mut InventoryTotals,
) -> Result<(u64, u64), InventoryError> {
    let directory = root.join(GC_DIRECTORY).join(QUARANTINE_DIRECTORY);
    let mut files = 0_u64;
    let mut bytes = 0_u64;
    walk_files(&directory, policy, 0, totals, &mut |metadata| {
        files = files.saturating_add(1);
        bytes = bytes.saturating_add(metadata.len());
    })?;
    totals.quarantined_files = files;
    totals.quarantined_bytes = bytes;
    Ok((files, bytes))
}

/// Visits every regular file below `path`, never following symbolic links.
fn walk_files(
    path: &Path,
    policy: &InventoryPolicy,
    depth: u32,
    totals: &mut InventoryTotals,
    visit: &mut impl FnMut(&fs::Metadata),
) -> Result<(), InventoryError> {
    if depth > policy.max_depth {
        return Err(InventoryError::Invalid(
            "cache directory nesting exceeds the configured depth bound",
        ));
    }
    for entry in read_directory(path, policy)? {
        totals.scanned_entries = totals.scanned_entries.saturating_add(1);
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            walk_files(
                &entry.path(),
                policy,
                depth.saturating_add(1),
                totals,
                visit,
            )?;
        } else if file_type.is_file() {
            visit(&entry.metadata()?);
        }
    }
    Ok(())
}

fn read_revisions(
    root: &Path,
    policy: &InventoryPolicy,
    totals: &mut InventoryTotals,
) -> Result<(Vec<RevisionRecord>, Vec<BuildRevision>, Vec<BuildRevision>), InventoryError> {
    let directory = root.join("revisions");
    let mut manifests = BTreeMap::new();
    let mut publications = BTreeMap::new();
    for entry in read_directory(&directory, policy)? {
        totals.scanned_entries = totals.scanned_entries.saturating_add(1);
        let file_type = entry.file_type()?;
        if !file_type.is_file() {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        };
        let length = entry.metadata()?.len();
        match split_revision_name(name) {
            Some((revision, RevisionFile::Manifest)) => {
                manifests.insert(BuildRevision(revision), length);
            }
            Some((revision, RevisionFile::Publication)) => {
                publications.insert(BuildRevision(revision), length);
            }
            None => {
                totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            }
        }
    }

    let (runtime, orphan_runtime) = read_runtime(root, policy, &manifests, totals)?;
    let mut revisions = Vec::with_capacity(manifests.len());
    let mut pending = Vec::new();
    for (revision, manifest_bytes) in manifests {
        // Only a journal-bound, digest-matching manifest establishes
        // reachability. Anything else is an in-flight or corrupt publication,
        // and guessing its references could delete a blob it still needs.
        let referenced = match RevisionStore::read_committed_manifest(root, revision) {
            Ok((manifest, _hash)) => {
                let mut hashes = BTreeSet::new();
                for descriptor in manifest.entries.values() {
                    hashes.insert(descriptor.content_hash);
                }
                hashes.into_iter().collect::<Vec<_>>()
            }
            Err(_) => {
                pending.push(revision);
                Vec::new()
            }
        };
        let (runtime_files, runtime_bytes) = runtime.get(&revision).copied().unwrap_or((0, 0));
        revisions.push(RevisionRecord {
            revision,
            manifest_bytes,
            publication_bytes: publications.get(&revision).copied(),
            runtime_files,
            runtime_bytes,
            referenced,
        });
    }
    revisions.sort_by_key(|record| record.revision);
    totals.revision_files = revisions
        .iter()
        .map(|record| u64::from(record.publication_bytes.is_some()).saturating_add(1))
        .fold(0_u64, u64::saturating_add);
    totals.revision_bytes = revisions
        .iter()
        .map(|record| {
            record
                .manifest_bytes
                .saturating_add(record.publication_bytes.unwrap_or(0))
        })
        .fold(0_u64, u64::saturating_add);
    totals.runtime_files = revisions
        .iter()
        .map(|record| record.runtime_files)
        .fold(0_u64, u64::saturating_add)
        .saturating_add(
            orphan_runtime
                .iter()
                .map(|(_, (files, _))| *files)
                .fold(0_u64, u64::saturating_add),
        );
    totals.runtime_bytes = revisions
        .iter()
        .map(|record| record.runtime_bytes)
        .fold(0_u64, u64::saturating_add)
        .saturating_add(
            orphan_runtime
                .iter()
                .map(|(_, (_, bytes))| *bytes)
                .fold(0_u64, u64::saturating_add),
        );
    totals.pending_publications = count(pending.len());
    pending.sort_by_key(|revision| revision.0);
    let mut orphan_revisions = orphan_runtime
        .keys()
        .copied()
        .collect::<BTreeSet<BuildRevision>>()
        .into_iter()
        .collect::<Vec<_>>();
    orphan_revisions.sort_by_key(|revision| revision.0);
    Ok((revisions, pending, orphan_revisions))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RevisionFile {
    Manifest,
    Publication,
}

fn split_revision_name(name: &str) -> Option<(u64, RevisionFile)> {
    if let Some(digits) = name.strip_suffix(".manifest") {
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        return digits
            .parse::<u64>()
            .ok()
            .map(|value| (value, RevisionFile::Manifest));
    }
    let digits = name.strip_suffix(".publication")?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits
        .parse::<u64>()
        .ok()
        .map(|value| (value, RevisionFile::Publication))
}

type RuntimeUsage = BTreeMap<BuildRevision, (u64, u64)>;

fn read_runtime(
    root: &Path,
    policy: &InventoryPolicy,
    manifests: &BTreeMap<BuildRevision, u64>,
    totals: &mut InventoryTotals,
) -> Result<(RuntimeUsage, RuntimeUsage), InventoryError> {
    let directory = root.join("runtime");
    let mut usage = RuntimeUsage::new();
    let mut orphans = RuntimeUsage::new();
    for entry in read_directory(&directory, policy)? {
        totals.scanned_entries = totals.scanned_entries.saturating_add(1);
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        };
        let Some(revision) = name.parse::<u64>().ok().map(BuildRevision) else {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        };
        if !entry.file_type()?.is_dir() {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        }
        let mut files = 0_u64;
        let mut bytes = 0_u64;
        walk_files(&entry.path(), policy, 0, totals, &mut |metadata| {
            files = files.saturating_add(1);
            bytes = bytes.saturating_add(metadata.len());
        })?;
        if manifests.contains_key(&revision) {
            usage.insert(revision, (files, bytes));
        } else {
            orphans.insert(revision, (files, bytes));
        }
    }
    Ok((usage, orphans))
}

fn read_blobs(
    root: &Path,
    policy: &InventoryPolicy,
    access: &AccessLog,
    revisions: &[RevisionRecord],
    totals: &mut InventoryTotals,
) -> Result<Vec<BlobRecord>, InventoryError> {
    let mut owners: BTreeMap<ContentHash, BTreeSet<BuildRevision>> = BTreeMap::new();
    for record in revisions {
        for hash in &record.referenced {
            owners.entry(*hash).or_default().insert(record.revision);
        }
    }
    let directory = root.join("cas");
    let mut blobs = Vec::new();
    for shard in read_directory(&directory, policy)? {
        totals.scanned_entries = totals.scanned_entries.saturating_add(1);
        if !shard.file_type()?.is_dir() {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        }
        let shard_name = shard.file_name();
        let Some(shard_name) = shard_name.to_str() else {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        };
        if shard_name.len() != SHARD_NAME_LEN
            || !shard_name.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
            continue;
        }
        for entry in read_directory(&shard.path(), policy)? {
            totals.scanned_entries = totals.scanned_entries.saturating_add(1);
            if !entry.file_type()?.is_file() {
                totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
                continue;
            };
            if name.len() != BLOB_NAME_LEN {
                // Staged writes (`.cas-write-*`, `.tmp-*`) are intentionally
                // not blobs and are never collected by this inventory.
                totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
                continue;
            }
            let mut hex = String::with_capacity(HASH_NAME_LEN);
            hex.push_str(shard_name);
            hex.push_str(name);
            let Some(hash) = decode_hex_hash(hex.as_bytes()) else {
                totals.unrecognized_entries = totals.unrecognized_entries.saturating_add(1);
                continue;
            };
            let metadata = entry.metadata()?;
            let modified = metadata.modified().ok().map_or(Duration::ZERO, |time| {
                time.duration_since(UNIX_EPOCH)
                    .map_or(Duration::ZERO, |age| age)
            });
            let (last_access, access_source) = match access.latest(hash) {
                Some(recorded) if recorded >= modified => (recorded, AccessSource::Recorded),
                _ => (modified, AccessSource::Modified),
            };
            let referenced_by = owners
                .get(&hash)
                .map_or_else(Vec::new, |set| set.iter().copied().collect());
            totals.blob_files = totals.blob_files.saturating_add(1);
            totals.blob_bytes = totals.blob_bytes.saturating_add(metadata.len());
            if referenced_by.is_empty() {
                totals.orphan_blobs = totals.orphan_blobs.saturating_add(1);
                totals.orphan_blob_bytes = totals.orphan_blob_bytes.saturating_add(metadata.len());
            } else {
                totals.referenced_blobs = totals.referenced_blobs.saturating_add(1);
                totals.referenced_blob_bytes =
                    totals.referenced_blob_bytes.saturating_add(metadata.len());
            }
            blobs.push(BlobRecord {
                hash,
                byte_len: metadata.len(),
                last_access,
                access_source,
                referenced_by,
            });
        }
    }
    blobs.sort_by_key(|blob| blob.hash);
    blobs.dedup_by(|left, right| left.hash == right.hash);
    let mut missing = 0_u64;
    for hash in owners.keys() {
        if blobs.binary_search_by(|blob| blob.hash.cmp(hash)).is_err() {
            missing = missing.saturating_add(1);
        }
    }
    totals.missing_references = missing;
    Ok(blobs)
}

fn count_unrecognized(root: &Path, policy: &InventoryPolicy) -> Result<u64, InventoryError> {
    let mut unrecognized = 0_u64;
    for entry in read_directory(root, policy)? {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            unrecognized = unrecognized.saturating_add(1);
            continue;
        };
        if !KNOWN_ROOT_ENTRIES.contains(&name) {
            unrecognized = unrecognized.saturating_add(1);
        }
    }
    Ok(unrecognized)
}

fn decode_hex_hash(hex: &[u8]) -> Option<ContentHash> {
    if hex.len() != HASH_NAME_LEN {
        return None;
    }
    let mut bytes = [0_u8; 32];
    for (index, pair) in hex.chunks_exact(2).enumerate() {
        let high = decode_hex_digit(pair.first().copied()?)?;
        let low = decode_hex_digit(pair.get(1).copied()?)?;
        bytes[index] = (high << 4) | low;
    }
    Some(ContentHash(bytes))
}

fn decode_hex_digit(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        _ => None,
    }
}

/// The digest of every blob file below `cas`, ignoring staged temporaries.
///
/// Exposed so a caller can assert that a collection removed exactly the blobs a
/// plan named without re-running a full inventory.
///
/// # Errors
///
/// Returns [`InventoryError::Io`] when a shard or blob cannot be read.
pub fn blob_digests(root: impl AsRef<Path>) -> Result<Vec<ContentHash>, InventoryError> {
    let root = root.as_ref().to_path_buf();
    let mut digests = Vec::new();
    for shard in read_directory(&root.join("cas"), &InventoryPolicy::default())? {
        if !shard.file_type()?.is_dir() {
            continue;
        }
        let shard_name = shard.file_name();
        let Some(shard_name) = shard_name.to_str() else {
            continue;
        };
        if shard_name.len() != SHARD_NAME_LEN
            || !shard_name.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            continue;
        }
        for entry in read_directory(&shard.path(), &InventoryPolicy::default())? {
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.len() != BLOB_NAME_LEN {
                continue;
            }
            let mut hex = String::with_capacity(HASH_NAME_LEN);
            hex.push_str(shard_name);
            hex.push_str(name);
            if let Some(hash) = decode_hex_hash(hex.as_bytes()) {
                digests.push(hash);
            }
        }
    }
    digests.sort();
    digests.dedup();
    Ok(digests)
}

/// Resolves the absolute path of one CAS blob below `root`.
///
/// The inventory never reports paths, but a caller that has to verify one blob
/// needs the canonical location. Returns `None` for a digest whose shard name
/// cannot be derived, which cannot happen for a [`ContentHash`].
#[must_use]
pub fn blob_path(root: impl AsRef<Path>, hash: ContentHash) -> Option<PathBuf> {
    let hex = hash.to_hex();
    let shard = hex.get(..SHARD_NAME_LEN)?;
    let name = hex.get(SHARD_NAME_LEN..)?;
    Some(root.as_ref().join("cas").join(shard).join(name))
}
