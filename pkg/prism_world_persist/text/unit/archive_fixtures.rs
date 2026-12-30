//! Fixture constructors for historical, on-disk archive formats.
//!
//! The crate can only *write* the current format version, so a test that needs
//! an older archive has to produce the old bytes itself. This module does that
//! by encoding with the real current writers and then rewriting the header
//! fields the version bump changed — the payload body, and therefore the frame
//! CRC-32 (which covers the payload only), is byte-for-byte the body a
//! version-1 writer produced.
//!
//! Everything here is `pub(crate)` and std-only: these helpers exist for the
//! `format` and `migration` test suites and are never part of the library API.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::checkpoint::{encode_manifest, generation_path, manifest_path, ManifestFields};
use crate::{
    checksum32, encode_scene_frame, encode_snapshot, EntityBinding, LocalInstanceId,
    SceneResidencySnapshot, SceneSegmentBudget, SceneTreeKey, SceneTreeSnapshot, SectorKey,
    SectorResidency, Snapshot, TemplateId,
};

/// Frame kind a version-1 writer used for a snapshot: no version field at all.
pub(crate) const LEGACY_SNAPSHOT_KIND: u8 = 4;

/// Marker a version-1 writer used for a scene segment.
pub(crate) const LEGACY_SCENE_MAGIC: [u8; 4] = *b"PWS1";

/// An isolated directory removed when the test finishes.
pub(crate) struct Scratch {
    path: PathBuf,
}

impl Scratch {
    /// Creates a uniquely named scratch directory.
    pub(crate) fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        let count = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = std::format!(
            "prism-archive-{label}-{}-{nanos}-{count}",
            std::process::id()
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).expect("create scratch directory");
        Self { path }
    }

    /// Returns the scratch directory path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the checkpoint base path inside the scratch directory.
    pub(crate) fn base(&self) -> PathBuf {
        self.path.join("world.ckpt")
    }

    /// Returns the generation file path for `generation`.
    pub(crate) fn generation_path(&self, generation: u64) -> PathBuf {
        generation_path(&self.base(), generation)
    }

    /// Returns the manifest path.
    pub(crate) fn manifest_path(&self) -> PathBuf {
        manifest_path(&self.base())
    }

    /// Returns the sorted file names inside the scratch directory.
    pub(crate) fn entries(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.path)
            .expect("read scratch directory")
            .map(|entry| {
                entry
                    .expect("directory entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Best effort: a leftover directory never fails a test.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Builds a small, fully valid scene at `sequence`.
///
/// One sector and one tree with one bound instance: enough shape to exercise the
/// sequence agreement, the reference rebuild, and the round-trip invariant,
/// without turning every test into a fixture of its own.
pub(crate) fn sample_scene(sequence: u64) -> SceneResidencySnapshot {
    let sector = SectorResidency::new(SectorKey::new(0, 0, 0, 0), 3);
    let tree = SceneTreeSnapshot::new(
        SceneTreeKey::new(TemplateId(0xA100_0000_0000_0000_0000_0000_0000_0001), 1),
        2,
        Some(0x0900_0000_0000_0001),
        1,
        None,
        vec![EntityBinding::new(
            0x0900_0000_0000_0001,
            LocalInstanceId(1),
        )],
    )
    .expect("valid scene tree");
    SceneResidencySnapshot::new(sequence, vec![sector], vec![tree]).expect("valid scene")
}

/// Encodes `snapshot` exactly as the current writer does.
pub(crate) fn current_snapshot_frame(snapshot: &Snapshot) -> Vec<u8> {
    encode_snapshot(snapshot).expect("encode current snapshot frame")
}

/// Encodes `snapshot` in the version-1 layout: `PWP1 | kind | len | body | crc`.
pub(crate) fn legacy_snapshot_frame(snapshot: &Snapshot) -> Vec<u8> {
    let current = current_snapshot_frame(snapshot);
    let mut bytes = Vec::with_capacity(current.len());
    bytes.extend_from_slice(&current[..4]);
    bytes.push(LEGACY_SNAPSHOT_KIND);
    bytes.extend_from_slice(&current[7..]);
    bytes
}

/// Encodes `snapshot` at an arbitrary declared version.
///
/// Used to build archives "from a newer build", which no real writer of this
/// crate can produce.
pub(crate) fn snapshot_frame_at(snapshot: &Snapshot, version: u16) -> Vec<u8> {
    let mut bytes = current_snapshot_frame(snapshot);
    bytes[5..7].copy_from_slice(&version.to_le_bytes());
    bytes
}

/// Encodes `scene` exactly as the current writer does.
pub(crate) fn current_scene_frame(scene: &SceneResidencySnapshot) -> Vec<u8> {
    encode_scene_frame(scene, SceneSegmentBudget::DEFAULT).expect("encode current scene frame")
}

/// Encodes `scene` in the version-1 layout: `PWS1 | version:u8 | len | body | crc`.
pub(crate) fn legacy_scene_frame(scene: &SceneResidencySnapshot) -> Vec<u8> {
    let current = current_scene_frame(scene);
    let mut bytes = Vec::with_capacity(current.len());
    bytes.extend_from_slice(&LEGACY_SCENE_MAGIC);
    bytes.push(1);
    bytes.extend_from_slice(&current[6..]);
    bytes
}

/// Encodes `scene` at an arbitrary declared version.
pub(crate) fn scene_frame_at(scene: &SceneResidencySnapshot, version: u16) -> Vec<u8> {
    let mut bytes = current_scene_frame(scene);
    bytes[4..6].copy_from_slice(&version.to_le_bytes());
    bytes
}

/// Writes one generation file plus a matching manifest.
///
/// The manifest is the real commit record, so a recovery path sees a committed,
/// checksum-consistent archive whose only unusual property is its age.
pub(crate) fn write_generation(scratch: &Scratch, generation: u64, sequence: u64, bytes: &[u8]) {
    fs::write(scratch.generation_path(generation), bytes).expect("write generation file");
    let manifest = encode_manifest(ManifestFields {
        generation,
        sequence,
        bytes_len: bytes.len() as u64,
        bytes_crc32: checksum32(bytes),
    });
    fs::write(scratch.manifest_path(), manifest).expect("write manifest file");
}

/// Writes a version-1 archive: one generation with a legacy snapshot and,
/// optionally, a legacy scene segment.
pub(crate) fn write_legacy_archive(
    scratch: &Scratch,
    sequence: u64,
    snapshot: &Snapshot,
    scene: Option<&SceneResidencySnapshot>,
) {
    let mut bytes = legacy_snapshot_frame(snapshot);
    if let Some(scene) = scene {
        bytes.extend_from_slice(&legacy_scene_frame(scene));
    }
    write_generation(scratch, 1, sequence, &bytes);
}

/// A byte-exact picture of a directory: names, sizes, mtimes, and contents.
///
/// Comparing two snapshots is how a test proves that a rejected operation wrote
/// nothing at all — not even a temporary file that was renamed later, and not
/// even a same-length edit that only changed a byte.
pub(crate) struct DirSnapshot {
    directory_modified: Option<SystemTime>,
    entries: Vec<EntrySnapshot>,
}

/// One file seen by [`DirSnapshot::capture`].
struct EntrySnapshot {
    name: String,
    len: u64,
    modified: Option<SystemTime>,
    bytes: Vec<u8>,
}

impl DirSnapshot {
    /// Captures every file in `root`, sorted by name.
    pub(crate) fn capture(root: &Path) -> Self {
        let directory_modified = fs::metadata(root)
            .ok()
            .and_then(|metadata| metadata.modified().ok());
        let mut entries: Vec<EntrySnapshot> = fs::read_dir(root)
            .expect("read directory")
            .map(|entry| {
                let entry = entry.expect("directory entry");
                let path = entry.path();
                let metadata = fs::metadata(&path).ok();
                EntrySnapshot {
                    name: entry.file_name().to_string_lossy().into_owned(),
                    len: metadata
                        .as_ref()
                        .map(|metadata| metadata.len())
                        .unwrap_or(0),
                    modified: metadata
                        .as_ref()
                        .and_then(|metadata| metadata.modified().ok()),
                    bytes: fs::read(&path).unwrap_or_default(),
                }
            })
            .collect();
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        Self {
            directory_modified,
            entries,
        }
    }

    /// Returns the file names captured, sorted.
    fn names(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// Describes every difference between this capture and `root`.
    ///
    /// An empty result means nothing changed: names, lengths, mtimes, and bytes
    /// all still match, and the directory mtime has not moved either, so even a
    /// temporary file that was created and removed is caught.
    pub(crate) fn difference(&self, root: &Path) -> Vec<String> {
        let current = Self::capture(root);
        let mut differences = Vec::new();
        if self.directory_modified != current.directory_modified {
            differences.push(std::format!(
                "directory mtime changed: {:?} -> {:?}",
                self.directory_modified,
                current.directory_modified
            ));
        }
        let names = self.names();
        let current_names = current.names();
        if names != current_names {
            differences.push(std::format!(
                "file list changed: {names:?} -> {current_names:?}"
            ));
        }
        for entry in &self.entries {
            let Some(other) = current
                .entries
                .iter()
                .find(|other| other.name == entry.name)
            else {
                continue;
            };
            if entry.len != other.len {
                differences.push(std::format!(
                    "{} length changed: {} -> {}",
                    entry.name,
                    entry.len,
                    other.len
                ));
            }
            if entry.modified != other.modified {
                differences.push(std::format!(
                    "{} mtime changed: {:?} -> {:?}",
                    entry.name,
                    entry.modified,
                    other.modified
                ));
            }
            if entry.bytes != other.bytes {
                differences.push(std::format!("{} bytes changed", entry.name));
            }
        }
        differences
    }
}
