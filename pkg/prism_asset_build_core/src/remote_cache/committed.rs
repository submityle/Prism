//! The committed-manifest gate: what a remote cache is allowed to serve.
//!
//! A build network must never publish or accept an artifact that is not part of
//! a committed revision, because an uncommitted artifact may be a half-written
//! intermediate from a build that never finished. This module reads that fact
//! from the existing manifest types instead of inventing a second source of
//! truth: [`CommittedArtifacts::from_manifest`] indexes a decoded
//! [`Manifest`](crate::types::Manifest), and
//! [`CommittedArtifacts::read_committed`] reads a durable committed manifest
//! through [`RevisionStore`] without opening a store, recovering a journal, or
//! creating files.

use crate::remote_cache::frame::ArtifactListing;
use crate::transaction::{PublishError, RevisionStore};
use crate::types::{ArtifactKey, BuildRevision, Manifest};
use alloc::collections::BTreeMap;
use std::path::Path;

/// An immutable key-to-listing index of committed artifacts.
///
/// Lookup is a `BTreeMap` probe rather than a scan, and insertion order cannot
/// change the result: two indexes built from the same manifest are equal.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CommittedArtifacts {
    entries: BTreeMap<ArtifactKey, ArtifactListing>,
}

impl CommittedArtifacts {
    /// Builds an index from explicit entries. A repeated key keeps the first
    /// listing, matching [`Self::from_manifest`]'s first-occurrence rule.
    #[must_use]
    pub fn new(entries: impl IntoIterator<Item = (ArtifactKey, ArtifactListing)>) -> Self {
        let mut index = Self::default();
        for (key, listing) in entries {
            index.entries.entry(key).or_insert(listing);
        }
        index
    }

    /// Indexes a committed manifest.
    ///
    /// Several assets may select the same artifact; entries are visited in
    /// ascending [`AssetId`](crate::types::AssetId) order and the first listing
    /// for a key wins, so the result does not depend on map iteration luck.
    /// A manifest that binds one key to two different listings is therefore
    /// read deterministically rather than rejected — the local store's own
    /// validation is the authority on whether that manifest is admissible.
    #[must_use]
    pub fn from_manifest(manifest: &Manifest) -> Self {
        let mut index = Self::default();
        for descriptor in manifest.entries.values() {
            index
                .entries
                .entry(descriptor.key)
                .or_insert(ArtifactListing {
                    content_hash: descriptor.content_hash,
                    byte_len: descriptor.byte_len,
                });
        }
        index
    }

    /// Reads a durable committed manifest and indexes it.
    ///
    /// This is a read-only view over [`RevisionStore::read_committed_manifest`];
    /// it inherits that function's admission limits and its refusal to treat a
    /// prepare-only revision as committed.
    pub fn read_committed(
        root: impl AsRef<Path>,
        revision: BuildRevision,
    ) -> Result<Self, PublishError> {
        let (manifest, _manifest_hash) =
            RevisionStore::read_committed_manifest(root.as_ref(), revision)?;
        Ok(Self::from_manifest(&manifest))
    }

    /// Adds one entry; returns the listing already present for the key.
    pub fn insert(
        &mut self,
        key: ArtifactKey,
        listing: ArtifactListing,
    ) -> Option<ArtifactListing> {
        self.entries.insert(key, listing)
    }

    /// The listing committed for `key`, if any.
    #[must_use]
    pub fn committed(&self, key: ArtifactKey) -> Option<ArtifactListing> {
        self.entries.get(&key).copied()
    }

    /// Number of committed artifacts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no artifact is committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Read-only answer to "is this artifact committed, and under which bytes?".
///
/// The cache client depends on this trait rather than on a concrete store so a
/// caller can supply a manifest read once per session, a filtered subset, or a
/// test double, without the protocol layer gaining a second source of truth.
pub trait CommittedArtifactView {
    /// The listing committed for `key`, or `None` when the artifact is not part
    /// of a committed revision.
    fn committed(&self, key: ArtifactKey) -> Option<ArtifactListing>;
}

impl CommittedArtifactView for CommittedArtifacts {
    fn committed(&self, key: ArtifactKey) -> Option<ArtifactListing> {
        Self::committed(self, key)
    }
}

impl<T: CommittedArtifactView + ?Sized> CommittedArtifactView for &T {
    fn committed(&self, key: ArtifactKey) -> Option<ArtifactListing> {
        T::committed(self, key)
    }
}
