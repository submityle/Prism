//! Explicit on-disk format versions and their read/write policies.
//!
//! Every persisted artifact family versions independently and states its
//! version *inside its own frame*, so a reader never has to infer a layout
//! from the file length, from a marker byte it happens to recognise, or from
//! the absence of a field. Three families exist:
//!
//! * [`FormatTag::Snapshot`] — the materialized snapshot frame at the front of
//!   a checkpoint generation. Versions 1 and 2 share the `PWP1` frame marker
//!   and the same payload body; version 2 adds an explicit `u16` version field
//!   to the header, version 1 has none and is therefore *defined* to be v1.
//! * [`FormatTag::Scene`] — the optional scene segment appended to a snapshot
//!   frame. Version 1 uses `PWS1 | version:u8`, version 2 uses
//!   `PWS2 | version:u16`; both carry the same payload body.
//! * [`FormatTag::Physics`] — the optional physics-runtime segment appended
//!   after the snapshot and scene frames. Its first and current version is
//!   `PWH1 | version:u16`, so `v1` is the only layout that has ever existed and
//!   there is no older physics ABI to migrate from.
//! * [`FormatTag::Prefab`] — the optional prefab-override segment appended last
//!   in the generation. Its first and current version is `PWF1 | version:u16`,
//!   so `v1` is the only layout that has ever existed and there is no older
//!   override ABI to migrate from. A frame from a newer build is refused before
//!   its payload is read, so a downgraded build never rewrites an archive whose
//!   overrides it cannot represent.
//!
//! Each family splits the version axis into three regions:
//!
//! * **current** — the version this build writes and reads;
//! * **readable** — the closed interval `min_readable..=current`, readable but
//!   only written after an explicit migration;
//! * **unreadable** — either too old (below `min_readable`) or from a newer
//!   build (above `current`). A newer artifact is *never* silently downgraded:
//!   reading it fails closed and says so.
//!
//! The types here are pure data plus policy predicates; they perform no I/O.
//! [`crate::migration`] consumes them, and the checkpoint store turns a
//! rejection into a hard error instead of a fallback.

use core::fmt;

/// The first format version any artifact family was written with.
const FIRST_VERSION: u16 = 1;

/// The format version this build writes for every artifact family.
const CURRENT_VERSION: u16 = 2;

/// The first physics-segment version that has ever been written.
///
/// The physics segment starts its own version axis at `v1`, exactly like the
/// other families, but it is *newer* than them: no build ever wrote a physics
/// segment with another layout. `v1` is therefore both the first and the
/// current physics version, and `v0` does not exist.
const PHYSICS_FIRST_VERSION: u16 = 1;

/// The physics-segment version this build writes.
///
/// Kept equal to [`PHYSICS_FIRST_VERSION`] on purpose: raising it is what
/// creates the first physics migration edge, and that edge must be authored
/// together with a [`crate::migration::MigrationStep`] for
/// [`FormatTag::Physics`]. Until then this build declares "no old physics ABI
/// is preserved" instead of pretending to migrate a layout nobody wrote.
const PHYSICS_VERSION: u16 = 1;

/// The first prefab-override-segment version that has ever been written.
///
/// The override segment starts its own version axis at `v1` for the same reason
/// the physics segment does: no build ever wrote an override segment with
/// another layout, so `v0` does not exist and there is nothing to migrate.
const PREFAB_FIRST_VERSION: u16 = 1;

/// The prefab-override-segment version this build writes.
///
/// Kept equal to [`PREFAB_FIRST_VERSION`] on purpose: raising it creates the
/// first override migration edge, and that edge must be authored together with
/// a [`crate::migration::MigrationStep`] for [`FormatTag::Prefab`].
const PREFAB_VERSION: u16 = 1;

/// One persisted artifact family that versions independently.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum FormatTag {
    /// The materialized snapshot frame stored at the front of a generation.
    Snapshot,
    /// The optional scene segment appended to a snapshot frame.
    Scene,
    /// The optional physics-runtime segment appended after the scene segment.
    Physics,
    /// The optional prefab-override segment appended after the physics segment.
    Prefab,
}

impl FormatTag {
    /// Returns the version this build writes for the artifact.
    pub const fn current(self) -> FormatVersion {
        match self {
            Self::Physics => FormatVersion::new(PHYSICS_VERSION),
            Self::Prefab => FormatVersion::new(PREFAB_VERSION),
            Self::Snapshot | Self::Scene => FormatVersion::new(CURRENT_VERSION),
        }
    }

    /// Returns the oldest version this build still reads.
    pub const fn min_readable(self) -> FormatVersion {
        match self {
            Self::Physics => FormatVersion::new(PHYSICS_FIRST_VERSION),
            Self::Prefab => FormatVersion::new(PREFAB_FIRST_VERSION),
            Self::Snapshot | Self::Scene => FormatVersion::new(FIRST_VERSION),
        }
    }

    /// Returns the read/write policy of the artifact.
    pub const fn policy(self) -> VersionPolicy {
        VersionPolicy::new(self, self.current(), self.min_readable())
    }

    /// Returns the human-readable name used in diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Snapshot => "snapshot",
            Self::Scene => "scene segment",
            Self::Physics => "physics segment",
            Self::Prefab => "prefab override segment",
        }
    }
}

impl fmt::Display for FormatTag {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// A numbered on-disk layout of one artifact family.
///
/// Versions are ordered, adjacent (`v1`, `v2`, ...), and start at
/// [`FormatVersion::FIRST`]; a migration step may only move one version up.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FormatVersion(u16);

impl FormatVersion {
    /// The first version any artifact family was written with.
    pub const FIRST: Self = Self::new(FIRST_VERSION);

    /// Wraps a raw version number.
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    /// Returns the raw version number.
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Returns the next version, or `None` when the number space is exhausted.
    pub const fn next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(next) => Some(Self(next)),
            None => None,
        }
    }

    /// Returns the previous version, or `None` for [`Self::FIRST`].
    pub const fn previous(self) -> Option<Self> {
        match self.0.checked_sub(1) {
            Some(previous) if previous >= FIRST_VERSION => Some(Self(previous)),
            _ => None,
        }
    }
}

impl fmt::Display for FormatVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// A closed interval of format versions.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct VersionRange {
    min: FormatVersion,
    max: FormatVersion,
}

impl VersionRange {
    /// Creates the inclusive range `min..=max`.
    pub const fn new(min: FormatVersion, max: FormatVersion) -> Self {
        Self { min, max }
    }

    /// Returns the lowest version in the range.
    pub const fn min(self) -> FormatVersion {
        self.min
    }

    /// Returns the highest version in the range.
    pub const fn max(self) -> FormatVersion {
        self.max
    }

    /// Returns whether `version` lies inside the range.
    pub const fn contains(self, version: FormatVersion) -> bool {
        version.0 >= self.min.0 && version.0 <= self.max.0
    }

    /// Returns how many versions the range covers, or zero when it is empty.
    pub const fn len(self) -> u64 {
        if self.max.0 >= self.min.0 {
            (self.max.0 - self.min.0) as u64 + 1
        } else {
            0
        }
    }

    /// Returns whether the range covers no version at all.
    pub const fn is_empty(self) -> bool {
        self.max.0 < self.min.0
    }
}

impl fmt::Display for VersionRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            formatter.write_str("empty range")
        } else {
            write!(formatter, "{}..={}", self.min, self.max)
        }
    }
}

/// How a found version relates to the policy of its artifact family.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VersionVerdict {
    /// The version is the one this build writes.
    Current,
    /// The version is older than current but still read (and migratable).
    Readable,
    /// The version is older than the oldest readable version.
    TooOld,
    /// The version was written by a build that knows more versions than this one.
    FromNewer,
}

impl VersionVerdict {
    /// Returns whether an artifact with this verdict can be read at all.
    pub const fn is_readable(self) -> bool {
        matches!(self, Self::Current | Self::Readable)
    }
}

/// Why a version is not readable by this build.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VersionRejection {
    /// The artifact predates the oldest version this build still reads.
    TooOld,
    /// The artifact was written by a newer build.
    FromNewer,
}

impl VersionRejection {
    /// Returns a short explanation suitable for an error message.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::TooOld => "the artifact is older than the oldest readable format version",
            Self::FromNewer => {
                "the artifact was written by a newer Prism build and is not downgraded"
            }
        }
    }
}

impl fmt::Display for VersionRejection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.reason())
    }
}

/// A version this build neither reads nor writes.
///
/// The value carries the found version, the supported range, and whether the
/// artifact is too old or from a newer build, so callers can report a precise,
/// non-guessable reason and so a newer artifact is never silently downgraded.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct UnsupportedVersion {
    tag: FormatTag,
    found: FormatVersion,
    supported: VersionRange,
    reason: VersionRejection,
}

impl UnsupportedVersion {
    /// Creates the rejection for `found`.
    pub const fn new(
        tag: FormatTag,
        found: FormatVersion,
        supported: VersionRange,
        reason: VersionRejection,
    ) -> Self {
        Self {
            tag,
            found,
            supported,
            reason,
        }
    }

    /// Returns the artifact family that rejected the version.
    pub const fn tag(self) -> FormatTag {
        self.tag
    }

    /// Returns the version that was found on disk (or requested).
    pub const fn found(self) -> FormatVersion {
        self.found
    }

    /// Returns the versions this build supports for the artifact family.
    pub const fn supported(self) -> VersionRange {
        self.supported
    }

    /// Returns whether the artifact is too old or from a newer build.
    pub const fn reason(self) -> VersionRejection {
        self.reason
    }
}

impl fmt::Display for UnsupportedVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} format {} is not supported: {} (supported {})",
            self.tag, self.found, self.reason, self.supported
        )
    }
}

/// The read/write policy of one artifact family.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct VersionPolicy {
    tag: FormatTag,
    current: FormatVersion,
    min_readable: FormatVersion,
}

impl VersionPolicy {
    /// Creates a policy for `tag` that writes `current` and reads down to
    /// `min_readable`.
    pub const fn new(tag: FormatTag, current: FormatVersion, min_readable: FormatVersion) -> Self {
        Self {
            tag,
            current,
            min_readable,
        }
    }

    /// Returns the artifact family this policy covers.
    pub const fn tag(self) -> FormatTag {
        self.tag
    }

    /// Returns the version this build writes.
    pub const fn current(self) -> FormatVersion {
        self.current
    }

    /// Returns the oldest version this build reads.
    pub const fn min_readable(self) -> FormatVersion {
        self.min_readable
    }

    /// Returns the readable interval `min_readable..=current`.
    pub const fn readable(self) -> VersionRange {
        VersionRange::new(self.min_readable, self.current)
    }

    /// Classifies `found` without building an error.
    pub const fn classify(self, found: FormatVersion) -> VersionVerdict {
        if found.0 > self.current.0 {
            VersionVerdict::FromNewer
        } else if found.0 < self.min_readable.0 {
            VersionVerdict::TooOld
        } else if found.0 == self.current.0 {
            VersionVerdict::Current
        } else {
            VersionVerdict::Readable
        }
    }

    /// Returns the rejection for `found`, when it is unreadable.
    pub const fn rejection(self, found: FormatVersion) -> Option<UnsupportedVersion> {
        match self.classify(found) {
            VersionVerdict::TooOld => Some(UnsupportedVersion::new(
                self.tag,
                found,
                self.readable(),
                VersionRejection::TooOld,
            )),
            VersionVerdict::FromNewer => Some(UnsupportedVersion::new(
                self.tag,
                found,
                self.readable(),
                VersionRejection::FromNewer,
            )),
            VersionVerdict::Current | VersionVerdict::Readable => None,
        }
    }

    /// Classifies `found`, returning an error for the unreadable regions.
    pub fn check(self, found: FormatVersion) -> Result<VersionVerdict, FormatError> {
        match self.rejection(found) {
            Some(unsupported) => Err(FormatError::Unsupported(unsupported)),
            None => Ok(self.classify(found)),
        }
    }

    /// Returns whether this build writes `version` for the artifact family.
    pub const fn is_writable(self, version: FormatVersion) -> bool {
        version.0 == self.current.0
    }
}

/// A format version the codec cannot produce or consume.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FormatError {
    /// The artifact declares an unreadable version (too old, or from a newer build).
    Unsupported(UnsupportedVersion),
    /// The caller asked the codec to write a version this build does not write.
    NotWritable {
        /// Artifact family that was requested.
        tag: FormatTag,
        /// Version the caller asked for.
        requested: FormatVersion,
        /// Version this build writes.
        current: FormatVersion,
    },
}

impl FormatError {
    /// Returns the unsupported-version detail, when this is that kind of error.
    pub const fn unsupported(self) -> Option<UnsupportedVersion> {
        match self {
            Self::Unsupported(unsupported) => Some(unsupported),
            Self::NotWritable { .. } => None,
        }
    }

    /// Returns the artifact family the error refers to.
    pub const fn tag(self) -> FormatTag {
        match self {
            Self::Unsupported(unsupported) => unsupported.tag(),
            Self::NotWritable { tag, .. } => tag,
        }
    }
}

impl From<UnsupportedVersion> for FormatError {
    fn from(unsupported: UnsupportedVersion) -> Self {
        Self::Unsupported(unsupported)
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(unsupported) => fmt::Display::fmt(unsupported, formatter),
            Self::NotWritable {
                tag,
                requested,
                current,
            } => write!(
                formatter,
                "cannot write {tag} format {requested}: this build writes {current}"
            ),
        }
    }
}

#[cfg(all(test, feature = "std"))]
#[path = "../text/unit/format_tests.rs"]
mod tests;
