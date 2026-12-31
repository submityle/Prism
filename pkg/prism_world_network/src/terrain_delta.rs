//! Terrain geometry revision replication over the world session seam.
//!
//! The world network already replicates three things: a resident set
//! ([`crate::residency_delta`]), a scene tree set ([`crate::scene_tree_delta`]),
//! and client movement ([`crate::move_auth`]). Terrain *geometry* — the height
//! field the rest of the world collides against — was not in that set: after the
//! authority carved a river or graded a road, a client could only converge by
//! dropping the whole `cell` and re-pulling it. That costs a full round trip, it
//! cannot express "only these samples moved", and it gives the client no way to
//! tell a lost frame from a stale tile.
//!
//! This module closes that gap with a per-tile, versioned, atomically applied
//! geometry delta. It reuses the framing skeleton in [`crate::delta_common`]
//! (chunk header, trailing checksum, reassembly, generation gating) so terrain
//! traffic is indistinguishable in shape from the two existing delta protocols,
//! and it reuses the class ledger in [`crate::amplification`] so terrain bytes
//! are accounted for by a budget that already exists instead of a fresh one
//! bolted on beside it.
//!
//! # Why this module owns its own tile vocabulary
//!
//! [`prism_world_terrain`] owns `TileKey` and the height field. This crate must
//! not depend on it: the terrain crate depends on the stream contract, and a
//! network -> terrain edge would close a dependency cycle. So the wire carries
//! its own plain data structures ([`TerrainTileKey`], [`TerrainSampleWindow`],
//! [`TerrainSampleRun`]) and the mapping to a real tile is the host's business.
//! The values are identical in layout to the terrain crate's, so the host
//! conversion is a field-by-field copy with no reinterpretation.
//!
//! # Load-bearing invariants
//!
//! * **Per-tile version gate, not whole-scene.** A client that missed a frame
//!   for three tiles re-syncs those three tiles, not the scene: the version
//!   triple `(held, base, target)` is carried *per tile*, and a mismatch
//!   produces [`TerrainTileGate::RequiresFull`] for that tile only.
//! * **Idempotent replay, explicit stale rejection.** A tile whose payload was
//!   already applied (`held == target`) is [`TerrainTileGate::AlreadyCurrent`]
//!   and skipped, because a reliable session may legitimately deliver the same
//!   chunk twice. A tile whose held version is *newer* than the delta
//!   (`held > target`) is [`TerrainTileGate::Stale`] and refuses to apply: that
//!   ordering means frames crossed or the sender replayed a superseded
//!   revision, and silently rolling the tile backwards would make two different
//!   byte streams converge to two different heights.
//! * **Atomic apply.** [`TerrainState::apply`] stages every tile into a local
//!   vector first and only mutates the map after the last tile has been
//!   validated *and* computed. Any refusal or arithmetic overflow leaves the
//!   state byte-for-byte unchanged, so a client either takes the whole delta or
//!   none of it — never a half-applied tile set.
//! * **Determinism.** Encoding is a pure function of the delta: canonical tile
//!   order, minimal (LEB128) integers with a canonicality check on decode, and
//!   no map iteration order that is not sorted. Encoding the same delta twice is
//!   byte-identical, and decoding then re-encoding is the identity on the wire.
//! * **Over-ratio increments degrade, they are never truncated.** A per-tile
//!   increment that touches more than `max_delta_ratio` of the tile's samples is
//!   not sent as a delta at all: [`TerrainTickPlanner`] reports it in
//!   [`TerrainTick::downgraded`] so the authority ships the whole tile instead.
//!   Sending a "delta" that is a full tile in disguise would burn bytes forever
//!   and never let the client's base catch up. The ratio is a *sender* policy:
//!   [`TerrainDelta::validate`] does not enforce it, because a receiver that can
//!   place a wide increment must still accept it — refusing it on receive would
//!   convert a suboptimal encoding into a convergence failure.
//!
//! # Frame kinds
//!
//! Terrain occupies its own frame namespace (`PWG1`) inside the shared skeleton:
//! kind `1` is a chunked delta, kind `2` is a resync request. The transport-level
//! message kind is `7`, the next value after the scene tree's `6`.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use prism_world_persist::checksum32;

use crate::amplification::{AmplificationError, AmplificationGuard, ResponseClass};
use crate::delta_codec::BodyFormat;
use crate::delta_common::{
    self, put_u16, put_u32, put_u64, ByteReader, ChunkAccept, ChunkBuffer, ChunkFrameHeader,
    ChunkHeaderKey, DeltaFrameError, Envelope, SharedFrame, CHUNK_FRAME_OVERHEAD,
};

/// Wire protocol version of the terrain geometry delta.
///
/// Version `1` is the first published layout. It is *not* the same number as
/// [`crate::residency_delta::RESIDENCY_PROTOCOL_VERSION`] or
/// [`crate::scene_tree_delta::SCENE_TREE_PROTOCOL_VERSION`]: each protocol
/// versions its own body independently and the frame magic keeps the
/// namespaces apart.
pub const TERRAIN_PROTOCOL_VERSION: u8 = 1;

/// Protocol versions this build still accepts besides the current one.
///
/// Empty on purpose: terrain replication has never shipped, so there is no
/// older layout to remain compatible with (see `docs/terrain_delta_zh.md`,
/// "破坏性变更").
pub const TERRAIN_LEGACY_PROTOCOL_VERSIONS: &[u8] = &[];

/// Maximum number of chunks one terrain delta body may be split into.
pub const MAX_TERRAIN_CHUNKS: u16 = 64;

/// Encoded bytes of one tile key: face, level, x, y.
pub const TERRAIN_TILE_KEY_BYTES: usize = 10;

/// Number of cube faces a tile key can name.
pub const TERRAIN_TILE_FACES: u8 = 6;

/// Highest tile level this codec accepts, matching `prism_world_terrain`.
pub const MAX_TERRAIN_TILE_LEVEL: u8 = 30;

/// Worst-case encoded bytes of one integer: a 64-bit zig-zag LEB128.
///
/// The varint reader refuses an eleventh byte, which is what keeps a corrupted
/// stream from looping without progress.
pub const TERRAIN_MAX_SAMPLE_BYTES: usize = 10;

/// Fixed overhead of a terrain resync request frame that names no tile.
pub const TERRAIN_RESYNC_OVERHEAD: usize = 6 + 8 + 2 + 4;

/// Frame magic. `PWT1` is the scene tree, `PWR1` the resident set.
const MAGIC: [u8; 4] = *b"PWG1";

/// Datagram tag a session driver should put in front of one terrain frame.
///
/// The driver already tags scene tree (`1`), residency (`2`) and retraction
/// (`3`) datagrams; terrain takes the next free value so a frame can be hung
/// into the existing tick loop without teaching the loop a new shape. The tag
/// lives here, next to the frames it labels, so the two cannot drift.
pub const TERRAIN_FRAME_TAG: u8 = 4;

/// Frame kind of a chunked terrain delta.
const KIND_DELTA_CHUNK: u8 = 1;
/// Frame kind of a terrain resync request.
const KIND_RESYNC_REQUEST: u8 = 2;

const ENVELOPE: Envelope = Envelope {
    magic: MAGIC,
    version: TERRAIN_PROTOCOL_VERSION,
    legacy_versions: TERRAIN_LEGACY_PROTOCOL_VERSIONS,
    chunk_kind: KIND_DELTA_CHUNK,
    resync_kind: KIND_RESYNC_REQUEST,
};

/// Flag bit: the authority kept the exact before-image of this change.
const FLAG_UNDO_AVAILABLE: u8 = 1 << 0;
/// Every other flag bit is reserved and must be zero on the wire.
const FLAG_RESERVED: u8 = !FLAG_UNDO_AVAILABLE;

/// Span tag of a dense sample rectangle.
const SPAN_RECT: u8 = 0;
/// Span tag of an ordered run list.
const SPAN_RUNS: u8 = 1;

/// Bytes of the delta body prefix that declares the tile count.
const BODY_COUNT_BYTES: usize = 2;

/// Failure surfaced by the terrain replication codec.
///
/// The first block mirrors [`DeltaFrameError`] one to one so the shared framing
/// layer keeps a single vocabulary; the second block is terrain-specific and
/// says exactly which tile, sample, or budget dimension was rejected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainError {
    /// A frame or body ended inside a field.
    UnexpectedEof,
    /// A frame did not start with the terrain magic.
    InvalidMagic([u8; 4]),
    /// The frame carries a protocol version this build does not accept.
    UnsupportedVersion(u8),
    /// The frame carries a kind this build does not accept.
    UnsupportedKind(u8),
    /// A declared length did not match the bytes present.
    InvalidLength,
    /// A length cannot be represented in the wire layout.
    LengthOverflow,
    /// The frame is larger than the budget allows.
    MessageTooLarge {
        /// Bytes offered.
        bytes: usize,
        /// Bytes allowed.
        limit: usize,
    },
    /// A chunk declared a generation span that is not strictly increasing.
    InvalidVersionSpan {
        /// Declared base generation.
        base: u64,
        /// Declared target generation.
        target: u64,
    },
    /// A chunk declared zero chunks, or more than the protocol maximum.
    InvalidChunkCount(u16),
    /// A chunk index is outside `1..=total`.
    InvalidChunkIndex {
        /// Declared index.
        index: u16,
        /// Declared total.
        total: u16,
    },
    /// A trailing frame checksum did not match.
    ChunkChecksumMismatch {
        /// Checksum carried by the frame.
        expected: u32,
        /// Checksum of the bytes present.
        actual: u32,
    },
    /// A chunk disagreed with the header the first chunk declared.
    ChunkHeaderMismatch {
        /// Name of the disagreeing field.
        field: &'static str,
    },
    /// A chunk arrived twice with a different body.
    ConflictingChunk(u16),
    /// A chunk's payload length disagreed with the declared body length.
    BodyLengthMismatch {
        /// Body bytes declared by the chunk header.
        expected: usize,
        /// Body bytes the payload carries.
        actual: usize,
    },
    /// The reassembled body checksum did not match the declared one.
    BodyChecksumMismatch {
        /// Checksum declared by the chunk header.
        expected: u32,
        /// Checksum of the reassembled body.
        actual: u32,
    },
    /// A budget dimension is zero.
    EmptyBudget(TerrainBudgetKind),
    /// The message budget cannot hold even the fixed frame overhead.
    MessageTooSmall {
        /// Configured message budget.
        limit: usize,
        /// Smallest usable message budget.
        minimum: usize,
    },
    /// A declared count exceeded its budget dimension.
    BudgetExceeded {
        /// The dimension that rejected the input.
        kind: TerrainBudgetKind,
        /// The configured limit.
        limit: u64,
        /// What the input needed.
        requested: u64,
    },
    /// The increment ratio is unusable.
    InvalidRatio,
    /// A tile key named a face, level, or coordinate outside the cube.
    InvalidTile {
        /// Named face.
        face: u8,
        /// Named level.
        level: u8,
        /// Named x coordinate.
        x: u32,
        /// Named y coordinate.
        y: u32,
    },
    /// A tile declared zero samples per edge, or more than the budget allows.
    InvalidGrid(u32),
    /// A change declared a sample count that does not match its span.
    InvalidSampleCount {
        /// Samples the values vector carries.
        declared: usize,
        /// Samples the span covers.
        expected: usize,
    },
    /// The same tile appeared twice in one delta.
    DuplicateTile(TerrainTileKey),
    /// Tiles were not in ascending key order.
    NotCanonicalTile {
        /// The previous key.
        previous: TerrainTileKey,
        /// The key that broke the order.
        key: TerrainTileKey,
    },
    /// A tile change named no sample at all.
    SpanEmpty {
        /// The tile that carried the empty span.
        key: TerrainTileKey,
    },
    /// A span reached outside its tile.
    SpanOutOfTile {
        /// The tile the span belongs to.
        key: TerrainTileKey,
        /// The offending span.
        span: TerrainChangeSpan,
    },
    /// A run list was not in ascending, non-overlapping order.
    SpanNotCanonical {
        /// The tile the run list belongs to.
        key: TerrainTileKey,
    },
    /// An increment declared the empty base version, which means "no tile
    /// held" and therefore can only be a full replacement.
    IncrementalWithoutBase {
        /// The tile that carried the contradiction.
        key: TerrainTileKey,
    },
    /// An increment covers more of a tile than the increment ratio allows, so it
    /// must be sent as a full replacement instead.
    DeltaRatioExceeded {
        /// The tile whose increment was too wide.
        key: TerrainTileKey,
        /// Samples the increment would carry.
        changed: u64,
        /// Samples the whole tile holds.
        total: u64,
        /// The configured ratio.
        ratio: TerrainRatio,
    },
    /// A tile change declared `target <= base`.
    TileVersionSpan {
        /// The tile that carried the contradiction.
        key: TerrainTileKey,
        /// Declared base version.
        base: u64,
        /// Declared target version.
        target: u64,
    },
    /// An incremental change applied to a tile of a different sample grid.
    GridMismatch {
        /// The tile that carried the contradiction.
        key: TerrainTileKey,
        /// Samples per edge the receiver holds.
        held: u32,
        /// Samples per edge the change declares.
        change: u32,
    },
    /// A change set a reserved flag bit.
    ReservedFlags(u8),
    /// An integer was not in its minimal encoding.
    NonCanonicalInteger {
        /// Diagnostic name of the field.
        field: &'static str,
    },
    /// An integer did not fit the width the schema gives its field.
    IntegerOverflow {
        /// Diagnostic name of the field.
        field: &'static str,
    },
    /// A height sample overflowed when the delta was added to it.
    HeightOverflow {
        /// The tile that overflowed.
        key: TerrainTileKey,
        /// The sample index that overflowed.
        index: [u32; 2],
        /// The height the receiver holds.
        current: i64,
        /// The delta that overflowed it.
        delta: i64,
    },
    /// The receiver cannot apply this tile and must ask for a full replacement.
    TileRefused {
        /// The tile that was refused.
        key: TerrainTileKey,
        /// Why it was refused.
        gate: TerrainTileGate,
    },
    /// The class amplification ledger refused the reply.
    Amplification(AmplificationError),
    /// An allocation failed before any output was published.
    AllocationFailed,
}

impl TerrainError {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::UnexpectedEof => "unexpected_eof",
            Self::InvalidMagic(_) => "invalid_magic",
            Self::UnsupportedVersion(_) => "unsupported_version",
            Self::UnsupportedKind(_) => "unsupported_kind",
            Self::InvalidLength => "invalid_length",
            Self::LengthOverflow => "length_overflow",
            Self::MessageTooLarge { .. } => "message_too_large",
            Self::InvalidVersionSpan { .. } => "invalid_version_span",
            Self::InvalidChunkCount(_) => "invalid_chunk_count",
            Self::InvalidChunkIndex { .. } => "invalid_chunk_index",
            Self::ChunkChecksumMismatch { .. } => "chunk_checksum_mismatch",
            Self::ChunkHeaderMismatch { .. } => "chunk_header_mismatch",
            Self::ConflictingChunk(_) => "conflicting_chunk",
            Self::BodyLengthMismatch { .. } => "body_length_mismatch",
            Self::BodyChecksumMismatch { .. } => "body_checksum_mismatch",
            Self::EmptyBudget(_) => "empty_budget",
            Self::MessageTooSmall { .. } => "message_too_small",
            Self::BudgetExceeded { .. } => "budget_exceeded",
            Self::InvalidRatio => "invalid_ratio",
            Self::InvalidTile { .. } => "invalid_tile",
            Self::InvalidGrid(_) => "invalid_grid",
            Self::InvalidSampleCount { .. } => "invalid_sample_count",
            Self::DuplicateTile(_) => "duplicate_tile",
            Self::NotCanonicalTile { .. } => "not_canonical_tile",
            Self::SpanEmpty { .. } => "span_empty",
            Self::SpanOutOfTile { .. } => "span_out_of_tile",
            Self::SpanNotCanonical { .. } => "span_not_canonical",
            Self::IncrementalWithoutBase { .. } => "incremental_without_base",
            Self::DeltaRatioExceeded { .. } => "delta_ratio_exceeded",
            Self::TileVersionSpan { .. } => "tile_version_span",
            Self::GridMismatch { .. } => "grid_mismatch",
            Self::ReservedFlags(_) => "reserved_flags",
            Self::NonCanonicalInteger { .. } => "non_canonical_integer",
            Self::IntegerOverflow { .. } => "integer_overflow",
            Self::HeightOverflow { .. } => "height_overflow",
            Self::TileRefused { .. } => "tile_refused",
            Self::Amplification(_) => "amplification",
            Self::AllocationFailed => "allocation_failed",
        }
    }
}

impl From<DeltaFrameError> for TerrainError {
    fn from(error: DeltaFrameError) -> Self {
        match error {
            DeltaFrameError::UnexpectedEof => Self::UnexpectedEof,
            DeltaFrameError::InvalidMagic(magic) => Self::InvalidMagic(magic),
            DeltaFrameError::UnsupportedVersion(version) => Self::UnsupportedVersion(version),
            DeltaFrameError::UnsupportedKind(kind) => Self::UnsupportedKind(kind),
            DeltaFrameError::InvalidLength => Self::InvalidLength,
            DeltaFrameError::LengthOverflow => Self::LengthOverflow,
            DeltaFrameError::MessageTooLarge { bytes, limit } => {
                Self::MessageTooLarge { bytes, limit }
            }
            DeltaFrameError::InvalidVersionSpan { base, target } => {
                Self::InvalidVersionSpan { base, target }
            }
            DeltaFrameError::InvalidChunkCount(total) => Self::InvalidChunkCount(total),
            DeltaFrameError::InvalidChunkIndex { index, total } => {
                Self::InvalidChunkIndex { index, total }
            }
            DeltaFrameError::ChunkChecksumMismatch { expected, actual } => {
                Self::ChunkChecksumMismatch { expected, actual }
            }
            DeltaFrameError::ChunkHeaderMismatch { field } => Self::ChunkHeaderMismatch { field },
            DeltaFrameError::ConflictingChunk(index) => Self::ConflictingChunk(index),
            DeltaFrameError::BodyLengthMismatch { expected, actual } => {
                Self::BodyLengthMismatch { expected, actual }
            }
            DeltaFrameError::BodyChecksumMismatch { expected, actual } => {
                Self::BodyChecksumMismatch { expected, actual }
            }
            DeltaFrameError::AllocationFailed => Self::AllocationFailed,
        }
    }
}

impl From<AmplificationError> for TerrainError {
    fn from(error: AmplificationError) -> Self {
        Self::Amplification(error)
    }
}

/// A tile of the cube-sphere height lattice, as the wire names it.
///
/// The layout is identical to `prism_world_terrain::TileKey` (face, level, x,
/// y) but deliberately a distinct type: this crate cannot depend on the terrain
/// crate, and a shared type would tie two independently versioned wire
/// protocols to one crate's evolution.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TerrainTileKey {
    face: u8,
    level: u8,
    x: u32,
    y: u32,
}

impl TerrainTileKey {
    /// Creates a validated tile key.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::InvalidTile`] when the face is not one of the six
    /// cube faces, the level exceeds [`MAX_TERRAIN_TILE_LEVEL`], or the
    /// coordinate is outside the level's `2^level` extent.
    pub fn new(face: u8, level: u8, x: u32, y: u32) -> Result<Self, TerrainError> {
        if face >= TERRAIN_TILE_FACES || level > MAX_TERRAIN_TILE_LEVEL {
            return Err(TerrainError::InvalidTile { face, level, x, y });
        }
        let side = 1_u32 << level;
        if x >= side || y >= side {
            return Err(TerrainError::InvalidTile { face, level, x, y });
        }
        Ok(Self { face, level, x, y })
    }

    /// Creates the level-zero root tile of a face.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::InvalidTile`] when the face is not one of the six
    /// cube faces.
    pub fn root(face: u8) -> Result<Self, TerrainError> {
        Self::new(face, 0, 0, 0)
    }

    /// Returns the cube face.
    pub const fn face(self) -> u8 {
        self.face
    }

    /// Returns the quadtree level.
    pub const fn level(self) -> u8 {
        self.level
    }

    /// Returns the x coordinate inside the face.
    pub const fn x(self) -> u32 {
        self.x
    }

    /// Returns the y coordinate inside the face.
    pub const fn y(self) -> u32 {
        self.y
    }

    /// Returns the number of tiles per face edge at this level.
    pub const fn side_len(self) -> u32 {
        1_u32 << self.level
    }

    /// Appends the fixed ten-byte encoding of this key.
    fn write(self, bytes: &mut Vec<u8>) {
        bytes.push(self.face);
        bytes.push(self.level);
        put_u32(bytes, self.x);
        put_u32(bytes, self.y);
    }

    /// Reads one fixed ten-byte key.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::UnexpectedEof`] when fewer than ten bytes remain
    /// and [`TerrainError::InvalidTile`] when the decoded key is not a legal
    /// cube tile.
    fn read(reader: &mut ByteReader<'_>) -> Result<Self, TerrainError> {
        let face = reader.u8()?;
        let level = reader.u8()?;
        let x = reader.u32()?;
        let y = reader.u32()?;
        Self::new(face, level, x, y)
    }
}

/// Monotonic revision of one tile's geometry.
///
/// Zero is not "revision zero": it is the empty version, meaning "this receiver
/// holds nothing for the tile". A change whose base version is empty is a full
/// replacement; every other change is an increment against exactly that version.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TerrainTileVersion(pub u64);

impl TerrainTileVersion {
    /// The empty version, meaning "no tile held".
    pub const ZERO: Self = Self(0);

    /// Returns the raw revision number.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns whether no tile is held at this version.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// An inclusive rectangle of sample indices inside one tile.
///
/// `min` and `max` are `[x, y]` index pairs. The rectangle is dense: every
/// sample inside it carries one encoded value, in row-major order (ascending
/// `y`, then ascending `x`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainSampleWindow {
    min: [u32; 2],
    max: [u32; 2],
}

impl TerrainSampleWindow {
    /// Creates a window, or `None` when `min` is not component-wise `<= max`.
    pub const fn new(min: [u32; 2], max: [u32; 2]) -> Option<Self> {
        if min[0] > max[0] || min[1] > max[1] {
            return None;
        }
        Some(Self { min, max })
    }

    /// Returns the inclusive lower corner.
    pub const fn min(self) -> [u32; 2] {
        self.min
    }

    /// Returns the inclusive upper corner.
    pub const fn max(self) -> [u32; 2] {
        self.max
    }

    /// Returns how many samples the window covers.
    pub fn count(self) -> u64 {
        let width = u64::from(self.max[0]) - u64::from(self.min[0]) + 1;
        let height = u64::from(self.max[1]) - u64::from(self.min[1]) + 1;
        width * height
    }

    /// Returns whether `index` lies inside the window.
    pub const fn contains(self, index: [u32; 2]) -> bool {
        index[0] >= self.min[0]
            && index[0] <= self.max[0]
            && index[1] >= self.min[1]
            && index[1] <= self.max[1]
    }

    /// Walks the window in canonical row-major order.
    fn visit<F>(self, mut visit: F) -> Result<(), TerrainError>
    where
        F: FnMut(usize, [u32; 2]) -> Result<(), TerrainError>,
    {
        let mut ordinal = 0_usize;
        let mut y = self.min[1];
        while y <= self.max[1] {
            let mut x = self.min[0];
            while x <= self.max[0] {
                visit(ordinal, [x, y])?;
                ordinal += 1;
                if x == self.max[0] {
                    break;
                }
                x += 1;
            }
            if y == self.max[1] {
                break;
            }
            y += 1;
        }
        Ok(())
    }
}

/// A horizontal run of adjacent samples on one row of one tile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainSampleRun {
    y: u32,
    start: u32,
    len: u32,
}

impl TerrainSampleRun {
    /// Creates a run, or `None` when it covers no sample.
    pub const fn new(y: u32, start: u32, len: u32) -> Option<Self> {
        if len == 0 {
            return None;
        }
        Some(Self { y, start, len })
    }

    /// Returns the row index.
    pub const fn y(self) -> u32 {
        self.y
    }

    /// Returns the first column index.
    pub const fn start(self) -> u32 {
        self.start
    }

    /// Returns the number of samples in the run.
    pub const fn len(self) -> u32 {
        self.len
    }

    /// Returns whether the run covers no sample.
    ///
    /// [`Self::new`] rejects a zero length, so a constructed run never is empty;
    /// the predicate exists so the length accessor has the conventional pair.
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Returns the exclusive end column, or `None` on overflow.
    pub const fn end(self) -> Option<u32> {
        self.start.checked_add(self.len)
    }

    /// Returns whether `index` lies inside the run.
    pub const fn contains(self, index: [u32; 2]) -> bool {
        if index[1] != self.y {
            return false;
        }
        match self.end() {
            Some(end) => index[0] >= self.start && index[0] < end,
            None => false,
        }
    }
}

/// The set of samples one tile change covers.
///
/// Two shapes are legal because terrain edits produce both: a graded road
/// touches a dense rectangle, a river down-cut produces long thin runs. A dense
/// rectangle is cheaper to describe for dense edits; a run list is far cheaper
/// for thin ones. Both encode their values in the same order they list samples.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainChangeSpan {
    /// A dense inclusive rectangle, walked row-major.
    Rect(TerrainSampleWindow),
    /// An ordered, non-overlapping, strictly ascending run list.
    Runs(Vec<TerrainSampleRun>),
}

impl TerrainChangeSpan {
    /// Returns the stable tag this span encodes as.
    pub const fn tag(&self) -> u8 {
        match self {
            Self::Rect(_) => SPAN_RECT,
            Self::Runs(_) => SPAN_RUNS,
        }
    }

    /// Returns how many samples the span covers.
    pub fn samples(&self) -> u64 {
        match self {
            Self::Rect(window) => window.count(),
            Self::Runs(runs) => runs.iter().map(|run| u64::from(run.len())).sum(),
        }
    }

    /// Returns whether `index` is covered by this span.
    pub fn contains(&self, index: [u32; 2]) -> bool {
        match self {
            Self::Rect(window) => window.contains(index),
            Self::Runs(runs) => runs.iter().any(|run| run.contains(index)),
        }
    }

    /// Validates that the span is inside a `grid`-sized tile and canonical.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::SpanEmpty`] for an empty run list,
    /// [`TerrainError::SpanOutOfTile`] when a sample leaves `0..grid`, and
    /// [`TerrainError::SpanNotCanonical`] when runs are unsorted or overlap.
    pub fn validate(&self, key: TerrainTileKey, grid: u32) -> Result<(), TerrainError> {
        match self {
            Self::Rect(window) => {
                if window.max[0] >= grid || window.max[1] >= grid {
                    return Err(TerrainError::SpanOutOfTile {
                        key,
                        span: self.clone(),
                    });
                }
            }
            Self::Runs(runs) => {
                if runs.is_empty() {
                    return Err(TerrainError::SpanEmpty { key });
                }
                let mut previous: Option<TerrainSampleRun> = None;
                for run in runs {
                    let Some(end) = run.end() else {
                        return Err(TerrainError::SpanOutOfTile {
                            key,
                            span: self.clone(),
                        });
                    };
                    if run.y >= grid || end > grid {
                        return Err(TerrainError::SpanOutOfTile {
                            key,
                            span: self.clone(),
                        });
                    }
                    if let Some(last) = previous {
                        let ordered = (run.y, run.start) > (last.y, last.start);
                        let disjoint =
                            run.y != last.y || run.start >= last.end().unwrap_or(u32::MAX);
                        if !ordered || !disjoint {
                            return Err(TerrainError::SpanNotCanonical { key });
                        }
                    }
                    previous = Some(*run);
                }
            }
        }
        Ok(())
    }

    /// Walks the covered samples in canonical order.
    fn visit<F>(&self, mut visit: F) -> Result<(), TerrainError>
    where
        F: FnMut(usize, [u32; 2]) -> Result<(), TerrainError>,
    {
        match self {
            Self::Rect(window) => window.visit(visit),
            Self::Runs(runs) => {
                let mut ordinal = 0_usize;
                for run in runs {
                    let mut x = run.start;
                    let end = run.start.saturating_add(run.len);
                    while x < end {
                        visit(ordinal, [x, run.y])?;
                        ordinal += 1;
                        x += 1;
                    }
                }
                Ok(())
            }
        }
    }

    /// Appends the span header, excluding the sample values.
    fn write(&self, bytes: &mut Vec<u8>) {
        bytes.push(self.tag());
        match self {
            Self::Rect(window) => {
                put_varint(bytes, u64::from(window.min[0]));
                put_varint(bytes, u64::from(window.min[1]));
                put_varint(bytes, u64::from(window.max[0]));
                put_varint(bytes, u64::from(window.max[1]));
            }
            Self::Runs(runs) => {
                put_varint(bytes, runs.len() as u64);
                for run in runs {
                    put_varint(bytes, u64::from(run.y));
                    put_varint(bytes, u64::from(run.start));
                    put_varint(bytes, u64::from(run.len));
                }
            }
        }
    }

    /// Returns the encoded length of the span header.
    fn written_len(&self) -> usize {
        match self {
            Self::Rect(window) => {
                1 + varint_len(u64::from(window.min[0]))
                    + varint_len(u64::from(window.min[1]))
                    + varint_len(u64::from(window.max[0]))
                    + varint_len(u64::from(window.max[1]))
            }
            Self::Runs(runs) => {
                let mut total = 1 + varint_len(runs.len() as u64);
                for run in runs {
                    total += varint_len(u64::from(run.y))
                        + varint_len(u64::from(run.start))
                        + varint_len(u64::from(run.len));
                }
                total
            }
        }
    }
}

/// Encodes `value` as a minimal LEB128 integer.
fn put_varint(bytes: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            bytes.push(byte);
            return;
        }
        bytes.push(byte | 0x80);
    }
}

/// Returns the minimal LEB128 length of `value`.
const fn varint_len(value: u64) -> usize {
    let bits = (64 - value.leading_zeros()) as usize;
    if bits == 0 {
        1
    } else {
        bits.div_ceil(7)
    }
}

/// Maps a signed value onto an unsigned one so small magnitudes stay short.
const fn zigzag(value: i64) -> u64 {
    ((value as u64) << 1) ^ ((value >> 63) as u64)
}

/// Inverts [`zigzag`].
const fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

/// Appends one zig-zag encoded signed integer.
fn put_zigzag(bytes: &mut Vec<u8>, value: i64) {
    put_varint(bytes, zigzag(value));
}

/// Returns the minimal zig-zag LEB128 length of `value`.
const fn zigzag_len(value: i64) -> usize {
    varint_len(zigzag(value))
}

/// Reads one minimal LEB128 integer.
///
/// The decoder rejects over-long encodings and continuations past the tenth
/// byte, so a body has exactly one legal byte sequence per value.
///
/// # Errors
///
/// Returns [`TerrainError::NonCanonicalInteger`] for a non-minimal encoding,
/// [`TerrainError::IntegerOverflow`] when the value does not fit 64 bits, and
/// [`TerrainError::UnexpectedEof`] at the end of the body.
fn read_varint(reader: &mut ByteReader<'_>, field: &'static str) -> Result<u64, TerrainError> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    let mut index = 0_usize;
    loop {
        if index >= TERRAIN_MAX_SAMPLE_BYTES {
            return Err(TerrainError::IntegerOverflow { field });
        }
        let byte = reader.u8()?;
        index += 1;
        let payload = u64::from(byte & 0x7F);
        if shift == 63 && payload > 1 {
            return Err(TerrainError::IntegerOverflow { field });
        }
        result |= payload << shift;
        if byte & 0x80 == 0 {
            if index > 1 && payload == 0 {
                return Err(TerrainError::NonCanonicalInteger { field });
            }
            return Ok(result);
        }
        if shift == 63 {
            return Err(TerrainError::IntegerOverflow { field });
        }
        shift += 7;
    }
}

/// Reads one zig-zag encoded signed integer.
fn read_zigzag(reader: &mut ByteReader<'_>, field: &'static str) -> Result<i64, TerrainError> {
    Ok(unzigzag(read_varint(reader, field)?))
}

/// One tile's geometry change: version triple, sample span, and values.
///
/// * **Full replacement** — `base_version` is [`TerrainTileVersion::ZERO`]. The
///   span is implicitly the whole tile and `values` are absolute heights.
/// * **Incremental** — `base_version` is the revision the receiver must already
///   hold. The span is explicit and `values` are per-sample height deltas.
///
/// Values are signed millimetres in both cases, encoded as minimal zig-zag
/// LEB128. Heights are kept as `i64` rather than narrowed to `i32`: the terrain
/// store is `i64` everywhere, and a narrow wire type would turn a legal absolute
/// height into a silent truncation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainTileChange {
    key: TerrainTileKey,
    base_version: TerrainTileVersion,
    target_version: TerrainTileVersion,
    grid: u32,
    span: TerrainChangeSpan,
    values: Vec<i64>,
    undo_available: bool,
}

impl TerrainTileChange {
    /// Creates an incremental change against `base_version`.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the version span is not increasing, the
    /// grid is zero, the span leaves the tile, or `deltas` does not carry
    /// exactly one value per covered sample.
    pub fn incremental(
        key: TerrainTileKey,
        base_version: TerrainTileVersion,
        target_version: TerrainTileVersion,
        grid: u32,
        span: TerrainChangeSpan,
        deltas: Vec<i64>,
    ) -> Result<Self, TerrainError> {
        if base_version.is_empty() {
            return Err(TerrainError::IncrementalWithoutBase { key });
        }
        let change = Self {
            key,
            base_version,
            target_version,
            grid,
            span,
            values: deltas,
            undo_available: false,
        };
        change.validate()?;
        Ok(change)
    }

    /// Creates a full replacement, which applies to any held version.
    ///
    /// The base version is always [`TerrainTileVersion::ZERO`]: a full
    /// replacement imposes no precondition on what the receiver holds, which is
    /// exactly what makes it the recovery path for a drifted tile.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the version span is not increasing, the
    /// grid is zero, or `heights` does not carry exactly one value per tile
    /// sample.
    pub fn full(
        key: TerrainTileKey,
        target_version: TerrainTileVersion,
        grid: u32,
        heights: Vec<i64>,
    ) -> Result<Self, TerrainError> {
        let span = Self::whole_span(grid)?;
        let change = Self {
            key,
            base_version: TerrainTileVersion::ZERO,
            target_version,
            grid,
            span,
            values: heights,
            undo_available: false,
        };
        change.validate()?;
        Ok(change)
    }

    /// Returns the same change marked as undoable.
    ///
    /// The flag is advisory: it tells the receiver that the authority retained
    /// the exact before-image, so a revert request for this tile can be honoured.
    /// It carries no bytes of the before-image itself.
    pub const fn with_undo_available(mut self, undo_available: bool) -> Self {
        self.undo_available = undo_available;
        self
    }

    /// Returns the tile this change targets.
    pub const fn key(&self) -> TerrainTileKey {
        self.key
    }

    /// Returns the revision the receiver must hold.
    pub const fn base_version(&self) -> TerrainTileVersion {
        self.base_version
    }

    /// Returns the revision this change produces.
    pub const fn target_version(&self) -> TerrainTileVersion {
        self.target_version
    }

    /// Returns samples per tile edge.
    pub const fn grid(&self) -> u32 {
        self.grid
    }

    /// Returns the covered sample span.
    pub const fn span(&self) -> &TerrainChangeSpan {
        &self.span
    }

    /// Returns the per-sample values: deltas for an increment, absolute heights
    /// for a full replacement.
    pub fn values(&self) -> &[i64] {
        &self.values
    }

    /// Returns whether the authority kept the before-image.
    pub const fn undo_available(&self) -> bool {
        self.undo_available
    }

    /// Returns whether this change replaces the whole tile.
    pub const fn is_full(&self) -> bool {
        self.base_version.is_empty()
    }

    /// Returns how many samples are covered.
    pub fn samples(&self) -> u64 {
        self.span.samples()
    }

    /// Returns how many samples one whole tile holds.
    pub fn samples_per_tile(&self) -> u64 {
        u64::from(self.grid) * u64::from(self.grid)
    }

    /// Returns the canonical whole-tile span.
    fn whole_span(grid: u32) -> Result<TerrainChangeSpan, TerrainError> {
        if grid == 0 {
            return Err(TerrainError::InvalidGrid(grid));
        }
        let last = grid - 1;
        let Some(window) = TerrainSampleWindow::new([0, 0], [last, last]) else {
            return Err(TerrainError::InvalidGrid(grid));
        };
        Ok(TerrainChangeSpan::Rect(window))
    }

    /// Validates the change on its own, without any budget.
    ///
    /// # Errors
    ///
    /// Returns an explicit error for every contradiction described on the type.
    pub fn validate(&self) -> Result<(), TerrainError> {
        if self.grid == 0 {
            return Err(TerrainError::InvalidGrid(self.grid));
        }
        if self.target_version <= self.base_version {
            return Err(TerrainError::TileVersionSpan {
                key: self.key,
                base: self.base_version.get(),
                target: self.target_version.get(),
            });
        }
        self.span.validate(self.key, self.grid)?;
        let expected = self.span.samples();
        if expected != self.values.len() as u64 {
            return Err(TerrainError::InvalidSampleCount {
                declared: self.values.len(),
                expected: usize::try_from(expected).unwrap_or(usize::MAX),
            });
        }
        if self.is_full() && expected != self.samples_per_tile() {
            return Err(TerrainError::InvalidSampleCount {
                declared: self.values.len(),
                expected: usize::try_from(self.samples_per_tile()).unwrap_or(usize::MAX),
            });
        }
        Ok(())
    }

    /// Returns the exact encoded length of this record.
    pub fn encoded_len(&self) -> usize {
        let mut total = TERRAIN_TILE_KEY_BYTES
            + varint_len(self.base_version.get())
            + varint_len(self.target_version.get())
            + varint_len(u64::from(self.grid))
            + 1;
        if !self.is_full() {
            total += self.span.written_len();
        }
        for value in &self.values {
            total += zigzag_len(*value);
        }
        total
    }

    /// Appends the record to `bytes`.
    fn write(&self, bytes: &mut Vec<u8>) -> Result<(), TerrainError> {
        self.key.write(bytes);
        put_varint(bytes, self.base_version.get());
        put_varint(bytes, self.target_version.get());
        put_varint(bytes, u64::from(self.grid));
        bytes.push(if self.undo_available {
            FLAG_UNDO_AVAILABLE
        } else {
            0
        });
        if !self.is_full() {
            self.span.write(bytes);
        }
        for value in &self.values {
            put_zigzag(bytes, *value);
        }
        Ok(())
    }

    /// Reads one record, checking every declared count against `budget` before
    /// reserving anything.
    fn read(reader: &mut ByteReader<'_>, budget: &TerrainBudget) -> Result<Self, TerrainError> {
        let key = TerrainTileKey::read(reader)?;
        let base = read_varint(reader, "base_version")?;
        let target = read_varint(reader, "target_version")?;
        let grid_raw = read_varint(reader, "grid")?;
        let grid =
            u32::try_from(grid_raw).map_err(|_| TerrainError::IntegerOverflow { field: "grid" })?;
        if grid == 0 {
            return Err(TerrainError::InvalidGrid(grid));
        }
        if grid > budget.max_grid() {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Grid,
                limit: u64::from(budget.max_grid()),
                requested: u64::from(grid),
            });
        }
        let flags = reader.u8()?;
        if flags & FLAG_RESERVED != 0 {
            return Err(TerrainError::ReservedFlags(flags));
        }
        let base_version = TerrainTileVersion(base);
        let target_version = TerrainTileVersion(target);
        let span = if base_version.is_empty() {
            Self::whole_span(grid)?
        } else {
            read_span(reader, key, grid)?
        };
        let samples = span.samples();
        if samples > budget.max_samples() as u64 {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Samples,
                limit: budget.max_samples() as u64,
                requested: samples,
            });
        }
        let capacity = usize::try_from(samples).map_err(|_| TerrainError::LengthOverflow)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| TerrainError::AllocationFailed)?;
        for _ in 0..capacity {
            values.push(read_zigzag(reader, "value")?);
        }
        let change = Self {
            key,
            base_version,
            target_version,
            grid,
            span,
            values,
            undo_available: flags & FLAG_UNDO_AVAILABLE != 0,
        };
        change.validate()?;
        Ok(change)
    }
}

/// Reads one span header.
fn read_span(
    reader: &mut ByteReader<'_>,
    key: TerrainTileKey,
    grid: u32,
) -> Result<TerrainChangeSpan, TerrainError> {
    let tag = reader.u8()?;
    let span = match tag {
        SPAN_RECT => {
            let min_x = read_u32(reader, "span_min_x")?;
            let min_y = read_u32(reader, "span_min_y")?;
            let max_x = read_u32(reader, "span_max_x")?;
            let max_y = read_u32(reader, "span_max_y")?;
            let Some(window) = TerrainSampleWindow::new([min_x, min_y], [max_x, max_y]) else {
                return Err(TerrainError::SpanNotCanonical { key });
            };
            TerrainChangeSpan::Rect(window)
        }
        SPAN_RUNS => {
            let count = read_varint(reader, "run_count")?;
            // One run per sample is the widest honest run list, and the bound is
            // compared in `u64` so a huge declared count cannot wrap the limit.
            let limit = u64::from(grid) * u64::from(grid);
            if count > limit {
                return Err(TerrainError::SpanOutOfTile {
                    key,
                    span: TerrainChangeSpan::Runs(Vec::new()),
                });
            }
            let count = usize::try_from(count).map_err(|_| TerrainError::LengthOverflow)?;
            let mut runs = Vec::new();
            runs.try_reserve_exact(count)
                .map_err(|_| TerrainError::AllocationFailed)?;
            for _ in 0..count {
                let y = read_u32(reader, "run_y")?;
                let start = read_u32(reader, "run_start")?;
                let len = read_u32(reader, "run_len")?;
                let Some(run) = TerrainSampleRun::new(y, start, len) else {
                    return Err(TerrainError::SpanNotCanonical { key });
                };
                runs.push(run);
            }
            TerrainChangeSpan::Runs(runs)
        }
        other => return Err(TerrainError::UnsupportedKind(other)),
    };
    span.validate(key, grid)?;
    Ok(span)
}

/// Reads one varint and narrows it to `u32`.
fn read_u32(reader: &mut ByteReader<'_>, field: &'static str) -> Result<u32, TerrainError> {
    let value = read_varint(reader, field)?;
    u32::try_from(value).map_err(|_| TerrainError::IntegerOverflow { field })
}

/// One dimension of a [`TerrainBudget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainBudgetKind {
    /// Bytes of one frame.
    Message,
    /// Tile changes in one delta.
    Tiles,
    /// Height samples in one delta.
    Samples,
    /// Samples per tile edge.
    Grid,
    /// Chunks one delta body may be split into.
    Chunks,
}

impl TerrainBudgetKind {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::Tiles => "tiles",
            Self::Samples => "samples",
            Self::Grid => "grid",
            Self::Chunks => "chunks",
        }
    }
}

/// The largest share of a tile that may be patched before a full replacement
/// wins.
///
/// This is the "单 tile 增量 ≤ 全量 × 比例" rule. It is expressed as a *sample*
/// ratio, not a byte ratio, for a concrete reason: both records are per-sample
/// variable-length encodings, so byte cost is monotone in sample count, while
/// the byte size of the equivalent full record is unknown to the network layer
/// (it would need the authority's entire height image, which the delta does not
/// carry and must not speculate about).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainRatio {
    numerator: u32,
    denominator: u32,
}

impl TerrainRatio {
    /// The whole tile: any incremental span is allowed.
    pub const WHOLE: Self = Self::new(1, 1);

    /// Creates a ratio.
    pub const fn new(numerator: u32, denominator: u32) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// Returns the numerator.
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the denominator.
    pub const fn denominator(self) -> u32 {
        self.denominator
    }

    /// Validates that the ratio is a fraction in `(0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::InvalidRatio`] for a zero numerator or
    /// denominator, or a numerator larger than the denominator.
    pub const fn validate(self) -> Result<(), TerrainError> {
        if self.numerator == 0 || self.denominator == 0 || self.numerator > self.denominator {
            return Err(TerrainError::InvalidRatio);
        }
        Ok(())
    }

    /// Returns whether `changed` out of `total` stays inside the ratio.
    ///
    /// The comparison is done in `u128` so no legal input can overflow it.
    pub fn permits(self, changed: u64, total: u64) -> bool {
        u128::from(changed) * u128::from(self.denominator)
            <= u128::from(total) * u128::from(self.numerator)
    }
}

/// Fail-closed limits for terrain replication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainBudget {
    max_message_bytes: usize,
    max_tiles: usize,
    max_samples: usize,
    max_grid: u32,
    max_delta_ratio: TerrainRatio,
}

impl TerrainBudget {
    /// The budget a normal session uses: 64 KiB frames, at most a quarter of a
    /// tile patched before a full replacement takes over.
    pub const DEFAULT: Self = Self::new(64 * 1024, 1024, 1 << 20, 512, TerrainRatio::new(1, 4));

    /// The ceiling the transport codec accepts, used when a payload has already
    /// passed the transport's own bound.
    pub const TRANSPORT_CEILING: Self = Self::new(
        crate::wire::MAX_TRANSPORT_PAYLOAD,
        u16::MAX as usize,
        1 << 22,
        4096,
        TerrainRatio::WHOLE,
    );

    /// Creates a budget.
    pub const fn new(
        max_message_bytes: usize,
        max_tiles: usize,
        max_samples: usize,
        max_grid: u32,
        max_delta_ratio: TerrainRatio,
    ) -> Self {
        Self {
            max_message_bytes,
            max_tiles,
            max_samples,
            max_grid,
            max_delta_ratio,
        }
    }

    /// Returns the frame byte limit.
    pub const fn max_message_bytes(&self) -> usize {
        self.max_message_bytes
    }

    /// Returns the tile-count limit of one delta.
    pub const fn max_tiles(&self) -> usize {
        self.max_tiles
    }

    /// Returns the sample-count limit of one delta.
    pub const fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// Returns the samples-per-edge limit of one tile.
    pub const fn max_grid(&self) -> u32 {
        self.max_grid
    }

    /// Returns the increment-to-full sample ratio.
    pub const fn max_delta_ratio(&self) -> TerrainRatio {
        self.max_delta_ratio
    }

    /// Returns the same budget with a different ratio.
    pub const fn with_ratio(mut self, ratio: TerrainRatio) -> Self {
        self.max_delta_ratio = ratio;
        self
    }

    /// Rejects an unusable budget.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::EmptyBudget`] for the first zero dimension and
    /// [`TerrainError::MessageTooSmall`] when the message budget cannot hold the
    /// fixed frame overhead.
    pub fn validate(&self) -> Result<(), TerrainError> {
        for (kind, limit) in [
            (TerrainBudgetKind::Message, self.max_message_bytes),
            (TerrainBudgetKind::Tiles, self.max_tiles),
            (TerrainBudgetKind::Samples, self.max_samples),
            (TerrainBudgetKind::Grid, self.max_grid as usize),
        ] {
            if limit == 0 {
                return Err(TerrainError::EmptyBudget(kind));
            }
        }
        if self.max_message_bytes <= CHUNK_FRAME_OVERHEAD {
            return Err(TerrainError::MessageTooSmall {
                limit: self.max_message_bytes,
                minimum: CHUNK_FRAME_OVERHEAD + 1,
            });
        }
        self.max_delta_ratio.validate()?;
        Ok(())
    }

    /// Returns the body bytes one chunk can carry.
    fn chunk_payload_capacity(&self) -> Result<usize, TerrainError> {
        let capacity = self
            .max_message_bytes
            .checked_sub(CHUNK_FRAME_OVERHEAD)
            .ok_or(TerrainError::MessageTooSmall {
                limit: self.max_message_bytes,
                minimum: CHUNK_FRAME_OVERHEAD + 1,
            })?;
        if capacity == 0 {
            return Err(TerrainError::MessageTooSmall {
                limit: self.max_message_bytes,
                minimum: CHUNK_FRAME_OVERHEAD + 1,
            });
        }
        Ok(capacity)
    }

    /// Checks one tile change against the per-tile hard bounds.
    ///
    /// The span ratio is deliberately *not* checked here. A ratio violation is a
    /// bad sender decision, not a malformed message: refusing it on receive
    /// would turn "this increment could have been a full replacement" into a
    /// convergence failure for a receiver that can place the increment
    /// perfectly well. Senders use [`Self::check_increment_ratio`] and downgrade
    /// the tile instead.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::BudgetExceeded`] for a grid above
    /// [`Self::max_grid`] or a sample count above [`Self::max_samples`].
    pub fn check_change(&self, change: &TerrainTileChange) -> Result<(), TerrainError> {
        if change.grid() > self.max_grid {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Grid,
                limit: u64::from(self.max_grid),
                requested: u64::from(change.grid()),
            });
        }
        let samples = change.samples();
        if samples > self.max_samples as u64 {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Samples,
                limit: self.max_samples as u64,
                requested: samples,
            });
        }
        Ok(())
    }

    /// Checks the sender-side span ratio of one tile change.
    ///
    /// This is the "单 tile 增量 ≤ 全量 × 比例" rule: an increment that covers
    /// more than the ratio of a tile costs more than shipping the tile whole, so
    /// the sender should send the tile whole. A `full` change always passes —
    /// there is nothing cheaper to downgrade to.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::DeltaRatioExceeded`] for an increment above
    /// [`Self::max_delta_ratio`]. The caller's response is to downgrade that one
    /// tile, never to truncate the increment.
    pub fn check_increment_ratio(&self, change: &TerrainTileChange) -> Result<(), TerrainError> {
        if change.is_full() {
            return Ok(());
        }
        let changed = change.samples();
        let total = change.samples_per_tile();
        if self.max_delta_ratio.permits(changed, total) {
            return Ok(());
        }
        Err(TerrainError::DeltaRatioExceeded {
            key: change.key(),
            changed,
            total,
            ratio: self.max_delta_ratio,
        })
    }
}

/// A per-tile, versioned terrain geometry delta.
///
/// The delta is canonically ordered: tiles ascend by key and no key repeats, so
/// two encoders given the same tile set produce the same bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainDelta {
    base: u64,
    target: u64,
    tiles: Vec<TerrainTileChange>,
}

impl TerrainDelta {
    /// Creates a validated delta.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::InvalidVersionSpan`] when `target <= base` (the
    /// chunk framing requires a strictly increasing span),
    /// [`TerrainError::DuplicateTile`] / [`TerrainError::NotCanonicalTile`] for a
    /// non-canonical tile list, and every error [`TerrainTileChange::validate`]
    /// raises.
    pub fn new(
        base: u64,
        target: u64,
        tiles: Vec<TerrainTileChange>,
    ) -> Result<Self, TerrainError> {
        if target <= base {
            return Err(TerrainError::InvalidVersionSpan { base, target });
        }
        for pair in tiles.windows(2) {
            let [previous, current] = pair else {
                continue;
            };
            match previous.key().cmp(&current.key()) {
                core::cmp::Ordering::Less => {}
                core::cmp::Ordering::Equal => {
                    return Err(TerrainError::DuplicateTile(current.key()));
                }
                core::cmp::Ordering::Greater => {
                    return Err(TerrainError::NotCanonicalTile {
                        previous: previous.key(),
                        key: current.key(),
                    });
                }
            }
        }
        for tile in &tiles {
            tile.validate()?;
        }
        Ok(Self {
            base,
            target,
            tiles,
        })
    }

    /// Returns the generation the delta applies to.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Returns the generation the delta produces.
    pub const fn target(&self) -> u64 {
        self.target
    }

    /// Returns the tile changes in canonical order.
    pub fn tiles(&self) -> &[TerrainTileChange] {
        &self.tiles
    }

    /// Returns how many tiles the delta touches.
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Returns how many samples the delta carries.
    pub fn samples(&self) -> u64 {
        self.tiles.iter().map(TerrainTileChange::samples).sum()
    }

    /// Returns whether the delta carries any tile.
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Validates the delta against a budget.
    ///
    /// # Errors
    ///
    /// Returns the budget's own error plus [`TerrainError::BudgetExceeded`] for
    /// too many tiles or samples and [`TerrainError::MessageTooLarge`] when the
    /// encoded body does not fit the message budget.
    pub fn validate(&self, budget: &TerrainBudget) -> Result<(), TerrainError> {
        budget.validate()?;
        if self.tiles.len() > budget.max_tiles() {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Tiles,
                limit: budget.max_tiles() as u64,
                requested: self.tiles.len() as u64,
            });
        }
        let samples = self.samples();
        if samples > budget.max_samples() as u64 {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Samples,
                limit: budget.max_samples() as u64,
                requested: samples,
            });
        }
        for tile in &self.tiles {
            budget.check_change(tile)?;
        }
        let bytes = self.body_len()?;
        if bytes > budget.max_message_bytes() {
            return Err(TerrainError::MessageTooLarge {
                bytes,
                limit: budget.max_message_bytes(),
            });
        }
        Ok(())
    }

    /// Returns the exact encoded body length.
    pub fn body_len(&self) -> Result<usize, TerrainError> {
        if self.tiles.len() > u16::MAX as usize {
            return Err(TerrainError::LengthOverflow);
        }
        let mut total = BODY_COUNT_BYTES;
        for tile in &self.tiles {
            total = total
                .checked_add(tile.encoded_len())
                .ok_or(TerrainError::LengthOverflow)?;
        }
        Ok(total)
    }

    /// Encodes the canonical body.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::LengthOverflow`] when the tile count cannot be
    /// declared and [`TerrainError::AllocationFailed`] when the body cannot be
    /// allocated.
    pub fn encode_body(&self) -> Result<Vec<u8>, TerrainError> {
        let capacity = self.body_len()?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|_| TerrainError::AllocationFailed)?;
        let count = u16::try_from(self.tiles.len()).map_err(|_| TerrainError::LengthOverflow)?;
        put_u16(&mut bytes, count);
        for tile in &self.tiles {
            tile.write(&mut bytes)?;
        }
        Ok(bytes)
    }

    /// Decodes one body against a declared generation span.
    ///
    /// # Errors
    ///
    /// Returns an explicit error for every malformed body, including a
    /// non-minimal integer, a sample count above the budget, and a body with
    /// trailing bytes.
    pub fn decode_body(
        body: &[u8],
        base: u64,
        target: u64,
        budget: &TerrainBudget,
    ) -> Result<Self, TerrainError> {
        budget.validate()?;
        let mut reader = ByteReader::new(body);
        let count = reader.u16()?;
        if usize::from(count) > budget.max_tiles() {
            return Err(TerrainError::BudgetExceeded {
                kind: TerrainBudgetKind::Tiles,
                limit: budget.max_tiles() as u64,
                requested: u64::from(count),
            });
        }
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(usize::from(count))
            .map_err(|_| TerrainError::AllocationFailed)?;
        let mut samples = 0_u64;
        for _ in 0..count {
            let change = TerrainTileChange::read(&mut reader, budget)?;
            samples = samples
                .checked_add(change.samples())
                .ok_or(TerrainError::LengthOverflow)?;
            if samples > budget.max_samples() as u64 {
                return Err(TerrainError::BudgetExceeded {
                    kind: TerrainBudgetKind::Samples,
                    limit: budget.max_samples() as u64,
                    requested: samples,
                });
            }
            tiles.push(change);
        }
        reader.finish()?;
        Self::new(base, target, tiles)
    }

    /// Splits the delta into framed chunks.
    ///
    /// # Errors
    ///
    /// Returns the budget's own error, [`TerrainError::InvalidChunkCount`] when
    /// the body needs more than [`MAX_TERRAIN_CHUNKS`] chunks, and the framing
    /// errors from [`crate::delta_common::encode_chunk`].
    pub fn encode_frames(
        &self,
        budget: &TerrainBudget,
        max_chunk_body: usize,
    ) -> Result<Vec<Vec<u8>>, TerrainError> {
        self.validate(budget)?;
        // An empty delta has nothing to replicate; returning no frame is the
        // difference between "quiet tick" and "one chunk that says nothing".
        if self.tiles.is_empty() {
            return Ok(Vec::new());
        }
        let body = self.encode_body()?;
        let capacity = budget.chunk_payload_capacity()?.min(max_chunk_body.max(1));
        let total = body.len().div_ceil(capacity);
        let total = u16::try_from(total).map_err(|_| TerrainError::LengthOverflow)?;
        if total == 0 || total > MAX_TERRAIN_CHUNKS {
            return Err(TerrainError::InvalidChunkCount(total));
        }
        let body_checksum = checksum32(&body);
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(usize::from(total))
            .map_err(|_| TerrainError::AllocationFailed)?;
        for (offset, payload) in body.chunks(capacity).enumerate() {
            let index = u16::try_from(offset + 1).map_err(|_| TerrainError::LengthOverflow)?;
            let frame = delta_common::encode_chunk(
                &ENVELOPE,
                ChunkFrameHeader {
                    version: TERRAIN_PROTOCOL_VERSION,
                    base: self.base,
                    target: self.target,
                    total,
                    index,
                    body_bytes: body.len(),
                    body_checksum,
                    payload,
                },
                MAX_TERRAIN_CHUNKS,
            )?;
            frames.push(frame);
        }
        Ok(frames)
    }
}

/// One numbered chunk of a terrain delta body.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainDeltaChunk {
    format: BodyFormat,
    base: u64,
    target: u64,
    index: u16,
    total: u16,
    body_bytes: u32,
    body_checksum: u32,
    payload: Vec<u8>,
}

impl TerrainDeltaChunk {
    /// Creates a chunk.
    pub fn new(
        base: u64,
        target: u64,
        index: u16,
        total: u16,
        body_bytes: u32,
        body_checksum: u32,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            format: BodyFormat::from_protocol_version(TERRAIN_PROTOCOL_VERSION)
                .unwrap_or(BodyFormat::Raw),
            base,
            target,
            index,
            total,
            body_bytes,
            body_checksum,
            payload,
        }
    }

    /// Returns the same chunk tagged with another body format.
    pub const fn with_format(mut self, format: BodyFormat) -> Self {
        self.format = format;
        self
    }

    /// Returns the body format this chunk carries.
    pub const fn format(&self) -> BodyFormat {
        self.format
    }

    /// Returns the generation the body applies to.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Returns the generation the body produces.
    pub const fn target(&self) -> u64 {
        self.target
    }

    /// Returns the one-based index of this chunk.
    pub const fn index(&self) -> u16 {
        self.index
    }

    /// Returns how many chunks the body is split into.
    pub const fn total(&self) -> u16 {
        self.total
    }

    /// Returns the declared reassembled body length.
    pub const fn body_bytes(&self) -> u32 {
        self.body_bytes
    }

    /// Returns the declared checksum of the reassembled body.
    pub const fn body_checksum(&self) -> u32 {
        self.body_checksum
    }

    /// Returns the chunk payload.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

/// A receiver's request to re-send named tiles in full.
///
/// This is the explicit recovery path the old protocol lacked: a client that
/// detects a tile version mismatch names *those tiles*, and the authority answers
/// with full replacements for exactly them. Everything else keeps flowing as
/// increments — the scene is never re-synced because three tiles drifted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainResyncRequest {
    have: u64,
    tiles: Vec<TerrainTileKey>,
}

impl TerrainResyncRequest {
    /// Creates a request for the named tiles, in canonical order.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::DuplicateTile`] or
    /// [`TerrainError::NotCanonicalTile`] for a non-canonical tile list.
    pub fn new(have: u64, tiles: Vec<TerrainTileKey>) -> Result<Self, TerrainError> {
        for pair in tiles.windows(2) {
            let [previous, current] = pair else {
                continue;
            };
            match previous.cmp(current) {
                core::cmp::Ordering::Less => {}
                core::cmp::Ordering::Equal => return Err(TerrainError::DuplicateTile(*current)),
                core::cmp::Ordering::Greater => {
                    return Err(TerrainError::NotCanonicalTile {
                        previous: *previous,
                        key: *current,
                    });
                }
            }
        }
        Ok(Self { have, tiles })
    }

    /// Creates a request that asks for the whole held scene to be re-synced.
    pub const fn all(have: u64) -> Self {
        Self {
            have,
            tiles: Vec::new(),
        }
    }

    /// Returns the global generation the receiver holds.
    pub const fn have(&self) -> u64 {
        self.have
    }

    /// Returns the tiles the receiver wants in full.
    pub fn tiles(&self) -> &[TerrainTileKey] {
        &self.tiles
    }

    /// Returns whether the request names no tile, meaning "every tile I track".
    pub fn is_all(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Returns whether the request names `key`.
    pub fn contains(&self, key: TerrainTileKey) -> bool {
        self.tiles.binary_search(&key).is_ok()
    }

    /// Returns the exact encoded frame length.
    pub fn encoded_len(&self) -> usize {
        TERRAIN_RESYNC_OVERHEAD + self.tiles.len() * TERRAIN_TILE_KEY_BYTES
    }
}

/// One terrain frame: a chunked delta or a resync request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainFrame {
    /// One chunk of a terrain geometry delta.
    DeltaChunk(TerrainDeltaChunk),
    /// A receiver's request for full replacements of named tiles.
    ResyncRequest(TerrainResyncRequest),
}

impl TerrainFrame {
    /// Returns the chunk, when this frame is a chunk.
    pub fn chunk(&self) -> Option<&TerrainDeltaChunk> {
        match self {
            Self::DeltaChunk(chunk) => Some(chunk),
            Self::ResyncRequest(_) => None,
        }
    }

    /// Returns the request, when this frame is a request.
    pub fn resync_request(&self) -> Option<&TerrainResyncRequest> {
        match self {
            Self::DeltaChunk(_) => None,
            Self::ResyncRequest(request) => Some(request),
        }
    }
}

/// Encodes one terrain frame.
///
/// # Errors
///
/// Returns the budget's own error and every framing error the shared chunk
/// encoder raises.
pub fn encode_frame(frame: &TerrainFrame, budget: &TerrainBudget) -> Result<Vec<u8>, TerrainError> {
    budget.validate()?;
    let bytes = match frame {
        TerrainFrame::DeltaChunk(chunk) => {
            if chunk.total() == 0 || chunk.total() > MAX_TERRAIN_CHUNKS {
                return Err(TerrainError::InvalidChunkCount(chunk.total()));
            }
            delta_common::encode_chunk(
                &ENVELOPE,
                ChunkFrameHeader {
                    version: chunk.format().version(),
                    base: chunk.base(),
                    target: chunk.target(),
                    total: chunk.total(),
                    index: chunk.index(),
                    body_bytes: chunk.body_bytes() as usize,
                    body_checksum: chunk.body_checksum(),
                    payload: chunk.payload(),
                },
                MAX_TERRAIN_CHUNKS,
            )?
        }
        TerrainFrame::ResyncRequest(request) => {
            if request.tiles().len() > budget.max_tiles() {
                return Err(TerrainError::BudgetExceeded {
                    kind: TerrainBudgetKind::Tiles,
                    limit: budget.max_tiles() as u64,
                    requested: request.tiles().len() as u64,
                });
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(request.encoded_len())
                .map_err(|_| TerrainError::AllocationFailed)?;
            bytes.extend_from_slice(&MAGIC);
            bytes.push(TERRAIN_PROTOCOL_VERSION);
            bytes.push(KIND_RESYNC_REQUEST);
            put_u64(&mut bytes, request.have());
            let count =
                u16::try_from(request.tiles().len()).map_err(|_| TerrainError::LengthOverflow)?;
            put_u16(&mut bytes, count);
            for key in request.tiles() {
                key.write(&mut bytes);
            }
            let checksum = checksum32(&bytes);
            put_u32(&mut bytes, checksum);
            bytes
        }
    };
    if bytes.len() > budget.max_message_bytes() {
        return Err(TerrainError::MessageTooLarge {
            bytes: bytes.len(),
            limit: budget.max_message_bytes(),
        });
    }
    Ok(bytes)
}

/// Decodes one terrain frame.
///
/// # Errors
///
/// Returns an explicit error for every malformed frame: wrong marker, version,
/// kind, length, chunk position, or trailing checksum.
pub fn decode_frame(bytes: &[u8], budget: &TerrainBudget) -> Result<TerrainFrame, TerrainError> {
    budget.validate()?;
    if bytes.len() > budget.max_message_bytes() {
        return Err(TerrainError::MessageTooLarge {
            bytes: bytes.len(),
            limit: budget.max_message_bytes(),
        });
    }
    if bytes.len() < 6 {
        return Err(TerrainError::UnexpectedEof);
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != MAGIC {
        return Err(TerrainError::InvalidMagic(magic));
    }
    if !ENVELOPE.accepts(bytes[4]) {
        return Err(TerrainError::UnsupportedVersion(bytes[4]));
    }
    match bytes[5] {
        KIND_DELTA_CHUNK => match delta_common::decode_frame(
            &ENVELOPE,
            bytes,
            budget.max_message_bytes(),
            MAX_TERRAIN_CHUNKS,
        )? {
            SharedFrame::Chunk(chunk) => {
                let Some(format) = BodyFormat::from_protocol_version(chunk.version) else {
                    return Err(TerrainError::UnsupportedVersion(chunk.version));
                };
                let body_bytes =
                    u32::try_from(chunk.body_bytes).map_err(|_| TerrainError::LengthOverflow)?;
                Ok(TerrainFrame::DeltaChunk(TerrainDeltaChunk {
                    format,
                    base: chunk.base,
                    target: chunk.target,
                    index: chunk.index,
                    total: chunk.total,
                    body_bytes,
                    body_checksum: chunk.body_checksum,
                    payload: chunk.payload,
                }))
            }
            SharedFrame::Resync { .. } => Err(TerrainError::UnsupportedKind(bytes[5])),
        },
        KIND_RESYNC_REQUEST => {
            decode_resync_request(bytes, budget).map(TerrainFrame::ResyncRequest)
        }
        other => Err(TerrainError::UnsupportedKind(other)),
    }
}

/// Decodes a terrain resync request frame.
fn decode_resync_request(
    bytes: &[u8],
    budget: &TerrainBudget,
) -> Result<TerrainResyncRequest, TerrainError> {
    if bytes.len() < TERRAIN_RESYNC_OVERHEAD {
        return Err(TerrainError::UnexpectedEof);
    }
    let trailer = bytes.len() - 4;
    let expected = u32::from_le_bytes(
        bytes[trailer..]
            .try_into()
            .map_err(|_| TerrainError::InvalidLength)?,
    );
    let actual = checksum32(&bytes[..trailer]);
    if expected != actual {
        return Err(TerrainError::ChunkChecksumMismatch { expected, actual });
    }
    let mut reader = ByteReader::new(&bytes[6..trailer]);
    let have = reader.u64()?;
    let count = reader.u16()?;
    if usize::from(count) > budget.max_tiles() {
        return Err(TerrainError::BudgetExceeded {
            kind: TerrainBudgetKind::Tiles,
            limit: budget.max_tiles() as u64,
            requested: u64::from(count),
        });
    }
    let expected_len = TERRAIN_RESYNC_OVERHEAD + usize::from(count) * TERRAIN_TILE_KEY_BYTES;
    if bytes.len() != expected_len {
        return Err(TerrainError::InvalidLength);
    }
    let mut tiles = Vec::new();
    tiles
        .try_reserve_exact(usize::from(count))
        .map_err(|_| TerrainError::AllocationFailed)?;
    for _ in 0..count {
        tiles.push(TerrainTileKey::read(&mut reader)?);
    }
    reader.finish()?;
    TerrainResyncRequest::new(have, tiles)
}

/// Result of handing one chunk to a [`TerrainChunkAssembler`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerrainAssembly {
    /// More chunks are still outstanding.
    NeedMore {
        /// Chunks accepted so far.
        received: usize,
        /// Chunks the body declares.
        total: usize,
        /// The one-based indices still missing, ascending.
        missing: Vec<u16>,
    },
    /// The chunk was already present with the same bytes.
    Duplicate {
        /// The one-based index that repeated.
        index: u16,
    },
    /// The body is complete and decoded.
    Complete(TerrainDelta),
}

/// Reassembles one terrain delta from its numbered chunks.
#[derive(Debug)]
pub struct TerrainChunkAssembler {
    budget: TerrainBudget,
    buffer: ChunkBuffer,
}

impl TerrainChunkAssembler {
    /// Creates an assembler with no chunks.
    ///
    /// # Errors
    ///
    /// Returns the budget's own error for an unusable budget.
    pub fn new(budget: TerrainBudget) -> Result<Self, TerrainError> {
        budget.validate()?;
        Ok(Self {
            budget,
            buffer: ChunkBuffer::new(),
        })
    }

    /// Returns the budget this assembler enforces.
    pub const fn budget(&self) -> &TerrainBudget {
        &self.budget
    }

    /// Returns how many chunks have been accepted.
    pub fn received(&self) -> usize {
        self.buffer.received()
    }

    /// Returns the one-based indices still missing.
    pub fn missing(&self) -> Vec<u16> {
        self.buffer.missing()
    }

    /// Accepts one chunk.
    ///
    /// # Errors
    ///
    /// Returns every framing error the shared buffer raises, plus
    /// [`TerrainError::UnexpectedEof`] when a body finishes short.
    pub fn push(&mut self, chunk: &TerrainDeltaChunk) -> Result<TerrainAssembly, TerrainError> {
        let key = ChunkHeaderKey {
            version: chunk.format().version(),
            base: chunk.base(),
            target: chunk.target(),
            total: chunk.total(),
            body_bytes: chunk.body_bytes() as usize,
            body_checksum: chunk.body_checksum(),
        };
        let outcome = self.buffer.accept(
            key,
            chunk.index(),
            chunk.payload(),
            self.budget.max_message_bytes(),
        )?;
        match outcome {
            ChunkAccept::NeedMore => Ok(TerrainAssembly::NeedMore {
                received: self.buffer.received(),
                total: usize::from(chunk.total()),
                missing: self.buffer.missing(),
            }),
            ChunkAccept::Duplicate { index } => Ok(TerrainAssembly::Duplicate { index }),
            ChunkAccept::Complete => {
                let body = self.buffer.assemble()?;
                let delta =
                    TerrainDelta::decode_body(&body, chunk.base(), chunk.target(), &self.budget)?;
                self.buffer.reset();
                Ok(TerrainAssembly::Complete(delta))
            }
        }
    }

    /// Drops the partial body and starts over.
    pub fn reset(&mut self) {
        self.buffer.reset();
    }
}

/// The decision for one tile under the per-tile version gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainTileGate {
    /// The change applies.
    Apply,
    /// The receiver already holds this exact revision; nothing to do.
    AlreadyCurrent,
    /// The receiver holds a *newer* revision than the change produces.
    Stale {
        /// What the receiver holds.
        held: TerrainTileVersion,
        /// What the change would produce.
        target: TerrainTileVersion,
    },
    /// The receiver cannot apply an increment and must ask for a full tile.
    RequiresFull {
        /// What the receiver holds, or `None` when it holds nothing.
        held: Option<TerrainTileVersion>,
        /// The base version the increment needs.
        base: TerrainTileVersion,
    },
}

impl TerrainTileGate {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Apply => "apply",
            Self::AlreadyCurrent => "already_current",
            Self::Stale { .. } => "stale",
            Self::RequiresFull { .. } => "requires_full",
        }
    }

    /// Returns whether the change can be applied.
    pub const fn is_applicable(self) -> bool {
        matches!(self, Self::Apply | Self::AlreadyCurrent)
    }
}

/// Decides one tile under the per-tile version gate.
///
/// The order of the branches is the whole rule:
///
/// 1. `held == target` — a replay of a change already applied. Idempotent, not
///    an error: a reliable session may hand the same chunk over twice.
/// 2. `held > target` — the receiver is ahead. Refuse, because rolling a tile
///    backwards would diverge from the authority on bytes, not just on timing.
/// 3. `base` empty — a full replacement, which applies from any older state
///    (including "nothing held").
/// 4. `held == base` — the increment's base matches; apply.
/// 5. otherwise — the increment cannot be placed; the receiver must ask for a
///    full replacement of this tile.
pub fn gate_tile(
    held: Option<TerrainTileVersion>,
    base: TerrainTileVersion,
    target: TerrainTileVersion,
) -> TerrainTileGate {
    if let Some(held) = held {
        if held == target {
            return TerrainTileGate::AlreadyCurrent;
        }
        if held > target {
            return TerrainTileGate::Stale { held, target };
        }
    }
    if base.is_empty() {
        return TerrainTileGate::Apply;
    }
    if held == Some(base) {
        TerrainTileGate::Apply
    } else {
        TerrainTileGate::RequiresFull { held, base }
    }
}

/// One tile the receiver holds.
#[derive(Clone, Debug, Eq, PartialEq)]
struct HeldTile {
    grid: u32,
    version: TerrainTileVersion,
    heights: Vec<i64>,
}

/// A receiver's terrain geometry state: one height field per tile.
///
/// The map is a [`BTreeMap`], so iteration is sorted by tile key and the state
/// has no iteration-order dependence to leak into encoding or diagnostics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainState {
    budget: TerrainBudget,
    tiles: BTreeMap<TerrainTileKey, HeldTile>,
}

impl TerrainState {
    /// Creates an empty receiver state.
    ///
    /// # Errors
    ///
    /// Returns the budget's own error for an unusable budget.
    pub fn new(budget: TerrainBudget) -> Result<Self, TerrainError> {
        budget.validate()?;
        Ok(Self {
            budget,
            tiles: BTreeMap::new(),
        })
    }

    /// Returns the budget this state enforces.
    pub const fn budget(&self) -> &TerrainBudget {
        &self.budget
    }

    /// Returns the tracked tile keys in ascending order.
    pub fn tiles(&self) -> impl Iterator<Item = TerrainTileKey> + '_ {
        self.tiles.keys().copied()
    }

    /// Returns how many tiles are held.
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Returns whether the state holds `key`.
    pub fn contains(&self, key: TerrainTileKey) -> bool {
        self.tiles.contains_key(&key)
    }

    /// Returns the held revision of `key`.
    pub fn version(&self, key: TerrainTileKey) -> Option<TerrainTileVersion> {
        self.tiles.get(&key).map(|tile| tile.version)
    }

    /// Returns the held sample grid of `key`.
    pub fn grid(&self, key: TerrainTileKey) -> Option<u32> {
        self.tiles.get(&key).map(|tile| tile.grid)
    }

    /// Returns the held heights of `key`.
    pub fn heights(&self, key: TerrainTileKey) -> Option<&[i64]> {
        self.tiles.get(&key).map(|tile| tile.heights.as_slice())
    }

    /// Returns one held height sample.
    pub fn height_mm(&self, key: TerrainTileKey, index: [u32; 2]) -> Option<i64> {
        let tile = self.tiles.get(&key)?;
        if index[0] >= tile.grid || index[1] >= tile.grid {
            return None;
        }
        let position =
            usize::try_from(u64::from(index[1]) * u64::from(tile.grid) + u64::from(index[0]))
                .ok()?;
        tile.heights.get(position).copied()
    }

    /// Returns an order-independent fingerprint of the whole state.
    ///
    /// Two states with the same tiles, versions, and heights have the same
    /// fingerprint; the hash is built in ascending tile order so it does not
    /// depend on insertion order either.
    pub fn fingerprint(&self) -> u64 {
        let mut hasher = Fingerprint::new();
        hasher.write_u64(self.tiles.len() as u64);
        for (key, tile) in &self.tiles {
            hasher.write_u8(key.face());
            hasher.write_u8(key.level());
            hasher.write_u32(key.x());
            hasher.write_u32(key.y());
            hasher.write_u32(tile.grid);
            hasher.write_u64(tile.version.get());
            for height in &tile.heights {
                hasher.write_i64(*height);
            }
        }
        hasher.finish()
    }

    /// Returns the gate decision for one tile change.
    pub fn gate(&self, change: &TerrainTileChange) -> TerrainTileGate {
        gate_tile(
            self.version(change.key()),
            change.base_version(),
            change.target_version(),
        )
    }

    /// Applies one delta atomically.
    ///
    /// Every tile is validated and computed into a staging vector first; the map
    /// is only mutated after the last tile succeeds. A refusal, a grid mismatch,
    /// or an arithmetic overflow therefore leaves the state unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainError::TileRefused`] when any tile is
    /// [`TerrainTileGate::Stale`] or [`TerrainTileGate::RequiresFull`], so the
    /// whole delta is refused rather than half-applied. Returns
    /// [`TerrainError::GridMismatch`] when an increment targets a tile held at a
    /// different sample grid, [`TerrainError::HeightOverflow`] when a delta
    /// overflows the height it is added to, and the budget errors from
    /// [`TerrainDelta::validate`].
    pub fn apply(&mut self, delta: &TerrainDelta) -> Result<TerrainApplyReport, TerrainError> {
        delta.validate(&self.budget)?;
        let mut staged: Vec<(TerrainTileKey, HeldTile)> = Vec::new();
        staged
            .try_reserve_exact(delta.tile_count())
            .map_err(|_| TerrainError::AllocationFailed)?;
        let mut unchanged = 0_usize;
        let mut samples = 0_u64;
        for change in delta.tiles() {
            match self.gate(change) {
                TerrainTileGate::AlreadyCurrent => {
                    unchanged += 1;
                }
                gate @ (TerrainTileGate::Stale { .. } | TerrainTileGate::RequiresFull { .. }) => {
                    return Err(TerrainError::TileRefused {
                        key: change.key(),
                        gate,
                    });
                }
                TerrainTileGate::Apply => {
                    staged.push((change.key(), self.stage(change)?));
                    samples += change.samples();
                }
            }
        }
        let applied = staged.len();
        for (key, tile) in staged {
            self.tiles.insert(key, tile);
        }
        Ok(TerrainApplyReport {
            applied,
            unchanged,
            samples,
        })
    }

    /// Computes the tile a change produces without touching the state.
    fn stage(&self, change: &TerrainTileChange) -> Result<HeldTile, TerrainError> {
        let key = change.key();
        let target = change.target_version();
        let grid = change.grid();
        if change.is_full() {
            return Ok(HeldTile {
                grid,
                version: target,
                heights: change.values().to_vec(),
            });
        }
        let Some(current) = self.tiles.get(&key) else {
            return Err(TerrainError::TileRefused {
                key,
                gate: TerrainTileGate::RequiresFull {
                    held: None,
                    base: change.base_version(),
                },
            });
        };
        if current.grid != grid {
            return Err(TerrainError::GridMismatch {
                key,
                held: current.grid,
                change: grid,
            });
        }
        let mut heights = current.heights.clone();
        change.span().visit(|ordinal, index| {
            let position =
                usize::try_from(u64::from(index[1]) * u64::from(grid) + u64::from(index[0]))
                    .map_err(|_| TerrainError::LengthOverflow)?;
            let Some(height) = heights.get_mut(position) else {
                return Err(TerrainError::SpanOutOfTile {
                    key,
                    span: change.span().clone(),
                });
            };
            let Some(delta) = change.values().get(ordinal) else {
                return Err(TerrainError::InvalidSampleCount {
                    declared: change.values().len(),
                    expected: ordinal + 1,
                });
            };
            let current = *height;
            let Some(next) = current.checked_add(*delta) else {
                return Err(TerrainError::HeightOverflow {
                    key,
                    index,
                    current,
                    delta: *delta,
                });
            };
            *height = next;
            Ok(())
        })?;
        Ok(HeldTile {
            grid,
            version: target,
            heights,
        })
    }
}

/// What one atomic apply changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainApplyReport {
    applied: usize,
    unchanged: usize,
    samples: u64,
}

impl TerrainApplyReport {
    /// Returns how many tiles were written.
    pub const fn applied(self) -> usize {
        self.applied
    }

    /// Returns how many tiles were already at the target revision.
    pub const fn unchanged(self) -> usize {
        self.unchanged
    }

    /// Returns how many samples were written.
    pub const fn samples(self) -> u64 {
        self.samples
    }

    /// Returns whether the delta changed nothing.
    pub const fn is_noop(self) -> bool {
        self.applied == 0
    }
}

/// A tiny deterministic fingerprint hasher (FNV-1a over 64 bits).
///
/// `core::hash::Hasher` would be equally deterministic, but a local
/// implementation keeps the fingerprint stable if the standard library ever
/// changes its default hasher, and costs twelve lines.
struct Fingerprint {
    state: u64,
}

impl Fingerprint {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self {
            state: Self::OFFSET,
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.state ^= u64::from(value);
        self.state = self.state.wrapping_mul(Self::PRIME);
    }

    fn write_u32(&mut self, value: u32) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.write_u8(byte);
        }
    }

    fn write_i64(&mut self, value: i64) {
        self.write_u64(value as u64);
    }

    const fn finish(self) -> u64 {
        self.state
    }
}

/// One tick of terrain frames that the driver should send.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainTick {
    frames: Vec<Vec<u8>>,
    class: ResponseClass,
    downgraded: Vec<TerrainTileKey>,
    skipped: Vec<TerrainTileKey>,
    samples: u64,
    bytes: usize,
}

impl TerrainTick {
    /// Returns the encoded frames to push onto this tick's outgoing queue.
    pub fn frames(&self) -> &[Vec<u8>] {
        &self.frames
    }

    /// Returns the amplification class these frames were charged to.
    pub const fn class(&self) -> ResponseClass {
        self.class
    }

    /// Returns the tiles whose increment was over ratio and must go out as a
    /// full replacement instead.
    pub fn downgraded(&self) -> &[TerrainTileKey] {
        &self.downgraded
    }

    /// Returns the tiles that were skipped because the receiver is already at
    /// the delta's target revision.
    pub fn skipped(&self) -> &[TerrainTileKey] {
        &self.skipped
    }

    /// Returns how many samples the tick carries.
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    /// Returns the total encoded bytes of the tick.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Returns whether the tick has nothing to send.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

/// Server-side planner that turns an authority delta into one tick of frames.
///
/// This is the seam the session frame loop uses; it deliberately owns no timer
/// and no queue. Each tick the driver calls
/// [`Self::plan_tick`] with the pending authority delta and the connection's
/// [`AmplificationGuard`], pushes [`TerrainTick::frames`] onto the outgoing
/// queue, and feeds [`TerrainTick::downgraded`] back to the authority, which
/// answers with full replacements for exactly those tiles.
///
/// The planner keeps its *belief* about what the receiver holds. That belief is
/// what lets a tick skip work: a tile already at the delta's target costs
/// nothing to send, so it is dropped from the tick instead of being re-sent as a
/// redundant patch of zero deltas.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerrainTickPlanner {
    budget: TerrainBudget,
    held: BTreeMap<TerrainTileKey, TerrainTileVersion>,
}

impl TerrainTickPlanner {
    /// Creates a planner with an empty belief.
    ///
    /// # Errors
    ///
    /// Returns the budget's own error for an unusable budget.
    pub fn new(budget: TerrainBudget) -> Result<Self, TerrainError> {
        budget.validate()?;
        Ok(Self {
            budget,
            held: BTreeMap::new(),
        })
    }

    /// Returns the budget this planner enforces.
    pub const fn budget(&self) -> &TerrainBudget {
        &self.budget
    }

    /// Returns the believed held revision of `key`.
    pub fn held_version(&self, key: TerrainTileKey) -> Option<TerrainTileVersion> {
        self.held.get(&key).copied()
    }

    /// Records that the receiver now holds `key` at `version`.
    pub fn set_held_version(&mut self, key: TerrainTileKey, version: TerrainTileVersion) {
        if version.is_empty() {
            self.held.remove(&key);
        } else {
            self.held.insert(key, version);
        }
    }

    /// Advances the belief to what `delta` produces.
    ///
    /// Call this after the tick's frames have been accepted by the transport, or
    /// after an acknowledgement — never before, or a lost tick is never retried.
    pub fn note_delivered(&mut self, delta: &TerrainDelta) {
        for change in delta.tiles() {
            self.set_held_version(change.key(), change.target_version());
        }
    }

    /// Forgets every believed revision.
    pub fn reset(&mut self) {
        self.held.clear();
    }

    /// Records a receiver's resync request in the class ledger.
    ///
    /// The inbound request is what earns reply credit under
    /// [`ResponseClass::Resync`]; this helper encodes the request first so the
    /// credit is derived from the bytes actually on the wire.
    ///
    /// # Errors
    ///
    /// Returns the frame encoding errors from [`encode_frame`] and the ledger's
    /// own error.
    pub fn note_request(
        &self,
        request: &TerrainResyncRequest,
        guard: &mut AmplificationGuard,
    ) -> Result<usize, TerrainError> {
        let frame = encode_frame(&TerrainFrame::ResyncRequest(request.clone()), &self.budget)?;
        Ok(guard.note_request(ResponseClass::Resync, frame.len())?)
    }

    /// Returns the amplification class a delta's reply belongs to.
    ///
    /// A reply that installs at least one whole tile *is* a resync, so it is
    /// charged to [`ResponseClass::Resync`]; a reply that only patches tiles in
    /// place is bulk chunk delivery and is charged to
    /// [`ResponseClass::ChunkRetransmit`]. Both are existing classes: terrain
    /// must not open a fourth one to escape a budget that already covers it.
    pub fn class_for(delta: &TerrainDelta) -> ResponseClass {
        if delta.tiles().iter().any(TerrainTileChange::is_full) {
            ResponseClass::Resync
        } else {
            ResponseClass::ChunkRetransmit
        }
    }

    /// Plans one tick of terrain frames.
    ///
    /// Steps, in order: drop tiles the receiver already holds at the target,
    /// downgrade increments over [`TerrainBudget::max_delta_ratio`], encode the
    /// remainder as chunks, then charge the result to the class ledger. A ledger
    /// refusal is returned as [`TerrainError::Amplification`] — the whole reply
    /// is refused rather than truncated, matching the ledger's own invariant.
    ///
    /// # Errors
    ///
    /// Returns the budget errors from [`TerrainDelta::validate`], the framing
    /// errors from [`TerrainDelta::encode_frames`], and
    /// [`TerrainError::Amplification`] when the ledger refuses the reply.
    pub fn plan_tick(
        &self,
        delta: &TerrainDelta,
        guard: &mut AmplificationGuard,
    ) -> Result<TerrainTick, TerrainError> {
        delta.validate(&self.budget)?;
        let mut keep: Vec<TerrainTileChange> = Vec::new();
        keep.try_reserve_exact(delta.tile_count())
            .map_err(|_| TerrainError::AllocationFailed)?;
        let mut downgraded = Vec::new();
        let mut skipped = Vec::new();
        for change in delta.tiles() {
            match self.held.get(&change.key()).copied() {
                Some(held) if held == change.target_version() => {
                    skipped.push(change.key());
                    continue;
                }
                Some(held) if held > change.target_version() => {
                    skipped.push(change.key());
                    continue;
                }
                _ => {}
            }
            if self.budget.check_increment_ratio(change).is_err() {
                downgraded.push(change.key());
                continue;
            }
            keep.push(change.clone());
        }
        if keep.is_empty() {
            return Ok(TerrainTick {
                frames: Vec::new(),
                class: Self::class_for(delta),
                downgraded,
                skipped,
                samples: 0,
                bytes: 0,
            });
        }
        let filtered = TerrainDelta::new(delta.base(), delta.target(), keep)?;
        // The class is computed from what is actually sent, not from what was
        // offered: a skipped full replacement must not charge the reply to the
        // resync budget when the wire only carries increments.
        let class = Self::class_for(&filtered);
        let samples = filtered.samples();
        let frames = filtered.encode_frames(&self.budget, self.budget.max_message_bytes())?;
        let bytes = frames.iter().map(Vec::len).sum::<usize>();
        guard.admit(class, bytes)?;
        Ok(TerrainTick {
            frames,
            class,
            downgraded,
            skipped,
            samples,
            bytes,
        })
    }
}

#[cfg(test)]
#[path = "../text/unit/terrain_delta_tests.rs"]
mod terrain_delta_tests;
