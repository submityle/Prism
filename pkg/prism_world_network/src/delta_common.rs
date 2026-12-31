//! Shared delta-replication skeleton for the two world replication protocols.
//!
//! The world network replicates two different things with the same shape: a
//! *resident set* ([`crate::residency_delta`]) and a *scene tree set*
//! ([`crate::scene_tree_delta`]). Both stream an incremental, versioned,
//! canonically ordered delta as numbered chunks over the session seam, both gate
//! a receiver by generation before applying anything, and both fail closed on
//! malformed input.
//!
//! # Extraction boundary
//!
//! What lives here is exactly the part that is protocol-independent and
//! error-agnostic:
//!
//! * **Byte-level primitives** — the little-endian writer helpers, the bounded
//!   [`ByteReader`], and the 24-byte tree-key codec.
//! * **Chunk framing** — the 38-byte chunk header plus trailing frame checksum,
//!   and the 18-byte resync request. Only the four namespace bytes (magic,
//!   protocol version, chunk kind, resync kind) are passed in by the protocol,
//!   so the two protocols occupy disjoint frame namespaces while sharing one
//!   layout and one validator.
//! * **Chunk bookkeeping** — [`ChunkBuffer`]: duplicate-versus-conflict
//!   detection, declared header agreement, the partial-byte accounting that
//!   rejects an over-long message early, and length/checksum verification of
//!   the reassembled body.
//! * **Generation gating** — [`gate_decision`]: the "replay / apply / stale /
//!   needs a full snapshot" decision, which must not diverge between the two
//!   protocols.
//!
//! What deliberately stays in the protocol modules:
//!
//! * the **body layout** (section counts, records, tags) and its canonical
//!   ordering rules, because the two bodies share no field;
//! * the **budget dimensions** and their diagnostics, because a resident set is
//!   bounded in sectors/trees/bindings/variants while a scene tree set is
//!   bounded in trees/instances/chunks;
//! * the **public error and outcome enums**, so each protocol keeps a small,
//!   domain-specific vocabulary. The shared layer raises [`DeltaFrameError`] and
//!   each protocol maps it once at its boundary via `From`.
//!
//! That boundary keeps roughly three hundred lines of framing and bookkeeping
//! logic in one tested place without forcing either protocol to expose the
//! other's vocabulary.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use prism_world_persist::{checksum32, SceneTreeKey, TemplateId};

/// Fixed header bytes of a chunk frame, up to the chunk payload.
pub(crate) const CHUNK_HEADER_BYTES: usize = 38;
/// Trailing checksum bytes of a chunk frame.
pub(crate) const CHUNK_TRAILER_BYTES: usize = 4;
/// Fixed overhead of one chunk frame.
pub(crate) const CHUNK_FRAME_OVERHEAD: usize = CHUNK_HEADER_BYTES + CHUNK_TRAILER_BYTES;
/// Total bytes of a resync request frame.
pub(crate) const RESYNC_REQUEST_BYTES: usize = 18;
/// Encoded bytes of one scene tree key: a template id plus an instance id.
pub(crate) const TREE_KEY_BYTES: usize = 24;

/// The four namespace bytes that separate one delta protocol from the other.
///
/// Both protocols share one frame layout, so the magic marker and the chunk
/// kind are the only things that make a residency frame and a scene tree frame
/// distinguishable — and a frame of one protocol is rejected as
/// [`DeltaFrameError::InvalidMagic`] by the other.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Envelope {
    /// Four-byte standalone frame marker.
    pub(crate) magic: [u8; 4],
    /// Protocol version this protocol emits.
    pub(crate) version: u8,
    /// Older protocol versions this protocol still accepts.
    ///
    /// A legacy version is not an alias for the current one: the version byte is
    /// what tells a receiver which body layout the payload carries, so accepting
    /// a legacy version here only admits the frame; the protocol still decides
    /// whether it can decode that body.
    pub(crate) legacy_versions: &'static [u8],
    /// Frame kind of one delta chunk.
    pub(crate) chunk_kind: u8,
    /// Frame kind of a full-snapshot request.
    pub(crate) resync_kind: u8,
}

impl Envelope {
    /// Returns whether this protocol accepts `version`.
    pub(crate) fn accepts(&self, version: u8) -> bool {
        version == self.version || self.legacy_versions.contains(&version)
    }
}

/// One chunk frame about to be encoded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ChunkFrameHeader<'a> {
    /// Protocol version this frame declares.
    pub(crate) version: u8,
    /// Generation the delta applies to.
    pub(crate) base: u64,
    /// Generation the delta produces.
    pub(crate) target: u64,
    /// Number of chunks the whole message needs.
    pub(crate) total: u16,
    /// One-based index of this chunk.
    pub(crate) index: u16,
    /// Declared length of the reassembled body.
    pub(crate) body_bytes: usize,
    /// Declared checksum of the reassembled body.
    pub(crate) body_checksum: u32,
    /// This chunk's slice of the body.
    pub(crate) payload: &'a [u8],
}

/// One decoded chunk frame, still in protocol-neutral form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SharedChunk {
    /// Protocol version the frame declared.
    pub(crate) version: u8,
    /// Generation the delta applies to.
    pub(crate) base: u64,
    /// Generation the delta produces.
    pub(crate) target: u64,
    /// One-based index of this chunk.
    pub(crate) index: u16,
    /// Number of chunks the whole message needs.
    pub(crate) total: u16,
    /// Declared length of the reassembled body.
    pub(crate) body_bytes: usize,
    /// Declared checksum of the reassembled body.
    pub(crate) body_checksum: u32,
    /// This chunk's slice of the body.
    pub(crate) payload: Vec<u8>,
}

/// One decoded frame, before a protocol turns it into its own frame type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SharedFrame {
    /// One chunk of a chunked delta message.
    Chunk(SharedChunk),
    /// A request for a full snapshot, carrying the generation the peer holds.
    Resync {
        /// Generation the requesting peer holds.
        have: u64,
    },
}

/// Failures raised by the shared framing, reassembly, and gating skeleton.
///
/// Each protocol maps these into its own error enum, so callers never match on
/// this type directly; it exists to keep the mechanics written once.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum DeltaFrameError {
    /// The input ended before the requested field.
    UnexpectedEof,
    /// The four-byte frame marker is wrong.
    InvalidMagic([u8; 4]),
    /// The protocol version is not supported.
    UnsupportedVersion(u8),
    /// The frame kind is not supported by this protocol.
    UnsupportedKind(u8),
    /// A declared length does not match the available bytes.
    InvalidLength,
    /// A length cannot be represented on this platform.
    LengthOverflow,
    /// The encoded frame or message exceeds the byte budget.
    MessageTooLarge {
        /// Size offered to the codec.
        bytes: usize,
        /// Configured byte limit.
        limit: usize,
    },
    /// The declared target does not follow the declared base.
    InvalidVersionSpan {
        /// Declared base version.
        base: u64,
        /// Declared target version.
        target: u64,
    },
    /// A chunk count outside `1..=max_chunks`.
    InvalidChunkCount(u16),
    /// A chunk index outside `1..=total`.
    InvalidChunkIndex {
        /// Declared chunk index.
        index: u16,
        /// Total chunks the message claims.
        total: u16,
    },
    /// The frame trailer checksum does not match the frame bytes.
    ChunkChecksumMismatch {
        /// Checksum stored in the frame.
        expected: u32,
        /// Checksum computed over the received bytes.
        actual: u32,
    },
    /// Two chunks of one message disagree about the message header.
    ChunkHeaderMismatch {
        /// Header field that disagreed.
        field: &'static str,
    },
    /// A chunk index was received twice with different bytes.
    ConflictingChunk(u16),
    /// The reassembled body length differs from the declared length.
    BodyLengthMismatch {
        /// Declared length.
        expected: usize,
        /// Reassembled length.
        actual: usize,
    },
    /// The reassembled body checksum differs from the declared checksum.
    BodyChecksumMismatch {
        /// Checksum declared by the chunk header.
        expected: u32,
        /// Checksum computed over the reassembled body.
        actual: u32,
    },
    /// An allocation failed before any bytes were published.
    AllocationFailed,
}

/// The message header every chunk of one delta must agree on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ChunkHeaderKey {
    /// Protocol version the chunk declared.
    pub(crate) version: u8,
    /// Generation the delta applies to.
    pub(crate) base: u64,
    /// Generation the delta produces.
    pub(crate) target: u64,
    /// Number of chunks the whole message needs.
    pub(crate) total: u16,
    /// Declared length of the reassembled body.
    pub(crate) body_bytes: usize,
    /// Declared checksum of the reassembled body.
    pub(crate) body_checksum: u32,
}

impl ChunkHeaderKey {
    /// Returns the name of the first header field that disagrees, if any.
    fn disagreement(self, other: Self) -> Option<&'static str> {
        if self.version != other.version {
            return Some("protocol_version");
        }
        if self.base != other.base {
            return Some("base_version");
        }
        if self.target != other.target {
            return Some("target_version");
        }
        if self.total != other.total {
            return Some("chunk_total");
        }
        if self.body_bytes != other.body_bytes {
            return Some("body_bytes");
        }
        if self.body_checksum != other.body_checksum {
            return Some("body_checksum");
        }
        None
    }
}

/// Result of offering one chunk to a [`ChunkBuffer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChunkAccept {
    /// More chunks are required before the body can be assembled.
    NeedMore,
    /// The chunk was already held byte for byte and was absorbed.
    Duplicate {
        /// Index of the absorbed duplicate.
        index: u16,
    },
    /// Every chunk of the message is now held.
    Complete,
}

/// Protocol-neutral chunk store for one delta message.
///
/// The buffer absorbs byte-identical duplicates, rejects a repeated index with
/// different bytes, refuses to hold more payload than the header declared, and
/// verifies the length and checksum of the reassembled body. It never returns a
/// partial body: [`ChunkAccept::Complete`] is only produced once every index in
/// `1..=total` is present.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChunkBuffer {
    header: Option<ChunkHeaderKey>,
    chunks: BTreeMap<u16, Vec<u8>>,
    payload_bytes: usize,
}

impl ChunkBuffer {
    /// Creates an empty buffer.
    pub(crate) const fn new() -> Self {
        Self {
            header: None,
            chunks: BTreeMap::new(),
            payload_bytes: 0,
        }
    }

    /// Returns how many chunks are currently held.
    pub(crate) fn received(&self) -> usize {
        self.chunks.len()
    }

    /// Returns the one-based indexes still missing, in ascending order.
    pub(crate) fn missing(&self) -> Vec<u16> {
        let Some(header) = self.header else {
            return Vec::new();
        };
        (1..=header.total)
            .filter(|index| !self.chunks.contains_key(index))
            .collect()
    }

    /// Offers one chunk of the message described by `header`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::MessageTooLarge`] when the declared body
    /// exceeds `max_message_bytes`, [`DeltaFrameError::ChunkHeaderMismatch`] when
    /// the chunk contradicts the message header,
    /// [`DeltaFrameError::ConflictingChunk`] when an index repeats with
    /// different bytes, and [`DeltaFrameError::BodyLengthMismatch`] when the held
    /// payload already exceeds the declared body length.
    pub(crate) fn accept(
        &mut self,
        header: ChunkHeaderKey,
        index: u16,
        payload: &[u8],
        max_message_bytes: usize,
    ) -> Result<ChunkAccept, DeltaFrameError> {
        if header.body_bytes > max_message_bytes {
            return Err(DeltaFrameError::MessageTooLarge {
                bytes: header.body_bytes,
                limit: max_message_bytes,
            });
        }
        match self.header {
            None => self.header = Some(header),
            Some(expected) => {
                if let Some(field) = expected.disagreement(header) {
                    return Err(DeltaFrameError::ChunkHeaderMismatch { field });
                }
            }
        }
        if let Some(existing) = self.chunks.get(&index) {
            if existing.as_slice() == payload {
                return Ok(ChunkAccept::Duplicate { index });
            }
            return Err(DeltaFrameError::ConflictingChunk(index));
        }
        let payload_bytes = self
            .payload_bytes
            .checked_add(payload.len())
            .ok_or(DeltaFrameError::LengthOverflow)?;
        if payload_bytes > header.body_bytes {
            return Err(DeltaFrameError::BodyLengthMismatch {
                expected: header.body_bytes,
                actual: payload_bytes,
            });
        }
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(payload.len())
            .map_err(|_| DeltaFrameError::AllocationFailed)?;
        owned.extend_from_slice(payload);
        self.payload_bytes = payload_bytes;
        self.chunks.insert(index, owned);
        if self.chunks.len() < usize::from(header.total) {
            return Ok(ChunkAccept::NeedMore);
        }
        Ok(ChunkAccept::Complete)
    }

    /// Assembles and verifies the complete body.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] for a gap,
    /// [`DeltaFrameError::BodyLengthMismatch`] for a wrong total length, and
    /// [`DeltaFrameError::BodyChecksumMismatch`] for a wrong checksum.
    pub(crate) fn assemble(&self) -> Result<Vec<u8>, DeltaFrameError> {
        let Some(header) = self.header else {
            return Err(DeltaFrameError::UnexpectedEof);
        };
        let mut body = Vec::new();
        body.try_reserve_exact(header.body_bytes)
            .map_err(|_| DeltaFrameError::AllocationFailed)?;
        for index in 1..=header.total {
            let chunk = self
                .chunks
                .get(&index)
                .ok_or(DeltaFrameError::UnexpectedEof)?;
            body.extend_from_slice(chunk);
        }
        if body.len() != header.body_bytes {
            return Err(DeltaFrameError::BodyLengthMismatch {
                expected: header.body_bytes,
                actual: body.len(),
            });
        }
        let actual = checksum32(&body);
        if actual != header.body_checksum {
            return Err(DeltaFrameError::BodyChecksumMismatch {
                expected: header.body_checksum,
                actual,
            });
        }
        Ok(body)
    }

    /// Drops every held chunk after a message has been delivered.
    pub(crate) fn reset(&mut self) {
        self.header = None;
        self.chunks.clear();
        self.payload_bytes = 0;
    }
}

/// Encodes one chunk frame from a protocol envelope.
///
/// # Errors
///
/// Returns a chunk-count, chunk-index, version-span, length, or allocation error,
/// and never returns a partial frame.
pub(crate) fn encode_chunk(
    envelope: &Envelope,
    header: ChunkFrameHeader<'_>,
    max_chunks: u16,
) -> Result<Vec<u8>, DeltaFrameError> {
    if header.total == 0 || header.total > max_chunks {
        return Err(DeltaFrameError::InvalidChunkCount(header.total));
    }
    if header.index == 0 || header.index > header.total {
        return Err(DeltaFrameError::InvalidChunkIndex {
            index: header.index,
            total: header.total,
        });
    }
    if header.target <= header.base {
        return Err(DeltaFrameError::InvalidVersionSpan {
            base: header.base,
            target: header.target,
        });
    }
    if !envelope.accepts(header.version) {
        return Err(DeltaFrameError::UnsupportedVersion(header.version));
    }
    let body_bytes =
        u32::try_from(header.body_bytes).map_err(|_| DeltaFrameError::LengthOverflow)?;
    let chunk_len =
        u32::try_from(header.payload.len()).map_err(|_| DeltaFrameError::LengthOverflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(CHUNK_FRAME_OVERHEAD + header.payload.len())
        .map_err(|_| DeltaFrameError::AllocationFailed)?;
    bytes.extend_from_slice(&envelope.magic);
    bytes.push(header.version);
    bytes.push(envelope.chunk_kind);
    put_u64(&mut bytes, header.base);
    put_u64(&mut bytes, header.target);
    put_u16(&mut bytes, header.total);
    put_u16(&mut bytes, header.index);
    put_u32(&mut bytes, body_bytes);
    put_u32(&mut bytes, header.body_checksum);
    put_u32(&mut bytes, chunk_len);
    bytes.extend_from_slice(header.payload);
    let checksum = checksum32(&bytes);
    put_u32(&mut bytes, checksum);
    Ok(bytes)
}

/// Encodes one resync request frame from a protocol envelope.
///
/// # Errors
///
/// Returns [`DeltaFrameError::AllocationFailed`] when the frame cannot be
/// allocated.
pub(crate) fn encode_resync(envelope: &Envelope, have: u64) -> Result<Vec<u8>, DeltaFrameError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(RESYNC_REQUEST_BYTES)
        .map_err(|_| DeltaFrameError::AllocationFailed)?;
    bytes.extend_from_slice(&envelope.magic);
    bytes.push(envelope.version);
    bytes.push(envelope.resync_kind);
    put_u64(&mut bytes, have);
    let checksum = checksum32(&bytes);
    put_u32(&mut bytes, checksum);
    Ok(bytes)
}

/// Decodes one frame of a protocol envelope.
///
/// The byte budget, marker, version, kind, chunk position, and trailing frame
/// checksum are all validated before the payload is copied.
///
/// # Errors
///
/// Returns an explicit error for every malformed input; a damaged frame is never
/// interpreted as an empty message.
pub(crate) fn decode_frame(
    envelope: &Envelope,
    bytes: &[u8],
    max_message_bytes: usize,
    max_chunks: u16,
) -> Result<SharedFrame, DeltaFrameError> {
    if bytes.len() > max_message_bytes {
        return Err(DeltaFrameError::MessageTooLarge {
            bytes: bytes.len(),
            limit: max_message_bytes,
        });
    }
    if bytes.len() < 6 {
        return Err(DeltaFrameError::UnexpectedEof);
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != envelope.magic {
        return Err(DeltaFrameError::InvalidMagic(magic));
    }
    if !envelope.accepts(bytes[4]) {
        return Err(DeltaFrameError::UnsupportedVersion(bytes[4]));
    }
    if bytes[5] == envelope.chunk_kind {
        decode_chunk(bytes, max_message_bytes, max_chunks)
    } else if bytes[5] == envelope.resync_kind {
        decode_resync(bytes)
    } else {
        Err(DeltaFrameError::UnsupportedKind(bytes[5]))
    }
}

fn decode_resync(bytes: &[u8]) -> Result<SharedFrame, DeltaFrameError> {
    if bytes.len() != RESYNC_REQUEST_BYTES {
        return Err(DeltaFrameError::InvalidLength);
    }
    let expected = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    let actual = checksum32(&bytes[..14]);
    if expected != actual {
        return Err(DeltaFrameError::ChunkChecksumMismatch { expected, actual });
    }
    let have = u64::from_le_bytes(
        bytes[6..14]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    Ok(SharedFrame::Resync { have })
}

fn decode_chunk(
    bytes: &[u8],
    max_message_bytes: usize,
    max_chunks: u16,
) -> Result<SharedFrame, DeltaFrameError> {
    let version = bytes[4];
    if bytes.len() < CHUNK_FRAME_OVERHEAD {
        return Err(DeltaFrameError::UnexpectedEof);
    }
    let trailer = bytes.len() - CHUNK_TRAILER_BYTES;
    let expected = u32::from_le_bytes(
        bytes[trailer..]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let actual = checksum32(&bytes[..trailer]);
    if expected != actual {
        return Err(DeltaFrameError::ChunkChecksumMismatch { expected, actual });
    }
    let base = u64::from_le_bytes(
        bytes[6..14]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let target = u64::from_le_bytes(
        bytes[14..22]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let total = u16::from_le_bytes(
        bytes[22..24]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let index = u16::from_le_bytes(
        bytes[24..26]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let body_bytes = u32::from_le_bytes(
        bytes[26..30]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let body_checksum = u32::from_le_bytes(
        bytes[30..34]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let chunk_len = u32::from_le_bytes(
        bytes[34..38]
            .try_into()
            .map_err(|_| DeltaFrameError::InvalidLength)?,
    );
    let chunk_len = usize::try_from(chunk_len).map_err(|_| DeltaFrameError::LengthOverflow)?;
    if total == 0 || total > max_chunks {
        return Err(DeltaFrameError::InvalidChunkCount(total));
    }
    if index == 0 || index > total {
        return Err(DeltaFrameError::InvalidChunkIndex { index, total });
    }
    if chunk_len != trailer - CHUNK_HEADER_BYTES {
        return Err(DeltaFrameError::InvalidLength);
    }
    let body_bytes = usize::try_from(body_bytes).map_err(|_| DeltaFrameError::LengthOverflow)?;
    if body_bytes > max_message_bytes {
        return Err(DeltaFrameError::MessageTooLarge {
            bytes: body_bytes,
            limit: max_message_bytes,
        });
    }
    let payload = bytes
        .get(CHUNK_HEADER_BYTES..trailer)
        .ok_or(DeltaFrameError::InvalidLength)?;
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(payload.len())
        .map_err(|_| DeltaFrameError::AllocationFailed)?;
    owned.extend_from_slice(payload);
    Ok(SharedFrame::Chunk(SharedChunk {
        version,
        base,
        target,
        index,
        total,
        body_bytes,
        body_checksum,
        payload: owned,
    }))
}

/// Which generation-gate decision a receiver must take for one delta.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GateDecision {
    /// The receiver sits exactly on the delta's base; apply it.
    Apply,
    /// The receiver already sits on the delta's target; the delta is a replay.
    AlreadyCurrent,
    /// The receiver is ahead of the delta; the delta must be dropped.
    Stale,
    /// The receiver cannot use this delta and must request a full snapshot.
    RequiresFullResync(ResyncReason),
}

/// Why an incremental delta cannot be applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResyncReason {
    /// The receiver's generation predates the delta's base.
    BehindBase,
    /// The receiver's generation falls strictly inside `(base, target)`.
    CrossGeneration,
}

/// Decides whether a receiver at `current` can apply a delta `base..=target`.
///
/// A full snapshot (`base == 0`) is an absolute statement of the replicated
/// set, so it replaces the receiver's copy and is acceptable from any older
/// generation. Every other case is explicit: a replay is a no-op, a stale delta
/// is dropped, and a receiver that is behind the base or straddling the span is
/// told to ask for a full snapshot rather than apply a delta it cannot complete.
pub(crate) const fn gate_decision(current: u64, base: u64, target: u64) -> GateDecision {
    if current == target {
        return GateDecision::AlreadyCurrent;
    }
    if base == 0 {
        if current < target {
            return GateDecision::Apply;
        }
        return GateDecision::Stale;
    }
    if current == base {
        return GateDecision::Apply;
    }
    if current < base {
        return GateDecision::RequiresFullResync(ResyncReason::BehindBase);
    }
    if current > target {
        return GateDecision::Stale;
    }
    GateDecision::RequiresFullResync(ResyncReason::CrossGeneration)
}

/// A bounded little-endian reader over one delta body.
pub(crate) struct ByteReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ByteReader<'a> {
    /// Creates a reader over `bytes`.
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// Returns whether the reader consumed every byte.
    pub(crate) const fn is_finished(&self) -> bool {
        self.position == self.bytes.len()
    }

    /// Takes the next `len` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::LengthOverflow`] for an overflowing position
    /// and [`DeltaFrameError::UnexpectedEof`] when the body is too short.
    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8], DeltaFrameError> {
        let end = self
            .position
            .checked_add(len)
            .ok_or(DeltaFrameError::LengthOverflow)?;
        let slice = self
            .bytes
            .get(self.position..end)
            .ok_or(DeltaFrameError::UnexpectedEof)?;
        self.position = end;
        Ok(slice)
    }

    /// Reads one byte.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] at the end of the body.
    pub(crate) fn u8(&mut self) -> Result<u8, DeltaFrameError> {
        Ok(self.take(1)?[0])
    }

    /// Reads one little-endian `u16`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] at the end of the body.
    pub(crate) fn u16(&mut self) -> Result<u16, DeltaFrameError> {
        let mut buffer = [0_u8; 2];
        buffer.copy_from_slice(self.take(2)?);
        Ok(u16::from_le_bytes(buffer))
    }

    /// Reads one little-endian `u32`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] at the end of the body.
    pub(crate) fn u32(&mut self) -> Result<u32, DeltaFrameError> {
        let mut buffer = [0_u8; 4];
        buffer.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(buffer))
    }

    /// Reads one little-endian `u64`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] at the end of the body.
    pub(crate) fn u64(&mut self) -> Result<u64, DeltaFrameError> {
        let mut buffer = [0_u8; 8];
        buffer.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(buffer))
    }

    /// Reads one little-endian `i64`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] at the end of the body.
    pub(crate) fn i64(&mut self) -> Result<i64, DeltaFrameError> {
        let mut buffer = [0_u8; 8];
        buffer.copy_from_slice(self.take(8)?);
        Ok(i64::from_le_bytes(buffer))
    }

    /// Reads one little-endian `u128`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::UnexpectedEof`] at the end of the body.
    pub(crate) fn u128(&mut self) -> Result<u128, DeltaFrameError> {
        let mut buffer = [0_u8; 16];
        buffer.copy_from_slice(self.take(16)?);
        Ok(u128::from_le_bytes(buffer))
    }

    /// Requires that the body was consumed exactly.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaFrameError::InvalidLength`] for trailing bytes.
    pub(crate) fn finish(&self) -> Result<(), DeltaFrameError> {
        if self.is_finished() {
            Ok(())
        } else {
            Err(DeltaFrameError::InvalidLength)
        }
    }
}

/// Writes one little-endian `u16`.
pub(crate) fn put_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Writes one little-endian `u32`.
pub(crate) fn put_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Writes one little-endian `u64`.
pub(crate) fn put_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Writes one little-endian `u128`.
pub(crate) fn put_u128(bytes: &mut Vec<u8>, value: u128) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Writes one little-endian `i64`.
pub(crate) fn put_i64(bytes: &mut Vec<u8>, value: i64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// Writes one scene tree key.
pub(crate) fn put_tree_key(bytes: &mut Vec<u8>, key: SceneTreeKey) {
    put_u128(bytes, key.template.0);
    put_u64(bytes, key.id);
}

/// Reads one scene tree key.
///
/// # Errors
///
/// Returns [`DeltaFrameError::UnexpectedEof`] when the body is too short.
pub(crate) fn read_tree_key(reader: &mut ByteReader<'_>) -> Result<SceneTreeKey, DeltaFrameError> {
    let template = reader.u128()?;
    let id = reader.u64()?;
    Ok(SceneTreeKey::new(TemplateId(template), id))
}
