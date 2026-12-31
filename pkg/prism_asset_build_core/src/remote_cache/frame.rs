//! Canonical wire frames for the remote artifact cache.
//!
//! A frame is the entire contract between a builder and a cache peer, so the
//! encoding is total and fixed-width: every field sits at a constant offset,
//! no field is optional, and the trailing `BLAKE3` checksum covers the header
//! and the payload. Decoding therefore has exactly two outcomes — the exact
//! input bytes re-encode identically, or the frame is refused. Accepting a
//! non-canonical encoding instead would let two byte streams denote the same
//! artifact, and a cache keyed on bytes cannot afford that ambiguity.

use crate::types::{ArtifactKey, ContentHash};

/// Magic prefix of every remote-cache frame.
///
/// Checked before any other field so a misconfigured endpoint, a proxy error
/// page, or a stdio-style conversational peer is refused immediately instead
/// of being reinterpreted as artifact bytes.
pub const FRAME_MAGIC: [u8; 8] = *b"PRISM-RC";

/// Frame protocol version carried by every frame.
///
/// A peer speaking any other version is refused rather than interpreted
/// optimistically: the payload layout is version-specific, so guessing would
/// mean decoding unknown bytes as artifact content.
pub const FRAME_VERSION: u16 = 1;

/// Bytes before the payload: magic, version, kind, role, reserved, length.
pub const FRAME_HEADER_BYTES: usize = 20;

/// Bytes after the payload: the `BLAKE3` frame checksum.
pub const FRAME_TRAILER_BYTES: usize = 32;

/// Largest payload a frame may declare.
///
/// Admission is checked on the declared length before the payload is copied,
/// so a hostile or corrupt header cannot force a 4 GiB allocation.
pub const FRAME_MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Fixed header plus trailer: the frame cost of an empty payload.
pub const FRAME_OVERHEAD_BYTES: usize = FRAME_HEADER_BYTES + FRAME_TRAILER_BYTES;

/// Payload bytes of a probe request: the artifact key under test.
pub const PROBE_REQUEST_PAYLOAD_BYTES: usize = 32;

/// Payload bytes of a probe response reporting the artifact absent.
pub const PROBE_RESPONSE_ABSENT_PAYLOAD_BYTES: usize = 32 + 1;

/// Payload bytes of a probe response reporting the artifact present.
pub const PROBE_RESPONSE_PRESENT_PAYLOAD_BYTES: usize = 32 + 1 + 32 + 8;

/// Payload bytes of a download request: the artifact key to resolve.
pub const DOWNLOAD_REQUEST_PAYLOAD_BYTES: usize = 32;

/// Payload bytes of a download response excluding the blob itself.
pub const DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES: usize = 32 + 32 + 8;

/// Payload bytes of an upload request excluding the blob itself.
pub const UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES: usize = 32 + 32 + 8;

/// Payload bytes of an upload response.
pub const UPLOAD_RESPONSE_PAYLOAD_BYTES: usize = 32 + 1;

/// Domain separation for the frame checksum, so a digest taken here can never
/// be confused with an artifact content hash.
const CHECKSUM_CONTEXT: &str = "Prism.AssetBuild.RemoteCache.Frame.v1";

const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 8;
const OFF_KIND: usize = 10;
const OFF_ROLE: usize = 11;
const OFF_RESERVED: usize = 12;
const OFF_PAYLOAD_LEN: usize = 16;

const WIRE_KIND_PROBE: u8 = 1;
const WIRE_KIND_UPLOAD: u8 = 2;
const WIRE_KIND_DOWNLOAD: u8 = 3;

const WIRE_ROLE_REQUEST: u8 = 1;
const WIRE_ROLE_RESPONSE: u8 = 2;

const WIRE_PRESENT: u8 = 1;
const WIRE_ABSENT: u8 = 0;

const WIRE_UPLOAD_STORED: u8 = 1;
const WIRE_UPLOAD_DUPLICATE: u8 = 2;

/// Wire length of a frame whose payload is `payload_bytes` long.
#[must_use]
pub const fn wire_len_of_payload(payload_bytes: usize) -> usize {
    FRAME_OVERHEAD_BYTES + payload_bytes
}

/// The three message classes the protocol carries.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FrameKind {
    /// Does the peer hold this artifact, and under which bytes?
    Probe,
    /// Here are bytes for this artifact; store them.
    Upload,
    /// Send the bytes for this artifact.
    Download,
}

impl FrameKind {
    /// Wire code of this kind.
    #[must_use]
    pub const fn to_wire(self) -> u8 {
        match self {
            Self::Probe => WIRE_KIND_PROBE,
            Self::Upload => WIRE_KIND_UPLOAD,
            Self::Download => WIRE_KIND_DOWNLOAD,
        }
    }

    /// Parses a wire code, refusing every value outside the three classes.
    pub fn from_wire(code: u8) -> Result<Self, FrameError> {
        match code {
            WIRE_KIND_PROBE => Ok(Self::Probe),
            WIRE_KIND_UPLOAD => Ok(Self::Upload),
            WIRE_KIND_DOWNLOAD => Ok(Self::Download),
            other => Err(FrameError::UnknownKind { found: other }),
        }
    }
}

/// Direction of a frame: requests travel builder to peer, responses the reverse.
///
/// The direction is an explicit header byte rather than an inference from the
/// payload, so a peer that answers a request with another request is refused
/// instead of being decoded as a plausible response.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FrameRole {
    /// Builder to peer.
    Request,
    /// Peer to builder.
    Response,
}

impl FrameRole {
    /// Wire code of this role.
    #[must_use]
    pub const fn to_wire(self) -> u8 {
        match self {
            Self::Request => WIRE_ROLE_REQUEST,
            Self::Response => WIRE_ROLE_RESPONSE,
        }
    }

    /// Parses a wire code, refusing every value outside the two roles.
    pub fn from_wire(code: u8) -> Result<Self, FrameError> {
        match code {
            WIRE_ROLE_REQUEST => Ok(Self::Request),
            WIRE_ROLE_RESPONSE => Ok(Self::Response),
            other => Err(FrameError::UnknownRole { found: other }),
        }
    }
}

/// Outcome code of an upload response.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UploadStatus {
    /// The peer now holds the bytes.
    Stored,
    /// The peer already held exactly these bytes; the upload was a no-op.
    Duplicate,
}

impl UploadStatus {
    /// Wire code of this status.
    #[must_use]
    pub const fn to_wire(self) -> u8 {
        match self {
            Self::Stored => WIRE_UPLOAD_STORED,
            Self::Duplicate => WIRE_UPLOAD_DUPLICATE,
        }
    }

    /// Parses a wire code, refusing every unknown status.
    pub fn from_wire(code: u8) -> Result<Self, FrameError> {
        match code {
            WIRE_UPLOAD_STORED => Ok(Self::Stored),
            WIRE_UPLOAD_DUPLICATE => Ok(Self::Duplicate),
            other => Err(FrameError::UnknownUploadStatus { found: other }),
        }
    }
}

/// The bytes a peer advertises for one artifact key.
///
/// The pair is carried as a unit because either half alone is not an identity:
/// a hash without a length permits an ambiguous truncation, a length without a
/// hash permits arbitrary substitution.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ArtifactListing {
    /// `BLAKE3` digest of the artifact bytes, as committed in the manifest.
    pub content_hash: ContentHash,
    /// Exact byte length of the artifact.
    pub byte_len: u64,
}

impl ArtifactListing {
    /// Builds a listing from the bytes it describes.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self {
            content_hash: ContentHash::digest(bytes),
            byte_len: bytes.len() as u64,
        }
    }
}

/// One message body. The variant fixes both the frame kind and the role, so an
/// inconsistent header cannot be constructed in the first place.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FramePayload {
    /// Ask whether the peer holds the artifact for this key.
    ProbeRequest {
        /// Artifact key under test.
        key: ArtifactKey,
    },
    /// Peer answer: the listing it holds, or `None` when it holds nothing.
    ProbeResponse {
        /// Key the answer refers to, echoed so a peer cannot answer about
        /// another artifact and have that read as a cache hit.
        key: ArtifactKey,
        /// `None` means the peer has no bytes for the key.
        listing: Option<ArtifactListing>,
    },
    /// Offer bytes for a key.
    UploadRequest {
        /// Artifact key being published.
        key: ArtifactKey,
        /// Listing the bytes claim to satisfy.
        listing: ArtifactListing,
        /// The offered bytes.
        bytes: Vec<u8>,
    },
    /// Peer answer to an upload.
    UploadResponse {
        /// Key the answer refers to.
        key: ArtifactKey,
        /// Whether the peer stored the bytes or already had them.
        status: UploadStatus,
    },
    /// Ask for the bytes of a key.
    DownloadRequest {
        /// Artifact key being resolved.
        key: ArtifactKey,
    },
    /// Peer answer carrying the bytes.
    DownloadResponse {
        /// Key the answer refers to.
        key: ArtifactKey,
        /// Listing the delivered bytes claim to satisfy.
        listing: ArtifactListing,
        /// The delivered bytes.
        bytes: Vec<u8>,
    },
}

impl FramePayload {
    /// Frame kind implied by the variant.
    #[must_use]
    pub const fn kind(&self) -> FrameKind {
        match self {
            Self::ProbeRequest { .. } | Self::ProbeResponse { .. } => FrameKind::Probe,
            Self::UploadRequest { .. } | Self::UploadResponse { .. } => FrameKind::Upload,
            Self::DownloadRequest { .. } | Self::DownloadResponse { .. } => FrameKind::Download,
        }
    }

    /// Frame role implied by the variant.
    #[must_use]
    pub const fn role(&self) -> FrameRole {
        match self {
            Self::ProbeRequest { .. }
            | Self::UploadRequest { .. }
            | Self::DownloadRequest { .. } => FrameRole::Request,
            Self::ProbeResponse { .. }
            | Self::UploadResponse { .. }
            | Self::DownloadResponse { .. } => FrameRole::Response,
        }
    }

    /// Payload byte length, excluding the frame header and trailer.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::ProbeRequest { .. } => PROBE_REQUEST_PAYLOAD_BYTES,
            Self::ProbeResponse { listing: None, .. } => PROBE_RESPONSE_ABSENT_PAYLOAD_BYTES,
            Self::ProbeResponse {
                listing: Some(_), ..
            } => PROBE_RESPONSE_PRESENT_PAYLOAD_BYTES,
            Self::UploadRequest { bytes, .. } => UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES + bytes.len(),
            Self::UploadResponse { .. } => UPLOAD_RESPONSE_PAYLOAD_BYTES,
            Self::DownloadRequest { .. } => DOWNLOAD_REQUEST_PAYLOAD_BYTES,
            Self::DownloadResponse { bytes, .. } => {
                DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES + bytes.len()
            }
        }
    }

    /// The artifact key this message names, when it names one.
    #[must_use]
    pub const fn key(&self) -> ArtifactKey {
        match self {
            Self::ProbeRequest { key }
            | Self::ProbeResponse { key, .. }
            | Self::UploadRequest { key, .. }
            | Self::UploadResponse { key, .. }
            | Self::DownloadRequest { key }
            | Self::DownloadResponse { key, .. } => *key,
        }
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        match self {
            Self::ProbeRequest { key } | Self::DownloadRequest { key } => {
                out.extend_from_slice(&key.0);
            }
            Self::ProbeResponse { key, listing } => {
                out.extend_from_slice(&key.0);
                match listing {
                    None => out.push(WIRE_ABSENT),
                    Some(listing) => {
                        out.push(WIRE_PRESENT);
                        out.extend_from_slice(&listing.content_hash.0);
                        out.extend_from_slice(&listing.byte_len.to_le_bytes());
                    }
                }
            }
            Self::UploadRequest {
                key,
                listing,
                bytes,
            }
            | Self::DownloadResponse {
                key,
                listing,
                bytes,
            } => {
                out.extend_from_slice(&key.0);
                out.extend_from_slice(&listing.content_hash.0);
                out.extend_from_slice(&listing.byte_len.to_le_bytes());
                out.extend_from_slice(bytes);
            }
            Self::UploadResponse { key, status } => {
                out.extend_from_slice(&key.0);
                out.push(status.to_wire());
            }
        }
    }

    /// Parses a payload under the kind and role already read from the header.
    fn parse(kind: FrameKind, role: FrameRole, bytes: &[u8]) -> Result<Self, FrameError> {
        match (kind, role) {
            (FrameKind::Probe, FrameRole::Request) => {
                expect_payload_len(bytes, PROBE_REQUEST_PAYLOAD_BYTES, "probe request")?;
                Ok(Self::ProbeRequest {
                    key: read_key(bytes, 0)?,
                })
            }
            (FrameKind::Probe, FrameRole::Response) => {
                let key = read_key(bytes, 0)?;
                match bytes.get(32).copied() {
                    Some(WIRE_ABSENT) => {
                        expect_payload_len(
                            bytes,
                            PROBE_RESPONSE_ABSENT_PAYLOAD_BYTES,
                            "probe response",
                        )?;
                        Ok(Self::ProbeResponse { key, listing: None })
                    }
                    Some(WIRE_PRESENT) => {
                        expect_payload_len(
                            bytes,
                            PROBE_RESPONSE_PRESENT_PAYLOAD_BYTES,
                            "probe response",
                        )?;
                        Ok(Self::ProbeResponse {
                            key,
                            listing: Some(read_listing(bytes, 33)?),
                        })
                    }
                    Some(_) => Err(FrameError::MalformedPayload(
                        "probe response presence byte is neither present nor absent",
                    )),
                    None => Err(FrameError::MalformedPayload(
                        "probe response ends before its presence byte",
                    )),
                }
            }
            (FrameKind::Upload, FrameRole::Request) => {
                if bytes.len() < UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES {
                    return Err(FrameError::MalformedPayload(
                        "upload request shorter than its fixed header",
                    ));
                }
                let key = read_key(bytes, 0)?;
                let listing = read_listing(bytes, 32)?;
                let bytes_blob = &bytes[UPLOAD_REQUEST_FIXED_PAYLOAD_BYTES..];
                if listing.byte_len != bytes_blob.len() as u64 {
                    return Err(FrameError::MalformedPayload(
                        "upload request blob length disagrees with its listing",
                    ));
                }
                Ok(Self::UploadRequest {
                    key,
                    listing,
                    bytes: bytes_blob.to_vec(),
                })
            }
            (FrameKind::Upload, FrameRole::Response) => {
                expect_payload_len(bytes, UPLOAD_RESPONSE_PAYLOAD_BYTES, "upload response")?;
                Ok(Self::UploadResponse {
                    key: read_key(bytes, 0)?,
                    status: UploadStatus::from_wire(bytes[32])?,
                })
            }
            (FrameKind::Download, FrameRole::Request) => {
                expect_payload_len(bytes, DOWNLOAD_REQUEST_PAYLOAD_BYTES, "download request")?;
                Ok(Self::DownloadRequest {
                    key: read_key(bytes, 0)?,
                })
            }
            (FrameKind::Download, FrameRole::Response) => {
                if bytes.len() < DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES {
                    return Err(FrameError::MalformedPayload(
                        "download response shorter than its fixed header",
                    ));
                }
                let key = read_key(bytes, 0)?;
                let listing = read_listing(bytes, 32)?;
                let bytes_blob = &bytes[DOWNLOAD_RESPONSE_FIXED_PAYLOAD_BYTES..];
                if listing.byte_len != bytes_blob.len() as u64 {
                    return Err(FrameError::MalformedPayload(
                        "download response blob length disagrees with its listing",
                    ));
                }
                Ok(Self::DownloadResponse {
                    key,
                    listing,
                    bytes: bytes_blob.to_vec(),
                })
            }
        }
    }
}

/// One canonical protocol frame.
///
/// Construction is deliberately narrow: the byte-length consistency between a
/// blob and its listing is verified here, while the *digest* is not. The frame
/// layer must be able to carry a peer's wrong bytes (that is how a poisoned
/// cache response is represented and then rejected on integrity grounds), so
/// content verification belongs to the cache client, not the codec.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Frame {
    payload: FramePayload,
}

impl Frame {
    /// A probe request for `key`.
    #[must_use]
    pub fn probe_request(key: ArtifactKey) -> Self {
        Self {
            payload: FramePayload::ProbeRequest { key },
        }
    }

    /// A probe response for `key`, holding `listing` when the peer has bytes.
    #[must_use]
    pub fn probe_response(key: ArtifactKey, listing: Option<ArtifactListing>) -> Self {
        Self {
            payload: FramePayload::ProbeResponse { key, listing },
        }
    }

    /// An upload request. `bytes` must be exactly `listing.byte_len` long; the
    /// digest is intentionally not checked here (see [`Frame`]).
    pub fn upload_request(
        key: ArtifactKey,
        listing: ArtifactListing,
        bytes: Vec<u8>,
    ) -> Result<Self, FrameError> {
        let frame = Self {
            payload: FramePayload::UploadRequest {
                key,
                listing,
                bytes,
            },
        };
        frame.check_blob_agrees_with_listing()?;
        Ok(frame)
    }

    /// An upload response for `key`.
    #[must_use]
    pub fn upload_response(key: ArtifactKey, status: UploadStatus) -> Self {
        Self {
            payload: FramePayload::UploadResponse { key, status },
        }
    }

    /// A download request for `key`.
    #[must_use]
    pub fn download_request(key: ArtifactKey) -> Self {
        Self {
            payload: FramePayload::DownloadRequest { key },
        }
    }

    /// A download response for `key`. `bytes` must be exactly
    /// `listing.byte_len` long; the digest is intentionally not checked here.
    pub fn download_response(
        key: ArtifactKey,
        listing: ArtifactListing,
        bytes: Vec<u8>,
    ) -> Result<Self, FrameError> {
        let frame = Self {
            payload: FramePayload::DownloadResponse {
                key,
                listing,
                bytes,
            },
        };
        frame.check_blob_agrees_with_listing()?;
        Ok(frame)
    }

    /// The message body.
    #[must_use]
    pub const fn payload(&self) -> &FramePayload {
        &self.payload
    }

    /// Frame kind.
    #[must_use]
    pub const fn kind(&self) -> FrameKind {
        self.payload.kind()
    }

    /// Frame direction.
    #[must_use]
    pub const fn role(&self) -> FrameRole {
        self.payload.role()
    }

    /// Payload byte length.
    #[must_use]
    pub const fn payload_len(&self) -> usize {
        self.payload.byte_len()
    }

    /// Complete wire byte length of this frame.
    #[must_use]
    pub const fn wire_len(&self) -> usize {
        wire_len_of_payload(self.payload_len())
    }

    fn check_blob_agrees_with_listing(&self) -> Result<(), FrameError> {
        let (FramePayload::UploadRequest { listing, bytes, .. }
        | FramePayload::DownloadResponse { listing, bytes, .. }) = &self.payload
        else {
            return Ok(());
        };
        if listing.byte_len != bytes.len() as u64 {
            return Err(FrameError::MalformedPayload(
                "frame blob length disagrees with its listing",
            ));
        }
        Ok(())
    }

    /// Encodes the canonical wire form.
    ///
    /// Fails only when the payload cannot be represented: it exceeds the
    /// admission cap, or a blob contradicts its own listing length.
    pub fn encode(&self) -> Result<Vec<u8>, FrameError> {
        self.check_blob_agrees_with_listing()?;
        let payload_len = self.payload_len();
        if payload_len > FRAME_MAX_PAYLOAD_BYTES {
            return Err(FrameError::PayloadTooLarge {
                declared: payload_len,
                limit: FRAME_MAX_PAYLOAD_BYTES,
            });
        }
        let declared = u32::try_from(payload_len).map_err(|_| FrameError::PayloadTooLarge {
            declared: payload_len,
            limit: FRAME_MAX_PAYLOAD_BYTES,
        })?;
        let mut out = Vec::with_capacity(self.wire_len());
        out.extend_from_slice(&FRAME_MAGIC);
        out.extend_from_slice(&FRAME_VERSION.to_le_bytes());
        out.push(self.kind().to_wire());
        out.push(self.role().to_wire());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&declared.to_le_bytes());
        self.payload.write_to(&mut out);
        if out.len() != FRAME_HEADER_BYTES + payload_len {
            return Err(FrameError::MalformedPayload(
                "encoded payload length disagrees with the declared length",
            ));
        }
        let checksum = frame_checksum(&out);
        out.extend_from_slice(&checksum);
        Ok(out)
    }

    /// Decodes a canonical wire frame, or refuses it.
    ///
    /// Every failure mode is explicit: wrong magic, unknown version, unknown
    /// kind or role, a non-zero reserved word, an impossible declared length,
    /// a trailing byte, a broken checksum, a malformed payload, or an encoding
    /// that does not re-encode byte-identically.
    pub fn decode(bytes: &[u8]) -> Result<Self, FrameError> {
        if bytes.len() < FRAME_OVERHEAD_BYTES {
            return Err(FrameError::TooShort {
                actual: bytes.len(),
                minimum: FRAME_OVERHEAD_BYTES,
            });
        }
        if bytes[OFF_MAGIC..OFF_MAGIC + FRAME_MAGIC.len()] != FRAME_MAGIC[..] {
            return Err(FrameError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[OFF_VERSION], bytes[OFF_VERSION + 1]]);
        if version != FRAME_VERSION {
            return Err(FrameError::UnsupportedVersion { found: version });
        }
        let kind = FrameKind::from_wire(bytes[OFF_KIND])?;
        let role = FrameRole::from_wire(bytes[OFF_ROLE])?;
        let reserved = u32::from_le_bytes([
            bytes[OFF_RESERVED],
            bytes[OFF_RESERVED + 1],
            bytes[OFF_RESERVED + 2],
            bytes[OFF_RESERVED + 3],
        ]);
        if reserved != 0 {
            return Err(FrameError::ReservedNotZero { found: reserved });
        }
        let declared = u32::from_le_bytes([
            bytes[OFF_PAYLOAD_LEN],
            bytes[OFF_PAYLOAD_LEN + 1],
            bytes[OFF_PAYLOAD_LEN + 2],
            bytes[OFF_PAYLOAD_LEN + 3],
        ]);
        // `u32` always fits in `usize` on the supported 64-bit and 32-bit
        // targets alike; the saturating conversion keeps this total without a
        // platform-width assumption.
        let declared = usize::try_from(declared).map_err(|_| FrameError::PayloadTooLarge {
            declared: usize::MAX,
            limit: FRAME_MAX_PAYLOAD_BYTES,
        })?;
        if declared > FRAME_MAX_PAYLOAD_BYTES {
            return Err(FrameError::PayloadTooLarge {
                declared,
                limit: FRAME_MAX_PAYLOAD_BYTES,
            });
        }
        let expected_total = FRAME_OVERHEAD_BYTES + declared;
        if bytes.len() != expected_total {
            let actual_payload = bytes.len().saturating_sub(FRAME_OVERHEAD_BYTES);
            return Err(FrameError::LengthMismatch {
                declared,
                actual: actual_payload,
            });
        }
        let signed_bytes = expected_total - FRAME_TRAILER_BYTES;
        let expected_checksum = frame_checksum(&bytes[..signed_bytes]);
        if expected_checksum[..] != bytes[signed_bytes..] {
            return Err(FrameError::ChecksumMismatch);
        }
        let payload = FramePayload::parse(
            kind,
            role,
            &bytes[FRAME_HEADER_BYTES..FRAME_HEADER_BYTES + declared],
        )?;
        let frame = Self { payload };
        if frame.encode()? != bytes {
            return Err(FrameError::NonCanonical);
        }
        Ok(frame)
    }
}

fn frame_checksum(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key(CHECKSUM_CONTEXT);
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

fn expect_payload_len(bytes: &[u8], expected: usize, what: &'static str) -> Result<(), FrameError> {
    if bytes.len() != expected {
        return Err(FrameError::MalformedPayload(what));
    }
    Ok(())
}

fn read_key(bytes: &[u8], offset: usize) -> Result<ArtifactKey, FrameError> {
    let end = offset + 32;
    let slice = bytes
        .get(offset..end)
        .ok_or(FrameError::MalformedPayload("payload ends before its key"))?;
    let mut key = [0u8; 32];
    key.copy_from_slice(slice);
    Ok(ArtifactKey(key))
}

fn read_listing(bytes: &[u8], offset: usize) -> Result<ArtifactListing, FrameError> {
    let hash_end = offset + 32;
    let hash_slice = bytes
        .get(offset..hash_end)
        .ok_or(FrameError::MalformedPayload(
            "payload ends before its content hash",
        ))?;
    let len_bytes = bytes
        .get(hash_end..hash_end + 8)
        .ok_or(FrameError::MalformedPayload(
            "payload ends before its byte length",
        ))?;
    let mut content_hash = [0u8; 32];
    content_hash.copy_from_slice(hash_slice);
    let mut byte_len = [0u8; 8];
    byte_len.copy_from_slice(len_bytes);
    Ok(ArtifactListing {
        content_hash: ContentHash(content_hash),
        byte_len: u64::from_le_bytes(byte_len),
    })
}

/// Why a byte stream is not a canonical frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameError {
    /// The stream is shorter than an empty frame.
    TooShort {
        /// Length received.
        actual: usize,
        /// Minimum length of any frame.
        minimum: usize,
    },
    /// The stream does not start with [`FRAME_MAGIC`].
    BadMagic,
    /// The stream declares a protocol version this decoder does not speak.
    UnsupportedVersion {
        /// Version found in the header.
        found: u16,
    },
    /// The kind byte is not one of the three message classes.
    UnknownKind {
        /// Kind code found in the header.
        found: u8,
    },
    /// The role byte is neither request nor response.
    UnknownRole {
        /// Role code found in the header.
        found: u8,
    },
    /// The reserved word is not zero. Refused so a future field can never be
    /// silently ignored by an old peer.
    ReservedNotZero {
        /// Reserved word found in the header.
        found: u32,
    },
    /// The declared payload length exceeds the admission cap.
    PayloadTooLarge {
        /// Payload length the header declares.
        declared: usize,
        /// Largest payload a frame may carry.
        limit: usize,
    },
    /// The declared payload length disagrees with the bytes received.
    LengthMismatch {
        /// Payload length the header declares.
        declared: usize,
        /// Payload bytes actually present.
        actual: usize,
    },
    /// The trailing checksum does not cover the received bytes.
    ChecksumMismatch,
    /// The header and payload describe different messages, or a payload field
    /// is outside its domain.
    MalformedPayload(&'static str),
    /// The kind byte is not one of the two upload statuses.
    UnknownUploadStatus {
        /// Status code found in the payload.
        found: u8,
    },
    /// The stream decodes to a message that does not re-encode to the same
    /// bytes. This is the guard that makes the codec canonical.
    NonCanonical,
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort { actual, minimum } => {
                write!(
                    f,
                    "frame is {actual} bytes, shorter than the {minimum}-byte minimum"
                )
            }
            Self::BadMagic => f.write_str("frame magic does not match PRISM-RC"),
            Self::UnsupportedVersion { found } => {
                write!(f, "frame protocol version {found} is not supported")
            }
            Self::UnknownKind { found } => write!(f, "frame kind {found} is unknown"),
            Self::UnknownRole { found } => write!(f, "frame role {found} is unknown"),
            Self::ReservedNotZero { found } => {
                write!(f, "frame reserved word is {found}, expected zero")
            }
            Self::PayloadTooLarge { declared, limit } => {
                write!(
                    f,
                    "frame payload of {declared} bytes exceeds the {limit}-byte limit"
                )
            }
            Self::LengthMismatch { declared, actual } => write!(
                f,
                "frame declares a {declared}-byte payload but carries {actual} bytes"
            ),
            Self::ChecksumMismatch => {
                f.write_str("frame checksum does not cover the received bytes")
            }
            Self::MalformedPayload(why) => write!(f, "frame payload is malformed: {why}"),
            Self::UnknownUploadStatus { found } => {
                write!(f, "upload status {found} is unknown")
            }
            Self::NonCanonical => {
                f.write_str("frame does not re-encode to the bytes it was decoded from")
            }
        }
    }
}

impl std::error::Error for FrameError {}
