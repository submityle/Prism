use core::fmt;

/// Eight-byte format discriminator.
pub const MAGIC: [u8; 8] = *b"PRISMCN\0";
/// Current on-disk format version. Incompatible versions are rejected.
pub const FORMAT_VERSION: u16 = 1;
/// Version of the independent chunk-table container layout.
pub const CHUNK_FORMAT_VERSION: u16 = 2;
/// The complete set of container versions accepted by this crate.
pub const SUPPORTED_FORMAT_VERSIONS: &[u16] = &[FORMAT_VERSION, CHUNK_FORMAT_VERSION];

pub(crate) const HEADER_SIZE: usize = 96;
pub(crate) const RECORD_SIZE: usize = 80;
pub(crate) const CHUNK_HEADER_SIZE: usize = 160;
pub(crate) const CHUNK_RECORD_SIZE: usize = 80;
pub(crate) const CHUNK_TABLE_RECORD_SIZE: usize = 64;

/// Payload encoding identifier stored in each directory/chunk-table record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Codec {
    /// Stored bytes are the raw asset bytes.
    Raw = 0,
    /// Stored bytes are a deterministic raw-DEFLATE stream.
    Deflate = 1,
    /// Stored bytes are a version-2 block-addressed raw-DEFLATE payload.
    ///
    /// This codec is valid only for the v2 chunk-table layout. Each block is
    /// independently addressable, so range reads need not decode the whole
    /// chunk.
    BlockDeflate = 2,
}

impl Codec {
    pub(crate) fn decode(value: u8) -> Result<Self, ContainerError> {
        match value {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Deflate),
            2 => Ok(Self::BlockDeflate),
            other => Err(ContainerError::UnsupportedCodec(other)),
        }
    }
}

/// Validated top-level container metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContainerInfo {
    /// Validated on-disk format version.
    pub version: u16,
    /// Number of entries in the table of contents.
    pub entry_count: u32,
    /// Number of independently stored chunks. This is zero for v1.
    pub chunk_count: u32,
    /// Exact container byte length.
    pub total_len: u64,
    /// BLAKE3 digest of the exact immutable container bytes.
    pub content_hash: [u8; 32],
    /// Stable generation token derived from `content_hash`.
    ///
    /// This is content identity, not a process-local mount counter, so a
    /// packaged manifest remains portable across machines and restarts.
    pub generation: u64,
}

/// Public information for a single GUID-addressed chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryInfo {
    /// Stable identity of the asset.
    pub guid: prism_asset::StableGuid,
    /// Zero-based chunk ordinal for v2; zero for v1.
    pub chunk_id: u32,
    /// Decoded byte offset within the chunk for v2; zero for v1.
    pub raw_offset: u64,
    /// Absolute byte offset of the stored payload.
    pub offset: u64,
    /// Number of bytes stored in the container.
    pub stored_len: u64,
    /// Number of decoded bytes.
    pub raw_len: u64,
    /// Payload encoding used by the record.
    pub codec: Codec,
    /// BLAKE3 digest of the payload bytes.
    pub hash: [u8; 32],
    /// Required absolute payload alignment in the container.
    pub alignment: u32,
}

/// Validated metadata for one independently stored chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkInfo {
    /// Zero-based chunk ordinal.
    pub id: u32,
    /// Absolute offset of the stored chunk bytes.
    pub offset: u64,
    /// Number of stored bytes.
    pub stored_len: u64,
    /// Number of decoded bytes, including layout padding.
    pub raw_len: u64,
    /// Chunk encoding.
    pub codec: Codec,
    /// BLAKE3 digest of the decoded chunk bytes.
    pub hash: [u8; 32],
}

/// Errors produced by strict container validation and reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerError {
    /// Input ended before a complete declared section or payload was available.
    Truncated,
    /// The file does not begin with the Prism container discriminator.
    BadMagic,
    /// The container uses an unsupported format version.
    UnsupportedVersion(u16),
    /// Header fields or section layout are inconsistent.
    InvalidHeader,
    /// TOC fields are non-canonical or internally inconsistent.
    InvalidDirectory,
    /// An offset, length, or range cannot be represented safely.
    IntegerOverflow,
    /// A payload range escapes the declared payload section.
    OutOfBounds,
    /// A GUID appears more than once in one container.
    DuplicateGuid(prism_asset::StableGuid),
    /// A TOC entry names a codec not implemented by this reader.
    UnsupportedCodec(u8),
    /// A known codec cannot be used with the requested physical layout.
    CodecNotSupportedForLayout(Codec),
    /// GPU-resident decode requires immutable memory or mmap container bytes.
    ResidentBackingUnsupported,
    /// A directory or complete-payload digest does not match its bytes.
    HashMismatch,
    /// A payload codec failed while encoding or decoding.
    CompressionFailed,
    /// A block backend returned metadata inconsistent with the decode request.
    InvalidDecodeReport,
    /// A block backend failed and supplied a diagnostic.
    BlockDecodeFailed(String),
    /// A block backend could not allocate its internal working memory.
    BackendAllocationFailed,
    /// No mounted container contains the requested asset.
    MissingAsset(prism_asset::StableGuid),
    /// The requested payload range exceeds the raw payload length.
    InvalidRange,
    /// A payload alignment is zero or not a power of two.
    InvalidAlignment,
    /// The caller-provided output buffer has an invalid length.
    LengthMismatch,
    /// The backing range source failed while serving a request.
    Source(String),
    /// The batch range policy cannot produce a bounded physical read.
    InvalidBatchPolicy,
    /// An explicit resource policy rejected work before allocation or decode.
    ResourceLimit {
        /// Name of the limited resource.
        resource: &'static str,
        /// Requested or declared amount.
        requested: u64,
        /// Configured maximum.
        limit: u64,
    },
    /// A fallible byte-buffer allocation was refused by the allocator.
    AllocationFailed {
        /// Requested allocation size.
        bytes: u64,
    },
    /// Bytes trailing a container are not a valid incremental patch segment.
    NotAPatchSegment,
    /// An incremental patch segment declares an unsupported patch version.
    PatchUnsupportedVersion(u16),
    /// An incremental patch segment was built against different base bytes.
    PatchBaseMismatch {
        /// Base container digest recorded inside the patch segment.
        expected: [u8; 32],
        /// Base container digest of the container the patch is mounted on.
        found: [u8; 32],
    },
    /// The base container layout cannot carry an incremental patch segment.
    PatchBaseVersionUnsupported(u16),
    /// A GUID appears more than once inside one incremental patch segment.
    PatchDuplicateGuid(prism_asset::StableGuid),
    /// A patch delete record names a GUID that is not in the patched view.
    PatchDeleteMissing(prism_asset::StableGuid),
    /// A patch record payload digest does not match the record.
    PatchHashMismatch,
    /// A chunk plan could not describe the compacted container.
    ChunkPlan(String),
    /// A caller demanded a signature but the container carries no signature
    /// segment.
    SignatureMissing,
    /// A signature segment is not a canonical encoding this crate writes.
    SignatureCorrupt,
    /// A signature segment declares an unsupported framing version.
    SignatureUnsupportedVersion(u16),
    /// A signature segment declares an unsupported authentication algorithm.
    SignatureUnsupportedAlgorithm(u16),
    /// A signature segment's claims do not describe the mounted container.
    SignatureScopeMismatch,
    /// A signature segment's keyed MAC does not match its claims.
    SignatureVerifyFailed,
    /// Signing was requested for bytes that already carry a signature segment.
    SignatureAlreadyPresent,
    /// A signature key cannot be used because the supplied secret was empty.
    SignatureKeyInvalid,
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("container is truncated"),
            Self::BadMagic => f.write_str("invalid container magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported container version {v}"),
            Self::InvalidHeader => f.write_str("invalid container header"),
            Self::InvalidDirectory => f.write_str("invalid container directory"),
            Self::IntegerOverflow => f.write_str("container integer arithmetic overflow"),
            Self::OutOfBounds => f.write_str("container range is out of bounds"),
            Self::DuplicateGuid(g) => write!(f, "duplicate asset guid {g:?}"),
            Self::UnsupportedCodec(c) => write!(f, "unsupported payload codec {c}"),
            Self::CodecNotSupportedForLayout(codec) => {
                write!(
                    f,
                    "payload codec {codec:?} is not supported for this layout"
                )
            }
            Self::ResidentBackingUnsupported => f.write_str(
                "GPU-resident decode requires memory-backed or mmap-backed container bytes",
            ),
            Self::HashMismatch => f.write_str("container or payload hash mismatch"),
            Self::CompressionFailed => f.write_str("container payload compression failed"),
            Self::InvalidDecodeReport => f.write_str("inconsistent block decode report"),
            Self::BlockDecodeFailed(error) => write!(f, "block decode backend failed: {error}"),
            Self::BackendAllocationFailed => {
                f.write_str("block decode backend working-memory allocation failed")
            }
            Self::MissingAsset(g) => write!(f, "asset {g:?} is not mounted"),
            Self::InvalidRange => f.write_str("requested asset range is invalid"),
            Self::InvalidAlignment => f.write_str("payload alignment is invalid"),
            Self::LengthMismatch => f.write_str("output buffer length does not match range"),
            Self::Source(error) => write!(f, "container range source failed: {error}"),
            Self::InvalidBatchPolicy => f.write_str("invalid range batch policy"),
            Self::ResourceLimit {
                resource,
                requested,
                limit,
            } => write!(
                f,
                "container {resource} limit exceeded: {requested} > {limit}"
            ),
            Self::AllocationFailed { bytes } => {
                write!(f, "container allocation of {bytes} bytes failed")
            }
            Self::NotAPatchSegment => f.write_str("trailing bytes are not a patch segment"),
            Self::PatchUnsupportedVersion(version) => {
                write!(f, "unsupported incremental patch version {version}")
            }
            Self::PatchBaseMismatch { expected, found } => write!(
                f,
                "incremental patch base mismatch: patch expects {} but base is {}",
                hex(expected),
                hex(found)
            ),
            Self::PatchBaseVersionUnsupported(version) => {
                write!(
                    f,
                    "base container version {version} cannot carry a patch segment"
                )
            }
            Self::PatchDuplicateGuid(guid) => {
                write!(f, "duplicate guid {guid:?} in incremental patch")
            }
            Self::PatchDeleteMissing(guid) => {
                write!(f, "incremental patch deletes missing guid {guid:?}")
            }
            Self::PatchHashMismatch => f.write_str("incremental patch digest mismatch"),
            Self::ChunkPlan(error) => write!(f, "chunk plan rejected: {error}"),
            Self::SignatureMissing => f.write_str("container carries no signature segment"),
            Self::SignatureCorrupt => f.write_str("signature segment is not canonical"),
            Self::SignatureUnsupportedVersion(version) => {
                write!(f, "unsupported signature segment version {version}")
            }
            Self::SignatureUnsupportedAlgorithm(algorithm) => {
                write!(f, "unsupported signature algorithm {algorithm}")
            }
            Self::SignatureScopeMismatch => {
                f.write_str("signature claims do not describe this container")
            }
            Self::SignatureVerifyFailed => f.write_str("container signature verification failed"),
            Self::SignatureAlreadyPresent => {
                f.write_str("container bytes already carry a signature segment")
            }
            Self::SignatureKeyInvalid => {
                f.write_str("signature key derivation rejected the secret")
            }
        }
    }
}

impl std::error::Error for ContainerError {}

/// Lower-case hexadecimal rendering of a digest for diagnostics.
fn hex(bytes: &[u8; 32]) -> String {
    use core::fmt::Write as _;

    let mut out = String::with_capacity(64);
    for byte in bytes {
        if write!(out, "{byte:02x}").is_err() {
            return String::from("unavailable");
        }
    }
    out
}

pub(crate) fn read_u16(b: &[u8], at: usize) -> Result<u16, ContainerError> {
    let end = at.checked_add(2).ok_or(ContainerError::IntegerOverflow)?;
    Ok(u16::from_le_bytes(
        b.get(at..end)
            .ok_or(ContainerError::Truncated)?
            .try_into()
            .unwrap(),
    ))
}
pub(crate) fn read_u32(b: &[u8], at: usize) -> Result<u32, ContainerError> {
    let end = at.checked_add(4).ok_or(ContainerError::IntegerOverflow)?;
    Ok(u32::from_le_bytes(
        b.get(at..end)
            .ok_or(ContainerError::Truncated)?
            .try_into()
            .unwrap(),
    ))
}
pub(crate) fn read_u64(b: &[u8], at: usize) -> Result<u64, ContainerError> {
    let end = at.checked_add(8).ok_or(ContainerError::IntegerOverflow)?;
    Ok(u64::from_le_bytes(
        b.get(at..end)
            .ok_or(ContainerError::Truncated)?
            .try_into()
            .unwrap(),
    ))
}
