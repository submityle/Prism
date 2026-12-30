//! Deterministic wire format for terrain-derived collision cells.
//!
//! [`TerrainCollisionCellCodec`] encodes one
//! [`TerrainCollisionCellSnapshot`] into a self-describing `PTCC` v2 frame and
//! decodes it back with every structural check performed *before* any heap
//! allocation is committed. A rejected frame never produces a partial snapshot,
//! so the caller's previous physics snapshot always stays intact.
//!
//! # Frame layout
//!
//! All integers are little endian. The header is
//! [`TERRAIN_COLLISION_HEADER_BYTES`] bytes, followed by the body and then a
//! trailing CRC-32 over header and body.
//!
//! | Offset | Size | Field |
//! | --- | --- | --- |
//! | 0 | 4 | magic `PTCC` |
//! | 4 | 2 | format version |
//! | 6 | 2 | flags, must be zero |
//! | 8 | 4 | header bytes, must be [`TERRAIN_COLLISION_HEADER_BYTES`] |
//! | 12 | 4 | reserved, must be zero |
//! | 16 | 8 | body bytes |
//! | 24 | 8 | content hash over the body streams |
//! | 32 | 1 | format: `0` triangle soup, `1` heightfield patch |
//! | 33 | 1 | sector level |
//! | 34 | 2 | reserved, must be zero |
//! | 36 | 4 | vertex count |
//! | 40 | 4 | triangle count |
//! | 44 | 4 | patch segment count, zero for a soup |
//! | 48 | 24 | sector `x`, `y`, `z` as `i64` |
//! | 72 | 8 | source revision |
//! | 80 | 16 | patch origin `x`, `z` as `f64` |
//! | 96 | 16 | patch spacing `x`, `z` as `f64` |
//! | 112 | 4 | patch side, zero for a soup |
//! | 116 | 4 | patch height count, zero for a soup |
//! | 120 | 40 | reserved, must be zero |
//! | 160 | 4 | target side morph ladder level |
//! | 164 | 4 | target side LOD difference |
//! | 168 | 4 | target side `Q0.32` morph image |
//! | 172 | 1 | target side representation: `1` heightfield, `2` dual contouring |
//! | 173 | 1 | switch window: `0` stable, `1` transitioning |
//! | 174 | 1 | outgoing side representation, zero when stable |
//! | 175 | 1 | reserved, must be zero |
//! | 176 | 4 | outgoing side morph ladder level, zero when stable |
//! | 180 | 4 | outgoing side LOD difference, zero when stable |
//! | 184 | 4 | outgoing side `Q0.32` morph image, zero when stable |
//! | 188 | 4 | reserved, must be zero |
//!
//! The body is the concatenation of the position stream (`12` bytes per
//! vertex), the normal stream (`12` bytes per vertex), the triangle stream (`12`
//! bytes per triangle) and, for a patch, the height stream (`4` bytes per
//! lattice sample). Nothing is padded, so the encoding is a pure function of the
//! snapshot.
//!
//! # The phase block
//!
//! A v2 header names the collision *side* it carries and, when the cell is in a
//! representation-switch window, the side that stays resident until the window
//! closes. Both sides are recorded as a representation tag plus a morph ladder
//! node *and* that node's `Q0.32` image, so a frame that disagrees with itself is
//! refused instead of being interpreted. A stable frame must leave the whole
//! outgoing block zero, and a heightfield side must carry a patch payload while a
//! dual-contoured side must carry a soup payload; anything else is a refusal.

use alloc::vec::Vec;
use core::fmt;

use prism_world_stream::{CellManifest, SectorId};
use prism_world_terrain::CollisionFormat;

use crate::checksum::crc32;
use crate::terrain_collision::{
    TerrainCollisionCellDecoder, TerrainCollisionCellSnapshot, TerrainCollisionMesh,
    TerrainCollisionMeshError, TerrainCollisionPatch, TerrainCollisionStream,
};
use crate::terrain_collision_lod::{
    CellCollisionPhase, CellCollisionPhaseError, CollisionSide, COLLISION_PHASE_TAG_STABLE,
};

/// Format version written into every [`TerrainCollisionCellCodec`] frame.
pub const TERRAIN_COLLISION_CODEC_VERSION: u16 = 2;
/// Magic bytes that open every frame.
pub const TERRAIN_COLLISION_MAGIC: [u8; 4] = *b"PTCC";
/// Header size in bytes.
pub const TERRAIN_COLLISION_HEADER_BYTES: usize = 192;

/// Offset of the target side's morph ladder level in a `PTCC` v2 header.
const OFF_MORPH_LEVEL: usize = 160;

/// Offset of the target side's LOD difference in a `PTCC` v2 header.
const OFF_MORPH_DELTA: usize = 164;

/// Offset of the target side's `Q0.32` morph image in a `PTCC` v2 header.
const OFF_MORPH_LOCAL: usize = 168;

/// Offset of the target side's representation tag in a `PTCC` v2 header.
const OFF_KIND: usize = 172;

/// Offset of the switch-window tag in a `PTCC` v2 header.
const OFF_TRANSITION: usize = 173;

/// Offset of the outgoing side's representation tag in a `PTCC` v2 header.
const OFF_OUTGOING_KIND: usize = 174;

/// Offset of the first reserved phase byte in a `PTCC` v2 header.
const OFF_PHASE_RESERVED: usize = 175;

/// Offset of the outgoing side's morph ladder level in a `PTCC` v2 header.
const OFF_OUTGOING_LEVEL: usize = 176;

/// Offset of the outgoing side's LOD difference in a `PTCC` v2 header.
const OFF_OUTGOING_DELTA: usize = 180;

/// Offset of the outgoing side's `Q0.32` morph image in a `PTCC` v2 header.
const OFF_OUTGOING_LOCAL: usize = 184;

/// Offset of the trailing reserved phase bytes in a `PTCC` v2 header.
const OFF_PHASE_TAIL: usize = 188;
/// Trailing CRC size in bytes.
pub const TERRAIN_COLLISION_CHECKSUM_BYTES: usize = 4;

/// Bytes one position or normal occupies in the body.
const VERTEX_BYTES: usize = 12;
/// Bytes one triangle occupies in the body.
const TRIANGLE_BYTES: usize = 12;
/// Bytes one patch height occupies in the body.
const HEIGHT_BYTES: usize = 4;

/// Format tag of a triangle soup.
const FORMAT_SOUP: u8 = 0;
/// Format tag of a heightfield patch.
const FORMAT_PATCH: u8 = 1;

/// Resource a [`TerrainCollisionCodecLimits`] bound applies to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainCollisionCodecResource {
    /// Encoded payload length.
    PayloadBytes,
    /// Vertex count.
    Vertices,
    /// Triangle count.
    Triangles,
    /// Decoded stream bytes.
    DecodedBytes,
}

impl fmt::Display for TerrainCollisionCodecResource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::PayloadBytes => "payload bytes",
            Self::Vertices => "vertices",
            Self::Triangles => "triangles",
            Self::DecodedBytes => "decoded bytes",
        };
        f.write_str(name)
    }
}

/// Failures a collision cell frame can report.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainCollisionCodecError {
    /// A byte count does not fit the wire representation or the address space.
    SizeOverflow,
    /// The decoder could not reserve decoded storage.
    AllocationFailed,
    /// A declared count exceeds its configured limit.
    LimitExceeded {
        /// Bound that was exceeded.
        resource: TerrainCollisionCodecResource,
        /// Count the frame declared.
        required: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// The frame ends before the declared structure does.
    Truncated {
        /// Bytes the structure needs.
        needed: usize,
        /// Bytes actually present.
        found: usize,
    },
    /// Bytes remain after the declared structure.
    TrailingBytes {
        /// Bytes the frame declares.
        declared: usize,
        /// Bytes actually present.
        found: usize,
    },
    /// The magic bytes are not [`TERRAIN_COLLISION_MAGIC`].
    InvalidMagic {
        /// Magic bytes found.
        found: [u8; 4],
    },
    /// The format version is not [`TERRAIN_COLLISION_CODEC_VERSION`].
    UnsupportedVersion {
        /// Version found.
        found: u16,
    },
    /// A header field violates the format.
    InvalidHeader {
        /// Offending field name.
        field: &'static str,
    },
    /// The declared body length disagrees with the declared counts.
    BodyLengthMismatch {
        /// Body length declared by the header.
        declared: u64,
        /// Body length implied by the counts.
        expected: u64,
    },
    /// The trailing CRC does not match the header and body.
    ChecksumMismatch {
        /// CRC recorded in the frame.
        expected: u32,
        /// CRC computed over header and body.
        found: u32,
    },
    /// The encoded sector is not the manifest's sector.
    ManifestSectorMismatch {
        /// Sector declared by the manifest.
        manifest: SectorId,
        /// Sector recorded in the frame.
        encoded: SectorId,
    },
    /// The recorded content hash does not match the body streams.
    ContentHashMismatch {
        /// Hash recorded in the frame.
        declared: u64,
        /// Hash computed over the body streams.
        computed: u64,
    },
    /// The body violates a mesh invariant.
    Mesh(TerrainCollisionMeshError),
    /// The collision phase block, or its agreement with the payload, is invalid.
    Phase(CellCollisionPhaseError),
}

impl fmt::Display for TerrainCollisionCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow => f.write_str("collision cell size overflows the wire format"),
            Self::AllocationFailed => f.write_str("collision cell decode allocation failed"),
            Self::LimitExceeded {
                resource,
                required,
                limit,
            } => write!(
                f,
                "collision cell {resource} {required} exceeds limit {limit}"
            ),
            Self::Truncated { needed, found } => write!(
                f,
                "collision cell truncated: needs {needed} bytes, found {found}"
            ),
            Self::TrailingBytes { declared, found } => write!(
                f,
                "collision cell has trailing bytes: declared {declared}, found {found}"
            ),
            Self::InvalidMagic { found } => write!(f, "collision cell magic {found:?} is invalid"),
            Self::UnsupportedVersion { found } => {
                write!(f, "collision cell version {found} is unsupported")
            }
            Self::InvalidHeader { field } => {
                write!(f, "collision cell header field {field} is invalid")
            }
            Self::BodyLengthMismatch { declared, expected } => write!(
                f,
                "collision cell body length {declared} does not match counts ({expected})"
            ),
            Self::ChecksumMismatch { expected, found } => write!(
                f,
                "collision cell checksum {found:#010x} does not match {expected:#010x}"
            ),
            Self::ManifestSectorMismatch { manifest, encoded } => write!(
                f,
                "collision cell sector mismatch: manifest {manifest:?}, encoded {encoded:?}"
            ),
            Self::ContentHashMismatch { declared, computed } => write!(
                f,
                "collision cell content hash {computed:#018x} does not match {declared:#018x}"
            ),
            Self::Mesh(error) => write!(f, "collision cell geometry is invalid: {error}"),
            Self::Phase(error) => write!(f, "collision cell phase is invalid: {error}"),
        }
    }
}

impl std::error::Error for TerrainCollisionCodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mesh(error) => Some(error),
            Self::Phase(error) => Some(error),
            _ => None,
        }
    }
}

/// Bounds the decoder enforces before it allocates decoded streams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainCollisionCodecLimits {
    /// Maximum accepted payload length in bytes.
    pub max_payload_bytes: usize,
    /// Maximum accepted vertex count.
    pub max_vertices: usize,
    /// Maximum accepted triangle count.
    pub max_triangles: usize,
    /// Maximum accepted decoded stream bytes.
    pub max_decoded_bytes: usize,
}

impl TerrainCollisionCodecLimits {
    /// Creates limits from their plain values.
    #[must_use]
    pub const fn new(
        max_payload_bytes: usize,
        max_vertices: usize,
        max_triangles: usize,
        max_decoded_bytes: usize,
    ) -> Self {
        Self {
            max_payload_bytes,
            max_vertices,
            max_triangles,
            max_decoded_bytes,
        }
    }
}

impl Default for TerrainCollisionCodecLimits {
    fn default() -> Self {
        Self::new(1 << 24, 1 << 20, 1 << 20, 1 << 26)
    }
}

/// Header fields a frame declares, once structurally validated.
#[derive(Clone, Copy, Debug)]
struct FrameHeader {
    body_bytes: u64,
    content_hash: u64,
    format: CollisionFormat,
    sector: SectorId,
    revision: u64,
    vertices: u32,
    triangles: u32,
    patch: Option<FramePatch>,
    phase: CellCollisionPhase,
}

/// Patch fields a frame declares, once structurally validated.
#[derive(Clone, Copy, Debug)]
struct FramePatch {
    origin: [f64; 2],
    spacing: [f64; 2],
    segments: u32,
    side: u32,
    heights: u32,
}

/// Reads one byte, or reports truncation.
fn read_byte(bytes: &[u8], offset: usize) -> Result<u8, TerrainCollisionCodecError> {
    bytes
        .get(offset)
        .copied()
        .ok_or(TerrainCollisionCodecError::Truncated {
            needed: offset.saturating_add(1),
            found: bytes.len(),
        })
}

/// Reads exactly `N` bytes, or reports truncation.
fn read_array<const N: usize>(
    bytes: &[u8],
    offset: usize,
) -> Result<[u8; N], TerrainCollisionCodecError> {
    let end = offset.saturating_add(N);
    let slice = bytes
        .get(offset..end)
        .ok_or(TerrainCollisionCodecError::Truncated {
            needed: end,
            found: bytes.len(),
        })?;
    <[u8; N]>::try_from(slice).map_err(|_| TerrainCollisionCodecError::Truncated {
        needed: end,
        found: bytes.len(),
    })
}

/// Reads one little-endian `u16`.
fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, TerrainCollisionCodecError> {
    read_array::<2>(bytes, offset).map(u16::from_le_bytes)
}

/// Reads one little-endian `u32`.
fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, TerrainCollisionCodecError> {
    read_array::<4>(bytes, offset).map(u32::from_le_bytes)
}

/// Reads one little-endian `u64`.
fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, TerrainCollisionCodecError> {
    read_array::<8>(bytes, offset).map(u64::from_le_bytes)
}

/// Reads one little-endian `i64`.
fn read_i64(bytes: &[u8], offset: usize) -> Result<i64, TerrainCollisionCodecError> {
    read_array::<8>(bytes, offset).map(i64::from_le_bytes)
}

/// Reads one little-endian `f64`.
fn read_f64(bytes: &[u8], offset: usize) -> Result<f64, TerrainCollisionCodecError> {
    read_array::<8>(bytes, offset).map(f64::from_le_bytes)
}

/// Returns whether a byte range is entirely zero.
fn all_zero(bytes: &[u8], start: usize, end: usize) -> bool {
    bytes
        .get(start..end)
        .is_some_and(|slice| slice.iter().all(|byte| *byte == 0))
}

/// Parses and structurally validates the header of one frame.
fn parse_header(header: &[u8]) -> Result<FrameHeader, TerrainCollisionCodecError> {
    let magic = read_array::<4>(header, 0)?;
    if magic != TERRAIN_COLLISION_MAGIC {
        return Err(TerrainCollisionCodecError::InvalidMagic { found: magic });
    }
    let version = read_u16(header, 4)?;
    if version != TERRAIN_COLLISION_CODEC_VERSION {
        return Err(TerrainCollisionCodecError::UnsupportedVersion { found: version });
    }
    if read_u16(header, 6)? != 0 {
        return Err(TerrainCollisionCodecError::InvalidHeader { field: "flags" });
    }
    if read_u32(header, 8)? as usize != TERRAIN_COLLISION_HEADER_BYTES {
        return Err(TerrainCollisionCodecError::InvalidHeader {
            field: "header_bytes",
        });
    }
    if !all_zero(header, 12, 16) || !all_zero(header, 34, 36) || !all_zero(header, 120, 160) {
        return Err(TerrainCollisionCodecError::InvalidHeader { field: "reserved" });
    }
    let body_bytes = read_u64(header, 16)?;
    let content_hash = read_u64(header, 24)?;
    let format = match read_byte(header, 32)? {
        FORMAT_SOUP => CollisionFormat::TriangleSoup,
        FORMAT_PATCH => CollisionFormat::HeightfieldPatch,
        _ => {
            return Err(TerrainCollisionCodecError::InvalidHeader { field: "format" });
        }
    };
    let sector = SectorId::new(
        read_byte(header, 33)?,
        read_i64(header, 48)?,
        read_i64(header, 56)?,
        read_i64(header, 64)?,
    );
    let revision = read_u64(header, 72)?;
    let vertices = read_u32(header, 36)?;
    let triangles = read_u32(header, 40)?;
    let segments = read_u32(header, 44)?;
    let side = read_u32(header, 112)?;
    let heights = read_u32(header, 116)?;
    let origin = [read_f64(header, 80)?, read_f64(header, 88)?];
    let spacing = [read_f64(header, 96)?, read_f64(header, 104)?];
    let patch = match format {
        CollisionFormat::TriangleSoup => {
            if segments != 0
                || side != 0
                || heights != 0
                || origin != [0.0, 0.0]
                || spacing != [0.0, 0.0]
            {
                return Err(TerrainCollisionCodecError::InvalidHeader { field: "format" });
            }
            None
        }
        CollisionFormat::HeightfieldPatch => {
            let expected_side = segments.saturating_add(1);
            if segments == 0 {
                return Err(TerrainCollisionCodecError::Mesh(
                    TerrainCollisionMeshError::PatchSegmentsZero,
                ));
            }
            if side != expected_side {
                return Err(TerrainCollisionCodecError::Mesh(
                    TerrainCollisionMeshError::PatchSideMismatch { segments, side },
                ));
            }
            let expected_heights = u64::from(side).checked_mul(u64::from(side)).ok_or(
                TerrainCollisionCodecError::Mesh(TerrainCollisionMeshError::PatchLatticeOverflow {
                    side,
                }),
            )?;
            if u64::from(heights) != expected_heights {
                return Err(TerrainCollisionCodecError::Mesh(
                    TerrainCollisionMeshError::PatchHeightCountMismatch {
                        side,
                        heights: heights as usize,
                    },
                ));
            }
            Some(FramePatch {
                origin,
                spacing,
                segments,
                side,
                heights,
            })
        }
    };
    let phase = parse_phase(header, patch.is_some())?;
    Ok(FrameHeader {
        body_bytes,
        content_hash,
        format,
        sector,
        revision,
        vertices,
        triangles,
        patch,
        phase,
    })
}

/// Parses the `PTCC` v2 phase block and checks it against the payload format.
///
/// Every decision is a pure function of the borrowed header: a refused frame has
/// allocated nothing and therefore published nothing.
fn parse_phase(
    header: &[u8],
    patch: bool,
) -> Result<CellCollisionPhase, TerrainCollisionCodecError> {
    let target = CollisionSide::from_wire(
        read_byte(header, OFF_KIND)?,
        read_u32(header, OFF_MORPH_LEVEL)?,
        read_u32(header, OFF_MORPH_DELTA)?,
        read_u32(header, OFF_MORPH_LOCAL)?,
    )
    .map_err(TerrainCollisionCodecError::Phase)?;
    let transition = read_byte(header, OFF_TRANSITION)?;
    let outgoing = if transition == COLLISION_PHASE_TAG_STABLE {
        // A stable cell owns one side, so the whole outgoing block is reserved.
        if !all_zero(header, OFF_OUTGOING_KIND, TERRAIN_COLLISION_HEADER_BYTES) {
            return Err(TerrainCollisionCodecError::Phase(
                CellCollisionPhaseError::ReservedNotZero {
                    field: "outgoing side",
                },
            ));
        }
        None
    } else {
        if !all_zero(header, OFF_PHASE_RESERVED, OFF_OUTGOING_LEVEL)
            || !all_zero(header, OFF_PHASE_TAIL, TERRAIN_COLLISION_HEADER_BYTES)
        {
            return Err(TerrainCollisionCodecError::Phase(
                CellCollisionPhaseError::ReservedNotZero {
                    field: "phase reserved",
                },
            ));
        }
        Some(
            CollisionSide::from_wire(
                read_byte(header, OFF_OUTGOING_KIND)?,
                read_u32(header, OFF_OUTGOING_LEVEL)?,
                read_u32(header, OFF_OUTGOING_DELTA)?,
                read_u32(header, OFF_OUTGOING_LOCAL)?,
            )
            .map_err(TerrainCollisionCodecError::Phase)?,
        )
    };
    let phase = CellCollisionPhase::from_wire(transition, target, outgoing)
        .map_err(TerrainCollisionCodecError::Phase)?;
    let mut index = 0;
    while let Some(side) = phase.side(index) {
        if side.governs_lattice() != patch {
            return Err(TerrainCollisionCodecError::Phase(
                CellCollisionPhaseError::RepresentationFormatMismatch {
                    kind: side.kind(),
                    patch,
                },
            ));
        }
        index += 1;
    }
    Ok(phase)
}

/// Returns the body bytes the header's counts imply.
fn expected_body_bytes(
    vertices: u32,
    triangles: u32,
    heights: u32,
) -> Result<u64, TerrainCollisionCodecError> {
    let vertices = u64::from(vertices);
    let triangles = u64::from(triangles);
    let heights = u64::from(heights);
    vertices
        .checked_mul((VERTEX_BYTES as u64).saturating_mul(2))
        .and_then(|bytes| bytes.checked_add(triangles.checked_mul(TRIANGLE_BYTES as u64)?))
        .and_then(|bytes| bytes.checked_add(heights.checked_mul(HEIGHT_BYTES as u64)?))
        .ok_or(TerrainCollisionCodecError::SizeOverflow)
}

/// Preflights every decoded coordinate and index on the borrowed body.
fn preflight_body(
    body: &[u8],
    vertices: u32,
    triangles: u32,
    heights: u32,
) -> Result<(), TerrainCollisionCodecError> {
    let positions = body
        .get(..VERTEX_BYTES.saturating_mul(vertices as usize))
        .ok_or(TerrainCollisionCodecError::Truncated {
            needed: VERTEX_BYTES.saturating_mul(vertices as usize),
            found: body.len(),
        })?;
    for (element, chunk) in positions.chunks_exact(VERTEX_BYTES).enumerate() {
        for axis in 0..3 {
            let start = axis * 4;
            let bytes = read_array::<4>(chunk, start)?;
            if !f32::from_le_bytes(bytes).is_finite() {
                return Err(TerrainCollisionCodecError::Mesh(
                    TerrainCollisionMeshError::NonFiniteCoordinate {
                        stream: TerrainCollisionStream::Positions,
                        element: element as u32,
                    },
                ));
            }
        }
    }
    let normals_start = VERTEX_BYTES.saturating_mul(vertices as usize);
    let normals_end = normals_start.saturating_add(VERTEX_BYTES.saturating_mul(vertices as usize));
    let normals =
        body.get(normals_start..normals_end)
            .ok_or(TerrainCollisionCodecError::Truncated {
                needed: normals_end,
                found: body.len(),
            })?;
    for (element, chunk) in normals.chunks_exact(VERTEX_BYTES).enumerate() {
        for axis in 0..3 {
            let bytes = read_array::<4>(chunk, axis * 4)?;
            if !f32::from_le_bytes(bytes).is_finite() {
                return Err(TerrainCollisionCodecError::Mesh(
                    TerrainCollisionMeshError::NonFiniteCoordinate {
                        stream: TerrainCollisionStream::Normals,
                        element: element as u32,
                    },
                ));
            }
        }
    }
    let indices_end = normals_end.saturating_add(TRIANGLE_BYTES.saturating_mul(triangles as usize));
    let indices =
        body.get(normals_end..indices_end)
            .ok_or(TerrainCollisionCodecError::Truncated {
                needed: indices_end,
                found: body.len(),
            })?;
    for (triangle, chunk) in indices.chunks_exact(TRIANGLE_BYTES).enumerate() {
        for corner in 0..3 {
            let index = read_u32(chunk, corner * 4)?;
            if index >= vertices {
                return Err(TerrainCollisionCodecError::Mesh(
                    TerrainCollisionMeshError::IndexOutOfRange {
                        triangle: triangle as u32,
                        index,
                        vertices,
                    },
                ));
            }
        }
    }
    let heights_end = indices_end.saturating_add(HEIGHT_BYTES.saturating_mul(heights as usize));
    let heights =
        body.get(indices_end..heights_end)
            .ok_or(TerrainCollisionCodecError::Truncated {
                needed: heights_end,
                found: body.len(),
            })?;
    for (element, chunk) in heights.chunks_exact(HEIGHT_BYTES).enumerate() {
        let bytes = read_array::<4>(chunk, 0)?;
        if !f32::from_le_bytes(bytes).is_finite() {
            return Err(TerrainCollisionCodecError::Mesh(
                TerrainCollisionMeshError::NonFiniteCoordinate {
                    stream: TerrainCollisionStream::PatchHeights,
                    element: element as u32,
                },
            ));
        }
    }
    Ok(())
}

/// Copies a body stream into a typed vector without panicking on allocation.
fn decode_stream<T, const N: usize>(
    bytes: &[u8],
    count: usize,
    convert: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>, TerrainCollisionCodecError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| TerrainCollisionCodecError::AllocationFailed)?;
    for chunk in bytes.chunks_exact(N) {
        let array =
            <[u8; N]>::try_from(chunk).map_err(|_| TerrainCollisionCodecError::AllocationFailed)?;
        values.push(convert(array));
    }
    if values.len() != count {
        return Err(TerrainCollisionCodecError::Truncated {
            needed: count.saturating_mul(N),
            found: bytes.len(),
        });
    }
    Ok(values)
}

/// Decodes one complete frame into an owned snapshot.
fn decode_payload(
    manifest: &CellManifest,
    payload: &[u8],
    limits: TerrainCollisionCodecLimits,
) -> Result<TerrainCollisionCellSnapshot, TerrainCollisionCodecError> {
    if payload.len()
        < TERRAIN_COLLISION_HEADER_BYTES.saturating_add(TERRAIN_COLLISION_CHECKSUM_BYTES)
    {
        return Err(TerrainCollisionCodecError::Truncated {
            needed: TERRAIN_COLLISION_HEADER_BYTES.saturating_add(TERRAIN_COLLISION_CHECKSUM_BYTES),
            found: payload.len(),
        });
    }
    let header = parse_header(payload.get(..TERRAIN_COLLISION_HEADER_BYTES).ok_or(
        TerrainCollisionCodecError::Truncated {
            needed: TERRAIN_COLLISION_HEADER_BYTES,
            found: payload.len(),
        },
    )?)?;
    let height_count = header.patch.map_or(0, |patch| patch.heights);
    let expected = expected_body_bytes(header.vertices, header.triangles, height_count)?;
    if header.body_bytes != expected {
        return Err(TerrainCollisionCodecError::BodyLengthMismatch {
            declared: header.body_bytes,
            expected,
        });
    }
    let body_len =
        usize::try_from(header.body_bytes).map_err(|_| TerrainCollisionCodecError::SizeOverflow)?;
    let declared = TERRAIN_COLLISION_HEADER_BYTES
        .checked_add(body_len)
        .and_then(|total| total.checked_add(TERRAIN_COLLISION_CHECKSUM_BYTES))
        .ok_or(TerrainCollisionCodecError::SizeOverflow)?;
    if payload.len() < declared {
        return Err(TerrainCollisionCodecError::Truncated {
            needed: declared,
            found: payload.len(),
        });
    }
    if payload.len() > declared {
        return Err(TerrainCollisionCodecError::TrailingBytes {
            declared,
            found: payload.len(),
        });
    }
    if payload.len() > limits.max_payload_bytes {
        return Err(TerrainCollisionCodecError::LimitExceeded {
            resource: TerrainCollisionCodecResource::PayloadBytes,
            required: payload.len(),
            limit: limits.max_payload_bytes,
        });
    }
    if header.vertices as usize > limits.max_vertices {
        return Err(TerrainCollisionCodecError::LimitExceeded {
            resource: TerrainCollisionCodecResource::Vertices,
            required: header.vertices as usize,
            limit: limits.max_vertices,
        });
    }
    if header.triangles as usize > limits.max_triangles {
        return Err(TerrainCollisionCodecError::LimitExceeded {
            resource: TerrainCollisionCodecResource::Triangles,
            required: header.triangles as usize,
            limit: limits.max_triangles,
        });
    }
    if body_len > limits.max_decoded_bytes {
        return Err(TerrainCollisionCodecError::LimitExceeded {
            resource: TerrainCollisionCodecResource::DecodedBytes,
            required: body_len,
            limit: limits.max_decoded_bytes,
        });
    }
    let body = payload
        .get(
            TERRAIN_COLLISION_HEADER_BYTES..TERRAIN_COLLISION_HEADER_BYTES.saturating_add(body_len),
        )
        .ok_or(TerrainCollisionCodecError::Truncated {
            needed: declared,
            found: payload.len(),
        })?;
    let recorded_checksum = read_array::<4>(
        payload,
        TERRAIN_COLLISION_HEADER_BYTES.saturating_add(body_len),
    )?;
    let recorded_checksum = u32::from_le_bytes(recorded_checksum);
    let computed_checksum = crc32(
        payload
            .get(..TERRAIN_COLLISION_HEADER_BYTES.saturating_add(body_len))
            .ok_or(TerrainCollisionCodecError::Truncated {
                needed: declared,
                found: payload.len(),
            })?,
    );
    if computed_checksum != recorded_checksum {
        return Err(TerrainCollisionCodecError::ChecksumMismatch {
            expected: recorded_checksum,
            found: computed_checksum,
        });
    }
    if header.sector != manifest.sector {
        return Err(TerrainCollisionCodecError::ManifestSectorMismatch {
            manifest: manifest.sector,
            encoded: header.sector,
        });
    }
    let computed_hash = {
        let mut hash = crate::checksum::Fnv1a64::new();
        hash.write(body);
        hash.finish()
    };
    if computed_hash != header.content_hash {
        return Err(TerrainCollisionCodecError::ContentHashMismatch {
            declared: header.content_hash,
            computed: computed_hash,
        });
    }
    preflight_body(body, header.vertices, header.triangles, height_count)?;
    let vertices = header.vertices as usize;
    let triangles = header.triangles as usize;
    let positions_end = VERTEX_BYTES.saturating_mul(vertices);
    let normals_end = positions_end.saturating_add(VERTEX_BYTES.saturating_mul(vertices));
    let indices_end = normals_end.saturating_add(TRIANGLE_BYTES.saturating_mul(triangles));
    let positions = decode_stream::<[f32; 3], VERTEX_BYTES>(
        body.get(..positions_end).unwrap_or(&[]),
        vertices,
        decode_vertex,
    )?;
    let normals = decode_stream::<[f32; 3], VERTEX_BYTES>(
        body.get(positions_end..normals_end).unwrap_or(&[]),
        vertices,
        decode_vertex,
    )?;
    let indices = decode_stream::<[u32; 3], TRIANGLE_BYTES>(
        body.get(normals_end..indices_end).unwrap_or(&[]),
        triangles,
        decode_triangle,
    )?;
    let patch = match header.patch {
        Some(patch) => {
            let heights = decode_stream::<f32, HEIGHT_BYTES>(
                body.get(
                    indices_end
                        ..indices_end
                            .saturating_add(HEIGHT_BYTES.saturating_mul(patch.heights as usize)),
                )
                .unwrap_or(&[]),
                patch.heights as usize,
                decode_scalar,
            )?;
            Some(
                TerrainCollisionPatch::new(
                    patch.origin,
                    patch.spacing,
                    patch.segments,
                    patch.side,
                    heights,
                )
                .map_err(TerrainCollisionCodecError::Mesh)?,
            )
        }
        None => None,
    };
    let mesh = TerrainCollisionMesh::new(header.format, positions, normals, indices, patch)
        .map_err(TerrainCollisionCodecError::Mesh)?;
    TerrainCollisionCellSnapshot::new(manifest.sector, header.revision, mesh, header.phase)
        .map_err(TerrainCollisionCodecError::Phase)
}

/// Decodes one 12-byte vertex chunk.
fn decode_vertex(bytes: [u8; VERTEX_BYTES]) -> [f32; 3] {
    [
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
    ]
}

/// Decodes one 12-byte triangle chunk.
fn decode_triangle(bytes: [u8; TRIANGLE_BYTES]) -> [u32; 3] {
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
    ]
}

/// Decodes one 4-byte height chunk.
fn decode_scalar(bytes: [u8; HEIGHT_BYTES]) -> f32 {
    f32::from_le_bytes(bytes)
}

/// Appends one little-endian `u32` to a reserved buffer.
fn push_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

/// Appends one little-endian `f32` to a reserved buffer.
fn push_f32(buffer: &mut Vec<u8>, value: f32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

/// Encodes one snapshot into a complete `PTCC` v2 frame.
///
/// # Errors
///
/// [`TerrainCollisionCodecError::SizeOverflow`] when a count exceeds `u32` or the
/// frame length overflows, and
/// [`TerrainCollisionCodecError::AllocationFailed`] when the frame cannot be
/// reserved.
pub fn encode_cell_payload(
    snapshot: &TerrainCollisionCellSnapshot,
) -> Result<Vec<u8>, TerrainCollisionCodecError> {
    let mesh = snapshot.mesh();
    let vertices =
        u32::try_from(mesh.vertex_count()).map_err(|_| TerrainCollisionCodecError::SizeOverflow)?;
    let triangles = u32::try_from(mesh.triangle_count())
        .map_err(|_| TerrainCollisionCodecError::SizeOverflow)?;
    let heights = u32::try_from(mesh.patch().map_or(0, |patch| patch.heights().len()))
        .map_err(|_| TerrainCollisionCodecError::SizeOverflow)?;
    let body_bytes = expected_body_bytes(vertices, triangles, heights)?;
    let body_len =
        usize::try_from(body_bytes).map_err(|_| TerrainCollisionCodecError::SizeOverflow)?;
    let total = TERRAIN_COLLISION_HEADER_BYTES
        .checked_add(body_len)
        .and_then(|size| size.checked_add(TERRAIN_COLLISION_CHECKSUM_BYTES))
        .ok_or(TerrainCollisionCodecError::SizeOverflow)?;
    let mut frame = Vec::new();
    frame
        .try_reserve_exact(total)
        .map_err(|_| TerrainCollisionCodecError::AllocationFailed)?;
    let mut header = [0_u8; TERRAIN_COLLISION_HEADER_BYTES];
    header[0..4].copy_from_slice(&TERRAIN_COLLISION_MAGIC);
    header[4..6].copy_from_slice(&TERRAIN_COLLISION_CODEC_VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&(TERRAIN_COLLISION_HEADER_BYTES as u32).to_le_bytes());
    header[16..24].copy_from_slice(&body_bytes.to_le_bytes());
    header[24..32].copy_from_slice(&mesh.content_hash().to_le_bytes());
    let format_tag = match mesh.format() {
        CollisionFormat::TriangleSoup => FORMAT_SOUP,
        CollisionFormat::HeightfieldPatch => FORMAT_PATCH,
    };
    header[32] = format_tag;
    header[33] = snapshot.sector().level;
    header[36..40].copy_from_slice(&vertices.to_le_bytes());
    header[40..44].copy_from_slice(&triangles.to_le_bytes());
    header[48..56].copy_from_slice(&snapshot.sector().x.to_le_bytes());
    header[56..64].copy_from_slice(&snapshot.sector().y.to_le_bytes());
    header[64..72].copy_from_slice(&snapshot.sector().z.to_le_bytes());
    header[72..80].copy_from_slice(&snapshot.revision().to_le_bytes());
    if let Some(patch) = mesh.patch() {
        let origin = patch.origin();
        let spacing = patch.spacing();
        header[44..48].copy_from_slice(&patch.segments().to_le_bytes());
        header[80..88].copy_from_slice(&origin[0].to_le_bytes());
        header[88..96].copy_from_slice(&origin[1].to_le_bytes());
        header[96..104].copy_from_slice(&spacing[0].to_le_bytes());
        header[104..112].copy_from_slice(&spacing[1].to_le_bytes());
        header[112..116].copy_from_slice(&patch.side().to_le_bytes());
        header[116..120].copy_from_slice(&heights.to_le_bytes());
    }
    let phase = snapshot.phase();
    let target = phase.target();
    header[OFF_MORPH_LEVEL..OFF_MORPH_LEVEL + 4].copy_from_slice(&target.level().to_le_bytes());
    header[OFF_MORPH_DELTA..OFF_MORPH_DELTA + 4].copy_from_slice(&target.delta().to_le_bytes());
    header[OFF_MORPH_LOCAL..OFF_MORPH_LOCAL + 4].copy_from_slice(&target.local_q32().to_le_bytes());
    header[OFF_KIND] = target.tag();
    header[OFF_TRANSITION] = phase.tag();
    if let Some(outgoing) = phase.outgoing() {
        header[OFF_OUTGOING_KIND] = outgoing.tag();
        header[OFF_OUTGOING_LEVEL..OFF_OUTGOING_LEVEL + 4]
            .copy_from_slice(&outgoing.level().to_le_bytes());
        header[OFF_OUTGOING_DELTA..OFF_OUTGOING_DELTA + 4]
            .copy_from_slice(&outgoing.delta().to_le_bytes());
        header[OFF_OUTGOING_LOCAL..OFF_OUTGOING_LOCAL + 4]
            .copy_from_slice(&outgoing.local_q32().to_le_bytes());
    }
    frame.extend_from_slice(&header);
    for position in mesh.positions() {
        for value in position {
            push_f32(&mut frame, *value);
        }
    }
    for normal in mesh.normals() {
        for value in normal {
            push_f32(&mut frame, *value);
        }
    }
    for corners in mesh.indices() {
        for corner in corners {
            push_u32(&mut frame, *corner);
        }
    }
    if let Some(patch) = mesh.patch() {
        for height in patch.heights() {
            push_f32(&mut frame, *height);
        }
    }
    if frame.len() != TERRAIN_COLLISION_HEADER_BYTES.saturating_add(body_len) {
        return Err(TerrainCollisionCodecError::SizeOverflow);
    }
    let checksum = crc32(&frame);
    frame.extend_from_slice(&checksum.to_le_bytes());
    Ok(frame)
}

/// Deterministic `PTCC` v2 codec for terrain-derived collision cells.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainCollisionCellCodec {
    limits: TerrainCollisionCodecLimits,
}

impl TerrainCollisionCellCodec {
    /// Creates a codec with decode and allocation limits.
    #[must_use]
    pub const fn new(limits: TerrainCollisionCodecLimits) -> Self {
        Self { limits }
    }

    /// Returns the configured limits.
    #[must_use]
    pub const fn limits(&self) -> TerrainCollisionCodecLimits {
        self.limits
    }

    /// Encodes one snapshot into a complete frame.
    ///
    /// # Errors
    ///
    /// As [`encode_cell_payload`].
    pub fn encode(
        &self,
        snapshot: &TerrainCollisionCellSnapshot,
    ) -> Result<Vec<u8>, TerrainCollisionCodecError> {
        encode_cell_payload(snapshot)
    }

    /// Decodes and fully validates one frame.
    ///
    /// # Errors
    ///
    /// Any [`TerrainCollisionCodecError`]; nothing is published on failure.
    pub fn decode(
        &self,
        manifest: &CellManifest,
        payload: &[u8],
    ) -> Result<TerrainCollisionCellSnapshot, TerrainCollisionCodecError> {
        decode_payload(manifest, payload, self.limits)
    }
}

impl Default for TerrainCollisionCellCodec {
    fn default() -> Self {
        Self::new(TerrainCollisionCodecLimits::default())
    }
}

impl TerrainCollisionCellDecoder for TerrainCollisionCellCodec {
    type Error = TerrainCollisionCodecError;

    fn decode(
        &mut self,
        manifest: &CellManifest,
        payload: &[u8],
    ) -> Result<TerrainCollisionCellSnapshot, Self::Error> {
        decode_payload(manifest, payload, self.limits)
    }
}
