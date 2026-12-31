//! Optional trailing signature segment for container provenance.
//!
//! A container created without this segment is byte-identical to the layout
//! documented in [`crate::format`], and every reader path that does not ask for
//! a signature keeps treating it as before. Adding the segment appends exactly
//! [`SIGNATURE_SEGMENT_SIZE`] bytes after the last byte the reader already
//! accepts (the base container, plus any trailing `PAP1` incremental patch
//! segment), so no existing entry offset, directory record, or chunk table
//! entry changes.
//!
//! # Segment layout (little endian, 132 bytes)
//!
//! | offset | width | field |
//! | --- | --- | --- |
//! | 0 | 8 | magic `PRSMSIGN` |
//! | 8 | 2 | segment version, [`SIGNATURE_VERSION`] |
//! | 10 | 2 | algorithm, [`SIGNATURE_ALGORITHM_BLAKE3_KEYED`] |
//! | 12 | 4 | flags, must be zero |
//! | 16 | 8 | `covered_len`: signed body length in bytes |
//! | 24 | 2 | container format version the scope was computed for |
//! | 26 | 2 | reserved, must be zero |
//! | 28 | 4 | `entry_count` in the merged logical view |
//! | 32 | 4 | `chunk_count` |
//! | 36 | 32 | `content_hash` over the covered body |
//! | 68 | 32 | `entry_table_digest` over the canonical entry summary |
//! | 100 | 32 | keyed MAC over `magic ..= entry_table_digest` |
//!
//! Parsing is canonical: an accepted segment is exactly the encoding of the
//! fields it decodes to, so verification can re-encode the scope and MAC over
//! it instead of retaining the raw bytes. A segment whose magic matches but
//! whose framing is invalid is a hard error, never a silent fallback to an
//! unsigned read.
//!
//! # What the signature covers
//!
//! `covered_len` must equal the segment's own offset, so the signed scope is
//! "every byte the parser consumes": the base container from byte `0` to the
//! declared `total_len`, plus every trailing `PAP1` patch byte. Three claims
//! bind that range:
//!
//! - `content_hash` is the BLAKE3 hash of the covered bytes, so any edit to the
//!   header, directory, chunk table, padding, stored payload, or patch payload
//!   is detected;
//! - `entry_table_digest` is BLAKE3 over an order-independent-of-placement,
//!   canonical summary: `ENTRY_DOMAIN`, the entry count as `u32`, then, in
//!   ascending `StableGuid` order, `guid` (`u128` little endian), `raw_len`
//!   (`u64` little endian), and the entry's decoded-payload hash. It is computed
//!   from the merged logical view on both sides (patch upserts included, patch
//!   deletes excluded), so a writer and a verifier prove the same range;
//! - the MAC binds the segment fields themselves, so the declared scope cannot
//!   be edited into agreement with modified body bytes.
//!
//! # Security boundary (stated honestly)
//!
//! The only cryptographic primitive here is BLAKE3's keyed mode used as a
//! pseudorandom function, i.e. a shared-secret message authentication code.
//! This crate has no asymmetric signer (no `ed25519`/`rsa` dependency) and this
//! module does not add one. Consequences:
//!
//! - It authenticates *possession of the key*: any party able to produce
//!   containers with the same key can also produce signatures. There is **no
//!   non-repudiation**: a verifier cannot prove to a third party that a specific
//!   publisher produced a container, and the key must be shared with every
//!   producer, so producer compromise forges signatures.
//! - It does not hide anything: the container body stays in clear text, and
//!   there is no encryption.
//! - A verifier that does not ask for a signature ([`ContainerReader::new`] and
//!   friends) accepts a container whose segment was simply deleted. Fail-closed
//!   behaviour requires an entry point that demands a signature, such as
//!   [`ContainerReader::open_verified_signed`].
//! - Signing and patching compose only when the result is signed again: an
//!   incremental patch appended to a signed container leaves a stale signature
//!   that no longer covers the file, and verification rejects it.
//! - The signature says nothing about *when* a container was produced; replaying
//!   an older, correctly signed container is not detected here.

use alloc::vec::Vec;
use core::fmt;

use crate::format::{read_u16, read_u32, read_u64, ContainerError, EntryInfo};
use crate::range_source::{RangeSource, RangeSourceError};
use crate::reader::{read_from_source, ContainerReader};

/// Magic that identifies a trailing signature segment.
pub const SIGNATURE_MAGIC: [u8; 8] = *b"PRSMSIGN";

/// Version of the signature segment framing.
pub const SIGNATURE_VERSION: u16 = 1;

/// Algorithm identifier for BLAKE3 keyed authentication.
///
/// The keyed BLAKE3 mode is a PRF, so this is a shared-secret MAC; see the
/// module documentation for the properties it does not provide.
pub const SIGNATURE_ALGORITHM_BLAKE3_KEYED: u16 = 1;

/// Total encoded length of the signature segment in bytes.
pub const SIGNATURE_SEGMENT_SIZE: usize = 132;

/// Length of the authenticated header prefix, i.e. the MAC input is
/// `magic ..= entry_table_digest` and excludes trailing key material.
pub const SIGNATURE_HEADER_SIZE: usize = 100;

/// Offset of the MAC inside the signature segment.
pub const SIGNATURE_MAC_OFFSET: usize = SIGNATURE_HEADER_SIZE;

/// Required length of a [`SignatureKey`].
pub const SIGNATURE_KEY_LEN: usize = 32;

/// MAC domain separator, so a keyed hash of a segment can never be confused
/// with any other keyed hash computed by this crate.
const MAC_DOMAIN: &[u8] = b"prism.asset_container.signature.segment.v1";

/// Entry-table domain separator.
const ENTRY_DOMAIN: &[u8] = b"prism.asset_container.signature.entries.v1";

/// Key derivation context for [`SignatureKey::from_secret`].
const KEY_DERIVE_CONTEXT: &str = "prism asset container signature key v1";

/// Encoded width of one canonical entry summary record.
const ENTRY_RECORD_SIZE: usize = 16 + 8 + 32;

/// Fixed width of the canonical entry-table input prefix (entry count).
const ENTRY_PREFIX_SIZE: u64 = 4;

/// A shared secret used to authenticate and verify container signatures.
///
/// The value is a raw 32-byte PRF key. [`SignatureKey::from_secret`] derives one
/// from an arbitrary-length passphrase; the crate keeps no copy of the secret
/// and exposes no accessor, and the [`fmt::Debug`] output is redacted so a key
/// cannot leak through logs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SignatureKey([u8; SIGNATURE_KEY_LEN]);

impl SignatureKey {
    /// Wraps an existing 32-byte key.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; SIGNATURE_KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Derives a key from `secret` with BLAKE3's key-derivation mode.
    ///
    /// The secret must not be empty; an empty secret would make every caller
    /// share the same trivially guessable key, so it is rejected instead of
    /// being silently accepted.
    pub fn from_secret(secret: &[u8]) -> Result<Self, ContainerError> {
        if secret.is_empty() {
            return Err(ContainerError::SignatureKeyInvalid);
        }
        Ok(Self(blake3::derive_key(KEY_DERIVE_CONTEXT, secret)))
    }

    /// Authenticates `message` with this key and the module domain separator.
    fn mac(self, message: &[u8]) -> [u8; SIGNATURE_KEY_LEN] {
        let mut hasher = blake3::Hasher::new_keyed(&self.0);
        hasher.update(MAC_DOMAIN);
        hasher.update(message);
        *hasher.finalize().as_bytes()
    }
}

impl fmt::Debug for SignatureKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SignatureKey(<redacted>)")
    }
}

/// Work and size limits for signing and verification.
///
/// Every field is checked before the corresponding buffer is allocated or the
/// corresponding hash input is built, so a hostile segment cannot make a reader
/// allocate proportional to an unvalidated length. The limits are deliberately
/// separate from [`crate::ContainerReadLimits`]: container limits describe
/// mount-time validation, while these describe extra authentication work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignatureLimits {
    /// Maximum number of covered body bytes hashed in one sign or verify pass.
    pub max_covered_bytes: u64,
    /// Maximum encoded signature segment length.
    pub max_segment_bytes: u64,
    /// Maximum canonical entry-summary input length hashed in one pass.
    pub max_entry_digest_bytes: u64,
}

impl Default for SignatureLimits {
    fn default() -> Self {
        Self {
            max_covered_bytes: 1024 * 1024 * 1024,
            max_segment_bytes: 4096,
            // 1_048_576 entries at 56 bytes each, plus the count prefix.
            max_entry_digest_bytes: 64 * 1024 * 1024,
        }
    }
}

impl SignatureLimits {
    pub(crate) fn check(
        self,
        resource: &'static str,
        requested: u64,
        limit: u64,
    ) -> Result<(), ContainerError> {
        if requested > limit {
            return Err(ContainerError::ResourceLimit {
                resource,
                requested,
                limit,
            });
        }
        Ok(())
    }

    /// Rejects a covered range longer than `max_covered_bytes`.
    pub(crate) fn check_covered(self, covered_len: u64) -> Result<(), ContainerError> {
        self.check(
            "signature covered bytes",
            covered_len,
            self.max_covered_bytes,
        )
    }

    /// Rejects a segment longer than `max_segment_bytes`.
    pub(crate) fn check_segment(self, segment_len: u64) -> Result<(), ContainerError> {
        self.check(
            "signature segment bytes",
            segment_len,
            self.max_segment_bytes,
        )
    }

    /// Returns the canonical entry-summary input length for `count` entries.
    pub(crate) fn entry_digest_bytes(count: u64) -> Result<u64, ContainerError> {
        count
            .checked_mul(ENTRY_RECORD_SIZE as u64)
            .and_then(|bytes| bytes.checked_add(ENTRY_PREFIX_SIZE))
            .ok_or(ContainerError::IntegerOverflow)
    }

    /// Rejects an entry set whose canonical input would exceed
    /// `max_entry_digest_bytes`, returning that input length.
    pub(crate) fn check_entry_digest(self, count: u64) -> Result<u64, ContainerError> {
        let bytes = Self::entry_digest_bytes(count)?;
        self.check(
            "signature entry digest bytes",
            bytes,
            self.max_entry_digest_bytes,
        )?;
        Ok(bytes)
    }
}

/// The authenticated claims of one signature segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedScope {
    /// Number of body bytes this segment signs. Always the segment's own offset.
    pub covered_len: u64,
    /// Container format version the scope was computed for.
    pub container_version: u16,
    /// Number of entries in the merged logical view.
    pub entry_count: u32,
    /// Number of independently stored chunks.
    pub chunk_count: u32,
    /// BLAKE3 hash of the covered body bytes.
    pub content_hash: [u8; 32],
    /// Digest of the canonical entry summary.
    pub entry_table_digest: [u8; 32],
}

/// A parsed signature segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContainerSignature {
    /// Authenticated claims.
    pub scope: SignedScope,
    /// Keyed MAC over the segment fields.
    pub mac: [u8; 32],
    /// Offset of the segment, which is also the signed body length.
    pub segment_offset: u64,
}

impl ContainerSignature {
    /// Encodes the authenticated header prefix of this segment.
    ///
    /// The result is byte-identical to `segment[..SIGNATURE_HEADER_SIZE]` of the
    /// parsed segment because parsing rejects every non-canonical encoding.
    #[must_use]
    pub fn header_bytes(&self) -> [u8; SIGNATURE_HEADER_SIZE] {
        encode_header(&self.scope)
    }
}

fn encode_header(scope: &SignedScope) -> [u8; SIGNATURE_HEADER_SIZE] {
    let mut header = [0_u8; SIGNATURE_HEADER_SIZE];
    header[0..8].copy_from_slice(&SIGNATURE_MAGIC);
    header[8..10].copy_from_slice(&SIGNATURE_VERSION.to_le_bytes());
    header[10..12].copy_from_slice(&SIGNATURE_ALGORITHM_BLAKE3_KEYED.to_le_bytes());
    // flags at 12..16 stay zero, which is the only accepted value.
    header[16..24].copy_from_slice(&scope.covered_len.to_le_bytes());
    header[24..26].copy_from_slice(&scope.container_version.to_le_bytes());
    // reserved at 26..28 stays zero, which is the only accepted value.
    header[28..32].copy_from_slice(&scope.entry_count.to_le_bytes());
    header[32..36].copy_from_slice(&scope.chunk_count.to_le_bytes());
    header[36..68].copy_from_slice(&scope.content_hash);
    header[68..100].copy_from_slice(&scope.entry_table_digest);
    header
}

fn encode_segment(scope: &SignedScope, mac: &[u8; 32]) -> [u8; SIGNATURE_SEGMENT_SIZE] {
    let mut segment = [0_u8; SIGNATURE_SEGMENT_SIZE];
    segment[..SIGNATURE_HEADER_SIZE].copy_from_slice(&encode_header(scope));
    segment[SIGNATURE_HEADER_SIZE..].copy_from_slice(mac);
    segment
}

/// Returns whether `bytes` ends with something shaped like a signature segment.
///
/// This is a framing probe only: it never authenticates anything and never
/// rejects a container that merely happens to end with the magic bytes by
/// accident in a position the parser would otherwise treat as invalid tail.
#[cfg(feature = "mmap")]
#[must_use]
pub(crate) fn tail_present(bytes: &[u8]) -> bool {
    bytes.len() >= SIGNATURE_SEGMENT_SIZE
        && bytes[bytes.len() - SIGNATURE_SEGMENT_SIZE..][..SIGNATURE_MAGIC.len()] == SIGNATURE_MAGIC
}

/// Parses one segment whose magic has already matched.
fn parse_segment(
    segment: &[u8; SIGNATURE_SEGMENT_SIZE],
    segment_offset: u64,
) -> Result<ContainerSignature, ContainerError> {
    if segment[0..8] != SIGNATURE_MAGIC {
        return Err(ContainerError::SignatureCorrupt);
    }
    let version = read_u16(segment, 8)?;
    if version != SIGNATURE_VERSION {
        return Err(ContainerError::SignatureUnsupportedVersion(version));
    }
    let algorithm = read_u16(segment, 10)?;
    if algorithm != SIGNATURE_ALGORITHM_BLAKE3_KEYED {
        return Err(ContainerError::SignatureUnsupportedAlgorithm(algorithm));
    }
    if read_u32(segment, 12)? != 0 || read_u16(segment, 26)? != 0 {
        return Err(ContainerError::SignatureCorrupt);
    }
    let covered_len = read_u64(segment, 16)?;
    if covered_len != segment_offset {
        // A segment whose declared range is not the range it occupies cannot be
        // verified against any body, so the container is rejected outright
        // rather than read as if it were unsigned.
        return Err(ContainerError::SignatureScopeMismatch);
    }
    let scope = SignedScope {
        covered_len,
        container_version: read_u16(segment, 24)?,
        entry_count: read_u32(segment, 28)?,
        chunk_count: read_u32(segment, 32)?,
        content_hash: segment[36..68]
            .try_into()
            .map_err(|_| ContainerError::SignatureCorrupt)?,
        entry_table_digest: segment[68..100]
            .try_into()
            .map_err(|_| ContainerError::SignatureCorrupt)?,
    };
    let mac: [u8; 32] = segment[SIGNATURE_MAC_OFFSET..]
        .try_into()
        .map_err(|_| ContainerError::SignatureCorrupt)?;
    Ok(ContainerSignature {
        scope,
        mac,
        segment_offset,
    })
}

/// A [`RangeSource`] that exposes only the first `len` bytes of its inner source.
#[derive(Clone, Debug)]
pub(crate) struct BodySource<'a> {
    inner: &'a dyn RangeSource,
    len: u64,
}

impl RangeSource for BodySource<'_> {
    fn len(&self) -> u64 {
        self.len
    }

    fn maximum_read_bytes(&self) -> core::num::NonZeroUsize {
        self.inner.maximum_read_bytes()
    }

    fn read_range(&self, offset: u64, out: &mut [u8]) -> Result<(), RangeSourceError> {
        let out_len = u64::try_from(out.len()).map_err(|_| RangeSourceError::OutOfBounds)?;
        let end = offset
            .checked_add(out_len)
            .ok_or(RangeSourceError::OutOfBounds)?;
        if end > self.len {
            return Err(RangeSourceError::OutOfBounds);
        }
        self.inner.read_range(offset, out)
    }
}

/// Splits an optional trailing signature segment off `source`.
///
/// Returns the body source the existing parser must see, plus the parsed
/// segment when the tail is a signature. Framing errors in a matched segment are
/// hard errors: a container that declares a signature is never silently read as
/// unsigned.
pub(crate) fn split_body<'a>(
    source: &'a dyn RangeSource,
    limits: SignatureLimits,
) -> Result<(BodySource<'a>, Option<ContainerSignature>), ContainerError> {
    let source_len = source.len();
    if source_len < SIGNATURE_SEGMENT_SIZE as u64 {
        return Ok((
            BodySource {
                inner: source,
                len: source_len,
            },
            None,
        ));
    }
    let segment_offset = source_len - SIGNATURE_SEGMENT_SIZE as u64;
    let mut magic = [0_u8; SIGNATURE_MAGIC.len()];
    // The probe reads only the last eight bytes, so an unsigned range-backed
    // mount pays one small extra request instead of materializing metadata.
    read_from_source(source, segment_offset, &mut magic)?;
    if magic != SIGNATURE_MAGIC {
        return Ok((
            BodySource {
                inner: source,
                len: source_len,
            },
            None,
        ));
    }
    limits.check_segment(SIGNATURE_SEGMENT_SIZE as u64)?;
    let mut segment = [0_u8; SIGNATURE_SEGMENT_SIZE];
    read_from_source(source, segment_offset, &mut segment)?;
    let signature = parse_segment(&segment, segment_offset)?;
    Ok((
        BodySource {
            inner: source,
            len: segment_offset,
        },
        Some(signature),
    ))
}

/// Collects the merged logical entry view, which is the only entry set a scope
/// may cover.
fn logical_entries(
    reader: &ContainerReader,
    limits: SignatureLimits,
) -> Result<Vec<EntryInfo>, ContainerError> {
    let count = reader.guids().count();
    let count_u64 = u64::try_from(count).map_err(|_| ContainerError::IntegerOverflow)?;
    let count_u32 = u32::try_from(count).map_err(|_| ContainerError::ResourceLimit {
        resource: "signature entry count",
        requested: count_u64,
        limit: u64::from(u32::MAX),
    })?;
    limits.check_entry_digest(u64::from(count_u32))?;
    let mut entries = Vec::with_capacity(count);
    for guid in reader.guids() {
        entries.push(
            reader
                .entry(guid)
                .ok_or(ContainerError::SignatureScopeMismatch)?,
        );
    }
    Ok(entries)
}

/// Computes the canonical entry-summary digest.
///
/// `entries` is sorted in place by GUID, so callers cannot leak
/// iteration order into the digest. Duplicate GUIDs are impossible in a
/// validated reader, and this function does not need to re-check them because a
/// duplicate would produce a digest that no writer could have produced.
fn entry_table_digest(
    entries: &mut [EntryInfo],
    limits: SignatureLimits,
) -> Result<[u8; 32], ContainerError> {
    let count = u64::try_from(entries.len()).map_err(|_| ContainerError::IntegerOverflow)?;
    let count_u32 = u32::try_from(entries.len()).map_err(|_| ContainerError::ResourceLimit {
        resource: "signature entry count",
        requested: count,
        limit: u64::from(u32::MAX),
    })?;
    limits.check_entry_digest(count)?;
    entries.sort_by_key(|entry| entry.guid);
    let mut hasher = blake3::Hasher::new();
    hasher.update(ENTRY_DOMAIN);
    hasher.update(&count_u32.to_le_bytes());
    for entry in entries.iter() {
        hasher.update(&entry.guid.to_u128().to_le_bytes());
        hasher.update(&entry.raw_len.to_le_bytes());
        hasher.update(&entry.hash);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Appends a signature segment to `body`.
///
/// `body` must be a complete, mountable container: it is mounted here with the
/// same validated parser the reader uses, so a writer can never sign a body that
/// no reader would accept, and the scope is derived from that validated view
/// rather than from writer state.
pub fn sign_container(body: &[u8], key: &SignatureKey) -> Result<Vec<u8>, ContainerError> {
    sign_container_with_limits(body, key, SignatureLimits::default())
}

/// Appends a signature segment under explicit signature work limits.
pub fn sign_container_with_limits(
    body: &[u8],
    key: &SignatureKey,
    limits: SignatureLimits,
) -> Result<Vec<u8>, ContainerError> {
    let covered_len = u64::try_from(body.len()).map_err(|_| ContainerError::IntegerOverflow)?;
    limits.check_covered(covered_len)?;
    limits.check_segment(SIGNATURE_SEGMENT_SIZE as u64)?;
    let reader = ContainerReader::new(body)?;
    if reader.signature().is_some() {
        return Err(ContainerError::SignatureAlreadyPresent);
    }
    let content_hash = covered_content_hash(&reader, covered_len)?;
    let chunk_count = reader.info().chunk_count;
    let mut entries = logical_entries(&reader, limits)?;
    let entry_count = u32::try_from(entries.len()).map_err(|_| ContainerError::ResourceLimit {
        resource: "signature entry count",
        requested: u64::try_from(entries.len()).unwrap_or(u64::MAX),
        limit: u64::from(u32::MAX),
    })?;
    let entry_table_digest = entry_table_digest(&mut entries, limits)?;
    let scope = SignedScope {
        covered_len,
        container_version: reader.info().version,
        entry_count,
        chunk_count,
        content_hash,
        entry_table_digest,
    };
    let mac = key.mac(&encode_header(&scope));
    let segment = encode_segment(&scope, &mac);
    let total_len = body
        .len()
        .checked_add(SIGNATURE_SEGMENT_SIZE)
        .ok_or(ContainerError::IntegerOverflow)?;
    let mut signed = Vec::with_capacity(total_len);
    signed.extend_from_slice(body);
    signed.extend_from_slice(&segment);
    Ok(signed)
}

/// Hashes exactly the bytes a signature claims, reusing the mount-time digest
/// when the covered range is the whole declared container.
pub(crate) fn covered_content_hash(
    reader: &ContainerReader,
    covered_len: u64,
) -> Result<[u8; 32], ContainerError> {
    reader.hash_covered_prefix(covered_len)
}

/// Verifies `reader`'s signature against `key`.
pub(crate) fn verify_reader(
    reader: &ContainerReader,
    key: &SignatureKey,
    limits: SignatureLimits,
) -> Result<ContainerSignature, ContainerError> {
    let signature = *reader.signature().ok_or(ContainerError::SignatureMissing)?;
    limits.check_segment(SIGNATURE_SEGMENT_SIZE as u64)?;
    let scope = signature.scope;
    limits.check_covered(scope.covered_len)?;
    if scope.covered_len != signature.segment_offset {
        return Err(ContainerError::SignatureScopeMismatch);
    }
    if scope.container_version != reader.info().version {
        return Err(ContainerError::SignatureScopeMismatch);
    }
    let entry_count = u32::try_from(reader.guids().count())
        .map_err(|_| ContainerError::SignatureScopeMismatch)?;
    if scope.entry_count != entry_count {
        return Err(ContainerError::SignatureScopeMismatch);
    }
    if scope.chunk_count != reader.info().chunk_count {
        return Err(ContainerError::SignatureScopeMismatch);
    }
    // Scope claims are checked before the MAC so a forged scope reports the
    // mismatch a caller can act on, and so verification work is bounded by the
    // claimed counts rather than by a key the caller may not hold.
    let mut entries = logical_entries(reader, limits)?;
    let entry_table_digest = entry_table_digest(&mut entries, limits)?;
    if entry_table_digest != scope.entry_table_digest {
        return Err(ContainerError::SignatureScopeMismatch);
    }
    let content_hash = covered_content_hash(reader, scope.covered_len)?;
    if content_hash != scope.content_hash {
        return Err(ContainerError::SignatureScopeMismatch);
    }
    let expected = key.mac(&encode_header(&scope));
    if !constant_time_eq(&expected, &signature.mac) {
        return Err(ContainerError::SignatureVerifyFailed);
    }
    Ok(signature)
}

/// Compares two MACs without an early exit on the first differing byte.
fn constant_time_eq(left: &[u8; 32], right: &[u8; 32]) -> bool {
    let mut difference = 0_u8;
    for index in 0..left.len() {
        difference |= left[index] ^ right[index];
    }
    core::hint::black_box(difference) == 0
}
