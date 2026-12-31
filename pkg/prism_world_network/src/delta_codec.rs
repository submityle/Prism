//! Deterministic, stateless compaction of replication delta bodies.
//!
//! [`crate::residency_delta`] and [`crate::scene_tree_delta`] each build a
//! canonical delta body: a fixed twelve-byte count header followed by one
//! fixed-width record per operation. That layout is trivially auditable and
//! trivially canonical, but it is also flat: every tree key costs 24 bytes, every
//! sector coordinate costs 8, and every operation repeats a one-byte tag that
//! its section already implies. On a full snapshot of a few hundred instances
//! the flat body is several kilobytes of mostly zero high bytes.
//!
//! This module adds one layer between "delta built" and "delta framed on the
//! wire": a pure byte transformation from the flat *raw* body into a *compact*
//! body, and back.
//!
//! # What this layer is, and what it deliberately is not
//!
//! It is a **codec over bytes**, not a serializer over deltas. It never looks at
//! a [`prism_world_persist`] type, never sorts, never validates an operation
//! against a budget: it transforms an already-canonical raw body into a compact
//! body with a different byte layout and back. The protocol modules keep owning
//! their own semantics, budgets, and error vocabulary; this module only knows
//! two *schemas* ([`BodySchema`]) whose field widths are fixed by the protocol.
//!
//! That boundary is what makes the layer safe to bolt on:
//!
//! * the raw layout stays the single source of truth for meaning, so all
//!   existing validation (ordering, duplicates, tag checks, budget checks) runs
//!   unchanged on the decoded raw body;
//! * the compaction adds no semantics of its own, so it cannot accept anything
//!   the raw parser would reject;
//! * the ledger in [`crate::bandwidth`] prices an operation as
//!   `DELTA_BODY_HEADER + op_bytes` where `op_bytes` is measured from
//!   `encode_body()`. Because compaction is **record-local** — a record's
//!   compact bytes never depend on any other record — that price stays additive
//!   and therefore stays exact.
//!
//! # Encoding
//!
//! The compact body keeps the twelve-byte count header byte-for-byte, so
//! `DELTA_BODY_HEADER` remains twelve and every declared count is still
//! available before any payload byte is read. Everything after the header is
//! re-encoded:
//!
//! * **Integers** become a byte-aligned prefix code (see [`put_var`]). One byte
//!   carries values below `2^7`, two below `2^14`, and so on up to eight bytes
//!   for values below `2^56`; a value of `2^56` or more uses the escape byte
//!   `0xFF` followed by the field's full fixed-width little-endian form. The
//!   decoder knows each field's width from the schema, so the escape is
//!   unambiguous and never longer than `width + 1`.
//! * **Signed** fields (sector coordinates) are zigzagged first, so small
//!   negatives are as short as small positives.
//! * **Tree keys** become two integers instead of a 16-byte template id plus an
//!   opaque 8-byte id.
//! * **Operation tags** disappear: the section a record belongs to *is* the tag,
//!   so the encoder verifies the raw tag and the decoder writes it back. A raw
//!   body whose tag does not match its section is rejected rather than
//!   re-encoded, so compaction can never launder a corrupt body.
//! * **Flag bytes merge**: the "variant present" and "persistent id present"
//!   bytes of a residency variant update become one control byte; the scene tree
//!   "persistent id present" byte becomes a control byte with reserved bits that
//!   must be zero.
//! * **Lengths** (`u32` override payload lengths) and **binding counts** become
//!   integers.
//! * **Entity bindings** of one rebinding record, which the raw body stores as
//!   absolute 8-byte ids, become one absolute id followed by wrapped differences.
//!   The differences are exact for any `u64` pair (`prev.wrapping_add(delta)`),
//!   so even a raw body with descending ids round-trips; the raw parser still
//!   rejects it later exactly as before.
//!
//! # Determinism
//!
//! [`compact_encode`] is a pure function of its input slice: no clock, no
//! randomness, no hash iteration, no shared state, no allocation whose layout
//! affects output. Two calls on equal bytes return equal bytes. [`compact_decode`]
//! is likewise pure apart from the budget counter it owns.
//!
//! The pair is also **canonical and mutually inverse**:
//! `compact_decode(compact_encode(raw)) == raw`, and
//! `compact_encode(compact_decode(compact)) == compact`. The second identity is
//! not merely asserted in tests: [`compact_decode`] re-encodes its own output
//! and rejects the input unless the result matches byte for byte. That turns
//! "this decoder accepts at most one encoding of each body" from a claim about
//! the field-by-field checks into a property that is enforced on every decode,
//! so a non-minimal integer, a reserved control bit, or a stray trailing byte
//! can never produce a second valid encoding of the same delta.
//!
//! # Budget
//!
//! Decoding hostile bytes must not allocate first and discover the problem
//! later, so [`compact_decode`] takes a [`CodecBudget`] with three independent
//! dimensions, all checked before the output buffer is reserved:
//!
//! * [`CodecBudgetDimension::Bytes`] — the compact input length itself;
//! * [`CodecBudgetDimension::Entries`] — the sum of the six declared counts,
//!   checked immediately after the twelve-byte header and before any record;
//! * [`CodecBudgetDimension::Work`] — the number of decode steps: every input
//!   byte consumed counts one, every record and every binding counts one more,
//!   and the canonicity pass counts the input length once more.
//!
//! A dimension that is exceeded yields an error and no body; a dimension that is
//! exactly sufficient yields a body. Nothing is ever truncated to fit.
//!
//! # Fail-closed
//!
//! Every read is bounds-checked before it happens, every declared count is
//! charged before its records are decoded, every integer must be in its minimal
//! encoding, every control byte must have its reserved bits clear, and the final
//! canonicity pass must reproduce the input. A body that fails any of those is
//! rejected with an explicit [`DeltaCodecError`]; there is no "best effort"
//! decode and no partial body.

use alloc::vec::Vec;

/// Bytes of the count header shared by the raw and the compact body.
///
/// The compaction deliberately leaves this header untouched: the header is what
/// makes a body self-describing before any payload byte is read, and it is the
/// constant the bandwidth ledger charges against (`DELTA_BODY_HEADER`).
pub const BODY_COUNTS_BYTES: usize = 12;

/// Number of count fields in the body header.
const COUNT_FIELDS: usize = 6;

/// Escape byte of the integer prefix code.
const VAR_ESCAPE: u8 = 0xFF;

/// Leading byte for each class of the integer prefix code.
///
/// Index `class` is the number of bytes the value occupies; index zero is
/// unused. Class `class` carries `7 * class` payload bits: `8 - class` bits in
/// the leading byte (zero for class eight) followed by `8 * (class - 1)`
/// little-endian bits. The fixed-width escape is [`VAR_ESCAPE`].
const VAR_LEAD: [u8; 9] = [0x00, 0x00, 0x80, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xFE];

/// Payload mask of the leading byte for each class of the integer prefix code.
const VAR_LEAD_MASK: [u8; 9] = [0x00, 0x7F, 0x3F, 0x1F, 0x0F, 0x07, 0x03, 0x01, 0x00];

/// Raw width in bytes of a `u64` field.
const WIDTH_U64: u8 = 8;

/// Raw width in bytes of a `u128` field.
const WIDTH_U128: u8 = 16;

/// Section tag the raw scene tree body writes for a tree addition.
const TAG_TREE_ADD: u8 = 1;

/// Section tag the raw scene tree body writes for a tree removal.
const TAG_TREE_REMOVE: u8 = 2;

/// Section tag the raw scene tree body writes for an instance addition.
const TAG_INSTANCE_ADD: u8 = 3;

/// Section tag the raw scene tree body writes for an instance removal.
const TAG_INSTANCE_REMOVE: u8 = 4;

/// Section tag the raw scene tree body writes for a component update.
const TAG_COMPONENT_UPDATE: u8 = 5;

/// Section tag the raw scene tree body writes for a variant update.
const TAG_VARIANT_UPDATE: u8 = 6;

/// The delta body schemas this codec understands.
///
/// A schema fixes the record layout of the raw body: the order and count of
/// sections, the fields of each record, and their widths. It carries no data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BodySchema {
    /// The resident set body of [`crate::residency_delta`].
    Residency,
    /// The scene tree body of [`crate::scene_tree_delta`].
    SceneTree,
}

impl BodySchema {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Residency => "residency",
            Self::SceneTree => "scene_tree",
        }
    }
}

/// How the body carried by one delta chunk is encoded.
///
/// The format is a function of the chunk's protocol version, so a receiver that
/// already validates the version cannot disagree with the sender about the
/// layout. Version one is the flat raw body; version two is the compact body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BodyFormat {
    /// The flat fixed-width body, byte-compatible with protocol version one.
    Raw,
    /// The compact body of this module.
    Compact,
}

impl BodyFormat {
    /// Maps a supported protocol version onto its body format.
    ///
    /// Both replication protocols number the formats identically, so the mapping
    /// lives here instead of being duplicated at each protocol boundary.
    pub const fn from_protocol_version(version: u8) -> Option<Self> {
        match version {
            1 => Some(Self::Raw),
            2 => Some(Self::Compact),
            _ => None,
        }
    }

    /// Returns the protocol version that carries this body format.
    pub const fn version(self) -> u8 {
        match self {
            Self::Raw => 1,
            Self::Compact => 2,
        }
    }

    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Compact => "compact",
        }
    }
}

/// One dimension of a [`CodecBudget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CodecBudgetDimension {
    /// Decode steps: input bytes consumed, plus records, plus bindings, plus the
    /// canonicity pass.
    Work,
    /// Bytes of the compact body handed to the decoder.
    Bytes,
    /// Sum of the six declared record counts.
    Entries,
}

impl CodecBudgetDimension {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Work => "work",
            Self::Bytes => "bytes",
            Self::Entries => "entries",
        }
    }
}

/// Fail-closed limits for one compaction decode.
///
/// All three limits are checked before the output buffer is reserved. Callers
/// must keep every limit non-zero; [`Self::check`] rejects a zero limit instead
/// of treating it as "unlimited".
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CodecBudget {
    max_work: usize,
    max_bytes: usize,
    max_entries: usize,
}

impl CodecBudget {
    /// Creates a budget.
    pub const fn new(max_work: usize, max_bytes: usize, max_entries: usize) -> Self {
        Self {
            max_work,
            max_bytes,
            max_entries,
        }
    }

    /// Returns the decode-step limit.
    pub const fn max_work(&self) -> usize {
        self.max_work
    }

    /// Returns the compact-body byte limit.
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the declared-count limit.
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Rejects an unusable budget.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaCodecError::EmptyBudget`] for the first zero limit.
    pub fn check(&self) -> Result<(), DeltaCodecError> {
        for (dimension, limit) in [
            (CodecBudgetDimension::Work, self.max_work),
            (CodecBudgetDimension::Bytes, self.max_bytes),
            (CodecBudgetDimension::Entries, self.max_entries),
        ] {
            if limit == 0 {
                return Err(DeltaCodecError::EmptyBudget(dimension));
            }
        }
        Ok(())
    }
}

/// Failures raised by the compaction layer.
///
/// Every variant names the bytes it rejected, so a caller can tell a truncated
/// body from a body that decodes to more than one byte sequence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeltaCodecError {
    /// A budget dimension is zero.
    EmptyBudget(CodecBudgetDimension),
    /// A budget dimension was exceeded before any body was produced.
    BudgetExceeded {
        /// The dimension that rejected the input.
        dimension: CodecBudgetDimension,
        /// The limit the caller set.
        limit: usize,
        /// What the input needed.
        requested: usize,
    },
    /// The input ended inside a field.
    Truncated {
        /// Offset of the field that ran out of bytes.
        offset: usize,
        /// Bytes the field needs.
        needed: usize,
        /// Bytes the input still had.
        available: usize,
    },
    /// An integer was not in its minimal encoding.
    NonCanonicalInteger {
        /// Offset of the leading byte.
        offset: usize,
    },
    /// The body was not the unique encoding of its contents.
    NotCanonicalBody {
        /// Offset at which the re-encoded body first differs, or the input
        /// length when the input was a strict prefix of the canonical body.
        offset: usize,
    },
    /// A body had bytes left over after the last declared record.
    TrailingBytes {
        /// Offset of the first leftover byte.
        offset: usize,
        /// Bytes left over.
        remaining: usize,
    },
    /// An integer did not fit the width the schema gives its field.
    IntegerOverflow {
        /// Diagnostic name of the field.
        field: &'static str,
        /// The value the body carried.
        value: u128,
    },
    /// A control byte had a reserved bit set.
    ReservedControlBits {
        /// The schema the body belongs to.
        schema: BodySchema,
        /// The offending byte.
        bits: u8,
    },
    /// A residency variant update set the persistent flag without a variant.
    PersistentWithoutVariant,
    /// A record carried a tag that does not belong to its section.
    SectionTagMismatch {
        /// Diagnostic name of the section.
        section: &'static str,
        /// The tag the body carried.
        tag: u8,
    },
    /// A declared length cannot be represented in the raw layout.
    LengthOverflow,
    /// An allocation failed before any body was published.
    AllocationFailed,
}

impl DeltaCodecError {
    /// Returns the stable lower-case name used by diagnostics.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::EmptyBudget(_) => "empty_budget",
            Self::BudgetExceeded { .. } => "budget_exceeded",
            Self::Truncated { .. } => "truncated",
            Self::NonCanonicalInteger { .. } => "non_canonical_integer",
            Self::NotCanonicalBody { .. } => "not_canonical_body",
            Self::TrailingBytes { .. } => "trailing_bytes",
            Self::IntegerOverflow { .. } => "integer_overflow",
            Self::ReservedControlBits { .. } => "reserved_control_bits",
            Self::PersistentWithoutVariant => "persistent_without_variant",
            Self::SectionTagMismatch { .. } => "section_tag_mismatch",
            Self::LengthOverflow => "length_overflow",
            Self::AllocationFailed => "allocation_failed",
        }
    }
}

/// Compacts one canonical raw body.
///
/// The result is a pure function of `raw`: no state, no clock, no randomness.
/// The compact body is never longer than the raw body by more than one byte per
/// integer field whose value reaches `2^56`.
///
/// # Errors
///
/// Returns [`DeltaCodecError::Truncated`] when `raw` ends inside a field,
/// [`DeltaCodecError::SectionTagMismatch`] when a scene tree record carries a
/// tag its section does not own, and [`DeltaCodecError::AllocationFailed`] when
/// the output cannot be allocated.
pub fn compact_encode(schema: BodySchema, raw: &[u8]) -> Result<Vec<u8>, DeltaCodecError> {
    let mut encoder = Encoder::new(raw)?;
    encoder.encode(schema)?;
    Ok(encoder.into_bytes())
}

/// Expands one compact body back into the canonical raw body it encodes.
///
/// # Errors
///
/// Returns a budget error when a dimension is zero or exceeded, and any
/// [`DeltaCodecError`] the field-level checks raise; a damaged body never
/// decodes to a partial body.
pub fn compact_decode(
    schema: BodySchema,
    compact: &[u8],
    budget: &CodecBudget,
) -> Result<Vec<u8>, DeltaCodecError> {
    budget.check()?;
    if compact.len() > budget.max_bytes() {
        return Err(DeltaCodecError::BudgetExceeded {
            dimension: CodecBudgetDimension::Bytes,
            limit: budget.max_bytes(),
            requested: compact.len(),
        });
    }
    // The canonicity pass re-reads the whole input, so the minimum work a decode
    // can possibly need is twice the input length. Rejecting here keeps the
    // failure before the single output allocation.
    if compact.len().saturating_mul(2) > budget.max_work() {
        return Err(DeltaCodecError::BudgetExceeded {
            dimension: CodecBudgetDimension::Work,
            limit: budget.max_work(),
            requested: compact.len().saturating_mul(2),
        });
    }
    let mut decoder = Decoder::new(compact, budget);
    let raw = decoder.decode(schema)?;
    Ok(raw)
}

/// Returns how many bytes the minimal encoding of `value` occupies.
///
/// Classes one to eight carry `7 * class` payload bits; every value of `2^56`
/// or more needs the fixed-width escape.
const fn var_class(value: u128) -> u8 {
    let mut class = 1_u8;
    while class < 8 {
        let bits = 7 * class as u32;
        if value < (1_u128 << bits) {
            return class;
        }
        class += 1;
    }
    if value < (1_u128 << 56) {
        8
    } else {
        9
    }
}

/// Appends the minimal encoding of `value` to `out`.
///
/// `width` is the raw width in bytes of the field, which must be
/// [`WIDTH_U64`] or [`WIDTH_U128`]. The width only affects the escape form.
fn put_var(out: &mut Vec<u8>, value: u128, width: u8) {
    let class = var_class(value);
    if class == 9 {
        out.push(VAR_ESCAPE);
        for index in 0..width {
            out.push((value >> (8 * u32::from(index))) as u8);
        }
        return;
    }
    let low_bits = 8 * u32::from(class - 1);
    let low_mask = (1_u128 << low_bits).wrapping_sub(1);
    let low = value & low_mask;
    let high = (value >> low_bits) as u8;
    let slot = usize::from(class);
    let lead = match VAR_LEAD.get(slot) {
        Some(lead) => *lead,
        None => 0,
    };
    let mask = match VAR_LEAD_MASK.get(slot) {
        Some(mask) => *mask,
        None => 0,
    };
    out.push(lead | (high & mask));
    for index in 0..(class - 1) {
        out.push((low >> (8 * u32::from(index))) as u8);
    }
}

/// Maps a signed coordinate onto an unsigned value with the same code length.
fn zigzag(value: i64) -> u64 {
    ((value as u64) << 1) ^ ((value >> 63) as u64)
}

/// Inverse of [`zigzag`].
fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

/// Reader over a raw body that appends the compact form to a buffer.
struct Encoder<'a> {
    raw: &'a [u8],
    position: usize,
    out: Vec<u8>,
}

impl<'a> Encoder<'a> {
    /// Creates an encoder over `raw`.
    fn new(raw: &'a [u8]) -> Result<Self, DeltaCodecError> {
        // Every integer field that can reach the escape form is at least four
        // raw bytes wide, so the compact body cannot exceed the raw body by more
        // than a quarter of its length plus the header.
        let hint = raw
            .len()
            .saturating_add(raw.len() / 4)
            .saturating_add(BODY_COUNTS_BYTES);
        let mut out = Vec::new();
        out.try_reserve_exact(hint)
            .map_err(|_| DeltaCodecError::AllocationFailed)?;
        Ok(Self {
            raw,
            position: 0,
            out,
        })
    }

    /// Returns the finished compact body.
    fn into_bytes(self) -> Vec<u8> {
        self.out
    }

    /// Encodes one body of `schema`.
    fn encode(&mut self, schema: BodySchema) -> Result<(), DeltaCodecError> {
        let counts = self.counts()?;
        match schema {
            BodySchema::Residency => self.encode_residency(counts),
            BodySchema::SceneTree => self.encode_scene_tree(counts),
        }
    }

    /// Copies the twelve-byte count header and returns the declared counts.
    fn counts(&mut self) -> Result<[u16; COUNT_FIELDS], DeltaCodecError> {
        let bytes = self.take(BODY_COUNTS_BYTES)?;
        self.out.extend_from_slice(bytes);
        let mut counts = [0_u16; COUNT_FIELDS];
        for (index, count) in counts.iter_mut().enumerate() {
            let low = match bytes.get(index * 2) {
                Some(byte) => *byte,
                None => 0,
            };
            let high = match bytes.get(index * 2 + 1) {
                Some(byte) => *byte,
                None => 0,
            };
            *count = u16::from_le_bytes([low, high]);
        }
        Ok(counts)
    }

    /// Encodes one residency body.
    fn encode_residency(&mut self, counts: [u16; COUNT_FIELDS]) -> Result<(), DeltaCodecError> {
        for _ in 0..counts[0] {
            self.sector()?;
        }
        for _ in 0..counts[1] {
            self.sector()?;
        }
        for _ in 0..counts[2] {
            self.tree()?;
        }
        for _ in 0..counts[3] {
            self.tree()?;
        }
        for _ in 0..counts[4] {
            self.rebinding()?;
        }
        for _ in 0..counts[5] {
            self.resident_variant()?;
        }
        self.finish()
    }

    /// Encodes one sector record: a raw level byte and three zigzagged
    /// coordinates.
    fn sector(&mut self) -> Result<(), DeltaCodecError> {
        let level = self.u8_at()?;
        self.out.push(level);
        for _ in 0..3 {
            let coordinate = self.i64_at()?;
            put_var(&mut self.out, u128::from(zigzag(coordinate)), WIDTH_U64);
        }
        Ok(())
    }

    /// Encodes one scene tree key.
    fn tree(&mut self) -> Result<(), DeltaCodecError> {
        let template = self.u128_at()?;
        put_var(&mut self.out, template, WIDTH_U128);
        let id = self.u64_at()?;
        put_var(&mut self.out, u128::from(id), WIDTH_U64);
        Ok(())
    }

    /// Encodes one rebinding record: tree key, binding count, then absolute first
    /// entity and wrapped ascending differences.
    fn rebinding(&mut self) -> Result<(), DeltaCodecError> {
        self.tree()?;
        let count = self.u16_at()?;
        put_var(&mut self.out, u128::from(count), WIDTH_U64);
        let mut previous: Option<u64> = None;
        for _ in 0..count {
            let entity = self.u64_at()?;
            let encoded = match previous {
                None => entity,
                Some(previous) => entity.wrapping_sub(previous),
            };
            put_var(&mut self.out, u128::from(encoded), WIDTH_U64);
            previous = Some(entity);
            let local = self.u64_at()?;
            put_var(&mut self.out, u128::from(local), WIDTH_U64);
        }
        Ok(())
    }

    /// Encodes one residency variant update: tree key, control byte, optional
    /// persistent id, tier, and the override payload.
    fn resident_variant(&mut self) -> Result<(), DeltaCodecError> {
        self.tree()?;
        let present = self.u8_at()?;
        if present > 1 {
            return Err(DeltaCodecError::ReservedControlBits {
                schema: BodySchema::Residency,
                bits: present,
            });
        }
        if present == 0 {
            self.out.push(0);
            return Ok(());
        }
        let persistent = self.persistent_flag(BodySchema::Residency)?;
        let tier = self.u8_at()?;
        let mut control = 1_u8;
        if persistent.is_some() {
            control |= 2;
        }
        self.out.push(control);
        if let Some(id) = persistent {
            put_var(&mut self.out, id, WIDTH_U128);
        }
        self.out.push(tier);
        self.blob()?;
        Ok(())
    }

    /// Reads the flat persistent-flag byte and the id it guards, if any.
    fn persistent_flag(&mut self, schema: BodySchema) -> Result<Option<u128>, DeltaCodecError> {
        match self.u8_at()? {
            0 => Ok(None),
            1 => Ok(Some(self.u128_at()?)),
            other => Err(DeltaCodecError::ReservedControlBits {
                schema,
                bits: other,
            }),
        }
    }

    /// Encodes one scene tree body.
    fn encode_scene_tree(&mut self, counts: [u16; COUNT_FIELDS]) -> Result<(), DeltaCodecError> {
        for _ in 0..counts[0] {
            self.section_tag("tree_additions", TAG_TREE_ADD)?;
            self.tree()?;
        }
        for _ in 0..counts[1] {
            self.section_tag("tree_removals", TAG_TREE_REMOVE)?;
            self.tree()?;
        }
        for _ in 0..counts[2] {
            self.section_tag("instance_additions", TAG_INSTANCE_ADD)?;
            self.tree()?;
            self.local()?;
            self.scene_variant()?;
            self.blob()?;
        }
        for _ in 0..counts[3] {
            self.section_tag("instance_removals", TAG_INSTANCE_REMOVE)?;
            self.tree()?;
            self.local()?;
        }
        for _ in 0..counts[4] {
            self.section_tag("component_updates", TAG_COMPONENT_UPDATE)?;
            self.tree()?;
            self.local()?;
            self.blob()?;
        }
        for _ in 0..counts[5] {
            self.section_tag("variant_updates", TAG_VARIANT_UPDATE)?;
            self.tree()?;
            self.local()?;
            self.scene_variant()?;
        }
        self.finish()
    }

    /// Verifies and skips the tag byte a scene tree record must carry.
    fn section_tag(&mut self, section: &'static str, expected: u8) -> Result<(), DeltaCodecError> {
        let tag = self.u8_at()?;
        if tag != expected {
            return Err(DeltaCodecError::SectionTagMismatch { section, tag });
        }
        Ok(())
    }

    /// Encodes a scene tree local instance id.
    fn local(&mut self) -> Result<(), DeltaCodecError> {
        let local = self.u64_at()?;
        put_var(&mut self.out, u128::from(local), WIDTH_U64);
        Ok(())
    }

    /// Encodes a scene tree variant state: control byte, optional persistent id,
    /// and tier.
    fn scene_variant(&mut self) -> Result<(), DeltaCodecError> {
        let persistent = self.persistent_flag(BodySchema::SceneTree)?;
        let tier = self.u8_at()?;
        let control = if persistent.is_some() { 1_u8 } else { 0 };
        self.out.push(control);
        if let Some(id) = persistent {
            put_var(&mut self.out, id, WIDTH_U128);
        }
        self.out.push(tier);
        Ok(())
    }

    /// Encodes a `u32`-length-prefixed override payload.
    fn blob(&mut self) -> Result<(), DeltaCodecError> {
        let length = self.u32_at()?;
        put_var(&mut self.out, u128::from(length), WIDTH_U64);
        let bytes = self.take(length as usize)?;
        self.out.extend_from_slice(bytes);
        Ok(())
    }

    /// Rejects a raw body with bytes left over after its last record.
    fn finish(&self) -> Result<(), DeltaCodecError> {
        if self.position == self.raw.len() {
            Ok(())
        } else {
            Err(DeltaCodecError::TrailingBytes {
                offset: self.position,
                remaining: self.raw.len() - self.position,
            })
        }
    }

    /// Returns the next byte of the raw body.
    fn u8_at(&mut self) -> Result<u8, DeltaCodecError> {
        let bytes = self.take(1)?;
        match bytes.first() {
            Some(byte) => Ok(*byte),
            None => Err(DeltaCodecError::Truncated {
                offset: self.position,
                needed: 1,
                available: 0,
            }),
        }
    }

    /// Returns the next little-endian `u16` of the raw body.
    fn u16_at(&mut self) -> Result<u16, DeltaCodecError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    /// Returns the next little-endian `u32` of the raw body.
    fn u32_at(&mut self) -> Result<u32, DeltaCodecError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Returns the next little-endian `u64` of the raw body.
    fn u64_at(&mut self) -> Result<u64, DeltaCodecError> {
        let bytes = self.take(8)?;
        let mut buffer = [0_u8; 8];
        buffer.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(buffer))
    }

    /// Returns the next little-endian `i64` of the raw body.
    fn i64_at(&mut self) -> Result<i64, DeltaCodecError> {
        let bytes = self.take(8)?;
        let mut buffer = [0_u8; 8];
        buffer.copy_from_slice(bytes);
        Ok(i64::from_le_bytes(buffer))
    }

    /// Returns the next little-endian `u128` of the raw body.
    fn u128_at(&mut self) -> Result<u128, DeltaCodecError> {
        let bytes = self.take(16)?;
        let mut buffer = [0_u8; 16];
        buffer.copy_from_slice(bytes);
        Ok(u128::from_le_bytes(buffer))
    }

    /// Consumes exactly `length` bytes of the raw body.
    fn take(&mut self, length: usize) -> Result<&'a [u8], DeltaCodecError> {
        let offset = self.position;
        let end = match offset.checked_add(length) {
            Some(end) => end,
            None => return Err(DeltaCodecError::LengthOverflow),
        };
        if end > self.raw.len() {
            return Err(DeltaCodecError::Truncated {
                offset,
                needed: length,
                available: self.raw.len() - offset,
            });
        }
        let bytes = match self.raw.get(offset..end) {
            Some(bytes) => bytes,
            None => {
                return Err(DeltaCodecError::Truncated {
                    offset,
                    needed: length,
                    available: self.raw.len() - offset,
                });
            }
        };
        self.position = end;
        Ok(bytes)
    }
}

/// Reader over a compact body that appends the raw form to a buffer.
struct Decoder<'a, 'b> {
    compact: &'a [u8],
    position: usize,
    budget: &'b CodecBudget,
    work: usize,
    out: Vec<u8>,
}

impl<'a, 'b> Decoder<'a, 'b> {
    /// Creates a decoder over `compact`.
    fn new(compact: &'a [u8], budget: &'b CodecBudget) -> Self {
        Self {
            compact,
            position: 0,
            budget,
            work: 0,
            out: Vec::new(),
        }
    }

    /// Decodes one body of `schema` and verifies that it is canonical.
    fn decode(&mut self, schema: BodySchema) -> Result<Vec<u8>, DeltaCodecError> {
        let counts = self.counts()?;
        let entries = counts.iter().fold(0_usize, |sum, count| {
            sum.saturating_add(usize::from(*count))
        });
        if entries > self.budget.max_entries() {
            return Err(DeltaCodecError::BudgetExceeded {
                dimension: CodecBudgetDimension::Entries,
                limit: self.budget.max_entries(),
                requested: entries,
            });
        }
        // The raw body cannot exceed the header plus sixteen raw bytes for every
        // remaining compact byte, because each field occupies at least one
        // compact byte and at most sixteen raw ones. The reservation is therefore
        // derived from the already-validated input length, never from a count.
        let capacity = BODY_COUNTS_BYTES.saturating_add(
            self.compact
                .len()
                .saturating_sub(BODY_COUNTS_BYTES)
                .saturating_mul(16),
        );
        if self.out.try_reserve_exact(capacity).is_err() {
            return Err(DeltaCodecError::AllocationFailed);
        }
        match schema {
            BodySchema::Residency => self.decode_residency(counts)?,
            BodySchema::SceneTree => self.decode_scene_tree(counts)?,
        }
        if self.position != self.compact.len() {
            return Err(DeltaCodecError::TrailingBytes {
                offset: self.position,
                remaining: self.compact.len() - self.position,
            });
        }
        self.verify(schema)
    }

    /// Copies the twelve-byte count header and returns the declared counts.
    fn counts(&mut self) -> Result<[u16; COUNT_FIELDS], DeltaCodecError> {
        let bytes = self.take(BODY_COUNTS_BYTES)?;
        self.out.extend_from_slice(bytes);
        let mut counts = [0_u16; COUNT_FIELDS];
        for (index, count) in counts.iter_mut().enumerate() {
            let low = match bytes.get(index * 2) {
                Some(byte) => *byte,
                None => 0,
            };
            let high = match bytes.get(index * 2 + 1) {
                Some(byte) => *byte,
                None => 0,
            };
            *count = u16::from_le_bytes([low, high]);
        }
        Ok(counts)
    }

    /// Re-encodes the produced raw body and requires it to reproduce the input.
    fn verify(&mut self, schema: BodySchema) -> Result<Vec<u8>, DeltaCodecError> {
        let length = self.compact.len();
        self.charge(length)?;
        let encoded = compact_encode(schema, &self.out)?;
        if encoded.as_slice() != self.compact {
            let offset = encoded
                .iter()
                .zip(self.compact.iter())
                .position(|(left, right)| left != right)
                .unwrap_or_else(|| encoded.len().min(self.compact.len()));
            return Err(DeltaCodecError::NotCanonicalBody { offset });
        }
        Ok(core::mem::take(&mut self.out))
    }

    /// Charges `units` decode steps and rejects the body as soon as the work
    /// budget is exceeded.
    fn charge(&mut self, units: usize) -> Result<(), DeltaCodecError> {
        self.work = self.work.saturating_add(units);
        if self.work > self.budget.max_work() {
            return Err(DeltaCodecError::BudgetExceeded {
                dimension: CodecBudgetDimension::Work,
                limit: self.budget.max_work(),
                requested: self.work,
            });
        }
        Ok(())
    }

    /// Charges one record.
    fn record(&mut self) -> Result<(), DeltaCodecError> {
        self.charge(1)
    }

    /// Decodes one residency body.
    fn decode_residency(&mut self, counts: [u16; COUNT_FIELDS]) -> Result<(), DeltaCodecError> {
        for _ in 0..counts[0] {
            self.record()?;
            self.sector()?;
        }
        for _ in 0..counts[1] {
            self.record()?;
            self.sector()?;
        }
        for _ in 0..counts[2] {
            self.record()?;
            self.tree()?;
        }
        for _ in 0..counts[3] {
            self.record()?;
            self.tree()?;
        }
        for _ in 0..counts[4] {
            self.record()?;
            self.rebinding()?;
        }
        for _ in 0..counts[5] {
            self.record()?;
            self.resident_variant()?;
        }
        Ok(())
    }

    /// Decodes one sector record.
    fn sector(&mut self) -> Result<(), DeltaCodecError> {
        let level = self.u8()?;
        self.out.push(level);
        for field in ["sector_x", "sector_y", "sector_z"] {
            let value = self.var(WIDTH_U64, field)?;
            let value = match u64::try_from(value) {
                Ok(value) => value,
                Err(_) => {
                    return Err(DeltaCodecError::IntegerOverflow { field, value });
                }
            };
            self.out.extend_from_slice(&unzigzag(value).to_le_bytes());
        }
        Ok(())
    }

    /// Decodes one scene tree key.
    fn tree(&mut self) -> Result<(), DeltaCodecError> {
        let template = self.var(WIDTH_U128, "template")?;
        self.out.extend_from_slice(&template.to_le_bytes());
        let id = self.var(WIDTH_U64, "tree_id")?;
        let id = match u64::try_from(id) {
            Ok(id) => id,
            Err(_) => {
                return Err(DeltaCodecError::IntegerOverflow {
                    field: "tree_id",
                    value: id,
                });
            }
        };
        self.out.extend_from_slice(&id.to_le_bytes());
        Ok(())
    }

    /// Decodes one rebinding record.
    fn rebinding(&mut self) -> Result<(), DeltaCodecError> {
        self.tree()?;
        let count = self.var(WIDTH_U64, "binding_count")?;
        let count = match u16::try_from(count) {
            Ok(count) => count,
            Err(_) => {
                return Err(DeltaCodecError::IntegerOverflow {
                    field: "binding_count",
                    value: count,
                });
            }
        };
        self.out.extend_from_slice(&count.to_le_bytes());
        let mut previous = 0_u64;
        for index in 0..count {
            self.record()?;
            let encoded = self.var(WIDTH_U64, "binding_entity")?;
            let encoded = match u64::try_from(encoded) {
                Ok(encoded) => encoded,
                Err(_) => {
                    return Err(DeltaCodecError::IntegerOverflow {
                        field: "binding_entity",
                        value: encoded,
                    });
                }
            };
            let entity = if index == 0 {
                encoded
            } else {
                previous.wrapping_add(encoded)
            };
            previous = entity;
            self.out.extend_from_slice(&entity.to_le_bytes());
            let local = self.var(WIDTH_U64, "binding_local")?;
            let local = match u64::try_from(local) {
                Ok(local) => local,
                Err(_) => {
                    return Err(DeltaCodecError::IntegerOverflow {
                        field: "binding_local",
                        value: local,
                    });
                }
            };
            self.out.extend_from_slice(&local.to_le_bytes());
        }
        Ok(())
    }

    /// Decodes one residency variant update.
    fn resident_variant(&mut self) -> Result<(), DeltaCodecError> {
        self.tree()?;
        let control = self.u8()?;
        if control & !3 != 0 {
            return Err(DeltaCodecError::ReservedControlBits {
                schema: BodySchema::Residency,
                bits: control,
            });
        }
        let present = control & 1;
        self.out.push(present);
        if present == 0 {
            if control & 2 != 0 {
                return Err(DeltaCodecError::PersistentWithoutVariant);
            }
            return Ok(());
        }
        if control & 2 == 0 {
            self.out.push(0);
        } else {
            self.out.push(1);
            let id = self.var(WIDTH_U128, "persistent")?;
            self.out.extend_from_slice(&id.to_le_bytes());
        }
        let tier = self.u8()?;
        self.out.push(tier);
        self.blob()?;
        Ok(())
    }

    /// Decodes one scene tree body.
    fn decode_scene_tree(&mut self, counts: [u16; COUNT_FIELDS]) -> Result<(), DeltaCodecError> {
        for _ in 0..counts[0] {
            self.record()?;
            self.out.push(TAG_TREE_ADD);
            self.tree()?;
        }
        for _ in 0..counts[1] {
            self.record()?;
            self.out.push(TAG_TREE_REMOVE);
            self.tree()?;
        }
        for _ in 0..counts[2] {
            self.record()?;
            self.out.push(TAG_INSTANCE_ADD);
            self.tree()?;
            self.local()?;
            self.scene_variant()?;
            self.blob()?;
        }
        for _ in 0..counts[3] {
            self.record()?;
            self.out.push(TAG_INSTANCE_REMOVE);
            self.tree()?;
            self.local()?;
        }
        for _ in 0..counts[4] {
            self.record()?;
            self.out.push(TAG_COMPONENT_UPDATE);
            self.tree()?;
            self.local()?;
            self.blob()?;
        }
        for _ in 0..counts[5] {
            self.record()?;
            self.out.push(TAG_VARIANT_UPDATE);
            self.tree()?;
            self.local()?;
            self.scene_variant()?;
        }
        Ok(())
    }

    /// Decodes one scene tree local instance id.
    fn local(&mut self) -> Result<(), DeltaCodecError> {
        let local = self.var(WIDTH_U64, "local")?;
        let local = match u64::try_from(local) {
            Ok(local) => local,
            Err(_) => {
                return Err(DeltaCodecError::IntegerOverflow {
                    field: "local",
                    value: local,
                });
            }
        };
        self.out.extend_from_slice(&local.to_le_bytes());
        Ok(())
    }

    /// Decodes one scene tree variant state.
    fn scene_variant(&mut self) -> Result<(), DeltaCodecError> {
        let control = self.u8()?;
        if control & !1 != 0 {
            return Err(DeltaCodecError::ReservedControlBits {
                schema: BodySchema::SceneTree,
                bits: control,
            });
        }
        if control == 0 {
            self.out.push(0);
        } else {
            self.out.push(1);
            let id = self.var(WIDTH_U128, "persistent")?;
            self.out.extend_from_slice(&id.to_le_bytes());
        }
        let tier = self.u8()?;
        self.out.push(tier);
        Ok(())
    }

    /// Decodes a length-prefixed override payload.
    fn blob(&mut self) -> Result<(), DeltaCodecError> {
        let length = self.var(WIDTH_U64, "override_length")?;
        let length = match u32::try_from(length) {
            Ok(length) => length,
            Err(_) => {
                return Err(DeltaCodecError::IntegerOverflow {
                    field: "override_length",
                    value: length,
                });
            }
        };
        self.out.extend_from_slice(&length.to_le_bytes());
        let bytes = self.take(length as usize)?;
        self.out.extend_from_slice(bytes);
        Ok(())
    }

    /// Returns the next byte of the compact body.
    fn u8(&mut self) -> Result<u8, DeltaCodecError> {
        let offset = self.position;
        let bytes = self.take(1)?;
        match bytes.first() {
            Some(byte) => Ok(*byte),
            None => Err(DeltaCodecError::Truncated {
                offset,
                needed: 1,
                available: 0,
            }),
        }
    }

    /// Decodes one integer in the prefix code, requiring the minimal encoding.
    fn var(&mut self, width: u8, field: &'static str) -> Result<u128, DeltaCodecError> {
        let offset = self.position;
        let lead = self.u8()?;
        if lead == VAR_ESCAPE {
            let mut value = 0_u128;
            for index in 0..width {
                let byte = self.u8()?;
                value |= u128::from(byte) << (8 * u32::from(index));
            }
            if var_class(value) != 9 {
                return Err(DeltaCodecError::NonCanonicalInteger { offset });
            }
            return Ok(value);
        }
        let class = (!lead).leading_zeros() as u8 + 1;
        if class > 8 {
            return Err(DeltaCodecError::NonCanonicalInteger { offset });
        }
        let slot = usize::from(class);
        let mask = match VAR_LEAD_MASK.get(slot) {
            Some(mask) => *mask,
            None => return Err(DeltaCodecError::NonCanonicalInteger { offset }),
        };
        let low_bits = 8 * u32::from(class - 1);
        let mut low = 0_u128;
        for index in 0..(class - 1) {
            let byte = self.u8()?;
            low |= u128::from(byte) << (8 * u32::from(index));
        }
        let value = (u128::from(lead & mask) << low_bits) | low;
        if var_class(value) != class {
            return Err(DeltaCodecError::NonCanonicalInteger { offset });
        }
        if width == WIDTH_U64 && value > u128::from(u64::MAX) {
            return Err(DeltaCodecError::IntegerOverflow { field, value });
        }
        Ok(value)
    }

    /// Consumes exactly `length` bytes of the compact body.
    fn take(&mut self, length: usize) -> Result<&'a [u8], DeltaCodecError> {
        self.charge(length)?;
        let offset = self.position;
        let end = match offset.checked_add(length) {
            Some(end) => end,
            None => return Err(DeltaCodecError::LengthOverflow),
        };
        let bytes = match self.compact.get(offset..end) {
            Some(bytes) => bytes,
            None => {
                return Err(DeltaCodecError::Truncated {
                    offset,
                    needed: length,
                    available: self.compact.len().saturating_sub(offset),
                });
            }
        };
        self.position = end;
        Ok(bytes)
    }
}

#[cfg(test)]
#[path = "../text/unit/delta_codec_tests.rs"]
mod delta_codec_tests;
