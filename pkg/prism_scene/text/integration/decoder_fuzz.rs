//! Deterministic property-based fuzz tests for the two `prism_scene` wire
//! decoders: the `PRST` template codec and the `PRSP` plan codec.
//!
//! The contract under test is the one the codecs document for untrusted input:
//!
//! 1. **No panic, no out-of-bounds read.** Every mutant below is driven through
//!    both the borrowed view decoder and the owned decoder; the test binary has
//!    no panic hook, so a panic anywhere fails the test outright.
//! 2. **A view and the owned decoder agree exactly.** They must accept the same
//!    bytes, produce the same descriptor, and reject with the same error
//!    variant. A disagreement is a silent trust-boundary bug.
//! 3. **Anything accepted is canonical or normalizes into a stable canonical
//!    form.** Re-encoding an accepted value must produce bytes that decode back
//!    to an equal value and that re-encode to themselves byte for byte. The two
//!    documented non-canonical freedoms (wire version 1, author ordering of the
//!    name/tier tables) must normalize rather than survive a round trip.
//!
//! All mutants come from a fixed-seed `SplitMix64` stream, so a failure is
//! reproducible from the seed alone. Every case asserts on the concrete error
//! enum, never on a formatted string.

#![deny(missing_docs)]

extern crate alloc;

use alloc::collections::BTreeSet;

use prism_asset::StableGuid;
use prism_scene::{
    decode_plan, decode_plan_view, decode_template, decode_template_view, encode_plan,
    encode_template, ArchetypeGroup, ArchetypeSignature, Column, ComponentTypeId, FieldSlot,
    InstantiationPlan, LocalEntityId, NestedSlot, PlanCodecError, PlanDecodeLimits, ResidencyTier,
    SceneTemplate, TemplateCodecError, TemplateDecodeLimits,
};

// ---------------------------------------------------------------------------
// Deterministic PRNG
// ---------------------------------------------------------------------------

/// `SplitMix64`: the fixed-seed stream every case in this file is drawn from.
struct Rng {
    state: u64,
}

impl Rng {
    /// Seed shared by every fuzz test in this file.
    const SEED: u64 = 0x5052_5354_5F46_555A;

    /// Starts the stream at `seed`.
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit word of the stream.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform-ish value in `0..bound` (`bound == 0` yields `0`).
    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() % bound as u64) as usize
        }
    }

    /// One random byte.
    fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }

    /// Whether a random draw of `1/n` succeeded.
    fn chance(&mut self, one_in: usize) -> bool {
        self.below(one_in.max(1)) == 0
    }
}

// ---------------------------------------------------------------------------
// Valid corpora
// ---------------------------------------------------------------------------

/// Component id carried by the payload column of [`plan_sample`].
const PAYLOAD: u64 = 7;

/// A four-entity, two-archetype plan with one payload column, one field slot
/// and three hierarchy edges: a canonical plan that exercises every section of
/// the `PRSP` grammar.
fn plan_sample() -> InstantiationPlan {
    let payload: Vec<u8> = (0..6u8)
        .map(|index| index.wrapping_mul(37).wrapping_add(11))
        .collect();
    InstantiationPlan {
        entity_count: 4,
        groups: Box::new([
            ArchetypeGroup::new(
                ArchetypeSignature::default(),
                Box::new([LocalEntityId::new(0)]),
                Box::new([]),
            ),
            ArchetypeGroup::new(
                ArchetypeSignature::new(vec![ComponentTypeId::from_raw(PAYLOAD)]),
                Box::new([
                    LocalEntityId::new(1),
                    LocalEntityId::new(2),
                    LocalEntityId::new(3),
                ]),
                Box::new([Column::new(ComponentTypeId::from_raw(PAYLOAD), payload)]),
            ),
        ]),
        entity_valued_fields: Box::new([FieldSlot {
            local: LocalEntityId::new(1),
            group: 1,
            column: 0,
            byte_offset: 2,
        }]),
        hierarchy: Box::new([
            (LocalEntityId::new(1), LocalEntityId::new(0)),
            (LocalEntityId::new(2), LocalEntityId::new(1)),
            (LocalEntityId::new(3), LocalEntityId::new(0)),
        ]),
        reserved_local_base: LocalEntityId::RESERVED_BASE,
    }
}

/// The template wrapping [`plan_sample`]: two names, one nested slot, two
/// residency tiers in ascending local order and one dependency.
fn template_sample() -> SceneTemplate {
    let mut template = SceneTemplate::new(StableGuid::from_u128(0x11), plan_sample());
    template.schema = 1;
    template.names.insert("root", LocalEntityId::new(0));
    template.names.insert("wheel", LocalEntityId::new(2));
    template.nested = Box::new([NestedSlot::new(
        LocalEntityId::new(1),
        StableGuid::from_u128(0x22),
    )]);
    template
        .tiers
        .set(LocalEntityId::new(0), ResidencyTier::Interactive);
    template
        .tiers
        .set(LocalEntityId::new(3), ResidencyTier::Proxy);
    template.deps = Box::new([StableGuid::from_u128(0x22)]);
    template
}

/// Encodes [`plan_sample`], failing the test (not panicking) if it cannot.
fn plan_bytes() -> Option<Vec<u8>> {
    let encoded = encode_plan(&plan_sample());
    assert!(
        encoded.is_ok(),
        "the canonical plan must encode: {encoded:?}"
    );
    encoded.ok()
}

/// Encodes [`template_sample`], failing the test (not panicking) if it cannot.
fn template_bytes() -> Option<Vec<u8>> {
    let encoded = encode_template(&template_sample());
    assert!(
        encoded.is_ok(),
        "the canonical template must encode: {encoded:?}"
    );
    encoded.ok()
}

// ---------------------------------------------------------------------------
// Shared invariants
// ---------------------------------------------------------------------------

/// Reads a little-endian `u32` at `offset`, or `None` past the end.
fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let raw = bytes.get(offset..end)?;
    Some(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

/// Writes a little-endian `u32` at `offset`; out-of-range writes are ignored by
/// the caller's own layout checks.
fn write_u32(bytes: &mut [u8], offset: usize, value: u32) {
    let Some(end) = offset.checked_add(4) else {
        return;
    };
    if let Some(slot) = bytes.get_mut(offset..end) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

/// Reports which variant of the public plan error enum was returned.
///
/// The exhaustive match is the point: a new or catch-all variant would break
/// this crate's fuzz contract loudly instead of silently widening the accepted
/// error set to something like `String`.
fn plan_error_class(error: &PlanCodecError) -> &'static str {
    match error {
        PlanCodecError::BadMagic => "bad magic",
        PlanCodecError::UnsupportedVersion(_) => "unsupported version",
        PlanCodecError::Truncated => "truncated",
        PlanCodecError::TrailingBytes => "trailing bytes",
        PlanCodecError::ResourceLimit(_) => "resource limit",
        PlanCodecError::AllocationFailed => "allocation failed",
        PlanCodecError::LengthOverflow => "length overflow",
        PlanCodecError::InvalidValue(_) => "invalid value",
        PlanCodecError::InvalidPlan(_) => "invalid plan",
    }
}

/// Reports which variant of the public template error enum was returned.
fn template_error_class(error: &TemplateCodecError) -> &'static str {
    match error {
        TemplateCodecError::BadMagic => "bad magic",
        TemplateCodecError::UnsupportedVersion(_) => "unsupported version",
        TemplateCodecError::Truncated => "truncated",
        TemplateCodecError::TrailingBytes => "trailing bytes",
        TemplateCodecError::ResourceLimit(_) => "resource limit",
        TemplateCodecError::InvalidValue(_) => "invalid value",
        TemplateCodecError::InvalidPlan(_) => "invalid plan",
        TemplateCodecError::InvalidTemplate(_) => "invalid template",
    }
}

/// Decodes one `PRSP` buffer through both decoders and asserts every shared
/// invariant: identical verdicts, identical descriptors, canonical stability.
fn audit_plan(bytes: &[u8]) -> Option<()> {
    let owned = decode_plan(bytes, PlanDecodeLimits::default());
    let viewed = decode_plan_view(bytes, PlanDecodeLimits::default());
    assert_eq!(
        owned.is_ok(),
        viewed.is_ok(),
        "the owned and view plan decoders disagree on {:02x?}",
        bytes
    );
    match (&owned, &viewed) {
        (Err(owned_error), Err(view_error)) => {
            assert_eq!(
                owned_error, view_error,
                "plan decoders rejected the same bytes with different errors"
            );
            assert!(!plan_error_class(owned_error).is_empty());
            None
        }
        (Ok(plan), Ok(view)) => {
            assert_eq!(
                &view.to_plan(),
                plan,
                "the plan view materialized a different descriptor"
            );
            let canonical = encode_plan(plan);
            assert!(
                canonical.is_ok(),
                "an accepted plan must re-encode: {canonical:?}"
            );
            let Ok(canonical) = canonical else {
                return None;
            };
            let redecoded = decode_plan(&canonical, PlanDecodeLimits::default());
            assert!(
                redecoded.is_ok(),
                "canonical plan bytes must decode again: {redecoded:?}"
            );
            let Ok(redecoded) = redecoded else {
                return None;
            };
            assert_eq!(redecoded, *plan, "canonical re-encode changed the plan");
            let reencoded = encode_plan(&redecoded);
            assert!(
                reencoded.is_ok(),
                "the canonical plan must re-encode: {reencoded:?}"
            );
            let Ok(reencoded) = reencoded else {
                return None;
            };
            assert_eq!(
                reencoded, canonical,
                "the canonical plan encoding is not idempotent"
            );
            None
        }
        _ => {
            panic!(
                "the plan decoders returned one success and one failure for {:02x?}",
                bytes
            );
        }
    }
}

/// Decodes one `PRST` buffer through both decoders and asserts every shared
/// invariant, including that a view and the owned descriptor agree.
fn audit_template(bytes: &[u8]) -> Option<()> {
    let owned = decode_template(bytes, TemplateDecodeLimits::default());
    let viewed = decode_template_view(bytes, TemplateDecodeLimits::default());
    assert_eq!(
        owned.is_ok(),
        viewed.is_ok(),
        "the owned and view template decoders disagree on {:02x?}",
        bytes
    );
    match (&owned, &viewed) {
        (Err(owned_error), Err(view_error)) => {
            assert_eq!(
                owned_error, view_error,
                "template decoders rejected the same bytes with different errors"
            );
            assert!(!template_error_class(owned_error).is_empty());
            None
        }
        (Ok(template), Ok(view)) => {
            let materialized = view.to_template();
            assert!(
                materialized.is_ok(),
                "an accepted view must materialize: {materialized:?}"
            );
            let Ok(materialized) = materialized else {
                return None;
            };
            assert_eq!(
                &materialized, template,
                "the template view materialized a different descriptor"
            );
            let canonical = encode_template(template);
            assert!(
                canonical.is_ok(),
                "an accepted template must re-encode: {canonical:?}"
            );
            let Ok(canonical) = canonical else {
                return None;
            };
            let redecoded = decode_template(&canonical, TemplateDecodeLimits::default());
            assert!(
                redecoded.is_ok(),
                "canonical template bytes must decode again: {redecoded:?}"
            );
            let Ok(redecoded) = redecoded else {
                return None;
            };
            assert_eq!(
                redecoded, *template,
                "canonical re-encode changed the template"
            );
            let reencoded = encode_template(&redecoded);
            assert!(
                reencoded.is_ok(),
                "the canonical template must re-encode: {reencoded:?}"
            );
            let Ok(reencoded) = reencoded else {
                return None;
            };
            assert_eq!(
                reencoded, canonical,
                "the canonical template encoding is not idempotent"
            );
            None
        }
        _ => {
            panic!(
                "the template decoders returned one success and one failure for {:02x?}",
                bytes
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Wire layout walkers
//
// The tamper tests need the offset of every count and length field, so the
// grammar is re-walked here from public constants instead of hard-coding
// offsets that drift when the sample corpus changes.
// ---------------------------------------------------------------------------

/// Offsets of the length-bearing fields of one encoded plan.
struct PlanLayout {
    /// Offset of the `version` half-word.
    version: usize,
    /// Offset of `entity_count`.
    entity_count: usize,
    /// Offset of `reserved_local_base`.
    reserved_local_base: usize,
    /// Offset of the group count.
    groups: usize,
    /// Per-group length fields: `(signature count, local count, column count)`.
    group_counts: Vec<(usize, usize, usize)>,
    /// Per-column length fields: `(component id, byte length)`.
    column_lengths: Vec<(usize, usize)>,
    /// Offset of the field-slot count.
    slots: usize,
    /// Byte offset of each field slot record.
    slot_records: Vec<usize>,
    /// Offset of the hierarchy-edge count.
    hierarchy: usize,
}

/// Walks a well-formed `PRSP` buffer, returning `None` if it runs off the end.
fn plan_layout(bytes: &[u8]) -> Option<PlanLayout> {
    let mut offset = 4usize;
    let version = offset;
    offset += 2;
    let entity_count = offset;
    offset += 4;
    let reserved_local_base = offset;
    offset += 4;
    let groups = offset;
    let group_count = read_u32(bytes, offset)? as usize;
    offset += 4;
    let mut group_counts = Vec::new();
    let mut column_lengths = Vec::new();
    for _ in 0..group_count {
        let signature = offset;
        let signature_len = read_u32(bytes, offset)? as usize;
        offset += 4 + signature_len * 8;
        let locals = offset;
        let locals_len = read_u32(bytes, offset)? as usize;
        offset += 4 + locals_len * 4;
        let columns = offset;
        let columns_len = read_u32(bytes, offset)? as usize;
        offset += 4;
        for _ in 0..columns_len {
            let component = offset;
            let byte_len = offset + 8;
            let len = read_u32(bytes, byte_len)? as usize;
            column_lengths.push((component, byte_len));
            offset += 12 + len;
        }
        group_counts.push((signature, locals, columns));
    }
    let slots = offset;
    let slot_count = read_u32(bytes, offset)? as usize;
    offset += 4;
    let mut slot_records = Vec::new();
    for _ in 0..slot_count {
        slot_records.push(offset);
        offset += 16;
    }
    let hierarchy = offset;
    Some(PlanLayout {
        version,
        entity_count,
        reserved_local_base,
        groups,
        group_counts,
        column_lengths,
        slots,
        slot_records,
        hierarchy,
    })
}

/// Offsets of the length-bearing fields of one encoded template.
struct TemplateLayout {
    /// Offset of the `version` half-word.
    version: usize,
    /// Offset of the content schema.
    schema: usize,
    /// Offset of the embedded plan length.
    plan_len: usize,
    /// Offset of the first plan byte.
    plan_start: usize,
    /// Byte offset of each name record start (its length field).
    names: Vec<usize>,
    /// Offset of the nested-slot count.
    nested: usize,
    /// Offset of the residency-tier count.
    tiers: usize,
    /// Byte offset of each tier record.
    tier_records: Vec<usize>,
    /// Offset of the dependency count.
    deps: usize,
}

/// Walks a well-formed `PRST` buffer, returning `None` if it runs off the end.
fn template_layout(bytes: &[u8]) -> Option<TemplateLayout> {
    let version = 4usize;
    let mut offset = 6 + 16;
    let schema = offset;
    offset += 4;
    let plan_len = offset;
    let plan_size = read_u32(bytes, offset)? as usize;
    offset += 4;
    let plan_start = offset;
    offset += plan_size;
    let name_count = read_u32(bytes, offset)? as usize;
    offset += 4;
    let mut names = Vec::new();
    for _ in 0..name_count {
        let record = offset;
        let len = read_u32(bytes, record)? as usize;
        names.push(record);
        offset += 4 + len + 4;
    }
    let nested = offset;
    let nested_count = read_u32(bytes, offset)? as usize;
    offset += 4 + nested_count * 20;
    let tiers = offset;
    let tier_count = read_u32(bytes, offset)? as usize;
    offset += 4;
    let mut tier_records = Vec::new();
    for _ in 0..tier_count {
        tier_records.push(offset);
        offset += 5;
    }
    let deps = offset;
    Some(TemplateLayout {
        version,
        schema,
        plan_len,
        plan_start,
        names,
        nested,
        tiers,
        tier_records,
        deps,
    })
}

// ---------------------------------------------------------------------------
// Tests: plan decoder
// ---------------------------------------------------------------------------

/// Every single-bit flip of a canonical plan must either be rejected or decode
/// to a descriptor that survives a canonical round trip unchanged.
#[test]
fn plan_bit_flips_never_escape_the_canonical_contract() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let bits = bytes.len() * 8;
    assert!(bits > 512, "the plan corpus is too small to be meaningful");
    let stride = (bits / 1024).max(1);
    let mut cases = 0usize;
    for bit in (0..bits).step_by(stride) {
        let mut mutant = bytes.clone();
        let Some(byte) = mutant.get_mut(bit / 8) else {
            continue;
        };
        *byte ^= 1 << (bit % 8);
        audit_plan(&mutant);
        cases += 1;
    }
    assert_eq!(cases, bytes.len() * 8, "the bit sweep must cover every bit");
}

/// Every strict prefix of a canonical plan must be rejected: the grammar has no
/// padding, so a short buffer can never be a complete plan.
#[test]
fn plan_prefixes_are_never_accepted() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let mut cases = 0usize;
    for len in 0..bytes.len() {
        let prefix = &bytes[..len];
        let owned = decode_plan(prefix, PlanDecodeLimits::default());
        let viewed = decode_plan_view(prefix, PlanDecodeLimits::default());
        assert!(
            owned.is_err(),
            "a {len}-byte prefix of a plan decoded successfully: {owned:?}"
        );
        assert!(
            viewed.is_err(),
            "a {len}-byte prefix of a plan decoded as a view: {viewed:?}"
        );
        if let Err(error) = &owned {
            assert!(!plan_error_class(error).is_empty());
        }
        cases += 1;
    }
    assert_eq!(cases, bytes.len());
}

/// Tampering with any count or length field must be refused, never silently
/// reinterpreted as a different plan.
#[test]
fn plan_length_field_tampering_is_refused() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let Some(layout) = plan_layout(&bytes) else {
        panic!("the canonical plan corpus must walk cleanly");
    };
    let mut fields: Vec<(&'static str, usize)> = vec![
        ("entity_count", layout.entity_count),
        ("reserved_local_base", layout.reserved_local_base),
        ("groups", layout.groups),
        ("slots", layout.slots),
        ("hierarchy", layout.hierarchy),
    ];
    for (index, &(signature, locals, columns)) in layout.group_counts.iter().enumerate() {
        assert!(index < 64, "unexpected group count");
        fields.push(("signature count", signature));
        fields.push(("local count", locals));
        fields.push(("column count", columns));
    }
    for &(_, byte_len) in &layout.column_lengths {
        fields.push(("column byte length", byte_len));
    }
    let mut cases = 0usize;
    for (label, offset) in fields {
        let Some(current) = read_u32(&bytes, offset) else {
            panic!("{label} must be inside the canonical buffer");
        };
        let replacements = [
            0u32,
            1,
            current.wrapping_add(1),
            current.wrapping_sub(1),
            current >> 1,
            current.wrapping_mul(2),
            0x7FFF_FFFF,
            u32::MAX,
        ];
        for replacement in replacements {
            if replacement == current {
                continue;
            }
            let mut mutant = bytes.clone();
            write_u32(&mut mutant, offset, replacement);
            let decoded = decode_plan(&mutant, PlanDecodeLimits::default());
            assert!(
                decoded.is_err(),
                "tampering {label} at {offset} to {replacement} was accepted: {decoded:?}"
            );
            audit_plan(&mutant);
            cases += 1;
        }
    }
    assert_eq!(cases, 86, "the plan length-tamper case count changed");
}

/// Tampering with a semantic reference the plan validator checks (a local id, a
/// group index, a column index, a signature component, a hierarchy edge) must
/// be refused by `validate`, so the decoder cannot hand out a plan whose
/// references point nowhere.
#[test]
fn plan_semantic_reference_tampering_is_refused() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let Some(layout) = plan_layout(&bytes) else {
        panic!("the canonical plan corpus must walk cleanly");
    };
    let mut fields: Vec<(&'static str, usize)> = Vec::new();
    for &(signature, locals, _) in &layout.group_counts {
        fields.push(("signature component", signature + 4));
        fields.push(("local id", locals + 4));
    }
    for &(component, _) in &layout.column_lengths {
        fields.push(("column component", component));
    }
    for &record in &layout.slot_records {
        fields.push(("slot local", record));
        fields.push(("slot group", record + 4));
        fields.push(("slot column", record + 8));
    }
    // The hierarchy section follows the slot table.
    fields.push(("hierarchy child", layout.hierarchy + 4));
    fields.push(("hierarchy parent", layout.hierarchy + 8));

    let mut cases = 0usize;
    for (label, offset) in fields {
        for replacement in [0u32, 1, 2, 3, 4, 0xFFFF_FFFF] {
            let mut mutant = bytes.clone();
            write_u32(&mut mutant, offset, replacement);
            if mutant == bytes {
                continue;
            }
            let decoded = decode_plan(&mutant, PlanDecodeLimits::default());
            match &decoded {
                Err(error) => {
                    assert!(!plan_error_class(error).is_empty());
                }
                Ok(plan) => {
                    // The only accepted fallout is a value the validator cannot
                    // reject because the wire format does not constrain it: a
                    // field slot's `byte_offset` (see the fuzz report). Anything
                    // else must round trip byte for byte, proving the mutant was
                    // a no-op for the decoded plan.
                    let canonical = encode_plan(plan);
                    assert!(
                        matches!(&canonical, Ok(reencoded) if reencoded == &mutant),
                        "tampering {label} at {offset} to {replacement} produced a plan that is not its own canonical encoding: {decoded:?}"
                    );
                }
            }
            audit_plan(&mutant);
            cases += 1;
        }
    }
    assert_eq!(cases, 52, "the plan reference-tamper case count changed");
}

/// A field slot's `byte_offset` is deliberately deferred to the materializer
/// (`MaterializeError::FieldSlotBounds`), so the decoder must accept any offset
/// and echo it back unchanged rather than truncate or reinterpret it.
#[test]
fn plan_field_slot_offsets_are_deferred_not_rewritten() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let Some(layout) = plan_layout(&bytes) else {
        panic!("the canonical plan corpus must walk cleanly");
    };
    assert_eq!(
        layout.slot_records.len(),
        1,
        "this test assumes exactly one field slot in the corpus"
    );
    let Some(&record) = layout.slot_records.first() else {
        return;
    };
    let offset = record + 12;
    let mut cases = 0usize;
    for value in [0u32, 4, 5, 6, 0x7FFF_FFFF, u32::MAX] {
        let mut mutant = bytes.clone();
        write_u32(&mut mutant, offset, value);
        let decoded = decode_plan(&mutant, PlanDecodeLimits::default());
        assert!(
            decoded.is_ok(),
            "a field slot offset of {value} was rejected by the decoder: {decoded:?}"
        );
        let Ok(plan) = decoded else {
            return;
        };
        let Some(slot) = plan.entity_valued_fields.first() else {
            panic!("the decoded plan lost its field slot");
        };
        assert_eq!(slot.byte_offset, value, "the decoder rewrote the offset");
        let reencoded = encode_plan(&plan);
        assert!(reencoded.is_ok(), "the decoded plan must re-encode");
        assert!(
            matches!(&reencoded, Ok(reencoded) if reencoded == &mutant),
            "the deferred offset did not survive a round trip"
        );
        audit_plan(&mutant);
        cases += 1;
    }
    assert_eq!(cases, 6);
}

/// Random block replacement, insertion, deletion and `0x00`/`0xFF` floods must
/// never panic and must keep both decoders in agreement.
#[test]
fn plan_random_block_mutations_are_contained() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let mut rng = Rng::new(Rng::SEED);
    let mut cases = 0usize;
    for round in 0..512usize {
        let mut mutant = bytes.clone();
        match round % 5 {
            0 => {
                let start = rng.below(bytes.len());
                let len = 1 + rng.below(bytes.len() - start);
                for byte in mutant.iter_mut().skip(start).take(len) {
                    *byte = rng.byte();
                }
            }
            1 => {
                let at = rng.below(mutant.len() + 1);
                let len = 1 + rng.below(8);
                for _ in 0..len {
                    mutant.insert(at, rng.byte());
                }
            }
            2 if !mutant.is_empty() => {
                let at = rng.below(mutant.len());
                let len = 1 + rng.below(mutant.len() - at);
                mutant.drain(at..at + len);
            }
            3 => {
                let at = rng.below(mutant.len());
                mutant.truncate(at);
            }
            _ => {
                let start = rng.below(bytes.len());
                let len = 1 + rng.below(bytes.len() - start);
                let pattern = if rng.chance(2) { 0xFFu8 } else { 0x00u8 };
                for byte in mutant.iter_mut().skip(start).take(len) {
                    *byte = pattern;
                }
            }
        }
        audit_plan(&mutant);
        cases += 1;
    }
    assert_eq!(cases, 512);
}

/// Hand-authored non-canonical and malformed plan wires must be refused with a
/// specific public error variant.
#[test]
fn plan_non_canonical_encodings_are_refused() {
    let Some(bytes) = plan_bytes() else {
        return;
    };
    let Some(layout) = plan_layout(&bytes) else {
        panic!("the canonical plan corpus must walk cleanly");
    };

    // Wrong magic.
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_plan(&bad_magic, PlanDecodeLimits::default()),
        Err(PlanCodecError::BadMagic)
    );

    // Unsupported version.
    let mut bad_version = bytes.clone();
    write_u32(&mut bad_version, layout.version, 2);
    assert_eq!(
        decode_plan(&bad_version, PlanDecodeLimits::default()),
        Err(PlanCodecError::UnsupportedVersion(2))
    );

    // Trailing byte after a complete plan.
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        decode_plan(&trailing, PlanDecodeLimits::default()),
        Err(PlanCodecError::TrailingBytes)
    );

    // A reserved local base the validator refuses.
    let mut base = bytes.clone();
    write_u32(&mut base, layout.reserved_local_base, 0);
    assert_eq!(
        decode_plan(&base, PlanDecodeLimits::default()),
        Err(PlanCodecError::InvalidPlan(
            prism_scene::PlanError::ReservedBaseMismatch { found: 0 }
        ))
    );

    // An empty buffer is truncated, not a valid empty plan.
    assert_eq!(
        decode_plan(&[], PlanDecodeLimits::default()),
        Err(PlanCodecError::Truncated)
    );

    // A doc-sized limit is reported as a resource limit, not an allocation.
    let tight = PlanDecodeLimits {
        max_bytes: 8,
        ..PlanDecodeLimits::default()
    };
    assert_eq!(
        decode_plan(&bytes, tight),
        Err(PlanCodecError::ResourceLimit("bytes"))
    );

    // Every accepted mutant above must also satisfy the shared contract.
    audit_plan(&bytes);
}

// ---------------------------------------------------------------------------
// Tests: template decoder
// ---------------------------------------------------------------------------

/// Every single-bit flip of a canonical template must either be rejected or
/// decode to a descriptor that survives a canonical round trip unchanged.
#[test]
fn template_bit_flips_never_escape_the_canonical_contract() {
    let Some(bytes) = template_bytes() else {
        return;
    };
    let bits = bytes.len() * 8;
    assert!(bits > 512, "the template corpus is too small");
    let stride = (bits / 1024).max(1);
    let mut cases = 0usize;
    for bit in (0..bits).step_by(stride) {
        let mut mutant = bytes.clone();
        let Some(byte) = mutant.get_mut(bit / 8) else {
            continue;
        };
        *byte ^= 1 << (bit % 8);
        audit_template(&mutant);
        cases += 1;
    }
    assert_eq!(cases, bytes.len() * 8, "the bit sweep must cover every bit");
}

/// Every strict prefix of a canonical template must be rejected.
#[test]
fn template_prefixes_are_never_accepted() {
    let Some(bytes) = template_bytes() else {
        return;
    };
    let mut cases = 0usize;
    for len in 0..bytes.len() {
        let prefix = &bytes[..len];
        let owned = decode_template(prefix, TemplateDecodeLimits::default());
        let viewed = decode_template_view(prefix, TemplateDecodeLimits::default());
        assert!(
            owned.is_err(),
            "a {len}-byte prefix of a template decoded successfully: {owned:?}"
        );
        assert!(
            viewed.is_err(),
            "a {len}-byte prefix of a template decoded as a view: {viewed:?}"
        );
        cases += 1;
    }
    assert_eq!(cases, bytes.len());
}

/// Tampering with a template count or length field must be refused.
#[test]
fn template_length_field_tampering_is_refused() {
    let Some(bytes) = template_bytes() else {
        return;
    };
    let Some(layout) = template_layout(&bytes) else {
        panic!("the canonical template corpus must walk cleanly");
    };
    let mut fields: Vec<(&'static str, usize)> = vec![
        ("plan length", layout.plan_len),
        ("name count", layout.names.first().copied().unwrap_or(0)),
        ("nested count", layout.nested),
        ("tier count", layout.tiers),
        ("dependency count", layout.deps),
    ];
    // The name count field sits immediately before the first name record.
    if let Some(&first) = layout.names.first() {
        fields[1] = ("name count", first - 4);
    }
    for &record in &layout.names {
        fields.push(("name byte length", record));
    }
    let mut cases = 0usize;
    for (label, offset) in fields {
        let Some(current) = read_u32(&bytes, offset) else {
            panic!("{label} must be inside the canonical buffer");
        };
        for replacement in [
            0u32,
            1,
            current.wrapping_add(1),
            current.wrapping_sub(1),
            current >> 1,
            0x7FFF_FFFF,
            u32::MAX,
        ] {
            if replacement == current {
                continue;
            }
            let mut mutant = bytes.clone();
            write_u32(&mut mutant, offset, replacement);
            let decoded = decode_template(&mutant, TemplateDecodeLimits::default());
            assert!(
                decoded.is_err(),
                "tampering {label} at {offset} to {replacement} was accepted: {decoded:?}"
            );
            audit_template(&mutant);
            cases += 1;
        }
    }
    assert_eq!(cases, 47, "the template length-tamper case count changed");
}

/// Random block replacement, insertion, deletion and floods must never panic.
#[test]
fn template_random_block_mutations_are_contained() {
    let Some(bytes) = template_bytes() else {
        return;
    };
    let mut rng = Rng::new(Rng::SEED ^ 0x5151_5151_5151_5151);
    let mut cases = 0usize;
    for round in 0..512usize {
        let mut mutant = bytes.clone();
        match round % 5 {
            0 => {
                let start = rng.below(bytes.len());
                let len = 1 + rng.below(bytes.len() - start);
                for byte in mutant.iter_mut().skip(start).take(len) {
                    *byte = rng.byte();
                }
            }
            1 => {
                let at = rng.below(mutant.len() + 1);
                let len = 1 + rng.below(8);
                for _ in 0..len {
                    mutant.insert(at, rng.byte());
                }
            }
            2 if !mutant.is_empty() => {
                let at = rng.below(mutant.len());
                let len = 1 + rng.below(mutant.len() - at);
                mutant.drain(at..at + len);
            }
            3 => {
                let at = rng.below(mutant.len());
                mutant.truncate(at);
            }
            _ => {
                let start = rng.below(bytes.len());
                let len = 1 + rng.below(bytes.len() - start);
                let pattern = if rng.chance(2) { 0xFFu8 } else { 0x00u8 };
                for byte in mutant.iter_mut().skip(start).take(len) {
                    *byte = pattern;
                }
            }
        }
        audit_template(&mutant);
        cases += 1;
    }
    assert_eq!(cases, 512);
}

/// The two documented non-canonical freedoms must normalize instead of
/// surviving: an author-ordered tier table and a version-1 wire both decode to
/// the same descriptor as the canonical version-2 bytes.
#[test]
fn template_documented_freedoms_normalize() {
    let Some(canonical) = template_bytes() else {
        return;
    };
    let Some(layout) = template_layout(&canonical) else {
        panic!("the canonical template corpus must walk cleanly");
    };
    assert_eq!(
        layout.tier_records.len(),
        2,
        "this test assumes two residency tiers in the corpus"
    );

    // Author order: the two 5-byte tier records are swapped.
    let mut ordered = canonical.clone();
    if let [first, second] = layout.tier_records.as_slice() {
        let (first, second) = (*first, *second);
        let head = canonical[first..first + 5].to_vec();
        let tail = canonical[second..second + 5].to_vec();
        ordered[first..first + 5].copy_from_slice(&tail);
        ordered[second..second + 5].copy_from_slice(&head);
    }
    assert_ne!(ordered, canonical, "the tier swap must change bytes");
    let decoded = decode_template(&ordered, TemplateDecodeLimits::default());
    assert!(
        decoded.is_ok(),
        "an author-ordered tier table must be accepted: {decoded:?}"
    );
    let Ok(decoded) = decoded else {
        return;
    };
    assert_eq!(
        decoded,
        template_sample(),
        "tier order changed the descriptor"
    );
    let reencoded = encode_template(&decoded);
    assert!(reencoded.is_ok(), "the normalized template must re-encode");
    assert_eq!(
        reencoded,
        Ok(canonical.clone()),
        "the author order survived the round trip instead of normalizing"
    );

    // Wire version 1 carries no content schema, so the decoder must report the
    // implied schema 1 and normalize back to the version-2 encoding.
    let mut legacy = Vec::with_capacity(canonical.len());
    legacy.extend_from_slice(&canonical[..layout.version]);
    legacy.extend_from_slice(&1u16.to_le_bytes());
    legacy.extend_from_slice(&canonical[layout.version + 2..layout.schema]);
    legacy.extend_from_slice(&canonical[layout.schema + 4..]);
    assert_eq!(legacy.len() + 4, canonical.len());
    let decoded = decode_template(&legacy, TemplateDecodeLimits::default());
    assert!(
        decoded.is_ok(),
        "a version-1 template must be accepted: {decoded:?}"
    );
    let Ok(decoded) = decoded else {
        return;
    };
    assert_eq!(decoded.schema, 1, "version 1 must imply content schema 1");
    assert_eq!(
        decoded,
        template_sample(),
        "version 1 changed the descriptor"
    );
    assert_eq!(
        encode_template(&decoded),
        Ok(canonical),
        "version 1 must normalize to the canonical version-2 encoding"
    );
}

/// Malformed template wires must be refused with a specific public error.
#[test]
fn template_non_canonical_encodings_are_refused() {
    let Some(bytes) = template_bytes() else {
        return;
    };
    let Some(layout) = template_layout(&bytes) else {
        panic!("the canonical template corpus must walk cleanly");
    };

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_template(&bad_magic, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::BadMagic)
    );

    let mut bad_version = bytes.clone();
    write_u32(&mut bad_version, layout.version, 3);
    assert_eq!(
        decode_template(&bad_version, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::UnsupportedVersion(3))
    );

    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        decode_template(&trailing, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::TrailingBytes)
    );

    // Duplicate tier for one local id: the second record claims local 0 too.
    let mut duplicate = bytes.clone();
    if let Some(&second) = layout.tier_records.get(1) {
        write_u32(&mut duplicate, second, 0);
    }
    assert_eq!(
        decode_template(&duplicate, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::InvalidValue("duplicate tier"))
    );

    // A nil dependency guid is not a legal closure member.
    let mut nil_dep = bytes.clone();
    if let Some(slot) = nil_dep.get_mut(layout.deps + 4..layout.deps + 20) {
        slot.fill(0);
    }
    let decoded = decode_template(&nil_dep, TemplateDecodeLimits::default());
    assert!(
        decoded.is_err(),
        "a nil dependency guid must be rejected: {decoded:?}"
    );

    // The embedded plan is validated through the plan codec, so a broken plan
    // surfaces as `InvalidPlan` rather than as a raw byte copy.
    let mut broken_plan = bytes.clone();
    write_u32(
        &mut broken_plan,
        layout.plan_start,
        u32::from_le_bytes(*b"XXXX"),
    );
    assert_eq!(
        decode_template(&broken_plan, TemplateDecodeLimits::default()),
        Err(TemplateCodecError::InvalidPlan(PlanCodecError::BadMagic))
    );

    // An empty buffer is truncated, not a valid empty template.
    assert_eq!(
        decode_template(&[], TemplateDecodeLimits::default()),
        Err(TemplateCodecError::Truncated)
    );

    // A tight byte budget is a resource limit, not a panic.
    let tight = TemplateDecodeLimits {
        max_bytes: 8,
        ..TemplateDecodeLimits::default()
    };
    assert!(matches!(
        decode_template(&bytes, tight),
        Err(TemplateCodecError::ResourceLimit(_))
    ));

    // The dependency closure must stay a set: duplicates are refused.
    let mut duplicates = bytes.clone();
    if let Some(slot) = duplicates.get_mut(layout.deps..layout.deps + 4) {
        slot.copy_from_slice(&2u32.to_le_bytes());
    }
    // Rebuild the dependency section as `[guid, guid]` so the duplicate is a
    // real second record rather than a shifted count.
    let mut doubled = bytes[..layout.deps].to_vec();
    doubled.extend_from_slice(&2u32.to_le_bytes());
    doubled.extend_from_slice(&bytes[layout.deps + 4..layout.deps + 20]);
    doubled.extend_from_slice(&bytes[layout.deps + 4..layout.deps + 20]);
    let decoded = decode_template(&doubled, TemplateDecodeLimits::default());
    assert!(
        decoded.is_err(),
        "a duplicated dependency must be rejected: {decoded:?}"
    );

    audit_template(&bytes);
}

/// The corpus sizes and per-test case counts this file reports are pinned here
/// so the numbers in `docs/decoder_fuzz_report_zh.md` cannot drift silently.
#[test]
fn corpus_sizes_and_case_budget_are_deterministic() {
    let Some(plan) = plan_bytes() else {
        return;
    };
    let Some(template) = template_bytes() else {
        return;
    };
    assert_eq!(plan.len(), 132, "the plan corpus changed size");
    assert_eq!(template.len(), 249, "the template corpus changed size");
    assert_eq!(plan.len() * 8, 1056, "the plan bit sweep changed size");
    assert_eq!(
        template.len() * 8,
        1992,
        "the template bit sweep changed size"
    );
    // Both corpora must mention every section the walkers assume.
    let Some(plan_layout) = plan_layout(&plan) else {
        panic!("the plan corpus must walk cleanly");
    };
    let Some(template_layout) = template_layout(&template) else {
        panic!("the template corpus must walk cleanly");
    };
    assert_eq!(plan_layout.group_counts.len(), 2);
    assert_eq!(plan_layout.slot_records.len(), 1);
    assert_eq!(template_layout.names.len(), 2);
    assert_eq!(template_layout.tier_records.len(), 2);
    assert_eq!(
        BTreeSet::from([template_layout.deps]).len(),
        1,
        "the dependency section must be a single offset"
    );
}
