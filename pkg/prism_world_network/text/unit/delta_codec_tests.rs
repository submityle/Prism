//! Executable evidence for the deterministic delta-body compaction layer.
//!
//! Every requirement of the compaction layer has a test here that fails if the
//! requirement regresses: byte-exact round trips for both schemas, the three
//! bandwidth scales, exhaustive truncation prefixes, exhaustive single-bit
//! corruption outside opaque payloads, the non-canonical integer and reserved
//! control-bit rejections, the escape form for wide values, the three budget
//! dimensions with an off-by-one rejection each, the exact work charge, and
//! two-pass determinism.

use super::*;
use alloc::vec::Vec;
use prism_world_persist::{
    EntityBinding, FieldId, FieldOverride, InstanceVariant, LocalInstanceId, OverrideDelta,
    OverrideValue, PersistentId, SceneTreeKey, TemplateId,
};

use crate::{
    InstanceState, InstanceVariantState, ResidencyDelta, ResidencyDeltaSections, ResidencyError,
    ResidencyVersion, SceneTreeDelta, SceneTreeEntry, SceneTreeError, SceneTreeState,
    SceneTreeVersion, SectorId, TreeRebinding, TreeVariantUpdate,
};

/// Failure of an executable evidence test.
enum TestFailure {
    /// The compaction codec rejected or accepted the wrong body.
    Codec(DeltaCodecError),
    /// The residency delta constructor failed.
    Residency(ResidencyError),
    /// The scene tree delta constructor failed.
    Scene(SceneTreeError),
    /// The persistence override codec failed.
    Delta,
    /// A hand-built compact body was constructed wrongly.
    Unexpected(&'static str),
}

impl From<DeltaCodecError> for TestFailure {
    fn from(error: DeltaCodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<ResidencyError> for TestFailure {
    fn from(error: ResidencyError) -> Self {
        Self::Residency(error)
    }
}

impl From<SceneTreeError> for TestFailure {
    fn from(error: SceneTreeError) -> Self {
        Self::Scene(error)
    }
}

impl core::fmt::Debug for TestFailure {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Codec(error) => formatter.debug_tuple("Codec").field(error).finish(),
            Self::Residency(error) => formatter.debug_tuple("Residency").field(error).finish(),
            Self::Scene(error) => formatter.debug_tuple("Scene").field(error).finish(),
            Self::Delta => formatter.write_str("Delta"),
            Self::Unexpected(reason) => formatter.debug_tuple("Unexpected").field(reason).finish(),
        }
    }
}

/// One raw body plus the record shape the work budget charges for.
struct Fixture {
    /// The canonical flat (v1) body.
    raw: Vec<u8>,
    /// Bindings carried by rebinding records, which the count header omits.
    bindings: usize,
}

impl Fixture {
    /// Returns the number of records the twelve-byte count header declares.
    fn records(&self) -> Result<usize, TestFailure> {
        declared_records(&self.raw)
    }

    /// Returns the work units a decode of this fixture must charge: one per
    /// input byte for the forward pass, one per input byte for the canonicity
    /// pass, one per record, and one per rebinding entry.
    fn work(&self, compact_len: usize) -> Result<usize, TestFailure> {
        Ok(compact_len
            .saturating_mul(2)
            .saturating_add(self.records()?)
            .saturating_add(self.bindings))
    }

    /// Compacts the flat body with a generous budget.
    fn compact(&self, schema: BodySchema) -> Result<Vec<u8>, TestFailure> {
        Ok(compact_encode(schema, &self.raw)?)
    }
}

/// Sums the six little-endian `u16` counts of a flat body header.
fn declared_records(raw: &[u8]) -> Result<usize, TestFailure> {
    if raw.len() < BODY_COUNTS_BYTES {
        return Err(TestFailure::Unexpected(
            "body shorter than the count header",
        ));
    }
    let mut total = 0_usize;
    for index in 0..6 {
        let offset = index * 2;
        let low = match raw.get(offset) {
            Some(byte) => *byte,
            None => return Err(TestFailure::Unexpected("count header truncated")),
        };
        let high = match raw.get(offset + 1) {
            Some(byte) => *byte,
            None => return Err(TestFailure::Unexpected("count header truncated")),
        };
        total = total.saturating_add(usize::from(u16::from_le_bytes([low, high])));
    }
    Ok(total)
}

/// Builds the twelve-byte count header of a hand-written compact body.
fn counts(values: [u16; 6]) -> Vec<u8> {
    let mut body = Vec::with_capacity(BODY_COUNTS_BYTES);
    for value in values {
        body.extend_from_slice(&value.to_le_bytes());
    }
    body
}

/// A budget that never fails on its own, used by the tests that probe the
/// format rather than the budget.
const fn generous() -> CodecBudget {
    CodecBudget::new(1 << 20, 1 << 16, 1 << 12)
}

fn tree_key(template: u128, id: u64) -> SceneTreeKey {
    SceneTreeKey::new(TemplateId(template), id)
}

/// A residency fixture with the requested record counts in four of six
/// sections, and `bindings` entries per rebinding record.
fn residency_fixture(
    sectors: i64,
    trees: u64,
    rebindings: u64,
    bindings: u64,
    variants: u64,
    payload_fields: usize,
) -> Result<Fixture, TestFailure> {
    let mut sections = ResidencyDeltaSections::default();
    for index in 0..sectors {
        sections
            .sector_additions
            .push(SectorId::new(0, index, -index, 7));
        sections
            .sector_removals
            .push(SectorId::new(1, index, -index, 9));
    }
    for index in 0..trees {
        sections.tree_registrations.push(tree_key(3, index));
        sections.tree_removals.push(tree_key(4, index));
    }
    for index in 0..rebindings {
        let mut entries = Vec::new();
        for offset in 0..bindings {
            entries.push(EntityBinding {
                entity: (index << 32) | offset,
                local: LocalInstanceId(offset),
            });
        }
        sections
            .tree_rebindings
            .push(TreeRebinding::new(tree_key(5, index), entries)?);
    }
    for index in 0..variants {
        let mut changes = Vec::new();
        for field in 0..payload_fields {
            changes.push(FieldOverride {
                field: FieldId(u64::try_from(field).unwrap_or(0)),
                value: OverrideValue::Integer(i64::try_from(index).unwrap_or(0)),
            });
        }
        let overrides = OverrideDelta::new(changes).map_err(|_| TestFailure::Delta)?;
        let variant = InstanceVariant::new(
            Some(PersistentId(u128::from(index) + 1)),
            u8::try_from(index % 3).unwrap_or(0),
            overrides,
        )
        .map_err(|_| TestFailure::Delta)?;
        sections
            .variant_updates
            .push(TreeVariantUpdate::new(tree_key(6, index), Some(variant)));
    }
    let delta = ResidencyDelta::new(ResidencyVersion(0), ResidencyVersion(1), sections)?;
    let raw = delta.encode_body_v1()?;
    let entries = usize::try_from(rebindings)
        .unwrap_or(0)
        .saturating_mul(usize::try_from(bindings).unwrap_or(0));
    Ok(Fixture {
        raw,
        bindings: entries,
    })
}

/// A scene tree fixture: `trees` trees, each hosting `per_tree` instances that
/// each carry `fields` override entries and one variant.
fn scene_fixture(trees: u128, per_tree: u64, fields: usize) -> Result<Fixture, TestFailure> {
    let mut entries = Vec::new();
    for tree in 0..trees {
        let mut instances = Vec::new();
        for index in 0..per_tree {
            let mut changes = Vec::new();
            for field in 0..fields {
                changes.push(FieldOverride {
                    field: FieldId(u64::try_from(field).unwrap_or(0)),
                    value: OverrideValue::Integer(
                        i64::try_from(index).unwrap_or(0) + i64::try_from(field).unwrap_or(0),
                    ),
                });
            }
            let overrides = OverrideDelta::new(changes).map_err(|_| TestFailure::Delta)?;
            let variant = InstanceVariantState::new(None, 1).map_err(TestFailure::Scene)?;
            instances.push(InstanceState::new(
                LocalInstanceId(index),
                overrides,
                variant,
            )?);
        }
        entries.push(SceneTreeEntry::new(
            tree_key(7, u64::try_from(tree).unwrap_or(u64::MAX)),
            instances,
        )?);
    }
    let target = SceneTreeState::new(SceneTreeVersion(1), entries)?;
    let from = SceneTreeState::empty(SceneTreeVersion::EMPTY);
    let delta = SceneTreeDelta::between(&from, &target)?;
    let raw = delta.encode_body_v1()?;
    Ok(Fixture { raw, bindings: 0 })
}

#[test]
fn a_residency_body_round_trips_byte_exactly() -> Result<(), TestFailure> {
    for (sectors, trees, rebindings, bindings, variants) in [
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),
        (3, 4, 2, 3, 5),
        (17, 9, 4, 7, 11),
    ] {
        let fixture = residency_fixture(sectors, trees, rebindings, bindings, variants, 3)?;
        let compact = fixture.compact(BodySchema::Residency)?;
        let decoded = compact_decode(BodySchema::Residency, &compact, &generous())?;
        assert_eq!(
            decoded, fixture.raw,
            "{sectors}/{trees}/{rebindings}/{bindings}/{variants}: raw mismatch"
        );
        assert!(
            compact.len() <= fixture.raw.len(),
            "compaction must not grow a typical body"
        );
    }
    Ok(())
}

#[test]
fn a_scene_tree_body_round_trips_byte_exactly() -> Result<(), TestFailure> {
    for (trees, per_tree, fields) in [(0, 0, 0), (1, 1, 1), (4, 3, 2), (32, 4, 3)] {
        let fixture = scene_fixture(trees, per_tree, fields)?;
        let compact = fixture.compact(BodySchema::SceneTree)?;
        let decoded = compact_decode(BodySchema::SceneTree, &compact, &generous())?;
        assert_eq!(
            decoded, fixture.raw,
            "{trees}/{per_tree}/{fields}: raw mismatch"
        );
        assert!(
            compact.len() <= fixture.raw.len(),
            "compaction must not grow a typical body"
        );
    }
    Ok(())
}

#[test]
fn an_empty_body_is_the_count_header_alone() -> Result<(), TestFailure> {
    let fixture = residency_fixture(0, 0, 0, 0, 0, 0)?;
    let compact = fixture.compact(BodySchema::Residency)?;
    assert_eq!(compact.len(), BODY_COUNTS_BYTES);
    assert_eq!(compact, fixture.raw);
    let decoded = compact_decode(BodySchema::Residency, &compact, &generous())?;
    assert_eq!(decoded, fixture.raw);
    Ok(())
}

#[test]
fn the_three_bandwidth_scales_measure_the_compaction_ratio() -> Result<(), TestFailure> {
    // Scale one: a single instance changes one component.
    let single = scene_fixture(1, 1, 1)?;
    // Scale two: one hundred and twenty instances each change one component.
    let crowded = scene_fixture(120, 1, 1)?;
    // Scale three: a full snapshot of five hundred and twelve instances.
    let full = scene_fixture(512, 1, 1)?;
    let mut measured = Vec::new();
    for (name, fixture) in [("single", &single), ("crowded", &crowded), ("full", &full)] {
        let compact = fixture.compact(BodySchema::SceneTree)?;
        assert_eq!(
            compact_decode(BodySchema::SceneTree, &compact, &generous())?.len(),
            fixture.raw.len(),
            "{name}: decoded length"
        );
        measured.push((name, fixture.raw.len(), compact.len()));
    }
    let [single_row, crowded_row, full_row] =
        <[(_, _, _); 3]>::try_from(measured).map_err(|_| TestFailure::Unexpected("scale table"))?;
    assert_eq!(
        [single_row, crowded_row, full_row],
        [
            ("single", 110, 54),
            ("crowded", 11772, 5052),
            ("full", 50188, 22284),
        ],
        "flat and compact body bytes per scale"
    );
    Ok(())
}

#[test]
fn the_residency_scale_measures_its_own_ratio() -> Result<(), TestFailure> {
    let fixture = residency_fixture(8, 32, 16, 4, 16, 0)?;
    let compact = fixture.compact(BodySchema::Residency)?;
    assert_eq!(
        (fixture.raw.len(), compact.len()),
        (4412, 816),
        "residency: flat and compact body bytes"
    );
    Ok(())
}

#[test]
fn every_truncated_prefix_is_rejected() -> Result<(), TestFailure> {
    let residency = residency_fixture(2, 3, 1, 2, 2, 0)?;
    let scene = scene_fixture(2, 2, 2)?;
    for (schema, fixture) in [
        (BodySchema::Residency, &residency),
        (BodySchema::SceneTree, &scene),
    ] {
        let compact = fixture.compact(schema)?;
        for length in 0..compact.len() {
            let prefix = match compact.get(..length) {
                Some(prefix) => prefix,
                None => return Err(TestFailure::Unexpected("prefix range")),
            };
            assert!(
                compact_decode(schema, prefix, &generous()).is_err(),
                "{}: a {length}-byte prefix was accepted",
                schema.as_str()
            );
        }
        assert!(
            compact_decode(schema, &compact, &generous()).is_ok(),
            "{}: the full body must decode",
            schema.as_str()
        );
    }
    Ok(())
}

#[test]
fn every_single_bit_flip_is_never_silently_absorbed() -> Result<(), TestFailure> {
    // The body format is a byte-preserving re-encoding, not a checksum: a flip
    // in the low bits of a small integer yields another canonical body. What
    // the codec guarantees is that no corruption is absorbed silently — every
    // flip is either rejected, or shows up in the decoded body and is therefore
    // caught by the frame's body checksum.
    let residency = residency_fixture(2, 3, 1, 2, 2, 0)?;
    let scene = scene_fixture(3, 2, 0)?;
    for (schema, fixture) in [
        (BodySchema::Residency, &residency),
        (BodySchema::SceneTree, &scene),
    ] {
        let compact = fixture.compact(schema)?;
        let mut accepted = 0_usize;
        let mut rejected = 0_usize;
        for index in 0..compact.len() {
            for bit in 0..8 {
                let mut corrupted = compact.clone();
                let byte = match corrupted.get_mut(index) {
                    Some(byte) => byte,
                    None => return Err(TestFailure::Unexpected("bit flip range")),
                };
                *byte ^= 1_u8 << bit;
                match compact_decode(schema, &corrupted, &generous()) {
                    Err(_) => rejected += 1,
                    Ok(decoded) => {
                        assert_ne!(
                            decoded,
                            fixture.raw,
                            "{}: byte {index} bit {bit} was absorbed",
                            schema.as_str()
                        );
                        accepted += 1;
                    }
                }
            }
        }
        assert!(
            rejected > 0,
            "{}: no structural check fired",
            schema.as_str()
        );
        assert_eq!(
            accepted + rejected,
            compact.len() * 8,
            "{}: every flip classified",
            schema.as_str()
        );
    }
    Ok(())
}

#[test]
fn every_bit_flip_in_the_count_header_is_rejected() -> Result<(), TestFailure> {
    // The header is read before any payload byte and fully validated: counts
    // that disagree with the body are either trailing, truncated, or
    // non-canonical.
    let residency = residency_fixture(2, 3, 1, 2, 2, 0)?;
    let scene = scene_fixture(3, 2, 0)?;
    for (schema, fixture) in [
        (BodySchema::Residency, &residency),
        (BodySchema::SceneTree, &scene),
    ] {
        let compact = fixture.compact(schema)?;
        for index in 0..BODY_COUNTS_BYTES {
            for bit in 0..8 {
                let mut corrupted = compact.clone();
                let byte = match corrupted.get_mut(index) {
                    Some(byte) => byte,
                    None => return Err(TestFailure::Unexpected("header flip range")),
                };
                *byte ^= 1_u8 << bit;
                assert!(
                    compact_decode(schema, &corrupted, &generous()).is_err(),
                    "{}: count byte {index} bit {bit} was accepted",
                    schema.as_str()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_flip_inside_an_opaque_payload_changes_the_carried_bytes() -> Result<(), TestFailure> {
    // Override payloads are opaque: the codec must carry them verbatim, so a
    // flip there is structurally legal and lands in the decoded raw body, where
    // the frame checksum catches it. This test pins that the byte is carried,
    // not reinterpreted.
    let fixture = scene_fixture(1, 1, 4)?;
    let compact = fixture.compact(BodySchema::SceneTree)?;
    let raw = compact_decode(BodySchema::SceneTree, &compact, &generous())?;
    assert_eq!(raw, fixture.raw);
    // The last four bytes of the record are the override payload's tail.
    let payload_start = compact.len() - 4;
    let mut flips = 0_usize;
    for index in payload_start..compact.len() {
        let mut corrupted = compact.clone();
        let byte = match corrupted.get_mut(index) {
            Some(byte) => byte,
            None => return Err(TestFailure::Unexpected("payload range")),
        };
        *byte ^= 0x01;
        if let Ok(decoded) = compact_decode(BodySchema::SceneTree, &corrupted, &generous()) {
            assert_ne!(
                decoded, fixture.raw,
                "a payload flip must change the carried bytes"
            );
            flips += 1;
        }
    }
    assert!(flips > 0, "at least one payload byte must be tolerant");
    Ok(())
}

#[test]
fn a_non_minimal_integer_is_rejected() -> Result<(), TestFailure> {
    // A scene tree addition whose template `1` is written in the two-byte class
    // instead of the one-byte class.
    let mut body = counts([1, 0, 0, 0, 0, 0]);
    body.push(0x80);
    body.push(0x01);
    body.push(0x01);
    let error = compact_decode(BodySchema::SceneTree, &body, &generous());
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::NonCanonicalInteger {
                offset: BODY_COUNTS_BYTES
            })
        ),
        "non-minimal template: {error:?}"
    );
    // The same body with the minimal one-byte class is canonical.
    let mut minimal = counts([1, 0, 0, 0, 0, 0]);
    minimal.push(0x01);
    minimal.push(0x01);
    let decoded = compact_decode(BodySchema::SceneTree, &minimal, &generous())?;
    assert_eq!(decoded.len(), BODY_COUNTS_BYTES + 1 + 24);
    Ok(())
}

#[test]
fn a_reserved_control_bit_is_rejected() -> Result<(), TestFailure> {
    // Scene tree: only bit zero of the control byte is defined.
    let mut scene = counts([0, 0, 1, 0, 0, 0]);
    scene.extend_from_slice(&[0x01, 0x01, 0x01]);
    scene.push(0x80);
    let error = compact_decode(BodySchema::SceneTree, &scene, &generous());
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::ReservedControlBits {
                schema: BodySchema::SceneTree,
                bits: 0x80
            })
        ),
        "scene control bits: {error:?}"
    );
    // Residency: bits zero and one are defined.
    let mut residency = counts([0, 0, 0, 0, 0, 1]);
    residency.extend_from_slice(&[0x01, 0x01]);
    residency.push(0x04);
    let error = compact_decode(BodySchema::Residency, &residency, &generous());
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::ReservedControlBits {
                schema: BodySchema::Residency,
                bits: 0x04
            })
        ),
        "residency control bits: {error:?}"
    );
    Ok(())
}

#[test]
fn a_persistent_flag_without_a_variant_is_rejected() -> Result<(), TestFailure> {
    let mut body = counts([0, 0, 0, 0, 0, 1]);
    body.extend_from_slice(&[0x01, 0x01]);
    body.push(0x02);
    let error = compact_decode(BodySchema::Residency, &body, &generous());
    assert!(
        matches!(error, Err(DeltaCodecError::PersistentWithoutVariant)),
        "persistent without variant: {error:?}"
    );
    Ok(())
}

#[test]
fn trailing_bytes_are_rejected() -> Result<(), TestFailure> {
    let fixture = scene_fixture(1, 1, 1)?;
    let compact = fixture.compact(BodySchema::SceneTree)?;
    let mut padded = compact.clone();
    padded.push(0x00);
    let error = compact_decode(BodySchema::SceneTree, &padded, &generous());
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::TrailingBytes {
                offset,
                remaining: 1
            }) if offset == compact.len()
        ),
        "trailing byte: {error:?}"
    );
    Ok(())
}

#[test]
fn a_mismatched_section_tag_is_rejected_on_encode() -> Result<(), TestFailure> {
    // A scene tree removal carrying the tree addition tag.
    let mut raw = counts([1, 0, 0, 0, 0, 0]);
    raw.push(2);
    raw.extend_from_slice(&[0_u8; 24]);
    let error = compact_encode(BodySchema::SceneTree, &raw);
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::SectionTagMismatch {
                section: "tree_additions",
                tag: 2
            })
        ),
        "section tag: {error:?}"
    );
    Ok(())
}

#[test]
fn the_escape_form_carries_wide_values() -> Result<(), TestFailure> {
    // One sector whose three coordinates need the nine-byte escape form, in a
    // body whose every other field is one byte wide.
    let mut sections = ResidencyDeltaSections::default();
    sections
        .sector_additions
        .push(SectorId::new(0, i64::MIN, i64::MAX, -1));
    let delta = ResidencyDelta::new(ResidencyVersion(0), ResidencyVersion(1), sections)?;
    let raw = delta.encode_body_v1()?;
    let compact = compact_encode(BodySchema::Residency, &raw)?;
    // Header, level byte, two nine-byte escapes, and one one-byte value.
    assert_eq!(compact.len(), BODY_COUNTS_BYTES + 1 + 9 + 9 + 1);
    assert_eq!(
        compact_decode(BodySchema::Residency, &compact, &generous())?,
        raw
    );
    Ok(())
}

#[test]
fn the_worst_case_grows_by_at_most_one_byte_per_integer() -> Result<(), TestFailure> {
    // Every integer at its maximum width: the escape form costs one byte more
    // than the flat field, and nothing else grows.
    let mut raw = counts([0, 0, 1, 0, 1, 1]);
    // Tree registration with a maximum template and a maximum id.
    raw.push(u128::MAX.to_le_bytes()[0]);
    raw.extend_from_slice(&u128::MAX.to_le_bytes()[1..]);
    raw.extend_from_slice(&u64::MAX.to_le_bytes());
    // Rebinding of the same shape with no bindings.
    raw.extend_from_slice(&u128::MAX.to_le_bytes());
    raw.extend_from_slice(&u64::MAX.to_le_bytes());
    raw.extend_from_slice(&0_u16.to_le_bytes());
    // Variant update: present, persistent, maximum id, tier, empty overrides.
    raw.extend_from_slice(&u128::MAX.to_le_bytes());
    raw.extend_from_slice(&u64::MAX.to_le_bytes());
    raw.push(1);
    raw.push(1);
    raw.extend_from_slice(&u128::MAX.to_le_bytes());
    raw.push(2);
    raw.extend_from_slice(&0_u32.to_le_bytes());
    let compact = compact_encode(BodySchema::Residency, &raw)?;
    // Four integers in the two tree records, one in the variant, plus the
    // override length, each gain at most one byte.
    assert!(
        compact.len() <= raw.len() + 6,
        "worst case grew by more than one byte per integer: {} vs {}",
        compact.len(),
        raw.len()
    );
    assert_eq!(
        compact_decode(BodySchema::Residency, &compact, &generous())?,
        raw
    );
    Ok(())
}

#[test]
fn a_body_that_exceeds_the_byte_budget_is_rejected() -> Result<(), TestFailure> {
    let fixture = residency_fixture(3, 4, 2, 3, 5, 0)?;
    let compact = fixture.compact(BodySchema::Residency)?;
    let records = fixture.records()?;
    let work = fixture.work(compact.len())?;
    assert!(compact_decode(BodySchema::Residency, &compact, &generous()).is_ok());
    let budget = CodecBudget::new(work, compact.len() - 1, records);
    let error = compact_decode(BodySchema::Residency, &compact, &budget);
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::BudgetExceeded {
                dimension: CodecBudgetDimension::Bytes,
                limit,
                requested,
            }) if limit == compact.len() - 1 && requested == compact.len()
        ),
        "byte budget: {error:?}"
    );
    Ok(())
}

#[test]
fn a_body_that_exceeds_the_entry_budget_is_rejected() -> Result<(), TestFailure> {
    let fixture = residency_fixture(3, 4, 2, 3, 5, 0)?;
    let compact = fixture.compact(BodySchema::Residency)?;
    let records = fixture.records()?;
    let work = fixture.work(compact.len())?;
    let budget = CodecBudget::new(work, compact.len(), records - 1);
    let error = compact_decode(BodySchema::Residency, &compact, &budget);
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::BudgetExceeded {
                dimension: CodecBudgetDimension::Entries,
                limit,
                requested,
            }) if limit == records - 1 && requested == records
        ),
        "entry budget: {error:?}"
    );
    Ok(())
}

#[test]
fn a_body_that_exceeds_the_work_budget_is_rejected() -> Result<(), TestFailure> {
    let fixture = residency_fixture(3, 4, 2, 3, 5, 0)?;
    let compact = fixture.compact(BodySchema::Residency)?;
    let records = fixture.records()?;
    let work = fixture.work(compact.len())?;
    let budget = CodecBudget::new(work - 1, compact.len(), records);
    let error = compact_decode(BodySchema::Residency, &compact, &budget);
    assert!(
        matches!(
            error,
            Err(DeltaCodecError::BudgetExceeded {
                dimension: CodecBudgetDimension::Work,
                limit,
                requested,
            }) if limit == work - 1 && requested == work
        ),
        "work budget: {error:?}"
    );
    // The same body fits exactly: no dimension has slack and every one passes.
    let exact = CodecBudget::new(work, compact.len(), records);
    assert_eq!(
        compact_decode(BodySchema::Residency, &compact, &exact)?,
        fixture.raw
    );
    Ok(())
}

#[test]
fn an_empty_budget_is_rejected_before_any_byte_is_read() {
    for (budget, dimension) in [
        (CodecBudget::new(0, 16, 16), CodecBudgetDimension::Work),
        (CodecBudget::new(16, 0, 16), CodecBudgetDimension::Bytes),
        (CodecBudget::new(16, 16, 0), CodecBudgetDimension::Entries),
    ] {
        let error = compact_decode(BodySchema::Residency, &[], &budget);
        assert!(
            matches!(error, Err(DeltaCodecError::EmptyBudget(found)) if found == dimension),
            "empty budget: {error:?}"
        );
    }
}

#[test]
fn two_passes_produce_identical_bytes() -> Result<(), TestFailure> {
    let residency = residency_fixture(4, 6, 3, 4, 7, 2)?;
    let scene = scene_fixture(9, 3, 2)?;
    for (schema, fixture) in [
        (BodySchema::Residency, &residency),
        (BodySchema::SceneTree, &scene),
    ] {
        let first = fixture.compact(schema)?;
        let second = fixture.compact(schema)?;
        let third = compact_encode(schema, &fixture.raw)?;
        assert_eq!(first, second, "{}: two encodes", schema.as_str());
        assert_eq!(first, third, "{}: three encodes", schema.as_str());
        let left = compact_decode(schema, &first, &generous())?;
        let right = compact_decode(schema, &second, &generous())?;
        assert_eq!(left, right, "{}: two decodes", schema.as_str());
    }
    Ok(())
}

#[test]
fn the_schema_names_are_stable() {
    assert_eq!(BodySchema::Residency.as_str(), "residency");
    assert_eq!(BodySchema::SceneTree.as_str(), "scene_tree");
    assert_eq!(BodyFormat::Raw.as_str(), "raw");
    assert_eq!(BodyFormat::Compact.as_str(), "compact");
    assert_eq!(BodyFormat::Raw.version(), 1);
    assert_eq!(BodyFormat::Compact.version(), 2);
    assert_eq!(BodyFormat::from_protocol_version(1), Some(BodyFormat::Raw));
    assert_eq!(
        BodyFormat::from_protocol_version(2),
        Some(BodyFormat::Compact)
    );
    assert_eq!(BodyFormat::from_protocol_version(0), None);
    assert_eq!(BodyFormat::from_protocol_version(3), None);
    assert_eq!(CodecBudgetDimension::Work.as_str(), "work");
    assert_eq!(CodecBudgetDimension::Bytes.as_str(), "bytes");
    assert_eq!(CodecBudgetDimension::Entries.as_str(), "entries");
}
