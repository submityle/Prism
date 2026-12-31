//! Conversion from a validated montage into runtime graph nodes.
//!
//! Design §8.6 makes the montage a *runtime* concept: sections, slots and
//! notifies are interpreted by the montage player, not by the pose graph. This
//! module therefore converts only the part of a montage that the graph node set
//! can express today, and reports everything else by name instead of dropping
//! it. Silently discarding a transition or a notify would produce an asset that
//! plays differently in-editor and in-game, which is the exact failure §22.1
//! forbids ("不得产出半成品").
//!
//! # Supported subset
//!
//! - Exactly one section, covering the whole montage `[0, duration)`.
//! - No transitions, no section links, no fallback, no notifies.
//! - Slots at unit rate (`1/1`) on looping clips.
//!
//! Every supported slot becomes a `SampleClip` node, optionally followed by an
//! `Inertialize` node when its tuning differs from the default. When the montage
//! binds exactly one slot and the graph has no `Output` node yet, an `Output`
//! node is emitted too; wiring an output for a multi-slot montage needs blending
//! weights, which the montage does not define.
//!
//! # Node ids
//!
//! Ids are allocated from `0x0100_0000` in a reserved high range, stepping the
//! whole block forward until it does not collide with existing nodes. That keeps
//! the mapping reproducible for a given graph and leaves room for 8 slots.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use prism_anim_core::{NodeId, Tick};
use prism_anim_runtime::{AnimGraph, InertializeSettings, NodeDef};

use crate::error::{AuthoringError, AuthoringResult};
use crate::validate::ValidatedMontage;

/// First node id the converter tries to allocate from.
const NODE_BASE: u32 = 0x0100_0000;

/// Step between allocations, in ids (two nodes per slot plus output room).
const NODE_BLOCK: u32 = 0x0000_0100;

/// Offset of the `Output` node inside an allocation block.
const OUTPUT_OFFSET: u32 = 0x0000_0080;

/// Maximum allocation attempts before giving up on a crowded graph.
const ALLOCATION_ATTEMPTS: u32 = 4096;

/// Emits `validated` into `graph`.
///
/// The graph is not touched when the montage uses an unsupported feature: all
/// checks and the id allocation happen first, so a failed conversion is a no-op.
///
/// # Errors
///
/// - [`AuthoringError::RuntimeUnsupported`] with the sorted list of parts the
///   graph cannot represent.
/// - [`AuthoringError::RuntimeGraph`] when the graph rejected a node.
/// - [`AuthoringError::Limit`] when no free node id block was found.
pub(crate) fn emit(validated: &ValidatedMontage, graph: &mut AnimGraph) -> AuthoringResult<()> {
    let mut unsupported: Vec<String> = Vec::new();
    let asset = validated.asset();

    if !asset.transitions.is_empty() {
        unsupported.push(String::from("transitions"));
    }
    if asset
        .sections
        .iter()
        .any(|section| !section.next.is_empty() || section.fallback.is_some())
    {
        unsupported.push(String::from("section_links"));
    }
    if asset
        .notify_tracks
        .iter()
        .any(|track| !track.notifies.is_empty())
    {
        unsupported.push(String::from("notifies"));
    }
    let single_section = asset.sections.len() == 1
        && asset.sections[0].start == Tick::ZERO
        && asset.sections[0].end == asset.duration;
    if !single_section {
        if asset.sections.len() != 1 {
            unsupported.push(format!("sections:{}", asset.sections.len()));
        } else {
            unsupported.push(String::from("section_span"));
        }
    }
    for binding in &asset.slots {
        let slot = binding.slot.get();
        if binding.asset.playback_rate != prism_anim_core::Rational::ONE {
            unsupported.push(format!(
                "slot_rate:{slot}={}/{}",
                binding.asset.playback_rate.num(),
                binding.asset.playback_rate.den()
            ));
        }
        if !binding.asset.looped {
            unsupported.push(format!("slot_loop:{slot}"));
        }
    }

    if !unsupported.is_empty() {
        unsupported.sort_unstable();
        unsupported.dedup();
        let parts: Vec<Box<str>> = unsupported
            .into_iter()
            .map(String::into_boxed_str)
            .collect();
        return Err(AuthoringError::RuntimeUnsupported {
            parts: parts.into_boxed_slice(),
        });
    }

    let base = allocate_base(graph, asset.slots.len())?;
    let mut nodes: Vec<NodeDef> = Vec::with_capacity(asset.slots.len() * 2 + 1);

    for (index, binding) in asset.slots.iter().enumerate() {
        let offset = u32::try_from(index).unwrap_or(0) * 2;
        let sample_id = NodeId::new(base + offset);
        let sample = NodeDef::sample_clip(sample_id, binding.asset.clip);
        let mut tail = sample_id;
        nodes.push(sample);
        if binding.asset.inertialize != InertializeSettings::default() {
            let inertial_id = NodeId::new(base + offset + 1);
            let seconds = binding.asset.inertialize.duration.to_seconds_f32();
            nodes.push(NodeDef::inertialize(inertial_id, tail, seconds));
            tail = inertial_id;
        }
        if asset.slots.len() == 1 && !has_output(graph) {
            nodes.push(NodeDef::output(NodeId::new(base + OUTPUT_OFFSET), tail));
        }
    }

    for node in nodes {
        graph.add(node).map_err(|_| AuthoringError::RuntimeGraph {
            code: "ANIM_MALFORMED",
        })?;
    }
    Ok(())
}

/// Returns `true` when the graph already contains an `Output` node.
fn has_output(graph: &AnimGraph) -> bool {
    graph
        .nodes()
        .iter()
        .any(|node| matches!(node.kind, prism_anim_runtime::NodeKind::Output))
}

/// Finds a node id block whose slots are all unused.
fn allocate_base(graph: &AnimGraph, slots: usize) -> AuthoringResult<u32> {
    let span = u32::try_from(slots).unwrap_or(0) * 2 + 1;
    let mut required: Vec<u32> = Vec::with_capacity(span as usize);
    for attempt in 0..ALLOCATION_ATTEMPTS {
        let base = NODE_BASE.saturating_add(attempt.saturating_mul(NODE_BLOCK));
        required.clear();
        for offset in 0..span {
            required.push(base.saturating_add(offset));
        }
        required.push(base.saturating_add(OUTPUT_OFFSET));
        let occupied = required
            .iter()
            .any(|id| graph.get(NodeId::new(*id)).is_some());
        if !occupied {
            return Ok(base);
        }
    }
    Err(AuthoringError::Limit {
        what: "graph_node_id",
        limit: u64::from(ALLOCATION_ATTEMPTS),
        actual: u64::from(ALLOCATION_ATTEMPTS),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montage::{LoopMode, MontageAsset, MontageSection, SlotAsset, SlotBinding};
    use prism_anim_core::{ClipId, SlotIndex, TICKS_PER_SECOND};

    fn single_section() -> MontageAsset {
        let mut montage = MontageAsset::new(
            "idle",
            ClipId::new(1),
            Tick::new(TICKS_PER_SECOND),
            Tick::new(10_000),
        );
        montage.push_section(MontageSection::new(
            "loop",
            Tick::ZERO,
            Tick::new(TICKS_PER_SECOND),
            LoopMode::Loop,
        ));
        montage
    }

    #[test]
    fn simple_montage_emits_sample_and_output() {
        let mut montage = single_section();
        montage.push_slot(SlotBinding::new(
            SlotIndex::new(0),
            SlotAsset::new(ClipId::new(9), Tick::new(TICKS_PER_SECOND)),
        ));
        let validated = montage.validate().expect("valid");
        let mut graph = AnimGraph::new();
        validated.to_runtime(&mut graph).expect("emits");
        assert_eq!(graph.len(), 2);
    }

    #[test]
    fn non_default_inertialize_adds_a_node() {
        let mut montage = single_section();
        let asset = SlotAsset::new(ClipId::new(9), Tick::new(TICKS_PER_SECOND))
            .with_inertialize(InertializeSettings::with_duration(Tick::new(100_000)));
        montage.push_slot(SlotBinding::new(SlotIndex::new(0), asset));
        let mut graph = AnimGraph::new();
        montage
            .validate()
            .expect("valid")
            .to_runtime(&mut graph)
            .expect("emits");
        assert_eq!(graph.len(), 3);
    }

    #[test]
    fn unsupported_parts_are_listed_and_graph_untouched() {
        let mut montage = single_section();
        montage.push_slot(SlotBinding::new(
            SlotIndex::new(0),
            SlotAsset::new(ClipId::new(9), Tick::new(TICKS_PER_SECOND)),
        ));
        montage.push_track({
            let mut track = crate::montage::NotifyTrack::new("combat");
            track.push(crate::montage::AnimNotify::new(
                Tick::new(100_000),
                crate::montage::NotifyKind::Gameplay,
                "hit",
            ));
            track
        });
        let validated = montage.validate().expect("valid");
        let mut graph = AnimGraph::new();
        let error = validated.to_runtime(&mut graph).unwrap_err();
        match error {
            AuthoringError::RuntimeUnsupported { parts } => {
                assert!(parts.iter().any(|part| &**part == "notifies"));
            }
            other => panic!("unexpected error: {other}"),
        }
        assert!(graph.is_empty(), "graph must not be mutated on failure");
    }

    #[test]
    fn non_unit_rate_is_reported_by_slot() {
        let mut montage = single_section();
        let asset = SlotAsset::new(ClipId::new(9), Tick::new(TICKS_PER_SECOND))
            .with_rate(2, 3)
            .expect("rate");
        montage.push_slot(SlotBinding::new(SlotIndex::new(3), asset));
        let validated = montage.validate().expect("valid");
        let mut graph = AnimGraph::new();
        match validated.to_runtime(&mut graph).unwrap_err() {
            AuthoringError::RuntimeUnsupported { parts } => {
                assert_eq!(&*parts[0], "slot_rate:3=2/3");
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn conversion_is_stable_across_runs() {
        let mut montage = single_section();
        montage.push_slot(SlotBinding::new(
            SlotIndex::new(0),
            SlotAsset::new(ClipId::new(9), Tick::new(TICKS_PER_SECOND)),
        ));
        let validated = montage.validate().expect("valid");
        let mut first = AnimGraph::new();
        let mut second = AnimGraph::new();
        validated.to_runtime(&mut first).expect("emits");
        validated.to_runtime(&mut second).expect("emits");
        assert_eq!(first.nodes(), second.nodes());
    }
}
