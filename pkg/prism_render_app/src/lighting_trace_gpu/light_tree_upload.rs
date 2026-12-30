//! Publishes the extracted punctual lights as the GPU light tree.
//!
//! The evaluator's sixteen-word config uniform is a frozen ABI, so the
//! hierarchy cannot ride there. It gets its own storage binding and carries its
//! own four-word header (`[node_count, leaf_offset_words, select_capacity,
//! visit_budget]`), which a consumer reads before it indexes anything.
//!
//! This module owns the one seam between the two: the host-side packer that
//! turns an [`ExtractedLightingInputs`] publication into words, the storage
//! binding's shader accessors, and the shader hook that decides whether a
//! shading point prunes at all.
//!
//! The published budget is a **conservative cull**, never a sample: the hook
//! keeps the lights the hierarchy reaches and sums them with weight one, so a
//! completed selection reproduces the unpruned loop's answer for every light
//! that can contribute at all (see [`selection_budget`]). Two situations make
//! that impossible, and both hand the point back to the unpruned loop instead
//! of a truncated list: more relevant lights than the shader's private array
//! holds (`candidate_overflow`), and a hierarchy too deep to walk inside the
//! node budget (`visit_overflow`).
//!
//! # Why the query uses a zero normal
//!
//! The traversal asks `lt_collect_candidates` with `vec3(0.0)`, i.e. with the
//! orientation term switched off, and that is what makes the cull exact rather
//! than merely plausible. [`LightTreeSource::power`] documents the reason: the
//! orientation factor is a sampling density, not an upper bound, so an oriented
//! query can rate a grazing light *below* its own un-attenuated contribution.
//! That is admissible for a sampler and fatal for a cull — the bound would no
//! longer hold, and a dropped light would be a missing term rather than a zero
//! one. Three consumers make it worse than a corner case: the LIT path already
//! multiplies by `N·L`, the NPR path wraps it to a positive floor, and a
//! registered body is free to sum `illuminance` without any cosine at all. With
//! no normal, reachability alone decides, the bound holds for every one of them,
//! and a completed traversal is the exact zero-sum-free result — with overflow
//! fallbacks covering the two cases where it cannot complete. The price is
//! coverage, not correctness: a zero-normal query prunes less than an oriented
//! one would.
//!
//! Threading the real shaded normal in is deliberately *not* done here. It would
//! need the contract in `light_tree.rs` changed (only the LIT path is entitled
//! to an oriented bound) and it buys pruning rate, not exactness.
//!
//! `select_capacity == 0` remains the "do not prune" sentinel. It is what the
//! zeroed dummy carries, and [`budget_for`] also uses it for a publication that
//! has nothing to gain from pruning.

use prism_render_architecture::lighting::light_tree::{LightTreeSource, build_light_tree};
use prism_render_architecture::lighting::light_tree_gpu::{
    GpuLightTree, GpuLightTreeHeader, LIGHT_TREE_GPU_WGSL,
};

use crate::lighting::{ExtractedLightingInputs, LightingPunctualInput};

use super::{LightTreeBudget, replace_wgsl_function_body};

/// Candidate slots behind the shader's private selection array.
///
/// WGSL arrays need a constant length, so the consumer publishes at most this
/// many candidates and the hook falls back to the unpruned loop for any header
/// that asks for more. One slot is one `u32` light index; keeping the ids
/// instead of whole candidate records keeps the private array at 1 KiB.
pub(super) const LIGHT_TREE_SELECTION_CAPACITY_LIMIT: u32 = 256;

/// Node-visit budget published with every pruning header.
///
/// One visit is a popped node, not a light: a point that reaches a handful of
/// leaf blocks still pops every internal node above them, so the budget has to
/// cover a descent (`log2(lights)`) plus one pop per leaf block it keeps. 128
/// covers the descent of a 1024-light hierarchy with room to spare while
/// bounding the pathological case — a point inside the bounds that reaches
/// everything — to a small fixed number of pops before the traversal gives up
/// and the shader runs the full loop. Raising it buys fewer fallbacks; lowering
/// it costs fewer pops per point.
///
/// The budget is only a cost bound: it never changes which lights a *completed*
/// traversal returns, because a truncated traversal reports `visit_overflow`
/// rather than a partial list.
pub(super) const LIGHT_TREE_VISIT_BUDGET: u32 = 128;

/// Name of the hook that reports how many punctual lights a point keeps.
const SELECTION_COUNT_HOOK: &str = "native_incident_selection_count";

/// Name of the hook that maps a kept local index back to a published light.
const SELECTION_PUNCTUAL_HOOK: &str = "native_incident_selection_punctual";

/// Typed accessors over the single packed light-tree storage buffer.
///
/// These are the same three seams the architecture crate's parity harness
/// fills from three separate bindings; the evaluator has one storage budget,
/// so the records are read out of the packed header/node/leaf layout instead.
/// Offsets come from [`GpuLightTree::write_packed`]: the header is four words,
/// a node is twelve words starting at word four, and the leaves start at
/// `header[1]` with eight words each.
pub(super) const LIGHT_TREE_GPU_PACKED_ACCESSORS_WGSL: &str = r#"
@group(2) @binding(1) var<storage, read> lt_packed: array<u32>;

const LT_PACKED_HEADER_WORDS: u32 = 4u;
const LT_PACKED_NODE_WORDS: u32 = 12u;
const LT_PACKED_LEAF_WORDS: u32 = 8u;
const LT_SELECTED_CAPACITY: u32 = 256u;
const LT_NO_PUNCTUAL: u32 = 0xFFFFFFFFu;

fn lt_packed_f32(word: u32) -> f32 { return bitcast<f32>(lt_packed[word]); }

fn lt_load_node(index: u32) -> GpuLightTreeNode {
    let base = LT_PACKED_HEADER_WORDS + index * LT_PACKED_NODE_WORDS;
    return GpuLightTreeNode(
        vec4<f32>(lt_packed_f32(base), lt_packed_f32(base + 1u), lt_packed_f32(base + 2u), lt_packed_f32(base + 3u)),
        vec4<f32>(lt_packed_f32(base + 4u), lt_packed_f32(base + 5u), lt_packed_f32(base + 6u), lt_packed_f32(base + 7u)),
        lt_packed_f32(base + 8u),
        lt_packed[base + 9u],
        lt_packed[base + 10u],
        lt_packed[base + 11u],
    );
}

fn lt_load_leaf(index: u32) -> GpuLightTreeLeaf {
    let base = lt_packed[1u] + index * LT_PACKED_LEAF_WORDS;
    return GpuLightTreeLeaf(
        vec4<f32>(lt_packed_f32(base), lt_packed_f32(base + 1u), lt_packed_f32(base + 2u), lt_packed_f32(base + 3u)),
        vec2<f32>(lt_packed_f32(base + 4u), lt_packed_f32(base + 5u)),
        lt_packed[base + 6u],
        lt_packed[base + 7u],
    );
}

var<private> lt_selected_lights: array<u32, LT_SELECTED_CAPACITY>;
var<private> lt_selected_count: u32;
var<private> lt_selection_active: u32;

// Note: the traversal's cost is deliberately not published to the shader. Only
// the evaluator's own pipeline is injected with this text, so a body that read a
// traversal counter would fail to compile in every other pass that reuses the
// registered-response body; the published set is the observable, and it is
// enough to tell a completed selection from a fallback.

fn lt_emit_candidate(slot: u32, candidate: GpuLightCandidate) {
    lt_selected_lights[slot] = candidate.light;
}
"#;

/// Body installed into the count hook once a tree may prune.
///
/// Every rejection path returns the unpruned count, so a header this build
/// cannot honour degrades to exactly today's light loop instead of a partial
/// list.
///
/// The query is **unoriented** (`vec3(0.0)`) on purpose. With a normal,
/// `light_importance` multiplies by `max(N·L, 1e-3)`, which is a sampling
/// density rather than an upper bound of what a light adds — and
/// `LightTreeSource::power` documents that a
/// consumer which needs the bound has to query with a zero normal. The evaluator
/// does: its punctual sum hands `registered_light`'s illuminance to the material
/// response, and responses are free to apply their own cosine (the NPR path
/// wraps it past the terminator, a registered body may skip it entirely). With
/// the zero normal the importance is `power / max(d², 1e-4)` inside the light's
/// reach and the reach test rejects exactly the lights whose contribution is
/// zero, so a completed traversal is exact, not sampled.
const LIGHT_TREE_SELECTION_COUNT_WGSL: &str = r#"
    lt_selection_active = 0u;
    lt_selected_count = 0u;
    let published = lighting.punctual_count;
    if (arrayLength(&lt_packed) < LT_PACKED_HEADER_WORDS) { return lighting.punctual_count; }
    let node_count = lt_packed[0u];
    let capacity = lt_packed[2u];
    let visit_budget = lt_packed[3u];
    // `capacity >= published` is the "nothing to prune" header: the traversal
    // would return the same set in visit order, which reorders a sum without
    // changing it, so keeping today's loop is both exact and bit-identical.
    if (node_count == 0u || capacity == 0u || visit_budget == 0u || capacity > LT_SELECTED_CAPACITY) {
        return lighting.punctual_count;
    }
    if (capacity >= published) { return published; }
    let collect = lt_collect_candidates(lighting.world_position, vec3<f32>(0.0), node_count, capacity, visit_budget);
    if (collect.candidate_overflow || collect.visit_overflow) {
        return published;
    }
    lt_selected_count = collect.count;
    lt_selection_active = 1u;
    return collect.count;
"#;

/// Body installed into the punctual hook once a tree may prune.
///
/// `local` is the index inside the published punctual array; a pruned list
/// maps it through the candidate the traversal kept at the same point. When no
/// selection is live the hook returns `local`, so the unpruned loop reads the
/// same record it reads today.
const LIGHT_TREE_SELECTION_PUNCTUAL_WGSL: &str = r#"
    if (lt_selection_active == 0u) { return local; }
    if (local >= lt_selected_count) { return LT_NO_PUNCTUAL; }
    return lt_selected_lights[local];
"#;

/// Appends the traversal and installs the pruning hooks on a compiled shader.
///
/// The evaluator is generated from WESL into WGSL at build time, so the hook
/// bodies are swapped in the same way the registered response body is: the
/// WESL file keeps a pass-through for every build that must not see the tree,
/// and this installs the real body exactly once.
pub(super) fn with_light_tree(source: impl Into<String>) -> String {
    let mut text = source.into();
    text.push('\n');
    text.push_str(LIGHT_TREE_GPU_WGSL);
    text.push_str(LIGHT_TREE_GPU_PACKED_ACCESSORS_WGSL);
    let text = replace_wgsl_function_body(&text, SELECTION_COUNT_HOOK, LIGHT_TREE_SELECTION_COUNT_WGSL)
        .expect("native evaluator must contain the light-tree selection count hook");
    replace_wgsl_function_body(&text, SELECTION_PUNCTUAL_HOOK, LIGHT_TREE_SELECTION_PUNCTUAL_WGSL)
        .expect("native evaluator must contain the light-tree punctual hook")
}

/// Header budget for a publication, or `(0, 0)` when pruning cannot be exact.
///
/// `capacity` is how many candidates a point may keep. Publishing it equal to
/// the light count is the deliberate "nothing to prune" header: the shader's
/// `capacity >= published` guard then keeps today's loop, which is both exact
/// and bit-identical, so a scene with [`LIGHT_TREE_SELECTION_CAPACITY_LIMIT`]
/// lights or fewer never pays for the traversal. Only a larger publication gets
/// a capacity strictly below its count, i.e. is pruned.
///
/// Decides the header a publication asks for, and says why.
///
/// A publication containing a light without a range window asks for no budget at
/// all. Such a light attenuates at every distance, so its leaf reach would be
/// zero while its contribution is not; pruning would drop it and darken the
/// frame. Refusing the budget keeps the frame exact, at the cost of the pruning
/// such a publication could otherwise have bought — and [`LightTreeBudget`]
/// records that this is why, so the lost speedup is diagnosable rather than
/// mysterious.
pub(super) fn budget_for(punctuals: &[LightingPunctualInput]) -> LightTreeBudget {
    if punctuals.is_empty() {
        return LightTreeBudget::NoLights;
    }
    if punctuals.iter().any(|light| !(light.range > 0.0)) {
        return LightTreeBudget::UnboundedReach;
    }
    let count = u32::try_from(punctuals.len()).unwrap_or(u32::MAX);
    let capacity = count.min(LIGHT_TREE_SELECTION_CAPACITY_LIMIT);
    if capacity >= count {
        // Nothing to choose from: the loop is exhaustive at this count, so a
        // traversal would cost more than it saves. The header still publishes
        // the count, which the shader reads as "keep today's loop".
        return LightTreeBudget::WithinCapacity { lights: count };
    }
    LightTreeBudget::Pruning {
        capacity,
        visit_budget: LIGHT_TREE_VISIT_BUDGET,
    }
}

/// Packs `inputs.punctuals` into `words`; returns whether a tree is bound.
///
/// [`LightTreeBudget::binds_tree`] is `false` when the caller must bind the
/// zeroed dummy instead: no punctual lights at all, or a hierarchy this build
/// cannot publish. Either way the shader keeps its unpruned loop, so the frame is
/// unaffected. The returned variant is also the publication's diagnostic — see
/// [`LightingTraceGpu::light_tree_budget`](super::LightingTraceGpu::light_tree_budget).
pub(super) fn pack_scene_lighting(
    words: &mut Vec<u32>,
    inputs: &ExtractedLightingInputs,
) -> LightTreeBudget {
    words.clear();
    if binding_suppressed() {
        return LightTreeBudget::Unavailable;
    }
    let sources = inputs.punctuals.iter().map(source_for).collect::<Vec<_>>();
    let Ok(tree) = build_light_tree(&sources) else {
        return LightTreeBudget::Unavailable;
    };
    let Ok(gpu) = GpuLightTree::encode(&tree) else {
        return LightTreeBudget::Unavailable;
    };
    // A light scene without punctual emitters has no hierarchy to publish; the
    // zeroed dummy header already means "no tree".
    if gpu.node_count() == 0 {
        return LightTreeBudget::NoLights;
    }
    let budget = selection_override().map_or_else(
        || budget_for(&inputs.punctuals),
        |(capacity, visit_budget)| LightTreeBudget::Pruning {
            capacity,
            visit_budget,
        },
    );
    words.resize(gpu.packed_words(), 0);
    let header = match budget {
        LightTreeBudget::Pruning {
            capacity,
            visit_budget,
        } => GpuLightTreeHeader::with_selection(&gpu, capacity, visit_budget),
        LightTreeBudget::WithinCapacity { lights } => {
            GpuLightTreeHeader::with_selection(&gpu, lights, LIGHT_TREE_VISIT_BUDGET)
        }
        _ => GpuLightTreeHeader::bound_without_selection(&gpu),
    };
    if gpu.write_packed(header, words).is_err() {
        words.clear();
        return LightTreeBudget::Unavailable;
    }
    budget
}

/// One bounding sphere per published punctual light.
///
/// The leaf id is the index into `inputs.punctuals`, which is exactly the
/// index the shader uses to find that light's twenty-word record, so no
/// separate mapping table is needed. `radius` stays zero and the influence
/// range carries the extent, because the evaluator's attenuation window is
/// zero outside it: a sphere of that radius bounds the light exactly, and the
/// resulting importance stays an upper bound of the unpruned contribution.
///
/// That equivalence is why [`selection_budget`] refuses a publication whose
/// lights have no window: it holds only for a bounded reach.
pub(super) fn source_for(light: &LightingPunctualInput) -> LightTreeSource {
    let power = light.intensity[0].max(light.intensity[1]).max(light.intensity[2]);
    LightTreeSource {
        center: light.position,
        radius: 0.0,
        // The builder rejects a non-positive power, and a dark punctual light
        // is legal input that contributes nothing. The smallest positive value
        // keeps the source indices aligned with the shader's record indices.
        power: if power > 0.0 { power } else { f32::MIN_POSITIVE },
        influence_range: light.range.max(0.0),
    }
}

// The two test knobs below are thread-local on purpose. The test harness runs
// modules in parallel inside one process, and every hardware probe in the crate
// repacks its own publication on its own thread, so a `static` would let one
// test's forced fallback leak into another test's frame. Thread-local state is
// invisible outside the thread that set it, which is exactly the scope a test
// wants.

// Test-only switch used to prove the binding itself is inert.
#[cfg(test)]
thread_local! {
    static LIGHT_TREE_BINDING_SUPPRESSED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    static LIGHT_TREE_SELECTION_OVERRIDE: core::cell::Cell<Option<(u32, u32)>> =
        const { core::cell::Cell::new(None) };
}

#[cfg(test)]
fn binding_suppressed() -> bool {
    LIGHT_TREE_BINDING_SUPPRESSED.with(core::cell::Cell::get)
}

#[cfg(test)]
pub(super) fn set_binding_suppressed(suppressed: bool) {
    LIGHT_TREE_BINDING_SUPPRESSED.with(|state| state.set(suppressed));
}

#[cfg(not(test))]
fn binding_suppressed() -> bool {
    false
}

/// Test-only header override: `Some((capacity, visit_budget))` replaces the
/// natural budget this thread publishes, `None` restores it.
///
/// A publication of a few lights aims at "nothing to prune", so a test that
/// needs the pruning path has to be able to ask for a budget smaller than the
/// light count, and one that needs a fallback has to be able to force each
/// overflow.
#[cfg(test)]
fn selection_override() -> Option<(u32, u32)> {
    LIGHT_TREE_SELECTION_OVERRIDE.with(core::cell::Cell::get)
}

#[cfg(test)]
pub(super) fn set_selection_override(budget: Option<(u32, u32)>) {
    if let Some((capacity, visit)) = budget {
        assert!(capacity > 0 && visit > 0, "an override must prune something");
    }
    LIGHT_TREE_SELECTION_OVERRIDE.with(|state| state.set(budget));
}

#[cfg(not(test))]
fn selection_override() -> Option<(u32, u32)> {
    None
}
