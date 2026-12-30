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
//! Stage P0 always publishes
//! [`GpuLightTreeHeader::bound_without_selection`]. The hierarchy is uploaded
//! and validated, `select_capacity == 0` is the documented "do not prune"
//! sentinel, and the hook below returns the unpruned counts untouched, so the
//! response stays bit-identical to a build with no light tree at all.

use prism_render_architecture::lighting::light_tree::{LightTreeSource, build_light_tree};
use prism_render_architecture::lighting::light_tree_gpu::{
    GpuLightTree, GpuLightTreeHeader, LIGHT_TREE_GPU_WGSL,
};

use crate::lighting::{ExtractedLightingInputs, LightingPunctualInput};

use super::replace_wgsl_function_body;

/// Candidate slots behind the shader's private selection array.
///
/// WGSL arrays need a constant length, so the consumer publishes at most this
/// many candidates and the hook falls back to the unpruned loop for any header
/// that asks for more. One slot is one `u32` light index; keeping the ids
/// instead of whole candidate records keeps the private array at 1 KiB.
pub(super) const LIGHT_TREE_SELECTION_CAPACITY_LIMIT: u32 = 256;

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

fn lt_emit_candidate(slot: u32, candidate: GpuLightCandidate) {
    lt_selected_lights[slot] = candidate.light;
}
"#;

/// Body installed into the count hook once a tree may prune.
///
/// Every rejection path returns the unpruned count, so a header this build
/// cannot honour degrades to exactly today's light loop instead of a partial
/// list. The traversal only runs for `select_capacity > 0`, which stage P0
/// never publishes.
///
/// Stage P1's precondition is that the shaded normal reaches this hook: the
/// incident context does not carry one yet, so the orientation below is the
/// degenerate zero vector. `lt_has_orientation(vec3(0.0))` is false, which
/// turns the traversal into distance-only selection: the AABB plane test is
/// skipped and `lt_importance` falls back to `power / falloff`, so nothing is
/// rejected for facing away from the shaded surface. Whether such a point keeps
/// a light behind it, or loses a near one to the candidate array, then depends
/// on how many reach the capacity limit — unpredictable dropped lights and
/// noise, not a uniform darkening. So publishing any capacity before the normal
/// is threaded through is a bug that shows up as an inconsistent frame rather
/// than an obviously broken one.
const LIGHT_TREE_SELECTION_COUNT_WGSL: &str = r#"
    if (arrayLength(&lt_packed) < LT_PACKED_HEADER_WORDS) { return lighting.punctual_count; }
    let node_count = lt_packed[0u];
    let capacity = lt_packed[2u];
    let visit_budget = lt_packed[3u];
    if (node_count == 0u || capacity == 0u || visit_budget == 0u || capacity > LT_SELECTED_CAPACITY) {
        return lighting.punctual_count;
    }
    let collect = lt_collect_candidates(lighting.world_position, vec3<f32>(0.0), node_count, capacity, visit_budget);
    if (collect.candidate_overflow || collect.visit_overflow) {
        lt_selected_count = 0u;
        lt_selection_active = 0u;
        return lighting.punctual_count;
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

/// Packs `inputs.punctuals` into `words`; returns whether a tree is bound.
///
/// `false` means the caller must bind the zeroed dummy instead: no punctual
/// lights at all, or a hierarchy this build cannot publish. Either way the
/// shader keeps its unpruned loop, so the frame is unaffected.
pub(super) fn pack_scene_lighting(
    words: &mut Vec<u32>,
    inputs: &ExtractedLightingInputs,
) -> bool {
    words.clear();
    if binding_suppressed() {
        return false;
    }
    let sources = inputs.punctuals.iter().map(source_for).collect::<Vec<_>>();
    let Ok(tree) = build_light_tree(&sources) else {
        return false;
    };
    let Ok(gpu) = GpuLightTree::encode(&tree) else {
        return false;
    };
    // A light scene without punctual emitters has no hierarchy to publish; the
    // zeroed dummy header already means "no tree".
    if gpu.node_count() == 0 {
        return false;
    }
    words.resize(gpu.packed_words(), 0);
    let header = GpuLightTreeHeader::bound_without_selection(&gpu);
    if gpu.write_packed(header, words).is_err() {
        words.clear();
        return false;
    }
    true
}

/// One bounding sphere per published punctual light.
///
/// The leaf id is the index into `inputs.punctuals`, which is exactly the
/// index the shader uses to find that light's twenty-word record, so no
/// separate mapping table is needed. `radius` stays zero and the influence
/// range carries the extent, because the evaluator's attenuation window is
/// zero outside it: a sphere of that radius bounds the light exactly, and the
/// resulting importance stays an upper bound of the unpruned contribution.
fn source_for(light: &LightingPunctualInput) -> LightTreeSource {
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

/// Test-only switch used to prove the binding itself is inert.
#[cfg(test)]
static LIGHT_TREE_BINDING_SUPPRESSED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn binding_suppressed() -> bool {
    LIGHT_TREE_BINDING_SUPPRESSED.load(core::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn set_binding_suppressed(suppressed: bool) {
    LIGHT_TREE_BINDING_SUPPRESSED.store(suppressed, core::sync::atomic::Ordering::Relaxed);
}

#[cfg(not(test))]
fn binding_suppressed() -> bool {
    false
}
