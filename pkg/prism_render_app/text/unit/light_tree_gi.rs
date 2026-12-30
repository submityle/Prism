// The evaluator's light-tree binding: what it publishes, and what it may change.
//
// Stage P0 bound a hierarchy but published `select_capacity == 0`, so the shader
// kept its unpruned light loop unconditionally. Stage P1 publishes a real budget
// and lets the shader prune, under three rules this file pins:
//
// * a publication with no bounded reach never prunes, because the tree's own
//   reachability would no longer bound the contribution;
// * a traversal that cannot complete (candidate or visit overflow) falls back to
//   the full loop instead of shading a prefix of it;
// * a completed traversal keeps exactly the lights that contribute, so the
//   result is the unpruned result with the zero terms removed, not a sample.
//
// Every fallback is bit-identical to the unbound frame, and the pruning path is
// compared against a host mirror of the same traversal.

use super::*;
use crate::lighting::LightingPunctualInput;
use prism_render_architecture::lighting::light_tree::{
    LightTree, LightTreeLeaf, LightTreeNode, build_light_tree,
};
use prism_render_architecture::lighting::light_tree_gpu::GpuLightTree;
use prism_render_material::response_source::{
    RegisteredResponseSource, linked_registered_response_wgsl,
};

/// `LT_MIN_DISTANCE_SQ` from the traversal's WGSL, mirrored so a host
/// expectation uses the same falloff floor as the shader.
const MIN_DISTANCE_SQ: f32 = 1.0e-4;

/// Registered body that reports which lights the point enumerated.
///
/// Counting valid lights and summing their indices is the exact signal pruning
/// changes, and both halves are integers, so the expected value is computed on
/// the host without replaying any of the shader's float math.
const LIGHT_INVENTORY_BODY: &str = "var count=0u;var idsum=0u;\
for(var i=0u;i<native_registered_light_count(lighting);i++){\
let light=registered_light(lighting,i);if light.valid!=0.0 {count+=1u;idsum+=i;}}\
return RegisteredResponse(vec3<f32>(f32(count),f32(idsum),0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);";

/// Registered body that reports which punctual records the loop enumerated.
///
/// Channel 0 is the sum of `light + 1` over the punctuals the loop actually
/// read, and channel 1 the loop count: together they pin the exact set, not just
/// its size.
const LIGHT_SELECTED_BODY: &str = "var sum=0u;var n=native_registered_light_count(lighting);for(var i=0u;i<n;i++){if(i>=lighting.directional_count){sum+=native_incident_selection_punctual(lighting,i-lighting.directional_count)+1u;}}return RegisteredResponse(vec3<f32>(f32(sum),f32(n),0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);";

/// Registered body that reports the summed illuminance of the enumerated lights.
///
/// The sum is the quantity pruning could change, and it is the only quantity a
/// pruned frame may not change. Whether the shader pruned is read from the
/// inventory body instead: with a budget it enumerates `directional_count +
/// selected` lights, without one it enumerates the whole publication.
const LIGHT_SUM_BODY: &str = "var rgb=vec3<f32>(0.0);\
for(var i=0u;i<native_registered_light_count(lighting);i++){\
let light=registered_light(lighting,i);if light.valid!=0.0 {rgb+=light.illuminance;}}\
return RegisteredResponse(rgb,vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);";

/// The probe surface the evaluator harness expects, with no emission of its
/// own, so the registered body's first three components are the whole response.
fn probe_material() -> prism_render_material::GpuSurfaceParameters {
    prism_render_material::GpuSurfaceParameters {
        base_color: [0.3, 0.5, 0.7, 1.0],
        specular_roughness: 0.45,
        emission_color: [0.1, 0.2, 0.3, 1.0],
        emission_luminance: 0.2,
        ..Default::default()
    }
}

fn light_tree_words(inputs: &ExtractedLightingInputs) -> Option<Vec<u32>> {
    let mut words = Vec::new();
    light_tree_upload::pack_scene_lighting(&mut words, inputs)
        .binds_tree()
        .then_some(words)
}

/// The hit position the harness's probe triangle puts under variant `index`.
///
/// Every scene-parameterized expectation below is evaluated here, so the two
/// tests that report a position assert it against the triangle's centroid.
fn probe_point(index: usize) -> [f32; 3] {
    [index as f32 * 3.0, 0.0, -1.0]
}

/// One omnidirectional punctual light. `spot_scale == 0` keeps the cone term out
/// of the host model below.
fn light_at(index: usize, position: [f32; 3], range: f32) -> LightingPunctualInput {
    let n = index as f32;
    LightingPunctualInput {
        position,
        range,
        intensity: [1.0 + n % 5.0, 0.5 + n % 3.0, 1.0 + n % 2.0],
        spot_scale: 0.0,
        direction: [0.0, -1.0, 0.0],
        spot_offset: 0.0,
        visibility: 1.0,
        _padding: [0.0; 7],
    }
}

fn scene_with(punctuals: Vec<LightingPunctualInput>) -> ExtractedLightingInputs {
    let mut inputs = incident_lighting_tests::scene();
    inputs.punctuals = punctuals;
    inputs.punctual_handles.clear();
    inputs
}

/// Sixty-four lights in one cluster, every one of which reaches the probe hit.
fn cluster_scene() -> ExtractedLightingInputs {
    let lattice = [-0.9_f32, -0.3, 0.3, 0.9];
    let depth = [-2.1_f32, -1.5, -0.9, -0.3];
    let mut punctuals = Vec::with_capacity(64);
    for z in depth {
        for y in lattice {
            for x in lattice {
                punctuals.push(light_at(punctuals.len(), [x, y, z], 2.0));
            }
        }
    }
    scene_with(punctuals)
}

/// A thousand lights on a lattice, of which only a neighbourhood reaches the hit.
fn lattice_scene(count: usize) -> ExtractedLightingInputs {
    let mut punctuals = Vec::with_capacity(count);
    for index in 0..count {
        let x = (index % 16) as f32 * 1.5 - 11.25;
        let y = ((index / 16) % 8) as f32 * 1.5 - 5.25;
        let z = (index / 128) as f32 * 1.5 - 1.0;
        punctuals.push(light_at(index, [x, y, z], 1.6));
    }
    scene_with(punctuals)
}

/// The evaluator's unpruned contribution for one punctual light at `point`.
///
/// Mirrors `registered_light`: inverse square, the range window and the
/// published visibility, with the cone term absent because every light here is
/// omnidirectional.
fn contribution(light: &LightingPunctualInput, point: [f32; 3]) -> [f32; 3] {
    let delta = [
        light.position[0] - point[0],
        light.position[1] - point[1],
        light.position[2] - point[2],
    ];
    let distance_sq = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    if !distance_sq.is_finite() || distance_sq <= 1.0e-8 {
        return [0.0; 3];
    }
    let mut attenuation = 1.0 / distance_sq.max(MIN_DISTANCE_SQ);
    if light.range > 0.0 {
        let ratio = (distance_sq / (light.range * light.range)).min(1.0_f32);
        let window = (1.0_f32 - ratio * ratio).max(0.0);
        attenuation *= window * window;
    }
    let scale = attenuation * light.visibility;
    [
        light.intensity[0] * scale,
        light.intensity[1] * scale,
        light.intensity[2] * scale,
    ]
}

fn distance_sq_point_aabb(node: &LightTreeNode, point: [f32; 3]) -> f32 {
    let mut sum = 0.0;
    for axis in 0..3 {
        let clamped = point[axis].clamp(node.min[axis], node.max[axis]);
        let delta = point[axis] - clamped;
        sum += delta * delta;
    }
    sum
}

/// `lt_importance` for the unoriented query the shader makes.
fn leaf_importance(leaf: &LightTreeLeaf, point: [f32; 3]) -> f32 {
    let delta = [
        leaf.center[0] - point[0],
        leaf.center[1] - point[1],
        leaf.center[2] - point[2],
    ];
    let distance_sq = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    if distance_sq > leaf.radius * leaf.radius {
        return 0.0;
    }
    leaf.power / distance_sq.max(MIN_DISTANCE_SQ)
}

/// One traversal's outcome, as the shader computes it.
#[derive(Debug, PartialEq, Eq)]
struct Selection {
    lights: Vec<u32>,
    visited: u32,
    candidates: u32,
    overflow: bool,
}

/// Host mirror of `lt_collect_candidates` over the tree the shader was given.
///
/// The traversal itself is pinned against the architecture crate's golden
/// inventory by `light_tree_gpu_parity`, so a disagreement here is a
/// disagreement about the *inputs* — the published budget and the published
/// set — which is what these tests are about.
fn mirror_selection(
    tree: &LightTree,
    point: [f32; 3],
    capacity: u32,
    visit_budget: u32,
) -> Selection {
    let mut selection = Selection {
        lights: Vec::new(),
        visited: 0,
        candidates: 0,
        overflow: false,
    };
    let mut stack = vec![0_u32];
    while let Some(index) = stack.pop() {
        selection.visited += 1;
        if selection.visited > visit_budget {
            selection.overflow = true;
            break;
        }
        let node = &tree.nodes[index as usize];
        if distance_sq_point_aabb(node, point) > 0.0 {
            continue;
        }
        if node.count == 0 {
            stack.push(node.first_child + 1);
            stack.push(node.first_child);
            continue;
        }
        let first = node.first_child as usize;
        for leaf in &tree.leaves[first..first + node.count as usize] {
            if leaf_importance(leaf, point) <= 0.0 {
                continue;
            }
            if selection.candidates >= capacity {
                selection.overflow = true;
                break;
            }
            selection.lights.push(leaf.light);
            selection.candidates += 1;
        }
        if selection.overflow {
            break;
        }
    }
    selection
}

/// The tree `pack_scene_lighting` builds for these punctuals.
fn tree_of(inputs: &ExtractedLightingInputs) -> LightTree {
    let sources = inputs
        .punctuals
        .iter()
        .map(light_tree_upload::source_for)
        .collect::<Vec<_>>();
    build_light_tree(&sources).expect("the probe scene is a valid light set")
}

/// Sum of the unpruned contribution over `lights`.
fn summed_illuminance(
    inputs: &ExtractedLightingInputs,
    point: [f32; 3],
    lights: impl Iterator<Item = u32>,
) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for index in lights {
        let light = contribution(&inputs.punctuals[index as usize], point);
        sum[0] += light[0];
        sum[1] += light[1];
        sum[2] += light[2];
    }
    sum
}

/// Sum of what the loop adds for the directionals, which every frame includes.
///
/// `registered_light` reports a directional's published `illuminance` as its
/// illuminance and its published scalar as a separate `visibility`, so the sum
/// body's `rgb += light.illuminance` adds the directionals unscaled. The mirror
/// has to match that instead of pre-multiplying a visibility the body ignores.
fn directional_illuminance(inputs: &ExtractedLightingInputs) -> [f32; 3] {
    let mut sum = [0.0; 3];
    for light in &inputs.directionals {
        sum[0] += light.illuminance[0];
        sum[1] += light.illuminance[1];
        sum[2] += light.illuminance[2];
    }
    sum
}

type FrameBits = Vec<([u32; 3], u32, u32, [u32; 3], [u32; 3], u32, u32, [u32; 3])>;

/// The evaluated frame as bit patterns, so "unchanged" means unchanged.
fn frame_bits(rows: &[LightingGiCandidateInput]) -> FrameBits {
    rows.iter()
        .map(|row| {
            (
                row.radiance.map(f32::to_bits),
                row.visibility.to_bits(),
                row.selection_u01.to_bits(),
                row.position.map(f32::to_bits),
                row.normal.map(f32::to_bits),
                row.source_pdf.to_bits(),
                row.target_pdf.to_bits(),
                row._padding.map(f32::to_bits),
            )
        })
        .collect()
}

/// Prepare and run one probe frame for `body` over `inputs`.
fn run(
    body: &str,
    inputs: &ExtractedLightingInputs,
    expected: &[[f32; 3]],
) -> Vec<LightingGiCandidateInput> {
    let link = linked_registered_response_wgsl(&[RegisteredResponseSource::new(
        23,
        vec![body.into(); 3],
    )]);
    run_hardware_material_evaluator_geometry_probe(
        probe_material(),
        1 << prism_render_material::ClosureKind::Emission as u32,
        link,
        expected,
        false,
        None,
        None,
        None,
        Some(incident_lighting_tests::SceneProbe {
            inputs,
            arm: incident_lighting_tests::Arm::Registered,
            corruption: None,
            coverage: None,
        }),
    )
}

/// The header a consumer reads first has to describe the words behind it.
#[test]
fn published_tree_describes_its_own_packed_layout() {
    let inputs = incident_lighting_tests::scene();
    let words = light_tree_words(&inputs).expect("a punctual scene publishes a hierarchy");
    let header = GpuLightTree::read_header(&words).expect("the header is present");
    assert!(header.is_consistent(), "leaf offset must follow the node count");
    assert_eq!(header.node_count, 1, "two punctual lights fit one leaf block");
    assert_eq!(
        header.leaf_offset,
        4 + 12,
        "leaves follow the single twelve-word node"
    );
    assert_eq!(words.len(), 4 + 12 + 2 * 8, "header, one node, two leaves");
    assert_eq!(
        &words[..4],
        &[1, 16, 2, 128],
        "two lights publish a budget at their own count, plus the visit budget"
    );
    for word in &words[4..] {
        assert!(f32::from_bits(*word).is_finite(), "records carry only finite values");
    }
}

/// A leaf id has to be the index of the punctual record the shader reads.
#[test]
fn published_leaf_ids_address_the_evaluator_records() {
    let inputs = incident_lighting_tests::scene();
    let words = light_tree_words(&inputs).expect("a punctual scene publishes a hierarchy");
    let header = GpuLightTree::read_header(&words).expect("the header is present");
    let leaves = header.leaf_offset as usize;
    let ids = (0..inputs.punctuals.len())
        .map(|index| words[leaves + index * 8 + 6])
        .collect::<Vec<_>>();
    assert_eq!(ids, vec![0, 1], "leaf ids must address the published records");
}

/// No hierarchy is published when there is nothing to prune.
#[test]
fn a_scene_without_punctual_lights_publishes_nothing() {
    let mut inputs = incident_lighting_tests::scene();
    inputs.punctuals.clear();
    let mut words = Vec::new();
    assert_eq!(
        light_tree_upload::pack_scene_lighting(&mut words, &inputs),
        LightTreeBudget::NoLights,
        "no punctual lights means no publication"
    );
    assert!(words.is_empty());
}

/// A light without a range window attenuates at every distance, so its reach is
/// unbounded and the tree could not bound it by reachability alone.
///
/// The publication still packs a hierarchy (the words are cheap), but the header
/// asks for no pruning, which the shader reads as "keep today's loop".
#[test]
fn a_publication_without_a_bounded_reach_keeps_todays_loop() {
    let mut inputs = incident_lighting_tests::scene();
    inputs.punctuals[1].range = 0.0;
    let mut words = Vec::new();
    assert_eq!(
        light_tree_upload::pack_scene_lighting(&mut words, &inputs),
        LightTreeBudget::UnboundedReach,
        "an unbounded light must be the reported reason, not a silent fallback"
    );
    let header = GpuLightTree::read_header(&words).expect("the header is present");
    assert!(
        !header.selects(),
        "an unbounded light must publish no budget at all"
    );
    assert_eq!(&words[..4], &[1, 16, 0, 0], "capacity and visit budget stay 0");
}

/// Every reason a frame did not prune is reported, so the missing speedup is
/// diagnosable without a GPU capture.
#[test]
fn the_budget_reports_why_it_did_not_prune() {
    assert_eq!(
        light_tree_upload::budget_for(&[]),
        LightTreeBudget::NoLights
    );
    let mut unbounded = cluster_scene().punctuals;
    unbounded[7].range = 0.0;
    assert_eq!(
        light_tree_upload::budget_for(&unbounded),
        LightTreeBudget::UnboundedReach,
        "one light that attenuates at every distance refuses the whole budget"
    );
    assert_eq!(
        light_tree_upload::budget_for(&cluster_scene().punctuals),
        LightTreeBudget::WithinCapacity { lights: 64 },
        "a publication inside the capacity gains nothing from a traversal"
    );
    assert_eq!(
        light_tree_upload::budget_for(&lattice_scene(1024).punctuals),
        LightTreeBudget::Pruning {
            capacity: 256,
            visit_budget: 128,
        },
        "a publication above the capacity asks for the capped budget"
    );
}

/// The published budget prunes only what it can bound, and only when there is
/// more than one light to choose from.
#[test]
fn the_published_budget_prunes_only_large_publications() {
    let small = light_tree_words(&cluster_scene()).expect("sixty-four lights publish a tree");
    let small = GpuLightTree::read_header(&small).expect("the header is present");
    assert_eq!(
        (small.select_capacity, small.visit_budget),
        (64, 128),
        "a publication below the capacity limit asks for its own count"
    );

    let large = light_tree_words(&lattice_scene(1024)).expect("a thousand lights publish a tree");
    let large = GpuLightTree::read_header(&large).expect("the header is present");
    assert_eq!(
        (large.select_capacity, large.visit_budget),
        (light_tree_upload::LIGHT_TREE_SELECTION_CAPACITY_LIMIT, 128),
        "a publication above the limit caps the candidate count"
    );
    assert!(
        large.select_capacity < 1024,
        "the capped budget must be a strict subset for pruning to happen"
    );
}

/// The tree's importance is an upper bound of the contribution it replaces.
///
/// This is what makes dropping a light whose leaves were culled exact: importance
/// is zero only where the contribution is zero, and where it is not zero it is at
/// least the brightest channel. Both properties are checked over a thousand
/// lights at sixty-four very different hit points, which is also what pins
/// `power = max(r, g, b)` (a luminance power would break the first inequality).
#[test]
fn the_host_bound_dominates_the_unpruned_contribution() {
    let inputs = lattice_scene(1024);
    let tree = tree_of(&inputs);
    let mut reachable = 0_usize;
    // Sixty-four points inside the lattice (spacing 1.5, so every one of them is
    // within range of several lights) plus sixteen points far outside every
    // light's reach, so both the bound and the zero case are exercised.
    let mut samples = Vec::with_capacity(80);
    for sample in 0..64usize {
        samples.push([
            -11.25 + (sample % 8) as f32 * 1.5,
            -5.25 + ((sample / 8) % 8) as f32 * 1.5,
            -1.0 - ((sample / 64) % 8) as f32 * 1.5,
        ]);
    }
    for sample in 0..16usize {
        samples.push([60.0 + sample as f32, 0.0, -1.0]);
    }
    for point in samples {
        for leaf in &tree.leaves {
            let light = &inputs.punctuals[leaf.light as usize];
            let radiance = contribution(light, point);
            let brightest = radiance[0].max(radiance[1]).max(radiance[2]);
            let importance = leaf_importance(leaf, point);
            if brightest > 0.0 || importance > 0.0 {
                reachable += 1;
            }
            assert!(
                importance >= brightest,
                "importance {importance} must bound {brightest} at {point:?}"
            );
            assert!(
                brightest <= 0.0 || importance > 0.0,
                "a light that contributes must stay reachable at {point:?}"
            );
        }
    }
    assert!(
        reachable >= 64,
        "the interior samples must exercise reachable lights, not only rejects: \
         {reachable} leaf hits over 80 points"
    );
}

/// A traversal that completes keeps every light that contributes, and no more.
///
/// The selection is not a sample: `candidate_overflow` and `visit_overflow` are
/// the only reasons the shader stops early, and either one makes it fall back to
/// the full loop. So a completed traversal has to be exactly the contributing
/// set, and this compares it against the contribution itself rather than against
/// the tree.
#[test]
fn a_completed_selection_keeps_exactly_the_contributing_lights() {
    let inputs = lattice_scene(1024);
    let tree = tree_of(&inputs);
    let selection = mirror_selection(
        &tree,
        probe_point(0),
        light_tree_upload::LIGHT_TREE_SELECTION_CAPACITY_LIMIT,
        light_tree_upload::LIGHT_TREE_VISIT_BUDGET,
    );
    assert!(!selection.overflow, "the probe hit must complete its traversal");
    assert_eq!(
        selection.candidates,
        selection.lights.len() as u32,
        "a completed traversal reports what it collected"
    );
    assert!(
        selection.lights.len() < inputs.punctuals.len(),
        "a thousand lights must not all reach one point"
    );
    for (index, light) in inputs.punctuals.iter().enumerate() {
        let radiance = contribution(light, probe_point(0));
        let contributes = radiance.iter().any(|channel| *channel > 0.0);
        let selected = selection.lights.contains(&(index as u32));
        assert_eq!(
            selected, contributes,
            "light {index} selected={selected} but contributes={contributes}"
        );
    }
}

/// Each way a traversal can give up, as the mirror reports it.
///
/// This is the trigger evidence for the two GPU tests below: it shows that the
/// forced budgets really do reach the overflow paths, and that the capacity case
/// is decided by the count rather than by luck.
#[test]
fn every_overflow_path_is_reachable_by_a_budget() {
    let inputs = cluster_scene();
    let tree = tree_of(&inputs);
    let point = probe_point(0);
    let complete = mirror_selection(&tree, point, 64, 128);
    assert!(!complete.overflow, "sixty-four slots hold the whole cluster");
    assert_eq!(complete.candidates, 64, "every light reaches this point");
    assert_eq!(
        complete.lights.len(),
        inputs.punctuals.len(),
        "a completed traversal keeps the whole reachable set"
    );
    assert!(
        complete.visited > 1,
        "the cluster spans more than one node, so the visit budget below is a real limit"
    );
    let candidate = mirror_selection(&tree, point, 63, 128);
    assert!(candidate.overflow, "sixty-three slots cannot hold sixty-four lights");
    assert_eq!(candidate.candidates, 63, "the traversal stops at the capacity");
    // One visit short of what the cluster needs: the budget is exceeded by a node
    // the tree really has, not by a budget that was never usable.
    let visit = mirror_selection(&tree, point, 63, complete.visited - 1);
    assert!(visit.overflow, "one visit fewer than the tree needs must overflow");
    assert!(
        visit.candidates < complete.candidates,
        "the truncated traversal collects less than the completed one"
    );
}

/// The hard acceptance: binding the tree cannot change one evaluated frame.
///
/// Both runs prepare and execute the same publication and the same registered
/// program; the only difference is whether the evaluator's light-tree binding
/// holds the packed hierarchy or its zeroed dummy. This scene publishes a
/// capacity equal to its own light count, so the shader takes its "nothing to
/// prune" branch and the frame has to be identical bit for bit.
#[test]
fn binding_a_light_tree_leaves_the_frame_bit_identical() {
    let inputs = incident_lighting_tests::scene();
    // Two directionals and two punctuals, all of them reachable from the probe
    // hit, so every light stays enumerated at every point.
    let expected = vec![[4.0, 6.0, 0.0]; 3];
    let probe = |probe: &ExtractedLightingInputs| run(LIGHT_INVENTORY_BODY, probe, &expected);
    let mut words = Vec::new();
    assert!(
        light_tree_upload::pack_scene_lighting(&mut words, &inputs).binds_tree(),
        "the probe scene must publish a tree for this test to mean anything"
    );
    let bound = probe(&inputs);
    let unbound = {
        light_tree_upload::set_binding_suppressed(true);
        let rows = probe(&inputs);
        light_tree_upload::set_binding_suppressed(false);
        rows
    };
    assert_eq!(
        frame_bits(&bound),
        frame_bits(&unbound),
        "the bound hierarchy must not change the frame"
    );
    // The expectations in this file are evaluated at the probe triangle's
    // centroid; pin it here rather than discovering it in a tolerance failure.
    for (index, row) in bound.iter().enumerate() {
        let point = probe_point(index);
        for axis in 0..3 {
            assert!(
                (row.position[axis] - point[axis]).abs() < 1.0e-5,
                "variant {index} hit at {:?}, expected {point:?}",
                row.position
            );
        }
        assert!(
            (row.normal[2] - 1.0).abs() < 1.0e-5 && row.normal[0].abs() < 1.0e-5,
            "variant {index} normal is {:?}, expected the surface normal",
            row.normal
        );
    }
}

/// The smallest publication that can exist: one punctual light.
///
/// Its capacity is its own count, so the shader takes the "nothing to prune"
/// branch on the narrowest possible boundary — the case a `capacity - 1` off-by-
/// one would turn into an empty selection and a black frame.
#[test]
fn a_single_light_publication_is_bit_identical() {
    let inputs = scene_with(vec![light_at(0, [0.0, 0.0, -2.0], 3.0)]);
    let expected = vec![[3.0, 3.0, 0.0]; 3];
    let mut words = Vec::new();
    assert_eq!(
        light_tree_upload::pack_scene_lighting(&mut words, &inputs),
        LightTreeBudget::WithinCapacity { lights: 1 },
        "one light is its own capacity"
    );
    let header = GpuLightTree::read_header(&words).expect("the header is present");
    assert_eq!(
        (header.select_capacity, header.visit_budget),
        (1, 128),
        "the header publishes the count it was compared against"
    );
    let bound = frame_bits(&run(LIGHT_INVENTORY_BODY, &inputs, &expected));
    light_tree_upload::set_binding_suppressed(true);
    let unbound = frame_bits(&run(LIGHT_INVENTORY_BODY, &inputs, &expected));
    light_tree_upload::set_binding_suppressed(false);
    assert_eq!(bound, unbound, "one light must enumerate exactly as before");
}

/// Every fallback has to leave the frame bit-identical to the unbound frame.
///
/// Three budgets on one scene: at the light count (nothing to prune), one below
/// it (candidate overflow), and one below it with a visit budget that cannot
/// finish (visit overflow). The inventory body makes the comparison exact — the
/// expected value is the four published lights either way — so any difference in
/// which lights the loop saw shows up as a different integer.
#[test]
fn every_fallback_keeps_the_frame_bit_identical() {
    let inputs = cluster_scene();
    // Two directionals plus sixty-four punctuals are all valid, so the idsum is
    // the sum of the loop indices `0..66`.
    //
    // One row, because the cluster surrounds one hit: the harness's other two
    // variants sit three units apart, outside every light's reach, and a frame
    // whose reachable set is empty legitimately enumerates nothing when pruned.
    let expected = vec![[66.0, 2145.0, 0.0]];
    let mut words = Vec::new();
    assert!(
        light_tree_upload::pack_scene_lighting(&mut words, &inputs).binds_tree(),
        "the cluster must publish a tree"
    );
    light_tree_upload::set_binding_suppressed(true);
    let reference = frame_bits(&run(LIGHT_INVENTORY_BODY, &inputs, &expected));
    light_tree_upload::set_binding_suppressed(false);
    for (capacity, visit_budget) in [(64, 128), (63, 128), (63, 1)] {
        light_tree_upload::set_selection_override(Some((capacity, visit_budget)));
        let frame = frame_bits(&run(LIGHT_INVENTORY_BODY, &inputs, &expected));
        light_tree_upload::set_selection_override(None);
        assert_eq!(
            frame, reference,
            "budget {capacity}/{visit_budget} must fall back to the full loop"
        );
    }
}

/// A publication that prunes has to shade the same frame as one that does not.
///
/// The sum over a thousand lights is the acceptance number: the unpruned loop
/// adds the same reachable lights plus zero terms for the rest, so a completed
/// selection has to reproduce it. The enumerated count and the light ids behind
/// it are read back from the frame, so "it pruned" is measured, not assumed.
#[test]
fn a_pruned_publication_shades_the_same_frame() {
    let inputs = lattice_scene(1024);
    let point = probe_point(0);
    let directional = directional_illuminance(&inputs);
    let punctual_sum = summed_illuminance(&inputs, point, 0..1024u32);
    let host_sum = [0, 1, 2].map(|axis| punctual_sum[axis] + directional[axis]);

    // The unpruned frame, measured on the GPU with the light-tree text present but
    // nothing to prune: the header's capacity equals the publication, so the
    // shader takes its "keep today's loop" branch. Two directionals plus a
    // thousand and twenty-four punctuals are all valid, so the idsum is the sum
    // of the loop indices `0..1026`.
    light_tree_upload::set_selection_override(Some((1024, 128)));
    let unpruned_inventory = run(LIGHT_INVENTORY_BODY, &inputs, &[[1026.0, 525_825.0, 0.0]]);
    let unpruned_sum = run(LIGHT_SUM_BODY, &inputs, &[host_sum]);
    light_tree_upload::set_selection_override(None);
    for axis in 0..3 {
        assert!(
            (unpruned_sum[0].radiance[axis] - host_sum[axis]).abs()
                <= host_sum[axis].abs() * 1.0e-5,
            "the unpruned frame must reproduce the host sum on axis {axis}: {} against {}",
            unpruned_sum[0].radiance[axis],
            host_sum[axis]
        );
    }

    // The published budget, applied to the same point: the shader decides, and
    // the host mirror of its traversal says what it should decide.
    let tree = tree_of(&inputs);
    let selection = mirror_selection(
        &tree,
        point,
        light_tree_upload::LIGHT_TREE_SELECTION_CAPACITY_LIMIT,
        light_tree_upload::LIGHT_TREE_VISIT_BUDGET,
    );
    assert!(!selection.overflow, "the probe hit must complete its traversal");
    assert!(
        selection.candidates * 4 < inputs.punctuals.len() as u32,
        "the probe hit must prune at least three quarters of the publication: {selection:?}"
    );

    // A pruned frame enumerates the two directionals plus exactly the selected
    // lights, so the inventory itself is the measurement that pruning happened.
    let selected_count = 2.0 + selection.lights.len() as f32;
    let pruned_inventory = run(
        LIGHT_INVENTORY_BODY,
        &inputs,
        &[[selected_count, (selected_count - 1.0) * selected_count / 2.0, 0.0]],
    );
    // The exact set the shader enumerated: `light + 1` summed over the punctuals
    // it read, plus the loop count.
    let idsum = selection
        .lights
        .iter()
        .map(|light| *light as f32 + 1.0)
        .sum::<f32>();
    let enumerated = run(
        LIGHT_SELECTED_BODY,
        &inputs,
        &[[idsum, selected_count, 0.0]],
    );
    assert_eq!(
        enumerated[0].radiance[0], idsum,
        "the shader enumerated a different set than the mirror {selection:?}"
    );
    let selected_punctuals = summed_illuminance(&inputs, point, selection.lights.iter().copied());
    let selected = [0, 1, 2].map(|axis| selected_punctuals[axis] + directional[axis]);
    let pruned_sum = run(LIGHT_SUM_BODY, &inputs, &[selected]);
    assert!(
        pruned_inventory[0].radiance[0] < unpruned_inventory[0].radiance[0],
        "the pruned frame enumerated {} lights, the unpruned frame {}",
        pruned_inventory[0].radiance[0],
        unpruned_inventory[0].radiance[0]
    );
    let difference = (pruned_sum[0].radiance[0] - unpruned_sum[0].radiance[0]).abs()
        / unpruned_sum[0].radiance[0].abs().max(f32::MIN_POSITIVE);
    assert!(
        difference <= 3.0e-2,
        "pruning changed the frame by {difference}: {} against {}",
        pruned_sum[0].radiance[0],
        unpruned_sum[0].radiance[0]
    );
}
