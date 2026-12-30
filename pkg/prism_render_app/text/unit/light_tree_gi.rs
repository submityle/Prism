// The evaluator's light-tree binding: what it publishes, and that it is inert.
//
// Stage P0 binds a hierarchy but publishes `select_capacity == 0`, so the
// shader keeps its unpruned light loop. These tests pin both halves of that
// claim: the packed words describe themselves, and a frame prepared with the
// tree bound is bit-identical to the same frame prepared without it.

use super::*;
use prism_render_architecture::lighting::light_tree_gpu::GpuLightTree;
use prism_render_material::response_source::{
    RegisteredResponseSource, linked_registered_response_wgsl,
};

/// Registered body that reports which lights the point enumerated.
///
/// Counting valid lights and summing their indices is the exact signal pruning
/// changes, and both halves are integers, so the expected value is computed on
/// the host without replaying any of the shader's float math.
const LIGHT_INVENTORY_BODY: &str = "var count=0u;var idsum=0u;\
for(var i=0u;i<native_registered_light_count(lighting);i++){\
let light=registered_light(lighting,i);if light.valid!=0.0 {count+=1u;idsum+=i;}}\
return RegisteredResponse(vec3<f32>(f32(count),f32(idsum),0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);";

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
    light_tree_upload::pack_scene_lighting(&mut words, inputs).then_some(words)
}

/// The header a consumer reads first has to describe the words behind it.
#[test]
fn published_tree_describes_its_own_packed_layout() {
    let inputs = incident_lighting_tests::scene();
    let words = light_tree_words(&inputs).expect("a punctual scene publishes a hierarchy");
    let header = GpuLightTree::read_header(&words).expect("the header is present");
    assert!(header.is_consistent(), "leaf offset must follow the node count");
    assert!(
        !header.selects(),
        "stage P0 must publish a header that never prunes"
    );
    assert_eq!(header.node_count, 1, "two punctual lights fit one leaf block");
    assert_eq!(
        header.leaf_offset,
        4 + 12,
        "leaves follow the single twelve-word node"
    );
    assert_eq!(words.len(), 4 + 12 + 2 * 8, "header, one node, two leaves");
    assert_eq!(&words[..4], &[1, 16, 0, 0], "header words, in order");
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
    assert!(light_tree_words(&inputs).is_none());
}

/// The hard acceptance: binding the tree cannot change one evaluated frame.
///
/// Both runs prepare and execute the same publication and the same registered
/// program; the only difference is whether the evaluator's light-tree binding
/// holds the packed hierarchy or its zeroed dummy. Radiance, visibility and
/// the candidate geometry are compared as bit patterns, not within a tolerance.
#[test]
fn binding_a_light_tree_leaves_the_frame_bit_identical() {
    let inputs = incident_lighting_tests::scene();
    let link = linked_registered_response_wgsl(&[RegisteredResponseSource::new(
        23,
        vec![LIGHT_INVENTORY_BODY.into(); 3],
    )]);
    // Two directionals and two punctuals, all of them reachable from the probe
    // hit, so every light stays enumerated at every P0 point.
    let expected = vec![[4.0, 6.0, 0.0]; 3];
    let project = |rows: &[LightingGiCandidateInput]| {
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
            .collect::<Vec<_>>()
    };
    let probe = |probe: &ExtractedLightingInputs| {
        run_hardware_material_evaluator_geometry_probe(
            probe_material(),
            1 << prism_render_material::ClosureKind::Emission as u32,
            link.clone(),
            &expected,
            false,
            None,
            None,
            None,
            Some(incident_lighting_tests::SceneProbe {
                inputs: probe,
                arm: incident_lighting_tests::Arm::Registered,
                corruption: None,
                coverage: None,
            }),
        )
    };
    let mut words = Vec::new();
    assert!(
        light_tree_upload::pack_scene_lighting(&mut words, &inputs),
        "the probe scene must publish a tree for this test to mean anything"
    );
    let bound = project(&probe(&inputs));
    light_tree_upload::set_binding_suppressed(true);
    let unbound = project(&probe(&inputs));
    light_tree_upload::set_binding_suppressed(false);
    assert_eq!(bound, unbound, "the bound hierarchy must not change the frame");
}
