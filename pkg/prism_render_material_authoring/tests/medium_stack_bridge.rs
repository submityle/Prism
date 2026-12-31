//! Medium-stack bridge: absolute chain lowering, reverse reconstruction,
//! rejection contracts, XML round-trip, fuzz and realtime parity evidence.

#![allow(missing_docs, reason = "integration tests are self-describing")]

use prism_render_architecture::reference_pt::medium_stack::{
    SlabExit, SlabInterfaces, SlabMedium, SlabMediumConfig,
};
use prism_render_architecture::reference_pt::Vec3;
use prism_render_material::medium_stack::{
    MediumLayer, MediumStack, MediumSubstrate, MAX_MEDIUM_STACK_LAYERS,
};
use prism_render_material::optical::MediumModel;
use prism_render_material::{
    directional_parameters::DirectionalParameterBlock, ClosureSchemaId, ExteriorMedium,
    OpticalNodeId, OpticalProgram, EXTERIOR_IOR_TOLERANCE,
};
use prism_render_material_authoring::compile_report::{CompileCapability, CompileReportProfile};
use prism_render_material_authoring::medium_stack::{
    lower_medium_stack, to_layer_stack, LayerStackMediumError, MediumStackLoweringError,
    MEDIUM_STACK_GRAPH, SUBSTRATE_INTERFACE_ID,
};
use prism_render_material_authoring::*;
use prism_render_shading::{
    layered::{
        CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
    },
    DirectLightSample, LobeSampleBudget, ResponseOutput, ShadingFrame, SurfaceSample,
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn surface(hash: u64) -> SurfaceIdentity {
    SurfaceIdentity::new(ClosureSchemaId::new(4), hash).expect("valid surface identity")
}

/// `n` layer surfaces plus the substrate closure. Hashes are `1..=n` for the
/// layers and `n + 1` for the substrate, so a provider can tell them apart.
fn surfaces(n: usize) -> Vec<SurfaceIdentity> {
    (1..=n as u64 + 1).map(surface).collect()
}

fn exterior(ior: f32) -> ExteriorMedium {
    ExteriorMedium::new(ior, [0.0; 3], 0.0).expect("valid exterior medium")
}

/// `ior = 1.0 / 1.33 / 1.5`, absorbing, transmissive: the canonical chain.
fn canonical_stack() -> MediumStack {
    let mut stack = MediumStack::new("film_medium", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    for layer in [
        MediumLayer::new(1.33, [0.4, 0.2, 0.1], [0.0; 3], 0.010).expect("layer 0"),
        MediumLayer::new(1.5, [0.05, 0.02, 0.01], [0.0; 3], 0.002).expect("layer 1"),
    ] {
        stack.push(layer).expect("appended layer");
    }
    stack
}

// ---------------------------------------------------------------------------
// absolute chain
// ---------------------------------------------------------------------------

#[test]
fn absolute_chain_lowers_to_relative_pairs() {
    let stack = canonical_stack();
    let lowered = lower_medium_stack(&stack, &surfaces(2)).expect("lowered");

    // N + 1 layer specs: one per pairwise interface, one for the far interface.
    assert_eq!(lowered.layer_stack().layer_count(), 3);
    assert_eq!(lowered.layer_stack().name(), "film_medium");
    assert_eq!(lowered.layer_stack().graph(), MEDIUM_STACK_GRAPH);
    assert_eq!(lowered.layer_stack().substrate(), surface(3));
    assert_eq!(lowered.substrate_surface(), surface(3));
    assert_eq!(lowered.layer_stack().exterior_medium(), Some(exterior(1.0)));

    let pairs: Vec<(f32, f32)> = lowered
        .interfaces()
        .iter()
        .map(|interface| interface.interface())
        .collect();
    assert_eq!(pairs, vec![(1.0, 1.33), (1.33, 1.5), (1.5, 1.0)]);

    let ids: Vec<&str> = lowered
        .layer_stack()
        .layers()
        .iter()
        .map(LayerSpec::id)
        .collect();
    assert_eq!(
        ids,
        vec!["medium_layer_0", "medium_layer_1", SUBSTRATE_INTERFACE_ID]
    );

    // Media ride on the layer they attenuate; the far interface carries none.
    let media: Vec<([f32; 3], f32)> = lowered
        .layer_stack()
        .layers()
        .iter()
        .map(|spec| spec.medium())
        .collect();
    assert_eq!(
        media,
        vec![
            ([0.4, 0.2, 0.1], 0.010),
            ([0.05, 0.02, 0.01], 0.002),
            ([0.0; 3], 0.0),
        ]
    );
    assert!(lowered.interfaces()[2].is_substrate_interface());
    assert!(!lowered.interfaces()[0].is_substrate_interface());

    // Every environment index is honoured: the outermost eta_a is the declared
    // exterior and the innermost eta_b is the substrate's transmitted side.
    assert_eq!(lowered.layer_stack().exterior_ior(), 1.0);
    assert_eq!(lowered.interfaces()[2].index, 2);

    // `to_layer_stack` is the accounting-free shortcut.
    let plain = to_layer_stack(&stack, &surfaces(2)).expect("lowered");
    assert_eq!(plain, *lowered.layer_stack());
}

#[test]
fn the_absolute_chain_is_reconstructed_from_the_relative_pairs() {
    let stack = canonical_stack();
    let lowered = lower_medium_stack(&stack, &surfaces(2)).expect("lowered");
    let restored = lowered
        .layer_stack()
        .to_medium_stack()
        .expect("reconstructed");

    assert_eq!(restored, stack, "the numeric projection is lossless");
    assert_eq!(restored.stack_name(), "film_medium");
    assert_eq!(restored.exterior(), exterior(1.0));
    assert_eq!(restored.substrate(), MediumSubstrate::Transmissive);
    assert_eq!(restored.total_thickness(), 0.012);
    assert_eq!(restored.layers(), stack.layers());
}

#[test]
fn a_denser_exterior_keeps_the_outermost_ratio() {
    let mut stack =
        MediumStack::new("oil", exterior(1.5), MediumSubstrate::Transmissive).expect("valid stack");
    stack
        .push(MediumLayer::new(1.33, [0.1; 3], [0.0; 3], 0.004).expect("layer"))
        .expect("appended layer");
    let lowered = lower_medium_stack(&stack, &surfaces(1)).expect("lowered");
    // Going from a dense exterior into a lighter medium is a legal chain, not a
    // total-internal-reflection case to be rejected at authoring time.
    assert_eq!(
        lowered
            .interfaces()
            .iter()
            .map(|interface| interface.interface())
            .collect::<Vec<_>>(),
        vec![(1.5, 1.33), (1.33, 1.5)]
    );
    assert_eq!(
        lowered
            .layer_stack()
            .to_medium_stack()
            .expect("reconstructed"),
        stack
    );
}

// ---------------------------------------------------------------------------
// rejections with reported values
// ---------------------------------------------------------------------------

#[test]
fn interface_chain_mismatch_is_rejected_with_both_sides() {
    let mut lowered = lower_medium_stack(&canonical_stack(), &surfaces(2))
        .expect("lowered")
        .into_layer_stack();
    // Break the chain: the upper layer now transmits into 1.4 while the lower
    // layer still assumes it is incident-on 1.33.
    lowered
        .set_parameter(
            "medium_layer_0",
            LayerParameter::InterfaceEtaB,
            LayerParameterValue::Scalar(1.4),
        )
        .expect("eta_b edit");
    let error = lowered.to_medium_stack().expect_err("gap must be rejected");
    assert_eq!(
        error,
        LayerStackMediumError::InterfaceChainMismatch {
            upper: "medium_layer_0".to_owned(),
            upper_eta_b: 1.4,
            lower: "medium_layer_1".to_owned(),
            lower_eta_a: 1.33,
        }
    );
    let text = error.to_string();
    assert!(
        text.contains("medium_layer_0") && text.contains("1.4"),
        "{text}"
    );
    assert!(
        text.contains("medium_layer_1") && text.contains("1.33"),
        "{text}"
    );
}

#[test]
fn the_tolerance_absorbs_floating_point_noise_only() {
    let mut lowered = lower_medium_stack(&canonical_stack(), &surfaces(2))
        .expect("lowered")
        .into_layer_stack();
    let seam = 1.33 * (1.0 + EXTERIOR_IOR_TOLERANCE * 0.5);
    lowered
        .set_parameter(
            "medium_layer_1",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(seam),
        )
        .expect("eta_a edit");
    assert!(
        lowered.to_medium_stack().is_ok(),
        "half the tolerance is noise, not a gap"
    );
    let gap = 1.33 * (1.0 + EXTERIOR_IOR_TOLERANCE * 4.0);
    lowered
        .set_parameter(
            "medium_layer_1",
            LayerParameter::InterfaceEtaA,
            LayerParameterValue::Scalar(gap),
        )
        .expect("eta_a edit");
    assert!(matches!(
        lowered.to_medium_stack(),
        Err(LayerStackMediumError::InterfaceChainMismatch { .. })
    ));
}

#[test]
fn the_top_interface_must_agree_with_the_declared_exterior() {
    let stack = canonical_stack();
    let lowered = lower_medium_stack(&stack, &surfaces(2))
        .expect("lowered")
        .into_layer_stack();
    let mut drifted = lowered.clone();
    drifted
        .set_exterior_medium(exterior(1.33))
        .expect("valid exterior");
    let error = drifted.to_medium_stack().expect_err("exterior mismatch");
    assert_eq!(
        error,
        LayerStackMediumError::TopInterfaceExteriorMismatch {
            layer: "medium_layer_0".to_owned(),
            eta_a: 1.0,
            exterior_ior: 1.33,
        }
    );
    assert!(error.to_string().contains("1.33"));

    // A stack that declares no exterior implicitly sits in vacuum.
    let mut legacy = lowered.clone();
    legacy.clear_exterior_medium();
    assert_eq!(legacy.to_medium_stack().expect("vacuum exterior"), stack);
}

#[test]
fn the_far_interface_must_not_carry_a_medium() {
    let mut lowered = lower_medium_stack(&canonical_stack(), &surfaces(2))
        .expect("lowered")
        .into_layer_stack();
    lowered
        .set_parameter(
            SUBSTRATE_INTERFACE_ID,
            LayerParameter::MediumThickness,
            LayerParameterValue::Scalar(0.003),
        )
        .expect("thickness edit");
    assert_eq!(
        lowered.to_medium_stack().expect_err("marker medium"),
        LayerStackMediumError::SubstrateInterfaceCarriesMedium {
            layer: SUBSTRATE_INTERFACE_ID.to_owned(),
        }
    );
}

#[test]
fn surface_count_must_match_the_layer_count_plus_the_substrate() {
    let stack = canonical_stack();
    assert_eq!(
        lower_medium_stack(&stack, &surfaces(1)).expect_err("short"),
        MediumStackLoweringError::SurfaceCountMismatch {
            expected: 3,
            found: 2
        }
    );
    assert_eq!(
        lower_medium_stack(&stack, &surfaces(3)).expect_err("long"),
        MediumStackLoweringError::SurfaceCountMismatch {
            expected: 3,
            found: 4
        }
    );
    assert!(lower_medium_stack(&stack, &surfaces(2)).is_ok());
}

// ---------------------------------------------------------------------------
// substrates
// ---------------------------------------------------------------------------

#[test]
fn transmissive_and_opaque_substrates_close_the_chain_differently() {
    let lowered = lower_medium_stack(&canonical_stack(), &surfaces(2)).expect("lowered");
    let marker = lowered.interfaces().last().expect("far interface");
    assert_eq!(
        marker.interface(),
        (1.5, 1.0),
        "a transmissive body returns into the exterior"
    );

    let mut swap = MediumStack::new(
        "film_medium",
        exterior(1.0),
        MediumSubstrate::Opaque { ior: 1.7 },
    )
    .expect("valid stack");
    for layer in canonical_stack().layers() {
        swap.push(*layer).expect("layer");
    }
    let lowered = lower_medium_stack(&swap, &surfaces(2)).expect("lowered");
    let marker = lowered.interfaces().last().expect("far interface");
    assert_eq!(
        marker.interface(),
        (1.5, 1.7),
        "an opaque body terminates on its own index"
    );
    assert_eq!(
        lowered
            .layer_stack()
            .to_medium_stack()
            .expect("reconstructed"),
        swap
    );

    // Documented tie-break: an opaque body whose index matches the exterior
    // yields the identical far interface, so it reads back as transmissive.
    let mut tied = MediumStack::new(
        "film_medium",
        exterior(1.5),
        MediumSubstrate::Opaque { ior: 1.5 },
    )
    .expect("valid stack");
    tied.push(MediumLayer::new(1.33, [0.1; 3], [0.0; 3], 0.004).expect("layer"))
        .expect("appended");
    let restored = lower_medium_stack(&tied, &surfaces(1))
        .expect("lowered")
        .layer_stack()
        .to_medium_stack()
        .expect("reconstructed");
    assert_eq!(restored.substrate(), MediumSubstrate::Transmissive);
    assert_eq!(restored.layers(), tied.layers());

    // Both directions of the bridge agree about a stack with no volume at all.
    let transmissive = MediumStack::new("empty", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    let lowered = lower_medium_stack(&transmissive, &surfaces(0)).expect("lowered");
    assert_eq!(lowered.layer_stack().layer_count(), 0);
    assert!(lowered.interfaces().is_empty());
    assert_eq!(
        lowered.layer_stack().substrate(),
        surface(1),
        "the substrate closure is still declared"
    );
    assert_eq!(
        lowered
            .layer_stack()
            .to_medium_stack()
            .expect("reconstructed"),
        transmissive
    );
}

// ---------------------------------------------------------------------------
// scattering
// ---------------------------------------------------------------------------

#[test]
fn isotropic_scattering_lowers_instead_of_being_rejected() {
    // A scattering medium now lowers. The runtime medium IR carries one scalar
    // isotropic coefficient per layer, so a chromatic `sigma_s` collapses to its
    // channel mean; the capability tier records that the stack needs the
    // single-scatter medium model.
    let mut scattering = MediumStack::new("smoke", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    let layer = MediumLayer::new(1.0, [0.1; 3], [0.0, 3.0, 0.0], 0.5).expect("layer");
    assert!(!layer.is_non_scattering());
    scattering.push(layer).expect("appended");
    let lowered = lower_medium_stack(&scattering, &surfaces(1)).expect("scattering lowers");
    assert_eq!(lowered.medium_model(), MediumModel::SingleScatter);
    let medium_layer = &lowered.layer_stack().layers()[0];
    assert_eq!(medium_layer.medium(), ([0.1; 3], 0.5));
    let carried = medium_layer.medium_scattering().expect("scattering carried");
    assert_eq!(carried.sigma_s(), 1.0);
    assert_eq!(carried.g(), 0.0, "the runtime model is isotropic");
    // The lowered stack is byte-identical in every other respect: the interface
    // accounting is untouched.
    assert_eq!(lowered.interfaces()[0].interface(), (1.0, 1.0));

    // Exactly zero in every channel stays absorption-only, keeps the legacy
    // medium node and reports the legacy capability tier.
    let mut absorbing = MediumStack::new("glass", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    let layer = MediumLayer::new(1.5, [0.2; 3], [0.0; 3], 0.01).expect("layer");
    assert!(layer.is_non_scattering());
    absorbing.push(layer).expect("appended");
    let lowered = lower_medium_stack(&absorbing, &surfaces(1)).expect("lowered");
    assert_eq!(lowered.layer_stack().layer_count(), 2);
    assert_eq!(lowered.medium_model(), MediumModel::AbsorptionOnly);
    assert!(lowered.layer_stack().layers()[0]
        .medium_scattering()
        .is_none());

    // A scattering layer deeper in the stack carries its own coefficient and no
    // other layer gains one.
    let mut deep = MediumStack::new("skin", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    deep.push(MediumLayer::new(1.4, [0.1; 3], [0.0; 3], 0.01).expect("layer"))
        .expect("appended");
    deep.push(MediumLayer::new(1.3, [0.1; 3], [0.5, 0.0, 0.0], 0.01).expect("layer"))
        .expect("appended");
    let lowered = lower_medium_stack(&deep, &surfaces(2)).expect("lowered");
    assert_eq!(lowered.medium_model(), MediumModel::SingleScatter);
    assert!(lowered.layer_stack().layers()[0]
        .medium_scattering()
        .is_none());
    assert_eq!(
        lowered.layer_stack().layers()[1]
            .medium_scattering()
            .expect("carried")
            .sigma_s(),
        0.5 / 3.0
    );

    // The reference slab still refuses to call scattering analytic: the runtime
    // model is an approximation, not an analytic reference.
    assert!(SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::new(0.1, 0.1, 0.1),
        sigma_s: Vec3::new(0.0, 1.0e-30, 0.0),
        anisotropy: 0.0,
        thickness: 0.5,
        ior: 1.0,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::NonReflecting,
        exit: SlabExit::Transmissive,
    })
    .expect("valid slab")
    .analytic(Vec3::new(0.0, 0.0, 1.0))
    .is_err());
}

// ---------------------------------------------------------------------------
// degenerate media
// ---------------------------------------------------------------------------

#[test]
fn zero_thickness_media_stay_interface_markers() {
    let mut stack = MediumStack::new("laminate", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    stack
        .push(MediumLayer::new(1.33, [0.5, 0.5, 0.5], [0.0; 3], 0.0).expect("layer"))
        .expect("appended");
    stack
        .push(MediumLayer::new(1.5, [0.2; 3], [0.0; 3], 0.001).expect("layer"))
        .expect("appended");
    let lowered = lower_medium_stack(&stack, &surfaces(2)).expect("lowered");
    assert_eq!(
        lowered.layer_stack().layers()[0].medium(),
        ([0.5, 0.5, 0.5], 0.0)
    );
    // A zero-length layer still owns its interface, so it still shifts the chain.
    assert_eq!(lowered.interfaces()[1].interface(), (1.33, 1.5));
    assert_eq!(
        lowered
            .layer_stack()
            .to_medium_stack()
            .expect("reconstructed"),
        stack
    );
}

#[test]
fn all_channels_at_equal_values_round_trip() {
    let mut stack = MediumStack::new("tint", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    stack
        .push(MediumLayer::new(1.2, [0.0; 3], [0.0; 3], 0.02).expect("layer"))
        .expect("appended");
    let lowered = lower_medium_stack(&stack, &surfaces(1)).expect("lowered");
    let restored = lowered
        .layer_stack()
        .to_medium_stack()
        .expect("reconstructed");
    assert_eq!(restored.layers()[0].sigma_a(), [0.0; 3]);
    assert_eq!(restored.layers()[0].thickness(), 0.02);
    assert_eq!(restored, stack);
}

// ---------------------------------------------------------------------------
// scale
// ---------------------------------------------------------------------------

#[test]
fn sixty_four_layers_fit_under_the_layer_cap() {
    let mut stack = MediumStack::new("deep", exterior(1.0), MediumSubstrate::Transmissive)
        .expect("valid stack");
    for index in 0..MAX_MEDIUM_STACK_LAYERS {
        let ior = 1.0 + (index as f32 + 1.0) * 0.01;
        stack
            .push(MediumLayer::new(ior, [0.01; 3], [0.0; 3], 0.0001).expect("layer"))
            .expect("appended");
    }
    assert_eq!(stack.len(), MAX_MEDIUM_STACK_LAYERS);
    assert!(
        stack
            .push(MediumLayer::new(1.9, [0.0; 3], [0.0; 3], 0.0).expect("layer"))
            .is_err(),
        "the medium IR caps itself too"
    );

    let lowered = lower_medium_stack(&stack, &surfaces(MAX_MEDIUM_STACK_LAYERS)).expect("lowered");
    assert_eq!(
        lowered.layer_stack().layer_count(),
        MAX_MEDIUM_STACK_LAYERS + 1,
        "one far interface on top of one interface per layer"
    );
    assert!(
        lowered.layer_stack().layer_count() <= MAX_LAYER_STACK_LAYERS,
        "the bridge must stay inside the runtime stack cap"
    );
    assert_eq!(
        lowered
            .layer_stack()
            .to_medium_stack()
            .expect("reconstructed"),
        stack
    );
}

// ---------------------------------------------------------------------------
// persistence
// ---------------------------------------------------------------------------

#[test]
fn xml_round_trip_preserves_the_absolute_stack() {
    let mut stack = canonical_stack();
    stack
        .push(MediumLayer::new(1.7, [0.02, 0.01, 0.0], [0.0; 3], 0.0005).expect("layer"))
        .expect("appended");
    let lowered = lower_medium_stack(&stack, &surfaces(3)).expect("lowered");
    let xml = lowered.layer_stack().to_xml().expect("serialized");
    assert!(xml.contains("medium_layer_0") && xml.contains(SUBSTRATE_INTERFACE_ID));
    let parsed = LayerStack::from_xml(&xml).expect("parsed");
    assert_eq!(
        parsed,
        *lowered.layer_stack(),
        "xml preserves every authored value"
    );
    let restored = parsed.to_medium_stack().expect("reconstructed");
    assert_eq!(restored, stack);
    // Round-tripping the reconstruction is stable.
    let second = lower_medium_stack(&restored, &surfaces(3)).expect("lowered again");
    assert_eq!(
        second.layer_stack().to_xml().expect("serialized"),
        xml,
        "lowering is idempotent"
    );
}

// ---------------------------------------------------------------------------
// fuzz
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }

    fn pick(&mut self, bound: usize) -> usize {
        (self.next_u32() as usize) % bound
    }
}

#[test]
fn fuzz_round_trips_over_a_thousand_stacks() {
    let mut rng = Lcg(0x5eed_1234_9abc_def0);
    let mut checked = 0usize;
    for case in 0..1024 {
        let count = rng.pick(9);
        let exterior_ior = rng.range(1.0, 2.0);
        let substrate_ior = rng.range(1.0, 1.6);
        let substrate = if rng.pick(2) == 0 {
            MediumSubstrate::Transmissive
        } else {
            MediumSubstrate::Opaque { ior: substrate_ior }
        };
        let mut stack = MediumStack::new(format!("fuzz_{case}"), exterior(exterior_ior), substrate)
            .expect("valid stack");
        for _ in 0..count {
            let ior = rng.range(1.0, 2.5);
            let sigma_a = [
                rng.range(0.0, 2.0),
                rng.range(0.0, 2.0),
                rng.range(0.0, 2.0),
            ];
            let thickness = if rng.pick(4) == 0 {
                0.0
            } else {
                rng.range(1.0e-6, 0.02)
            };
            stack
                .push(MediumLayer::new(ior, sigma_a, [0.0; 3], thickness).expect("layer"))
                .expect("appended");
        }

        let lowered = lower_medium_stack(&stack, &surfaces(count)).expect("lowered");
        assert_eq!(
            lowered.layer_stack().layer_count(),
            count + if count == 0 { 0 } else { 1 }
        );
        // Every interface closes on the next environment's index.
        let mut incident = exterior_ior;
        for (index, interface) in lowered.interfaces().iter().enumerate() {
            assert_eq!(interface.eta_a, incident);
            assert_eq!(interface.index, index);
            incident = interface.eta_b;
            // f32 copies, so the chain is exact rather than merely tolerated.
            assert!(incident.is_finite());
        }
        if let Some(last) = lowered.interfaces().last() {
            let expected_exit = match stack.exit_ior() {
                Some(ior) => ior,
                None => unreachable!("a non-empty stack always has an exit index"),
            };
            assert_eq!(last.eta_b, expected_exit);
        }

        let restored = lowered
            .layer_stack()
            .to_medium_stack()
            .expect("reconstructed");
        assert_eq!(restored.stack_name(), stack.stack_name());
        assert_eq!(restored.exterior(), stack.exterior());
        assert_eq!(restored.layers(), stack.layers());
        // Documented tie-break: an opaque substrate that is index-matched to the
        // exterior produces the very same far interface as a transmissive one.
        // An empty stack owns no interface, so its marker cannot be encoded at
        // all and normalizes to a transmissive one.
        let expected_substrate = if count == 0 {
            MediumSubstrate::Transmissive
        } else {
            match stack.substrate() {
                MediumSubstrate::Opaque { ior } if stack.exterior().matches_ior(ior) => {
                    MediumSubstrate::Transmissive
                }
                other => other,
            }
        };
        assert_eq!(restored.substrate(), expected_substrate);
        checked += 1;
    }
    assert_eq!(checked, 1024);
}

// ---------------------------------------------------------------------------
// realtime parity
// ---------------------------------------------------------------------------

fn profile() -> CompileReportProfile {
    let mut profile = CompileReportProfile::new("medium_stack/test", Default::default());
    for capability in [
        CompileCapability::StaticOpticalProgram,
        CompileCapability::OrderedLayer,
        CompileCapability::RuntimeOpticalParameters,
    ] {
        profile.capabilities.insert(capability);
    }
    profile.schemas.insert(ClosureSchemaId::new(4));
    profile
}

/// Terminals keyed by content hash: layer surfaces are neutral and the substrate
/// conducts radiance (transmission weight 1 through an index-matched interface).
struct Provider {
    substrate_hash: u64,
    layer: LayeredTerminal,
    substrate: LayeredTerminal,
}

impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        if hash == self.substrate_hash {
            Some(self.substrate)
        } else {
            Some(self.layer)
        }
    }

    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        _: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        None
    }
}

fn terminals(substrate_hash: u64) -> Provider {
    Provider {
        substrate_hash,
        layer: LayeredTerminal {
            // Neutral, non-scattering, no albedo: the multiple-scattering gain is
            // exactly 1, so the lane reports the interface/medium transport only.
            surface: SurfaceSample {
                base_color: [0.0; 3],
                base_weight: 0.0,
                specular_weight: 0.0,
                ..SurfaceSample::default()
            },
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance: [1.0; 3],
        },
        substrate: LayeredTerminal {
            surface: SurfaceSample {
                base_color: [0.0; 3],
                base_weight: 1.0,
                specular_weight: 0.0,
                transmission: 1.0,
                // Index-matched and thin-walled: the terminal contributes a clean
                // unit transmission, no Fresnel and no second Beer term.
                index_of_refraction: 1.0,
                thin_walled: 1.0,
                ..SurfaceSample::default()
            },
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            beam_transmittance: [1.0; 3],
        },
    }
}

fn context(view: [f32; 3]) -> LayeredShadingContext {
    LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view,
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.5; 2],
        uv_footprint: Some([[0.01, 0.0], [0.0, 0.01]]),
        uv_footprint_area: Some(0.0001),
    }
}

fn evaluate(
    response: &CompiledLayeredResponse,
    provider: &Provider,
    view: [f32; 3],
    light: [f32; 3],
) -> ResponseOutput {
    let mut workspace = response.workspace();
    let context = context(view);
    response
        .prepare(&mut workspace, provider, &context)
        .expect("prepared");
    response
        .evaluate_direct(
            &mut workspace,
            DirectLightSample {
                direction: light,
                illuminance: [1.0; 3],
                visibility: 1.0,
            },
            &LobeSampleBudget::default(),
        )
        .expect("evaluated")
}

fn direction(theta_degrees: f32) -> [f32; 3] {
    let theta = theta_degrees.to_radians();
    [theta.sin(), 0.0, theta.cos()]
}

/// Literally authored equivalent of [`canonical_stack`]'s lowering: the numbers
/// are written out by hand so the lowered stack is compared against an
/// independent source rather than against itself.
fn authored_equivalent() -> LayerStack {
    let mut stack = LayerStack::new("film_medium", MEDIUM_STACK_GRAPH, surface(3)).expect("valid");
    for spec in [
        LayerSpec::new(
            "medium_layer_0",
            surface(1),
            1.0,
            1.33,
            [0.4, 0.2, 0.1],
            0.010,
        )
        .expect("spec"),
        LayerSpec::new(
            "medium_layer_1",
            surface(2),
            1.33,
            1.5,
            [0.05, 0.02, 0.01],
            0.002,
        )
        .expect("spec"),
        LayerSpec::new(SUBSTRATE_INTERFACE_ID, surface(3), 1.5, 1.0, [0.0; 3], 0.0).expect("spec"),
    ] {
        stack.add_bottom_layer(spec).expect("appended");
    }
    stack
        .set_exterior_medium(exterior(1.0))
        .expect("valid exterior");
    stack
}

#[test]
fn lowered_stack_evaluates_like_the_authored_equivalent() {
    let lowered = lower_medium_stack(&canonical_stack(), &surfaces(2)).expect("lowered");
    let authored = authored_equivalent();
    assert_eq!(
        lowered.layer_stack().to_xml().expect("xml"),
        authored.to_xml().expect("xml"),
        "the lowering is structurally identical to the authored stack"
    );

    let views = [direction(0.0), direction(30.0), direction(50.0)];
    // The transport lane only opens for a light on the surface's own side, so the
    // grid stays in the front hemisphere; a back-facing light is a different
    // (zero) response and is covered by the span check below.
    let lights = [direction(0.0), direction(25.0), direction(60.0)];
    for roughness in [0.0f32, 0.15, 0.4] {
        let mut lowered = lowered.layer_stack().clone();
        let mut authored = authored.clone();
        for stack in [&mut lowered, &mut authored] {
            for id in ["medium_layer_0", "medium_layer_1", SUBSTRATE_INTERFACE_ID] {
                stack
                    .set_parameter(
                        id,
                        LayerParameter::InterfaceRoughness,
                        LayerParameterValue::Scalar(roughness),
                    )
                    .expect("roughness edit");
            }
        }
        assert_eq!(
            lowered.to_xml().expect("xml"),
            authored.to_xml().expect("xml"),
            "roughness is a runtime parameter, not a structural difference"
        );
        let lowered_program = lowered
            .preview(&profile())
            .program
            .expect("admitted program");
        let authored_program = authored
            .preview(&profile())
            .program
            .expect("admitted program");
        assert_eq!(
            lowered_program.hash(),
            authored_program.hash(),
            "the lowered program is the authored program"
        );

        let provider = terminals(3);
        let lowered_response = CompiledLayeredResponse::compile(lowered_program).expect("compiled");
        let authored_response =
            CompiledLayeredResponse::compile(authored_program).expect("compiled");
        let mut transported = 0.0f32;
        for view in views {
            for light in lights {
                let a = evaluate(&lowered_response, &provider, view, light);
                let b = evaluate(&authored_response, &provider, view, light);
                for (left, right) in [
                    (a.direct, b.direct),
                    (a.transmission, b.transmission),
                    (a.emission, b.emission),
                ] {
                    for channel in 0..3 {
                        assert!(
                            (left[channel] - right[channel]).abs() <= 1.0e-7,
                            "roughness {roughness} view {view:?} light {light:?}: {left:?} vs {right:?}"
                        );
                    }
                }
                assert_eq!(a.alpha, b.alpha);
                transported = transported.max(a.transmission[0]);
            }
        }
        assert!(
            transported > 0.0,
            "roughness {roughness}: the parity grid must exercise the transport lane"
        );
    }
}

/// Lossless absorption-only stack against the reference slab's analytic answer.
///
/// The transport lane applies each interface and each Beer term once per
/// crossing, so the lane is the *single-pass* transmittance squared rather than
/// the slab's multiple-internal-reflection series. The lane is measured against a
/// zero-absorption control of the identical geometry, which cancels the
/// terminal's own unit-transmission response and isolates the medium mapping this
/// bridge is responsible for.
#[test]
fn absorption_only_stack_matches_the_reference_slab() {
    fn measure(stack: &MediumStack) -> [f32; 3] {
        let lowered = lower_medium_stack(stack, &surfaces(stack.len())).expect("lowered");
        let program = lowered
            .layer_stack()
            .preview(&profile())
            .program
            .expect("admitted program");
        let response = CompiledLayeredResponse::compile(program).expect("compiled");
        let provider = terminals(stack.len() as u64 + 1);
        let output = evaluate(&response, &provider, direction(0.0), direction(0.0));
        output.transmission
    }

    fn stack(ior: f32, sigma_a: [f32; 3], thickness: f32) -> MediumStack {
        let mut stack = MediumStack::new("slab", exterior(1.0), MediumSubstrate::Transmissive)
            .expect("valid stack");
        stack
            .push(MediumLayer::new(ior, sigma_a, [0.0; 3], thickness).expect("layer"))
            .expect("appended");
        stack
    }

    let sigma_a = [2.0f32, 1.0, 0.5];
    let thickness = 0.01f32;
    let control = measure(&stack(1.0, [0.0; 3], thickness));
    let absorbing = measure(&stack(1.0, sigma_a, thickness));
    assert!(
        control[0] > 0.0,
        "the control must transport something: {control:?}"
    );

    let analytic = SlabMedium::new(SlabMediumConfig {
        sigma_a: Vec3::new(sigma_a[0], sigma_a[1], sigma_a[2]),
        sigma_s: Vec3::ZERO,
        anisotropy: 0.0,
        thickness,
        ior: 1.0,
        exterior_ior: 1.0,
        interfaces: SlabInterfaces::NonReflecting,
        exit: SlabExit::Transmissive,
    })
    .expect("valid slab")
    .analytic(Vec3::new(0.0, 0.0, 1.0))
    .expect("analytic");

    for channel in 0..3 {
        let single = analytic.single_pass_transmittance.to_array()[channel];
        let expected = single * single;
        let relative = absorbing[channel] / control[channel];
        assert!(
            (relative - expected).abs() <= 1.0e-5,
            "channel {channel}: absorption response {relative} vs reference single-pass squared {expected}"
        );
        assert!(
            absorbing[channel] <= control[channel] + 1.0e-6,
            "absorption may only remove transport"
        );
        assert!(
            analytic.transmittance.to_array()[channel]
                >= analytic.single_pass_transmittance.to_array()[channel],
            "the reference series can only add internal-reflection transport"
        );
    }

    // Beer is linear in path length: doubling the medium thickness squares the
    // two-crossing transmittance, which is what the reference analytic model
    // reports for the doubled optical depth as well.
    let doubled_control = measure(&stack(1.0, [0.0; 3], thickness * 2.0));
    let doubled = measure(&stack(1.0, sigma_a, thickness * 2.0));
    for channel in 0..3 {
        let single = analytic.single_pass_transmittance.to_array()[channel];
        let expected = single * single * single * single;
        let relative = doubled[channel] / doubled_control[channel];
        assert!(
            (relative - expected).abs() <= 1.0e-5,
            "channel {channel}: doubled-path response {relative} vs {expected}"
        );
    }

    // A refracting interface adds the evaluator's own per-direction interface
    // weighting, which the bridge does not own: the medium IR carries absolute
    // indices, not a Fresnel convention, and the lane's interface factors are
    // the shading crate's. What the bridge does own is the volume term, so
    // absorption may only ever remove transport here and must keep the
    // per-channel ordering of `sigma_a`.
    let refracting_control = measure(&stack(1.5, [0.0; 3], thickness));
    let refracting = measure(&stack(1.5, sigma_a, thickness));
    let eta = 1.5f32;
    let fresnel = ((eta - 1.0) / (eta + 1.0)).powi(2);
    let transmittance = 1.0 - fresnel;
    assert!(
        refracting_control[0] < control[0],
        "a Fresnel face must lose transport: {refracting_control:?} vs {control:?}"
    );
    assert!(
        refracting_control[0] > control[0] * transmittance * transmittance,
        "the lane cannot transport less than the two-face Fresnel bound"
    );
    for channel in 0..3 {
        assert!(
            refracting[channel] > 0.0,
            "channel {channel} lost all transport: {refracting:?}"
        );
        assert!(
            refracting[channel] < refracting_control[channel],
            "channel {channel}: absorption may only remove transport"
        );
    }
    assert!(
        refracting[0] < refracting[1] && refracting[1] < refracting[2],
        "the per-channel absorption ordering must survive: {refracting:?}"
    );
}
