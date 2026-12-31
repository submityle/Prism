// Actual scene-light inputs reach secondary BSDFs; the unit-normal oracle is
// explicitly chosen by old fixtures and cannot stand in for a production scene.

use super::*;
use crate::lighting::{
    ExtractedLightingInputs, LightingAreaInput, LightingDirectionalInput, LightingPunctualInput,
};
use core::mem::size_of;
use prism_render_shading::{DirectLightSample, ShadingFrame};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Arm {
    Lit,
    Npr,
    Registered,
}

#[derive(Clone, Copy)]
pub(super) struct SceneProbe<'a> {
    pub(super) inputs: &'a ExtractedLightingInputs,
    pub(super) arm: Arm,
    pub(super) corruption: Option<(u32, u32)>,
    pub(super) coverage: Option<CoverageProbe>,
}

#[derive(Clone, Copy)]
pub(super) struct CoverageProbe {
    pub(super) render_class: u32,
    pub(super) dissolve: f32,
    pub(super) visibility: f32,
}

pub(super) fn scene() -> ExtractedLightingInputs {
    let mut input = ExtractedLightingInputs::default();
    input.directionals = vec![
        LightingDirectionalInput {
            direction_to_light: [0.0, 0.0, 1.0],
            illuminance: [0.2, 1.0, 0.4],
            visibility: 0.4,
            _padding: 0.0,
        },
        LightingDirectionalInput {
            direction_to_light: [0.0, 0.6, 0.8],
            illuminance: [1.0, 0.1, 0.3],
            visibility: 0.75,
            _padding: 0.0,
        },
    ];
    input.punctuals = vec![
        LightingPunctualInput {
            position: [1.0, 0.0, 1.0],
            range: 6.0,
            intensity: [6.0, 9.0, 12.0],
            visibility: 0.7,
            ..Default::default()
        },
        LightingPunctualInput {
            position: [2.0, 0.0, 2.0],
            range: 10.0,
            intensity: [3.0, 2.0, 1.0],
            direction: [0.0, 0.0, -1.0],
            spot_scale: 3.0,
            spot_offset: -2.0,
            visibility: 0.9,
            ..Default::default()
        },
    ];
    input.stylized.bands = 5;
    input.stylized.wrap = 0.17;
    input.stylized.ramp_softness = 0.2;
    input.stylized.specular_intensity = 0.25;
    input.stylized.shadow_threshold = 0.35;
    input.stylized.shadow_softness = 0.12;
    input
}

// A numeric oracle uses the documented scene-light units and the independent
// CPU production BSDF. It never reads a finished GPU response or GI light row.
pub(super) fn cpu_samples(
    input: &ExtractedLightingInputs,
    position: [f32; 3],
) -> Vec<DirectLightSample> {
    let mut samples: Vec<_> = input
        .directionals
        .iter()
        .map(|light| {
            let len = light
                .direction_to_light
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            DirectLightSample {
                direction: light.direction_to_light.map(|v| v / len),
                illuminance: light.illuminance,
                visibility: light.visibility,
            }
        })
        .collect();
    for light in &input.punctuals {
        let delta: [f32; 3] = core::array::from_fn(|c| light.position[c] - position[c]);
        let d2 = delta.iter().map(|v| v * v).sum::<f32>();
        if d2 <= 1e-8 {
            continue;
        }
        let direction = delta.map(|v| v / d2.sqrt());
        let mut attenuation = 1.0 / d2.max(1e-4);
        if light.range > 0.0 {
            let ratio = (d2 / (light.range * light.range)).min(1.0);
            attenuation *= (1.0 - ratio * ratio).max(0.0).powi(2);
        }
        if light.spot_scale != 0.0 {
            let cone = (-direction
                .iter()
                .zip(light.direction)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * light.spot_scale
                + light.spot_offset)
                .clamp(0.0, 1.0);
            attenuation *= cone * cone;
        }
        samples.push(DirectLightSample {
            direction,
            illuminance: light.intensity.map(|v| v * attenuation * light.visibility),
            visibility: 1.0,
        });
    }
    for light in &input.areas {
        let measure = incident_area_measure(light);
        if !measure.is_finite() || measure <= 0.0 {
            continue;
        }
        // The production quadrature is reused here so the CPU lane cannot drift
        // from the packed oracle; `incident_area_quadrature_matches_analytic_
        // emitters` pins its four sample points against closed-form values.
        let visibility = (light.shape_kind[1] as f32).clamp(0.0, 1.0);
        for sample_index in 0..4 {
            let point = incident_area_sample(light, sample_index);
            let delta: [f32; 3] = core::array::from_fn(|c| point[c] - position[c]);
            let d2 = delta.iter().map(|v| v * v).sum::<f32>();
            if !d2.is_finite() || d2 <= 1e-8 {
                continue;
            }
            let direction = delta.map(|v| v / d2.sqrt());
            let source_cosine = incident_area_source_cosine(light, point, direction);
            samples.push(DirectLightSample {
                direction,
                illuminance: core::array::from_fn(|c| {
                    light.radiance[c] * measure * 0.25 * source_cosine / d2
                }),
                visibility,
            });
        }
    }
    samples
}

/// No source means unavailable, never a white light. Malformed/unsupported
/// publications must not partially append into the current execution table.
#[test]
fn incident_publication_is_explicit_bounded_and_transactional() {
    assert_eq!(
        NativeGiIncidentLighting::Unavailable.validate(),
        Err(TraceGpuError::IncidentLightingUnavailable)
    );
    for variant in 0..11 {
        let mut input = scene();
        match variant {
            0 => input.directionals[0].illuminance[0] = f32::NAN,
            1 => input.punctuals[0].visibility = -0.1,
            2 => input.punctuals[1].direction = [0.0; 3],
            // An unknown area kind is not a silently skippable emitter.
            3 => input.areas.push(LightingAreaInput {
                shape_kind: [3, 1, 0, 0],
                ..Default::default()
            }),
            4 => input.directionals.resize(1025, Default::default()),
            5 => input.stylized.bands = 0,
            // Visibility is published as a count, so 2 is out of range.
            6 => input.areas.push(LightingAreaInput {
                shape_kind: [0, 2, 0, 0],
                ..Default::default()
            }),
            7 => input.areas.push(LightingAreaInput {
                shape_kind: [0, 1, 1, 0],
                ..Default::default()
            }),
            8 => input.areas.push(LightingAreaInput {
                radiance: [-1.0, 0.0, 0.0, 0.0],
                ..Default::default()
            }),
            // A rectangle/disk carries a propagation direction that must be
            // normalized, exactly like a spot.
            9 => input.areas.push(LightingAreaInput {
                vector_a: [0.0, 0.5, 0.0, 0.0],
                ..Default::default()
            }),
            _ => input.areas.resize(1025, Default::default()),
        }
        let mut packed = vec![3, 7, 9];
        assert!(NativeGiIncidentLighting::Analytic(&input)
            .append(&mut packed)
            .is_err());
        assert_eq!(packed, [3, 7, 9]);
    }
}

/// Warm capture borrows arrays and reuses the packed allocation. Edits change
/// bytes without changing the layout; an empty scene has zero incident lights.
#[test]
fn incident_suffix_preserves_empty_scene_and_reuses_warm_storage() {
    let mut input = scene();
    let mut packed = Vec::with_capacity(128);
    let pointer = packed.as_ptr();
    let mut baseline = None;
    for step in 0..128 {
        input.directionals[0].illuminance[0] = 0.2 + step as f32 * 0.01;
        packed.clear();
        NativeGiIncidentLighting::Analytic(&input)
            .append(&mut packed)
            .unwrap();
        assert_eq!(packed.as_ptr(), pointer);
        // `[MAGIC, mode, directional, punctual, area, 0, 0, 0]`.
        assert_eq!(&packed[..5], &[incident_lighting::MAGIC, 1, 2, 2, 0]);
        assert_eq!(&packed[5..8], &[0, 0, 0]);
        assert_eq!(packed.len(), 24 + 2 * 8 + 2 * 20);
        if let Some(first) = baseline {
            if step > 0 {
                // First directional illuminance: 24 header words + 4 row words.
                assert_ne!(packed[28], first);
            }
        } else {
            baseline = Some(packed[28]);
        }
    }
    packed.clear();
    NativeGiIncidentLighting::Analytic(&ExtractedLightingInputs::default())
        .append(&mut packed)
        .unwrap();
    assert_eq!(&packed[..5], &[incident_lighting::MAGIC, 1, 0, 0, 0]);
    assert_eq!(packed.len(), 24);
}

/// The rig every analytic area expectation below uses: the receiver sits at
/// the origin facing `+z` and the emitter is two units away on `+z`. For a
/// rectangle of half extent 0.5 the four corner samples sit at
/// `|p|² = 4 + 1/6`, so the receiver and source cosines are both `2/|p|` and
/// the four-sample irradiance of a `radiance = π` emitter is `4π/r⁴`.
fn rect_light() -> LightingAreaInput {
    LightingAreaInput {
        origin: [0.0, 0.0, 2.0, 0.0],
        vector_a: [0.0, 0.0, -1.0, 0.0],
        vector_b: [1.0, 0.0, 0.0, 0.0],
        vector_c: [0.0, 1.0, 0.0, 0.0],
        radiance: [core::f32::consts::PI; 4],
        shape: [0.5, 0.5, 0.0, 0.0],
        shape_kind: [0, 1, 0, 0],
    }
}

fn disk_light() -> LightingAreaInput {
    LightingAreaInput {
        origin: [0.0, 0.0, 2.0, 0.0],
        vector_a: [0.0, 0.0, -1.0, 0.0],
        radiance: [1.0; 4],
        shape: [0.5, 0.0, 0.0, 0.0],
        shape_kind: [1, 1, 0, 0],
        ..Default::default()
    }
}

/// Capsule endpoint A to endpoint B carries the segment, not a direction.
fn capsule_light() -> LightingAreaInput {
    LightingAreaInput {
        origin: [-1.0, 0.0, 2.0, 0.0],
        vector_a: [1.0, 0.0, 2.0, 0.0],
        radiance: [1.0; 4],
        shape: [0.4, 0.0, 0.0, 0.0],
        shape_kind: [2, 1, 0, 0],
        ..Default::default()
    }
}

fn area_scene(light: LightingAreaInput) -> ExtractedLightingInputs {
    let mut input = ExtractedLightingInputs::default();
    input.areas = vec![light];
    input
}

fn area_hit(light: LightingAreaInput) -> [f32; 3] {
    let input = area_scene(light);
    gi_incident_diffuse_radiance(
        [1.0; 3],
        [0.0; 3],
        [0.0, 0.0, 1.0],
        &NativeGiIncidentLighting::Analytic(&input),
    )
    .expect("the analytic area rig is a valid incident publication")
}

/// Areas use one fixed 28-word record per emitter and their own mode, so the
/// evaluator can tell a publication with emitters from one without.
#[test]
fn incident_area_suffix_publishes_one_fixed_record_per_emitter() {
    let plain = scene();
    let mut with_area = scene();
    with_area.areas.push(rect_light());

    let mut plain_packed = Vec::new();
    NativeGiIncidentLighting::Analytic(&plain)
        .append(&mut plain_packed)
        .unwrap();
    let mut packed = Vec::new();
    NativeGiIncidentLighting::Analytic(&with_area)
        .append(&mut packed)
        .unwrap();

    // `[MAGIC, mode, directional, punctual, area, 0, 0, 0]`: the presence of an
    // emitter is the only difference between the two modes.
    assert_eq!(&plain_packed[..5], &[incident_lighting::MAGIC, 1, 2, 2, 0]);
    assert_eq!(&packed[..5], &[incident_lighting::MAGIC, 3, 2, 2, 1]);
    assert_eq!(&packed[5..8], &[0, 0, 0]);
    assert_eq!(
        packed.len(),
        incident_lighting::suffix_words(2, 2, 1),
        "the append length must be the published layout"
    );
    assert_eq!(packed.len(), plain_packed.len() + 28);
    // Everything before the area record is byte-identical to the area-less
    // publication, so adding an emitter cannot move a directional or punctual.
    assert_eq!(&packed[8..plain_packed.len()], &plain_packed[8..]);

    // `LightingAreaInput` order: origin, vector_a, vector_b, vector_c,
    // radiance, shape, shape_kind.
    let base = plain_packed.len();
    assert_eq!(packed[base + 2], 2.0f32.to_bits());
    assert_eq!(packed[base + 6], (-1.0f32).to_bits());
    assert_eq!(packed[base + 8], 1.0f32.to_bits());
    assert_eq!(packed[base + 13], 1.0f32.to_bits());
    assert_eq!(packed[base + 16], core::f32::consts::PI.to_bits());
    assert_eq!(packed[base + 20], 0.5f32.to_bits());
    assert_eq!(packed[base + 21], 0.5f32.to_bits());
    assert_eq!(packed[base + 24], 0);
    assert_eq!(packed[base + 25], 1);
    assert_eq!(&packed[base + 26..base + 28], &[0, 0]);
}

/// The evaluator config and the packed header must name the same publication
/// class, and an area-free publication must keep the historical mode-1 bytes.
/// This is the regression guard for "no area emitters is bit-identical": the
/// capability word is the only difference, and no directional or punctual row
/// moves when it is set.
#[test]
fn incident_mode_names_exactly_the_published_area_capability() {
    use NativeGiIncidentLighting as Source;
    let area_free = scene();
    assert_eq!(Source::Unavailable.mode(), 0);
    assert_eq!(Source::Analytic(&area_free).mode(), 1);
    let mut with_area = scene();
    with_area.areas.push(rect_light());
    assert_eq!(Source::Analytic(&with_area).mode(), 3);

    let mut plain = Vec::new();
    Source::Analytic(&area_free).append(&mut plain).unwrap();
    assert_eq!(&plain[..5], &[incident_lighting::MAGIC, 1, 2, 2, 0]);
    assert_eq!(plain.len(), incident_lighting::suffix_words(2, 2, 0));

    let mut packed = Vec::new();
    Source::Analytic(&with_area).append(&mut packed).unwrap();
    assert_eq!(&packed[..5], &[incident_lighting::MAGIC, 3, 2, 2, 1]);
    assert_eq!(&packed[8..plain.len()], &plain[8..]);
    assert_eq!(packed.len(), plain.len() + 28);
}

/// D1: the CPU oracle integrates the composite lane's four-sample quadrature.
/// Every expectation below is analytic, not a copy of the implementation.
#[test]
fn incident_area_quadrature_matches_analytic_emitters() {
    // Rectangle: `albedo * 4/r⁴` with `r⁴ = (25/6)²`.
    let rect = area_hit(rect_light());
    for (channel, value) in rect.iter().enumerate() {
        assert!(
            (value - 144.0 / 625.0).abs() <= 1.0e-6,
            "rect channel {channel}: {value} != 144/625"
        );
    }
    // A rectangle that propagates away from the hit point has a zero source
    // cosine, so it contributes nothing rather than a negative lobe.
    let mut backwards = rect_light();
    backwards.vector_a = [0.0, 0.0, 1.0, 0.0];
    assert_eq!(area_hit(backwards), [0.0; 3]);
    // Disk: `measure = πr²` and every sample sits at `|p|² = 4.0625`, so the
    // response is `albedo * π/r⁴ / π = albedo/r⁴`.
    let disk = area_hit(disk_light());
    let r4 = 4.0625f32 * 4.0625f32;
    for (channel, value) in disk.iter().enumerate() {
        assert!(
            (value - 1.0 / r4).abs() <= 1.0e-6,
            "disk channel {channel}: {value} != 1/{r4}"
        );
    }
    // Capsule A(-1,0,2) -> B(1,0,2) with r = 0.4, `measure = 2.24π`. Only the
    // first sample faces the receiver: p = (-0.75, 0, 1.6), |p|² = 3.1225, the
    // receiver cosine is `1.6/|p| = 0.905455`, the source cosine is
    // `dot(normalize(p - (0,0,2)), -p/|p|) = 0.0516167` and the response is
    // `0.56 * 0.0516167 * 0.905455 / 3.1225 = 0.008378878`. The other three
    // samples face away from the receiver.
    let capsule = area_hit(capsule_light());
    for (channel, value) in capsule.iter().enumerate() {
        assert!(
            (value - 0.008378878).abs() <= 1.0e-6,
            "capsule channel {channel}: {value} != 0.008378878"
        );
    }
}

/// Light-count/value edits within an allocation reuse the actual pipeline,
/// execution binding and buffer. Old allocator tail words are not live rows.
#[test]
fn incident_light_edits_reuse_the_prepared_execution_allocation_and_binding() {
    let (device, queue) = descriptor_device();
    let mut pass = LightingTraceGpu::new(device.clone());
    let (scene, ray, _) = candidate_fixture();
    let buffer = device.create_buffer(&BufferDescriptor::new(
        4096,
        BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    ));
    let mut input = ExtractedLightingInputs::default();
    let mut previous = None;
    for count in [0, 1, 0, 1, 1] {
        input
            .directionals
            .resize(count, LightingDirectionalInput::default());
        if count != 0 {
            input.directionals[0].illuminance[0] += 0.25;
        }
        let evaluator = NativeGiMaterialEvaluatorInput {
            frame_owner: None,
            incident_lighting: NativeGiIncidentLighting::Analytic(&input),
            config: NativeGiMaterialEvaluatorConfig {
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                lighting_mode: 1,
                material_epoch_low: 23,
                execution_table_version: 1,
                material_header_count: 1,
                parameter_word_count: 1,
                texture_row_count: 1,
                execution_plan_count: 1,
                execution_program_count: 1,
                ..NativeGiMaterialEvaluatorConfig::empty()
            },
            material_headers: TraceGraphBuffer {
                id: buffer,
                size_bytes: size_of::<prism_render_material::GpuMaterialHeader>() as u64,
            },
            material_parameters: TraceGraphBuffer {
                id: buffer,
                size_bytes: 4,
            },
            material_texture_rows: TraceGraphBuffer {
                id: buffer,
                size_bytes: size_of::<prism_render_material::GpuMaterialTexture>() as u64,
            },
            execution_plans: TraceGraphBuffer {
                id: buffer,
                size_bytes: 32,
            },
            execution_programs: TraceGraphBuffer {
                id: buffer,
                size_bytes: 20,
            },
            execution_plan_rows: Arc::new(vec![[0, u32::MAX, 0, 0, 0, 0, 0, u32::MAX]]),
            execution_program_rows: Arc::new(vec![[0, 0, 1, 0, 0]]),
            registered_response_wgsl: Arc::from(""),
            vt: None,
            direct_textures: None,
            lobe_sample_budget: Some(TraceGraphBuffer {
                id: buffer,
                size_bytes: 32,
            }),
            camera_view: None,
            frame_shadow: None,
            shadow_atlas: None,
            shadow_sampler: None,
        };
        let _recorder = pass
            .prepare_graph_with_material_evaluator(
                &queue,
                &BorrowedPackedTraceScene::from(&scene),
                &[ray],
                buffer,
                4096,
                None,
                Some(evaluator),
                None,
            )
            .unwrap();
        let identity = (
            pass.evaluator_pipeline,
            pass.upload.evaluator_execution_bind_group.unwrap(),
        );
        if let Some(previous) = previous {
            assert_eq!(identity, previous);
        }
        previous = Some(identity);
        assert_eq!(pass.packed_execution_table.len(), 13 + 24 + count * 8);
    }
    drop(pass);
    device.destroy_buffer(buffer);
    assert_eq!(device.inner.live_resource_count(), 0);
}

fn material() -> prism_render_material::GpuSurfaceParameters {
    prism_render_material::GpuSurfaceParameters {
        base_color: [0.3, 0.5, 0.7, 1.0],
        specular_roughness: 0.45,
        emission_color: [0.1, 0.2, 0.3, 1.0],
        emission_luminance: 0.2,
        ..Default::default()
    }
}

fn frame() -> ShadingFrame {
    ShadingFrame {
        normal: [0.0, 0.0, 1.0],
        view: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        bitangent: [0.0, 1.0, 0.0],
    }
}

fn expected(input: &ExtractedLightingInputs, arm: Arm) -> Vec<[f32; 3]> {
    let surface = prism_render_shading::surface_sample_from_parameters(&material());
    (0..3)
        .map(|index| {
            let mut rgb = surface.emissive;
            for light in cpu_samples(input, [index as f32 * 3.0, 0.0, -1.0]) {
                let value = match arm {
                    Arm::Registered => light.illuminance.map(|v| v * light.visibility),
                    Arm::Lit => {
                        let pre = prism_render_shading::principled_pre(&surface, &frame());
                        let c =
                            prism_render_shading::evaluate_principled_direct_channels_with_budget(
                                surface,
                                frame(),
                                light,
                                &pre,
                                &prism_render_shading::LobeSampleBudget::default(),
                            );
                        core::array::from_fn(|i| c.direct[i] + c.transmission[i])
                    }
                    Arm::Npr => {
                        let p = input.stylized;
                        let style = prism_render_shading::StylizedParams {
                            bands: p.bands,
                            wrap: p.wrap,
                            ramp_softness: p.ramp_softness,
                            shadow_threshold: p.shadow_threshold,
                            shadow_softness: p.shadow_softness,
                            specular_intensity: p.specular_intensity,
                            specular_threshold: p.specular_threshold,
                            specular_softness: p.specular_softness,
                            specular_color: p.specular_color,
                            rim_intensity: p.rim_intensity,
                            rim_color: p.rim_color,
                            rim_power: p.rim_power,
                        };
                        let mut sample = surface;
                        sample.emissive = [0.0; 3];
                        prism_render_shading::evaluate_stylized_direct(
                            sample,
                            frame(),
                            light,
                            &style,
                        )
                    }
                };
                for c in 0..3 {
                    rgb[c] += value[c];
                }
            }
            rgb
        })
        .collect()
}

fn run_scene(arm: Arm) {
    let body="var rgb=vec3<f32>(0.0);for(var i=0u;i<lighting.directional_count+lighting.punctual_count;i++){let light=registered_light(lighting,i);if light.valid!=0.0 {rgb+=light.illuminance*light.visibility;}}return RegisteredResponse(rgb,vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),surface.sample.emissive,1.0);";
    let link = prism_render_material::response_source::linked_registered_response_wgsl(&[
        prism_render_material::response_source::RegisteredResponseSource::new(
            23,
            vec![body.into(); 3],
        ),
    ]);
    for input in [scene(), ExtractedLightingInputs::default()] {
        let expected = expected(&input, arm);
        if input.directionals.is_empty() {
            assert_eq!(
                expected,
                vec![prism_render_shading::surface_sample_from_parameters(&material()).emissive; 3]
            );
        }
        run_hardware_material_evaluator_geometry_probe(
            material(),
            1 << prism_render_material::ClosureKind::Emission as u32,
            link.clone(),
            &expected,
            false,
            None,
            None,
            None,
            Some(SceneProbe {
                inputs: &input,
                arm,
                corruption: None,
                coverage: None,
            }),
        );
    }
}

/// Multiple colored light types, real distance and visibility affect builtin
/// OpenPBR; zero lights must leave emission alone, not invent a white probe.
#[test]
fn hardware_scene_lights_drive_builtin_openpbr_and_leave_dark_scene_emission() {
    run_scene(Arm::Lit);
}

/// Registered programs see the same per-hit directions/units and empty scene.
#[test]
fn hardware_scene_lights_drive_registered_programs() {
    run_scene(Arm::Registered);
}

/// NPR consumes the frame's actual controls as well as actual light colors.
#[test]
fn hardware_scene_lights_drive_npr_with_published_style_controls() {
    run_scene(Arm::Npr);
}

/// D2: the stylized branch integrates the same four-sample area quadrature as
/// the OpenPBR branch. Without it a stylized material would be strictly darker
/// than a physical one on the exact same publication — the energy hole this
/// branch used to have. `bands = 4` keeps every sample's band fraction at
/// 0.01/0.19..0.21/0.91, outside the softstep window, so the expectation can
/// never straddle a band boundary and the comparison is meaningful.
#[test]
fn hardware_npr_area_emitters_match_the_stylized_oracle() {
    let mut input = ExtractedLightingInputs::default();
    input.stylized = scene().stylized;
    input.stylized.bands = 4;
    input.areas = vec![rect_light()];
    let expected = expected(&input, Arm::Npr);
    assert!(
        expected.iter().all(|rgb| rgb.iter().any(|v| *v > 1.0e-3)),
        "the stylized expectation must actually carry the area emitter"
    );
    let candidates = run_hardware_material_evaluator_geometry_probe(
        material(),
        1 << prism_render_material::ClosureKind::Emission as u32,
        String::new(),
        &expected,
        false,
        None,
        None,
        None,
        Some(SceneProbe {
            inputs: &input,
            arm: Arm::Npr,
            corruption: None,
            coverage: None,
        }),
    );
    // The stylized branch must carry the published emitter, not merely be
    // finite: require the quadrature to agree with the CPU stylized oracle
    // well inside the probe's generic 2e-3 budget.
    let mut worst = 0.0f32;
    for (index, candidate) in candidates.iter().enumerate() {
        for channel in 0..3 {
            worst = worst.max((candidate.radiance[channel] - expected[index][channel]).abs());
        }
    }
    assert!(
        worst <= 1.0e-6,
        "stylized area quadrature worst delta {worst} exceeds 5e-4"
    );
}

/// D1: a registered program reads the published area rows through
/// `registered_area`. The body sums `radiance * intensity * half extents`, so
/// it only matches when the row offsets, the 28-word stride and the field
/// mapping are the published ones; a single misplaced word changes the sum.
/// One past the published count must return the invalid record (all words zero,
/// `shape == 0xffffffff`), so an out-of-range read contributes nothing instead
/// of reaching a neighboring row.
#[test]
fn hardware_registered_programs_read_published_area_rows() {
    let mut second = rect_light();
    second.origin = [1.0, 0.0, 3.0, 0.0];
    second.radiance = [0.25, 0.5, 1.0, 2.0];
    second.shape = [0.3, 0.7, 0.0, 0.0];
    let mut input = ExtractedLightingInputs::default();
    input.areas = vec![rect_light(), second];
    let body = "var rgb=vec3<f32>(0.0);\
for(var i=0u;i<lighting.area_count;i++){\
let a=registered_area(lighting,i);\
rgb+=vec3<f32>(a.color_x,a.color_y,a.color_z)*a.intensity*(a.half_width*a.half_height);}\
let past=registered_area(lighting,lighting.area_count);\
if past.shape!=0xffffffffu||past.intensity!=0.0||past.half_width!=0.0 {rgb+=vec3<f32>(1.0e6);}\
return RegisteredResponse(rgb,vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),surface.sample.emissive,1.0);";
    let link = prism_render_material::response_source::linked_registered_response_wgsl(&[
        prism_render_material::response_source::RegisteredResponseSource::new(
            23,
            vec![body.into(); 3],
        ),
    ]);
    let emissive = prism_render_shading::surface_sample_from_parameters(&material()).emissive;
    // An area-free publication must leave the response at the emission value:
    // no row is published and the accessor still answers with the invalid
    // record, never with a NaN or a neighboring row.
    for scene_input in [input, ExtractedLightingInputs::default()] {
        let gain: [f32; 3] = core::array::from_fn(|channel| {
            scene_input
                .areas
                .iter()
                .map(|light| {
                    light.radiance[channel] * light.radiance[3] * light.shape[0] * light.shape[1]
                })
                .sum()
        });
        let expected = vec![core::array::from_fn(|c| emissive[c] + gain[c]); 3];
        let candidates = run_hardware_material_evaluator_geometry_probe(
            material(),
            1 << prism_render_material::ClosureKind::Emission as u32,
            link.clone(),
            &expected,
            false,
            None,
            None,
            None,
            Some(SceneProbe {
                inputs: &scene_input,
                arm: Arm::Registered,
                corruption: None,
                coverage: None,
            }),
        );
        // The published record is read, not approximated: the program only
        // reads and multiplies row fields, so the hardware result must match
        // the analytic sum far below the probe's generic 2e-3 budget.
        for (index, candidate) in candidates.iter().enumerate() {
            for channel in 0..3 {
                let delta = (candidate.radiance[channel] - expected[index][channel]).abs();
                assert!(
                    delta <= 1.0e-6,
                    "variant {index} channel {channel}: area row delta {delta} exceeds one f32 ulp scale"
                );
            }
        }
    }
}

/// Runtime layer fields and textures are integrated per incident direction,
/// including point-light directions that differ between secondary hits.
#[test]
fn hardware_scene_lights_drive_textured_runtime_layers_and_parameter_blends() {
    let input = scene();
    directional_layered_tests::run_layered_probe_with_scene(
        true,
        true,
        false,
        false,
        false,
        Some(&input),
    );
    directional_layered_tests::run_layered_probe_with_scene(
        true,
        true,
        false,
        false,
        true,
        Some(&input),
    );
}

/// Tamper after CPU validation/upload: the GPU must reject bad suffix magic,
/// mode, extent, values and padding, not authorize a white-light fallback.
#[test]
fn hardware_corrupt_incident_publications_clear_evaluation_and_candidates() {
    let input = scene();
    for corruption in [
        // magic, mode, directional count, area count past the packed tail
        (0, 0),
        (1, 2),
        (2, 1025),
        (4, 1),
        // reserved header words must stay zero
        (5, 1),
        (6, 1),
        // stylized.wrap is the first scalar after the band count
        (9, (-0.1f32).to_bits()),
        // first directional illuminance and its reserved word
        (28, f32::NAN.to_bits()),
        (31, 1),
    ] {
        run_hardware_material_evaluator_geometry_probe(
            material(),
            1 << prism_render_material::ClosureKind::Emission as u32,
            String::new(),
            &[[0.0; 3]],
            false,
            None,
            None,
            None,
            Some(SceneProbe {
                inputs: &input,
                arm: Arm::Lit,
                corruption: Some(corruption),
                coverage: None,
            }),
        );
    }
}

/// One triangle per variant at `z = -1` with a ray from `(3i, 0, 0)` along
/// `-z`, so every hit is exactly `(3i, 0, -1)` with the shading normal
/// `(0, 0, 1)` the evaluator probe uploads.
fn hit_point_oracle_rig(
    count: usize,
) -> (
    PackedTraceScene,
    Vec<TraceRay>,
    Vec<TraceHit>,
    Vec<LightingSurfaceInput>,
    Vec<u64>,
) {
    use prism_render_architecture::ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };

    // Mirror of the evaluator probe geometry: one triangle per variant at
    // z = -1, ray from (3i, 0, 0) along -z, so every hit is exactly (3i, 0, -1).
    let triangles: Vec<_> = (0..count)
        .map(|index| {
            let x = index as f32 * 3.0;
            Triangle::new(
                [x - 0.8, -0.8, -1.0],
                [x + 0.8, -0.8, -1.0],
                [x, 0.8, -1.0],
                100 + index as u32,
            )
        })
        .collect();
    let bvh = Bvh::build(&triangles);
    let attributes: Vec<_> = bvh
        .primitives()
        .iter()
        .map(|triangle| {
            let index = (triangle.primitive - 100) as usize;
            RayHitAttributeRecord::new(
                RayHitIdentity::new(1, triangle.primitive, 7 + index as u32).with_material_proof(
                    index as u32,
                    11,
                    23,
                    [index as u32, index as u32, 0, index as u32, 0],
                ),
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )
        })
        .collect();
    let packed = GpuBvhBuffers::from_bvh(&bvh)
        .with_hit_attributes(attributes)
        .expect("oracle probe attributes match packed triangles");
    let scene = PackedTraceScene::from(&packed);

    let mut rays = Vec::with_capacity(count);
    let mut hits = Vec::with_capacity(count);
    let mut surfaces = Vec::with_capacity(count);
    let mut stable_ids = Vec::with_capacity(count);
    for index in 0..count {
        let x = index as f32 * 3.0;
        let attributes = scene
            .hit_attributes()
            .expect("oracle probe publishes hit attributes")[index]
            .interpolate(0.25, 0.5)
            .expect("oracle probe attributes interpolate");
        rays.push(TraceRay {
            origin: [x, 0.0, 0.0],
            t_min: 0.001,
            direction: [0.0, 0.0, -1.0],
            t_max: 10.0,
            direction_pdf: 1.0,
            selection_u01: 0.5,
            differentials: None,
        });
        hits.push(TraceHit {
            hit: true,
            primitive: 100 + index as u32,
            triangle_index: index as u32,
            instance_id: attributes.identity.instance_id,
            geometry_id: attributes.identity.geometry_id,
            material_index: attributes.identity.material_index,
            material_generation: attributes.identity.material_generation,
            material_revision: attributes.identity.material_revision,
            material_epoch: attributes.identity.material_epoch,
            execution_binding: attributes.identity.execution_binding,
            uv: attributes.uv,
            shading_normal: attributes.shading_normal,
            position: [x, 0.0, -1.0],
            geometry_normal: [0.0, 0.0, 1.0],
            uv_differentials: None,
            tangent: attributes.tangent,
            t: 1.0,
            // Barycentrics of the axis-aligned (3i, 0, -1) hit, not 0.5/0.5:
            // a=(3i-0.8,-0.8,-1), b=(3i+0.8,-0.8,-1), c=(3i,0.8,-1).
            u: 0.25,
            v: 0.5,
        });
        // Exactly the primary-surface row the evaluator probe uploads.
        surfaces.push(LightingSurfaceInput {
            position: [0.0; 3],
            normal: [0.0, 0.0, -1.0],
            albedo: [1.0; 3],
            ambient: [0.0; 3],
        });
        stable_ids.push(42);
    }
    (scene, rays, hits, surfaces, stable_ids)
}

/// Real hit evaluation must apply the same material-class and dissolve cut
/// as raster; a rejected hit must not publish radiance or a valid candidate.
#[test]
fn hardware_material_coverage_rejects_masked_and_dissolved_secondary_responses() {
    use prism_render_material::MaterialRenderClass::*;
    let input = scene();
    for (class, alpha, opacity, dissolve, cutoff) in [
        (Masked, 0.49, 1.0, 0.0, 0.5),
        (Masked, 0.5, 1.0, 0.0, 0.5),
        (MaskedTwoSided, 0.8, 0.5, 0.0, 0.5),
        (Opaque, 0.0, 0.0, 0.0, 0.5),
        (Opaque, 1.0, 1.0, 1.0, 0.0),
        (Masked, 1.0, 1.0, 1.0, 0.0),
        (Masked, 1.0, 1.0, f32::NAN, 0.5),
    ] {
        let mut surface = material();
        surface.base_color[3] = alpha;
        surface.geometry_opacity = opacity;
        surface.alpha_cutoff = cutoff;
        let coverage = prism_render_shading::evaluate_material_coverage(
            class, alpha, opacity, 1.0, cutoff, dissolve, [0.25, 0.5],
        );
        let visibility = match coverage {
            None => -1.0,
            Some(sample) if sample.coverage == 0.0 => 0.0,
            Some(_) => 1.0,
        };
        let expected = expected(&input, Arm::Lit);
        run_hardware_material_evaluator_geometry_probe(
            surface,
            1 << prism_render_material::ClosureKind::Emission as u32,
            String::new(), &expected, false, None, None, None,
            Some(SceneProbe {
                inputs: &input, arm: Arm::Lit, corruption: None,
                coverage: Some(CoverageProbe { render_class: class as u32, dissolve, visibility }),
            }),
        );
    }
}

/// D2: the GPU candidate radiance must equal the CPU oracle that integrates the
/// same analytic lights at the hit point. A diffuse-only material removes the
/// dielectric specular lobe, so the oracle's Lambert integrand *is* the whole
/// GPU response instead of only its diffuse part.
#[test]
fn hardware_hit_point_direct_term_matches_the_cpu_oracle() {
    // Lambert only: no specular/metal/coat/fuzz/subsurface/transmission lobe and
    // no emission, so `direct` is exactly `base_color / PI * E * cos`.
    let surface = prism_render_material::GpuSurfaceParameters {
        base_color: [0.3, 0.5, 0.7, 1.0],
        base_weight: 1.0,
        base_metalness: 0.0,
        base_diffuse_roughness: 0.0,
        specular_weight: 0.0,
        specular_roughness: 1.0,
        emission_color: [0.0; 4],
        emission_luminance: 0.0,
        coat_weight: 0.0,
        fuzz_weight: 0.0,
        subsurface_weight: 0.0,
        transmission_weight: 0.0,
        thin_film_weight: 0.0,
        ..Default::default()
    };
    let lighting_inputs = scene();
    let count = 3usize;

    let (scene, rays, hits, surfaces, stable_ids) = hit_point_oracle_rig(count);

    let hit_albedo: Vec<[f32; 3]> = (0..count)
        .map(|_| {
            [
                surface.base_color[0],
                surface.base_color[1],
                surface.base_color[2],
            ]
        })
        .collect();
    let emission = vec![[0.0f32; 3]; count];
    let oracle = build_gi_candidates_reference_with_incident(
        &scene,
        &rays,
        &hits,
        &surfaces,
        &stable_ids,
        0,
        &emission,
        &GiHitIncident {
            albedo: &hit_albedo,
            lighting: NativeGiIncidentLighting::Analytic(&lighting_inputs),
        },
    )
    .expect("the oracle accepts the probe scene");
    let expected: Vec<[f32; 3]> = oracle.iter().map(|batch| batch[0].radiance).collect();

    let candidates = run_hardware_material_evaluator_geometry_probe(
        surface,
        1 << prism_render_material::ClosureKind::Emission as u32,
        String::new(),
        &expected,
        false,
        None,
        None,
        None,
        Some(SceneProbe {
            inputs: &lighting_inputs,
            arm: Arm::Lit,
            corruption: None,
            coverage: None,
        }),
    );
    assert_eq!(candidates.len(), count);
    // Hardware vs the product's own CPU OpenPBR evaluation of the same
    // diffuse-only material, frame and light samples: this is the D2 claim.
    let cpu_surface = prism_render_shading::surface_sample_from_parameters(&surface);
    let mut worst_hardware = 0.0f32;
    let mut worst_oracle = 0.0f32;
    for (index, (candidate, expected)) in candidates.iter().zip(expected.iter()).enumerate() {
        let mut cpu = [0.0f32; 3];
        for light in cpu_samples(&lighting_inputs, [index as f32 * 3.0, 0.0, -1.0]) {
            let pre = prism_render_shading::principled_pre(&cpu_surface, &frame());
            let channels = prism_render_shading::evaluate_principled_direct_channels_with_budget(
                cpu_surface,
                frame(),
                light,
                &pre,
                &prism_render_shading::LobeSampleBudget::default(),
            );
            for c in 0..3 {
                cpu[c] += channels.direct[c] + channels.transmission[c];
            }
        }
        assert_eq!(candidate.visibility, 1.0, "candidate {index} must be valid");
        let mut offset = [0.0f32; 3];
        for c in 0..3 {
            // A dark channel has no relative error to measure; the oracle must
            // stay lit on all three here so the comparison is meaningful.
            assert!(
                expected[c] > 1.0e-3,
                "oracle {index}/{c} must be lit, got {}",
                expected[c]
            );
            let hardware = (candidate.radiance[c] - cpu[c]).abs() / cpu[c];
            worst_hardware = worst_hardware.max(hardware);
            assert!(
                hardware <= 1.0e-4,
                "candidate {index}/{c}: {} vs CPU OpenPBR {} (relative {hardware:e})",
                candidate.radiance[c],
                cpu[c]
            );
            // The plain-Lambert oracle differs from OpenPBR's base diffuse by a
            // white albedo offset: `cpu == (albedo + offset) * E / PI`, so
            // `(cpu - oracle) / oracle * albedo` recovers that offset per
            // channel. OpenPBR's base diffuse is Lambert plus an
            // angle-dependent term that survives `specular_weight = 0`, which
            // is why the oracle cannot match it inside 1e-4.
            let oracle = (cpu[c] - expected[c]).abs() / expected[c];
            worst_oracle = worst_oracle.max(oracle);
            offset[c] = (cpu[c] - expected[c]) / expected[c] * surface.base_color[c];
            assert!(
                oracle <= 3.0e-3,
                "oracle {index}/{c}: {oracle:e} from CPU OpenPBR exceeds the \
                 documented base-diffuse offset budget"
            );
        }
        let lo = offset.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = offset.iter().cloned().fold(0.0f32, f32::max);
        assert!(
            lo > 5.0e-4 && hi < 1.0e-3 && hi / lo < 1.05,
            "hit {index}: the oracle gap must be one white albedo offset, got {offset:?}"
        );
    }
    eprintln!(
        "D2: hardware vs CPU OpenPBR worst {worst_hardware:e}; \
         plain-Lambert oracle vs OpenPBR worst {worst_oracle:e} (documented offset)"
    );
}

/// D2 for emitters: an area light published into the incident suffix must land
/// on the hardware hit point with exactly the energy the composite lane applies,
/// i.e. the packed four-sample quadrature times OpenPBR's diffuse response. The
/// emitter sits two units in front of the triangle hit at `(0, 0, -1)`, whose
/// shading normal is `(0, 0, 1)`, so the closed form from D1 applies unchanged.
#[test]
fn hardware_area_hit_point_direct_term_matches_the_cpu_oracle() {
    let surface = prism_render_material::GpuSurfaceParameters {
        base_color: [0.3, 0.5, 0.7, 1.0],
        base_weight: 1.0,
        base_metalness: 0.0,
        base_diffuse_roughness: 0.0,
        specular_weight: 0.0,
        specular_roughness: 1.0,
        emission_color: [0.0; 4],
        emission_luminance: 0.0,
        coat_weight: 0.0,
        fuzz_weight: 0.0,
        subsurface_weight: 0.0,
        transmission_weight: 0.0,
        thin_film_weight: 0.0,
        ..Default::default()
    };
    // `rect_light()` sits at `z = 2` for a receiver at the origin; the probe
    // hit is at `(0, 0, -1)`, so move the emitter to `z = 1` to keep the same
    // two-unit rig the D1 closed form is written for.
    let mut emitter = rect_light();
    emitter.origin = [0.0, 0.0, 1.0, 0.0];
    let mut lighting_inputs = ExtractedLightingInputs::default();
    lighting_inputs.areas = vec![emitter];
    let count = 1usize;

    let (scene, rays, hits, surfaces, stable_ids) = hit_point_oracle_rig(count);
    let hit_albedo: Vec<[f32; 3]> = (0..count)
        .map(|_| {
            [
                surface.base_color[0],
                surface.base_color[1],
                surface.base_color[2],
            ]
        })
        .collect();
    let emission = vec![[0.0f32; 3]; count];
    let oracle = build_gi_candidates_reference_with_incident(
        &scene,
        &rays,
        &hits,
        &surfaces,
        &stable_ids,
        0,
        &emission,
        &GiHitIncident {
            albedo: &hit_albedo,
            lighting: NativeGiIncidentLighting::Analytic(&lighting_inputs),
        },
    )
    .expect("the oracle accepts an area-only scene");
    let expected: Vec<[f32; 3]> = oracle.iter().map(|batch| batch[0].radiance).collect();

    // The oracle must be the D1 closed form at this hit point, not merely some
    // positive number, or the hardware comparison below proves nothing.
    for c in 0..3 {
        let closed_form = surface.base_color[c] * 144.0 / 625.0;
        assert!(
            (expected[0][c] - closed_form).abs() <= 1.0e-6,
            "oracle {c}: {} != albedo*144/625 = {closed_form}",
            expected[0][c]
        );
    }

    let candidates = run_hardware_material_evaluator_geometry_probe(
        surface,
        1 << prism_render_material::ClosureKind::Emission as u32,
        String::new(),
        &expected,
        false,
        None,
        None,
        None,
        Some(SceneProbe {
            inputs: &lighting_inputs,
            arm: Arm::Lit,
            corruption: None,
            coverage: None,
        }),
    );
    assert_eq!(candidates.len(), count);

    let cpu_surface = prism_render_shading::surface_sample_from_parameters(&surface);
    let mut cpu = [0.0f32; 3];
    for light in cpu_samples(&lighting_inputs, [0.0, 0.0, -1.0]) {
        let pre = prism_render_shading::principled_pre(&cpu_surface, &frame());
        let channels = prism_render_shading::evaluate_principled_direct_channels_with_budget(
            cpu_surface,
            frame(),
            light,
            &pre,
            &prism_render_shading::LobeSampleBudget::default(),
        );
        for c in 0..3 {
            cpu[c] += channels.direct[c] + channels.transmission[c];
        }
    }
    assert_eq!(candidates[0].visibility, 1.0, "the area hit must be valid");
    let mut worst_hardware = 0.0f32;
    let mut worst_oracle = 0.0f32;
    for c in 0..3 {
        assert!(cpu[c] > 1.0e-3, "CPU channel {c} must be lit, got {}", cpu[c]);
        let hardware = (candidates[0].radiance[c] - cpu[c]).abs() / cpu[c];
        worst_hardware = worst_hardware.max(hardware);
        assert!(
            hardware <= 1.0e-4,
            "candidate {c}: {} vs CPU OpenPBR {} (relative {hardware:e})",
            candidates[0].radiance[c],
            cpu[c]
        );
        // Same documented gap as the analytic-light D2: OpenPBR's base diffuse
        // is Lambert plus an angle-dependent term that survives
        // `specular_weight = 0`, so the plain-Lambert oracle cannot match it
        // inside 1e-4.
        // The quadrature samples arrive at `cos ~ 0.49`, where OpenPBR's
        // angle-dependent diffuse term is larger than on the analytic rig
        // (5e-4..1e-3 there), so this budget is wider on purpose.
        let oracle_gap = (cpu[c] - expected[0][c]).abs() / expected[0][c];
        worst_oracle = worst_oracle.max(oracle_gap);
        assert!(
            oracle_gap <= 5.0e-3,
            "oracle {c}: {oracle_gap:e} from CPU OpenPBR exceeds the documented \
             base-diffuse offset budget"
        );
    }
    eprintln!(
        "D2 areas: hardware vs CPU OpenPBR worst {worst_hardware:e}; \
         plain-Lambert oracle vs OpenPBR worst {worst_oracle:e} (documented offset)"
    );
}

// --- Shadow block ----------------------------------------------------------
//
// The suffix's shadow block is the data layer the evaluator samples next
// stage: the frame's `ShadowUniforms` and one inverse-projection matrix per
// atlas layer, published behind the area rows and addressed only through the
// header. These tests pin the ABI itself — byte identity when no shadow is
// published, a full round trip when one is, and a named refusal for every way a
// publication can be malformed.

/// One column-major `mat4x4` per atlas layer, distinct per layer and finite.
///
/// A read-back that shifted a layer, or dropped the last one, cannot compare
/// equal to this by accident.
fn shadow_layer_matrices() -> Vec<f32> {
    (0..incident_lighting::SHADOW_MATRIX_WORDS)
        .map(|word| (word as f32 + 1.0) * 0.25)
        .collect()
}

/// The narrow shape the suffix publishes, covering all three atlas groups:
/// two spot layers at base 16, one area layer at base 24 and the point cube's
/// six faces at base 32, so the extent is the whole 38-layer atlas.
fn shadow_publication<'a>(
    uniforms: &'a [u8],
    matrices: &'a [u8],
) -> incident_lighting::ShadowPublication<'a> {
    incident_lighting::ShadowPublication {
        uniforms,
        matrices,
        layer_count: crate::shadow::SHADOW_MATRIX_COUNT as u32,
        spot_count: 2,
        spot_base_layer: 16,
        area_count: 1,
        area_base_layer: 24,
        point_cubes: 1,
        point_base_layer: 32,
    }
}

/// Header word 5 is the flag word, so a publication that carries no shadow keeps
/// it at zero and stays byte-identical to the layout published before the block
/// existed.
///
/// The expected vector below is written from that historical layout — five
/// header words, three reserved zero words, the stylized block, then one row per
/// light — and never consults the shadow helpers, so a moved row, a stray flag
/// bit or a block appended to a shadow-free publication fails here.
#[test]
fn incident_shadow_absent_publication_is_byte_identical_to_the_historical_layout() {
    let mut input = scene();
    input.areas.push(rect_light());
    let mut packed = Vec::new();
    NativeGiIncidentLighting::Analytic(&input)
        .append_with_shadow(&mut packed, None, false)
        .unwrap();

    let mut expected = Vec::new();
    expected.extend([incident_lighting::MAGIC, 3, 2, 2, 1, 0, 0, 0]);
    expected.extend_from_slice(bytemuck::cast_slice(core::slice::from_ref(&input.stylized)));
    expected.extend_from_slice(bytemuck::cast_slice(input.directionals.as_slice()));
    expected.extend_from_slice(bytemuck::cast_slice(input.punctuals.as_slice()));
    expected.extend_from_slice(bytemuck::cast_slice(input.areas.as_slice()));
    assert_eq!(
        packed, expected,
        "a shadow-free publication must keep the historical layout word for word"
    );

    // The shadow-aware entry point and the legacy one agree word for word when
    // no block is published, so the production call site does not have to move.
    let mut legacy = Vec::new();
    NativeGiIncidentLighting::Analytic(&input)
        .append(&mut legacy)
        .unwrap();
    assert_eq!(packed, legacy);
    // `[MAGIC, mode, dc, pc, ac, flags, 0, 0]` with flags clear.
    assert_eq!(&packed[5..8], &[0, 0, 0]);
    assert_eq!(packed.len(), 24 + 2 * 8 + 2 * 20 + 28);
    assert_eq!(
        incident_lighting::read_shadow_block(&packed),
        Err(incident_lighting::ShadowSuffixError::ShadowBlockAbsent)
    );
}

/// The block's two tables survive publication and read-back byte for byte, and
/// publishing it moves nothing that was already there.
#[test]
fn incident_shadow_suffix_round_trips_both_tables_byte_for_byte() {
    let frame_uniforms = crate::shadow::ShadowUniforms::disabled();
    let uniforms = bytemuck::bytes_of(&frame_uniforms);
    let matrices = shadow_layer_matrices();
    let matrix_bytes: &[u8] = bytemuck::cast_slice(&matrices);
    let publication = shadow_publication(uniforms, matrix_bytes);

    let input = scene();
    let mut packed = Vec::new();
    NativeGiIncidentLighting::Analytic(&input)
        .append_with_shadow(&mut packed, Some(&publication), false)
        .unwrap();

    let rows = incident_lighting::suffix_words(2, 2, 0);
    assert_eq!(packed[5], 1, "flag bit 0 announces the block");
    assert_eq!(packed.len(), rows + incident_lighting::SHADOW_BLOCK_WORDS);
    assert_eq!(
        packed.len(),
        incident_lighting::suffix_words_with_shadow(2, 2, 0)
    );

    // The light rows are untouched: a shadow publication only appends, and the
    // flag word is the one word in the whole suffix that may differ.
    let mut plain = Vec::new();
    NativeGiIncidentLighting::Analytic(&input)
        .append(&mut plain)
        .unwrap();
    assert_eq!(
        &packed[..incident_lighting::FLAGS_WORD],
        &plain[..incident_lighting::FLAGS_WORD]
    );
    assert_eq!(
        &packed[incident_lighting::FLAGS_WORD + 1..rows],
        &plain[incident_lighting::FLAGS_WORD + 1..]
    );

    let block = incident_lighting::read_shadow_block(&packed)
        .expect("a publication this module just wrote must read back");
    assert_eq!(block.layer_count, 38);
    assert_eq!(block.spot_count, 2);
    assert_eq!(block.spot_base_layer, 16);
    assert_eq!(block.area_count, 1);
    assert_eq!(block.area_base_layer, 24);
    assert_eq!(block.point_cubes, 1);
    assert_eq!(block.point_base_layer, 32);
    // Both tables, byte for byte: the uniform block and every layer matrix.
    assert_eq!(block.uniform_bytes().as_slice(), uniforms);
    assert_eq!(block.matrix_bytes().as_slice(), matrix_bytes);
    assert_eq!(
        block.uniforms.len(),
        incident_lighting::SHADOW_UNIFORM_WORDS,
        "the reader must hand back the whole uniform block"
    );
    assert_eq!(block.matrices.len(), incident_lighting::SHADOW_MATRIX_WORDS);
    // Column-major, by layer: layer 7 word 5 is the element the producer wrote.
    let element = 7 * incident_lighting::SHADOW_MATRIX_WORDS_PER_LAYER + 5;
    assert_eq!(block.matrices[element], matrices[element].to_bits());
}

/// Every malformed publication fails closed, by name, before it can append.
#[test]
fn incident_shadow_suffix_refuses_malformed_publications_by_name() {
    use incident_lighting::{ShadowLayerGroup, ShadowSuffixError};

    let frame_uniforms = crate::shadow::ShadowUniforms::disabled();
    let uniforms = bytemuck::bytes_of(&frame_uniforms);
    let matrices = shadow_layer_matrices();
    let matrix_bytes: &[u8] = bytemuck::cast_slice(&matrices);
    let good = shadow_publication(uniforms, matrix_bytes);
    assert_eq!(good.validate(), Ok(()), "the fixture must be publishable");

    // Wrong table lengths: the block has one fixed size, so a short or long
    // table is a different ABI rather than something to pad.
    let short_uniforms = shadow_publication(&uniforms[..uniforms.len() - 4], matrix_bytes);
    assert_eq!(
        short_uniforms.validate(),
        Err(ShadowSuffixError::UniformBytes {
            bytes: uniforms.len() - 4
        })
    );
    let short_matrices = shadow_publication(uniforms, &matrix_bytes[..matrix_bytes.len() - 4]);
    assert_eq!(
        short_matrices.validate(),
        Err(ShadowSuffixError::MatrixBytes {
            bytes: matrix_bytes.len() - 4
        })
    );

    // `base + count` past the atlas is refused for each group, including the
    // point cube's six faces rather than its one cube.
    let mut over = good;
    over.spot_base_layer = 30;
    over.spot_count = 10;
    assert_eq!(
        over.validate(),
        Err(ShadowSuffixError::LayerRange {
            group: ShadowLayerGroup::Spot,
            base: 30,
            count: 10,
            capacity: 38,
        })
    );
    let mut over = good;
    over.area_base_layer = 38;
    over.area_count = 1;
    assert_eq!(
        over.validate(),
        Err(ShadowSuffixError::LayerRange {
            group: ShadowLayerGroup::Area,
            base: 38,
            count: 1,
            capacity: 38,
        })
    );
    let mut over = good;
    over.point_base_layer = 33;
    over.point_cubes = 1;
    assert_eq!(
        over.validate(),
        Err(ShadowSuffixError::LayerRange {
            group: ShadowLayerGroup::Point,
            base: 33,
            count: 6,
            capacity: 38,
        })
    );
    let mut over = good;
    over.layer_count = 39;
    assert_eq!(
        over.validate(),
        Err(ShadowSuffixError::LayerCount {
            layer_count: 39,
            capacity: 38,
        })
    );

    // A non-finite matrix element names the layer it sits in, so a producer can
    // report which light lost its projection.
    let mut broken = matrices.clone();
    let element = 3 * incident_lighting::SHADOW_MATRIX_WORDS_PER_LAYER + 9;
    broken[element] = f32::INFINITY;
    let infinite: &[u8] = bytemuck::cast_slice(&broken);
    let non_finite = shadow_publication(uniforms, infinite);
    assert_eq!(
        non_finite.validate(),
        Err(ShadowSuffixError::NonFiniteMatrix { layer: 3 })
    );

    // Every refusal leaves the execution table untouched, and the published
    // error type stays the one the ABI already has.
    for publication in [short_uniforms, short_matrices, over, non_finite] {
        let mut packed = vec![3, 7, 9];
        assert_eq!(
            NativeGiIncidentLighting::Analytic(&scene())
                .append_with_shadow(&mut packed, Some(&publication), false),
            Err(TraceGpuError::InvalidIncidentLighting)
        );
        assert_eq!(packed, [3, 7, 9]);
    }

    // The reader refuses the same publication states, by name as well.
    let mut published = Vec::new();
    NativeGiIncidentLighting::Analytic(&scene())
        .append_with_shadow(&mut published, Some(&good), false)
        .unwrap();
    assert_eq!(
        incident_lighting::read_shadow_block(&published[..published.len() - 1]),
        Err(ShadowSuffixError::Truncated {
            published: published.len() - 1,
            needed: published.len(),
        })
    );
    assert_eq!(
        incident_lighting::read_shadow_block(
            &published[..incident_lighting::suffix_words(2, 2, 0)]
        ),
        Err(ShadowSuffixError::Truncated {
            published: incident_lighting::suffix_words(2, 2, 0),
            needed: incident_lighting::suffix_words(2, 2, 0)
                + incident_lighting::SHADOW_BLOCK_HEADER_WORDS,
        })
    );
    let mut trailing = published.clone();
    trailing.push(0);
    assert_eq!(
        incident_lighting::read_shadow_block(&trailing),
        Err(ShadowSuffixError::TrailingWords {
            published: trailing.len(),
            expected: published.len(),
        })
    );
    // A reserved flag bit is a version mismatch, never something to ignore.
    let mut flagged = published.clone();
    flagged[incident_lighting::FLAGS_WORD] |= 16;
    assert_eq!(
        incident_lighting::read_shadow_block(&flagged),
        Err(ShadowSuffixError::ReservedFlags { flags: 17 })
    );
    // The block lengths the writer stamps must match the reader's arithmetic,
    // otherwise the two halves of the ABI have drifted apart.
    let mut mis_sized = published.clone();
    let block = incident_lighting::suffix_words(2, 2, 0);
    mis_sized[block] = (incident_lighting::SHADOW_BLOCK_WORDS - 1) as u32;
    assert_eq!(
        incident_lighting::read_shadow_block(&mis_sized),
        Err(ShadowSuffixError::BlockWords {
            published: incident_lighting::SHADOW_BLOCK_WORDS - 1,
            expected: incident_lighting::SHADOW_BLOCK_WORDS,
        })
    );
}

/// The block describes its own size, so a sampler never has to measure it.
#[test]
fn incident_shadow_block_sizes_itself_from_its_header() {
    use incident_lighting::{
        SHADOW_BLOCK_HEADER_WORDS, SHADOW_BLOCK_WORDS, SHADOW_MATRIX_WORDS, SHADOW_UNIFORM_WORDS,
    };
    assert_eq!(
        SHADOW_BLOCK_WORDS,
        SHADOW_BLOCK_HEADER_WORDS + SHADOW_UNIFORM_WORDS + SHADOW_MATRIX_WORDS
    );
    assert_eq!(
        SHADOW_UNIFORM_WORDS * 4,
        crate::shadow::SHADOW_UNIFORM_BYTES
    );
    assert_eq!(SHADOW_MATRIX_WORDS, crate::shadow::SHADOW_MATRIX_COUNT * 16);
    for (directionals, punctuals, areas) in [(0, 0, 0), (2, 2, 0), (2, 2, 1), (4, 8, 8)] {
        assert_eq!(
            incident_lighting::suffix_words_with_shadow(directionals, punctuals, areas),
            incident_lighting::suffix_words(directionals, punctuals, areas) + SHADOW_BLOCK_WORDS
        );
    }

    let frame_uniforms = crate::shadow::ShadowUniforms::disabled();
    let uniforms = bytemuck::bytes_of(&frame_uniforms);
    let matrices = shadow_layer_matrices();
    let matrix_bytes: &[u8] = bytemuck::cast_slice(&matrices);
    let mut packed = Vec::new();
    NativeGiIncidentLighting::Analytic(&scene())
        .append_with_shadow(
            &mut packed,
            Some(&shadow_publication(uniforms, matrix_bytes)),
            false,
        )
        .unwrap();
    let block = incident_lighting::suffix_words(2, 2, 0);
    // `[block_words, layer_count, uniform_words, matrix_count, matrix_words, ...]`
    assert_eq!(
        &packed[block..block + 5],
        &[
            SHADOW_BLOCK_WORDS as u32,
            38,
            SHADOW_UNIFORM_WORDS as u32,
            crate::shadow::SHADOW_MATRIX_COUNT as u32,
            SHADOW_MATRIX_WORDS as u32,
        ]
    );
    // The five reserved words after the group table stay zero.
    assert_eq!(
        &packed[block + 11..block + SHADOW_BLOCK_HEADER_WORDS],
        &[0; 5]
    );
    // Stamped size, declared size and actual size all agree.
    assert_eq!(packed[block] as usize, packed.len() - block);
}
