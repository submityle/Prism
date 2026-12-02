// Actual scene-light inputs reach secondary BSDFs; the unit-normal oracle is
// explicitly chosen by old fixtures and cannot stand in for a production scene.

use super::*;
use crate::lighting::{ExtractedLightingInputs, LightingDirectionalInput, LightingPunctualInput};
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
    for variant in 0..6 {
        let mut input = scene();
        match variant {
            0 => input.directionals[0].illuminance[0] = f32::NAN,
            1 => input.punctuals[0].visibility = -0.1,
            2 => input.punctuals[1].direction = [0.0; 3],
            3 => input.areas.push(Default::default()),
            4 => input.directionals.resize(1025, Default::default()),
            _ => input.stylized.bands = 0,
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
        assert_eq!(&packed[..4], &[incident_lighting::MAGIC, 1, 2, 2]);
        assert_eq!(packed.len(), 20 + 2 * 8 + 2 * 20);
        if let Some(first) = baseline {
            if step > 0 {
                assert_ne!(packed[24], first);
            }
        } else {
            baseline = Some(packed[24]);
        }
    }
    packed.clear();
    NativeGiIncidentLighting::Analytic(&ExtractedLightingInputs::default())
        .append(&mut packed)
        .unwrap();
    assert_eq!(&packed[..4], &[incident_lighting::MAGIC, 1, 0, 0]);
    assert_eq!(packed.len(), 20);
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
        assert_eq!(pass.packed_execution_table.len(), 13 + 20 + count * 8);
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
        (0, 0),
        (1, 2),
        (2, 1025),
        (24, f32::NAN.to_bits()),
        (27, 1),
        (5, (-0.1f32).to_bits()),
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
