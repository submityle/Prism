//! CPU contracts only. These tests do not claim GPU publication or parity.

#[path = "registry_tests.rs"]
mod registry_tests;

#[path = "layer_tests.rs"]
mod layer_tests;

#[path = "../../text/unit/instance_optical_inputs.rs"]
mod optical_input_tests;

#[path = "../../text/unit/instance_parameter_blend.rs"]
mod parameter_blend_tests;

use super::*;
use crate::{ClosureKind, MaterialGraph, MaterialNode, MaterialNodeId, MaterialValue};
use alloc::{string::ToString, vec};

fn context() -> InstanceResourceContext {
    InstanceResourceContext {
        device_generation: 1,
        resource_epoch: 1,
        capabilities: CapabilitySet::full(),
    }
}

fn graph() -> MaterialGraph {
    MaterialGraph {
        nodes: BTreeMap::from([
            (
                MaterialNodeId(0),
                MaterialNode::Constant(MaterialValue::Scalar(0.5)),
            ),
            (
                MaterialNodeId(1),
                MaterialNode::Closure {
                    kind: ClosureKind::Diffuse,
                    inputs: vec![MaterialNodeId(0)],
                },
            ),
        ]),
        output: Some(MaterialNodeId(1)),
        ..Default::default()
    }
}

fn reference() -> MaterialDefinitionRef {
    MaterialDefinitionRef {
        id: MaterialDefinitionId(9),
        revision: 1,
    }
}

fn texture_ref(generation: u32) -> InstanceTextureRef {
    InstanceTextureRef {
        asset: [7; 32],
        generation,
        color_space: InstanceColorSpace::LinearSrgb,
    }
}

fn descriptor(textured: bool) -> MaterialDefinitionDescriptor {
    let graph = graph();
    let normalized = graph.normalize().unwrap();
    let mut template = crate::fallback_material_record(
        GenerationalHandle {
            index: 55,
            generation: 8,
        },
        999,
    );
    template.features = normalized.features;
    template.render_class = normalized.render_class;
    template.closure_mask = normalized.closure_mask;
    template.response_plan = normalized.plan;
    template.optical_program = normalized.optical_program;
    let default_textures = if textured {
        template
            .textures
            .push(crate::GpuMaterialTexture::non_virtual(11, 1, 3, 2));
        vec![texture_ref(1)]
    } else {
        vec![]
    };
    let override_schema =
        InstanceOverrideSchema::from_surface(&template, &default_textures).unwrap();
    MaterialDefinitionDescriptor {
        version: MATERIAL_DEFINITION_VERSION,
        reference: reference(),
        graph,
        template,
        override_schema,
        default_textures,
        compiled_artifact: [2; 32],
    }
}

fn store(textured: bool) -> MaterialInstanceStore {
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor(textured)).unwrap())
        .unwrap();
    store
}

fn request(index: u32, revision: u32, overrides: Vec<InstanceOverride>) -> MaterialInstance {
    MaterialInstance {
        version: MATERIAL_INSTANCE_VERSION,
        handle: GenerationalHandle {
            index,
            generation: 1,
        },
        revision,
        definition: reference(),
        source: InstanceUpdateSource::Authoring,
        overrides,
    }
}

fn scalar(field: &str, value: f32) -> InstanceOverride {
    InstanceOverride {
        field: field.to_string(),
        value: Some(InstanceOverrideValue::Scalar(value)),
    }
}

struct Resolver {
    context: InstanceResourceContext,
    fail_generation: Option<u32>,
    row_generation: Option<u32>,
    vt_generation: u64,
    lease: Arc<dyn Send + Sync>,
}

impl Default for Resolver {
    fn default() -> Self {
        Self {
            context: context(),
            fail_generation: None,
            row_generation: None,
            vt_generation: 0,
            lease: Arc::new(()),
        }
    }
}

impl InstanceTextureResolver for Resolver {
    fn resolve(
        &self,
        texture: &InstanceTextureRef,
    ) -> Result<ResolvedInstanceTexture, InstanceTextureError> {
        if self.fail_generation == Some(texture.generation) {
            return Err(InstanceTextureError::NotResident);
        }
        Ok(ResolvedInstanceTexture {
            reference: texture.clone(),
            row: crate::GpuMaterialTexture::non_virtual(
                11,
                self.row_generation.unwrap_or(texture.generation),
                3,
                2,
            ),
            context: self.context,
            vt_generation: self.vt_generation,
            required_capabilities: CapabilitySet::EMPTY,
            resident: true,
            lease: self.lease.clone(),
        })
    }
}

fn reject(store: &MaterialInstanceStore, instance: MaterialInstance) -> InstanceValidationError {
    let prepared = store.prepare(&[instance], &Resolver::default()).unwrap();
    assert!(prepared.accepted().is_empty());
    prepared.rejected()[0].reason.clone()
}

#[test]
fn generated_ranges_match_the_full_schema_parser() {
    // Check the narrow cold-path reader against the canonical TOML parser for
    // every surface field, including aliases and lobe-local repeated names.
    let schema = prism_material_schema::surface_schema();
    let descriptor = descriptor(false);
    for layout in crate::SURFACE_FIELDS {
        let fields = if let Some(lobe) = layout.lobe {
            &schema
                .lobes
                .iter()
                .find(|entry| entry.id == lobe)
                .unwrap()
                .fields
        } else {
            &schema.core.fields
        };
        let field = fields
            .iter()
            .find(|field| field.name == layout.name)
            .unwrap();
        let expected =
            prism_material_schema::ValidRange::parse(field.valid.as_ref().unwrap()).unwrap();
        let metadata = &descriptor
            .override_schema
            .field(layout.surface_field)
            .unwrap()
            .metadata;
        assert_eq!(
            metadata.range,
            Some(InstanceValueRange {
                min: expected.min,
                max: expected.max
            })
        );
    }
    for channel in &schema.channels {
        let expected =
            prism_material_schema::ValidRange::parse(channel.valid.as_ref().unwrap()).unwrap();
        let name = alloc::format!("channel:{}", channel.id);
        assert_eq!(
            descriptor
                .override_schema
                .field(&name)
                .unwrap()
                .metadata
                .range,
            Some(InstanceValueRange {
                min: expected.min,
                max: expected.max
            })
        );
    }
    assert_eq!(
        descriptor
            .override_schema
            .field("emission_luminance")
            .unwrap()
            .metadata
            .unit,
        InstanceUnit::Nits
    );
    assert_eq!(
        descriptor
            .override_schema
            .field("thin_film_thickness")
            .unwrap()
            .metadata
            .unit,
        InstanceUnit::Micrometers
    );
    assert_eq!(
        descriptor
            .override_schema
            .field("base_color")
            .unwrap()
            .metadata
            .color_space,
        InstanceColorSpace::LinearSrgb
    );
}

#[test]
fn rejects_unknown_versions_fields_types_and_nonfinite_values() {
    let store = store(false);
    let mut unknown_version = request(1, 1, vec![]);
    unknown_version.version += 1;
    assert!(matches!(
        reject(&store, unknown_version),
        InstanceValidationError::UnsupportedVersion(_)
    ));
    assert!(matches!(
        reject(
            &store,
            request(1, 1, vec![scalar("arbitrary_gpu_offset", 0.5)])
        ),
        InstanceValidationError::UnknownField(_)
    ));
    for value in [-0.1, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            reject(
                &store,
                request(1, 1, vec![scalar("specular_roughness", value)])
            ),
            InstanceValidationError::InvalidValue(_)
        ));
    }
    assert!(matches!(
        reject(
            &store,
            request(
                1,
                1,
                vec![InstanceOverride {
                    field: "specular_roughness".into(),
                    value: Some(InstanceOverrideValue::Boolean(true))
                }]
            )
        ),
        InstanceValidationError::TypeMismatch(_)
    ));
    let mut unknown_definition = request(1, 1, vec![]);
    unknown_definition.definition.revision += 1;
    assert!(matches!(
        reject(&store, unknown_definition),
        InstanceValidationError::UnknownDefinition(_)
    ));
}

#[test]
fn color_encoding_is_explicit_and_never_silently_converted() {
    let store = store(false);
    let wrong_space = InstanceOverride {
        field: "base_color".into(),
        value: Some(InstanceOverrideValue::Color {
            value: [0.5; 4],
            space: InstanceColorSpace::Srgb,
        }),
    };
    assert!(matches!(
        reject(&store, request(1, 1, vec![wrong_space])),
        InstanceValidationError::ColorSpace(_)
    ));
    let vector = InstanceOverride {
        field: "base_color".into(),
        value: Some(InstanceOverrideValue::Vector([0.5; 4])),
    };
    assert!(matches!(
        reject(&store, request(1, 1, vec![vector])),
        InstanceValidationError::TypeMismatch(_)
    ));
    let bad_alpha = InstanceOverride {
        field: "base_color".into(),
        value: Some(InstanceOverrideValue::Color {
            value: [0.5, 0.5, 0.5, f32::NAN],
            space: InstanceColorSpace::LinearSrgb,
        }),
    };
    assert!(matches!(
        reject(&store, request(1, 1, vec![bad_alpha])),
        InstanceValidationError::InvalidValue(_)
    ));
}

#[test]
fn instance_identity_and_data_do_not_change_program_topology() {
    let mut store = store(false);
    let prepared = store
        .prepare(
            &[
                request(1, 1, vec![scalar("specular_roughness", 0.2)]),
                request(2, 14, vec![scalar("specular_roughness", 0.8)]),
            ],
            &Resolver::default(),
        )
        .unwrap();
    let report = store.commit(prepared).unwrap();
    assert_eq!(report.published.len(), 2);
    assert_eq!(
        report.published[0].definition().program_key(),
        report.published[1].definition().program_key()
    );
    assert_ne!(
        report.published[0].content_hash(),
        report.published[1].content_hash()
    );
    assert_eq!(report.groups().len(), 1);
    let same_data = store
        .prepare(
            &[request(3, 999, vec![scalar("specular_roughness", 0.2)])],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(
        same_data.accepted()[0].content_hash(),
        report.published[0].content_hash()
    );
    let mut other = descriptor(false);
    other.reference.id.0 += 1;
    other.reference.revision = 200;
    other.template.handle.index = 991;
    assert_eq!(
        MaterialDefinition::new(other).unwrap().program_key(),
        report.published[0].definition().program_key()
    );
}

#[test]
fn malformed_instance_is_isolated_and_retains_its_old_snapshot() {
    let mut store = store(false);
    let resolver = Resolver::default();
    let first = store
        .prepare(
            &[request(1, 1, vec![scalar("specular_roughness", 0.2)])],
            &resolver,
        )
        .unwrap();
    let old = store.commit(first).unwrap().published[0].clone();
    let epoch = store.epoch();
    let prepared = store
        .prepare(
            &[
                request(1, 2, vec![scalar("specular_roughness", 5.0)]),
                request(2, 1, vec![scalar("specular_roughness", 0.7)]),
            ],
            &resolver,
        )
        .unwrap();
    assert_eq!(store.epoch(), epoch);
    assert!(store
        .snapshot(GenerationalHandle {
            index: 2,
            generation: 1
        })
        .is_none());
    let report = store.commit(prepared).unwrap();
    assert_eq!(report.epoch, epoch + 1);
    assert_eq!(report.published.len(), 1);
    assert!(Arc::ptr_eq(
        report.rejected[0].previous.as_ref().unwrap(),
        &old
    ));
    assert!(Arc::ptr_eq(
        store.snapshot(old.record().handle).unwrap(),
        &old
    ));
    assert_eq!(old.record().surface.specular_roughness, 0.2);
}

#[test]
fn stale_and_foreign_preparations_never_publish_partial_rows() {
    let mut store = store(false);
    let first = store
        .prepare(
            &[request(1, 1, vec![]), request(2, 1, vec![])],
            &Resolver::default(),
        )
        .unwrap();
    let intervening = store
        .prepare(&[request(3, 1, vec![])], &Resolver::default())
        .unwrap();
    store.commit(intervening).unwrap();
    let epoch = store.epoch();
    assert!(matches!(
        store.commit(first),
        Err(InstanceCommitError::StalePreparation)
    ));
    assert_eq!(store.epoch(), epoch);
    assert!(store
        .snapshot(GenerationalHandle {
            index: 1,
            generation: 1
        })
        .is_none());
    assert!(store
        .snapshot(GenerationalHandle {
            index: 2,
            generation: 1
        })
        .is_none());
    let other = super::tests::store(false);
    let foreign = other
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    assert!(matches!(
        store.commit(foreign),
        Err(InstanceCommitError::ForeignPreparation)
    ));
}

#[test]
fn definition_and_device_changes_invalidate_prepared_receipts() {
    let mut store = store(false);
    let prepared = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let mut next = descriptor(false);
    next.reference.revision = 2;
    store
        .publish_definition(MaterialDefinition::new(next).unwrap())
        .unwrap();
    assert!(matches!(
        store.commit(prepared),
        Err(InstanceCommitError::StalePreparation)
    ));
    let mut update = request(1, 1, vec![]);
    update.definition.revision = 2;
    let prepared = store.prepare(&[update], &Resolver::default()).unwrap();
    store
        .set_resource_context(InstanceResourceContext {
            device_generation: 2,
            resource_epoch: 2,
            ..context()
        })
        .unwrap();
    assert!(matches!(
        store.commit(prepared),
        Err(InstanceCommitError::StalePreparation)
    ));
    assert!(store.set_resource_context(context()).is_err());
}

#[test]
fn old_frame_keeps_exact_definition_and_parameter_snapshot() {
    let mut store = store(false);
    let prepared = store
        .prepare(
            &[request(1, 1, vec![scalar("specular_roughness", 0.2)])],
            &Resolver::default(),
        )
        .unwrap();
    let old = store.commit(prepared).unwrap().published[0].clone();
    let mut next = descriptor(false);
    next.reference.revision = 2;
    next.template.surface.specular_roughness = 0.6;
    next.override_schema = InstanceOverrideSchema::from_surface(&next.template, &[]).unwrap();
    store
        .publish_definition(MaterialDefinition::new(next).unwrap())
        .unwrap();
    let mut update = request(1, 2, vec![]);
    update.definition.revision = 2;
    let prepared = store.prepare(&[update], &Resolver::default()).unwrap();
    let current = store.commit(prepared).unwrap().published[0].clone();
    assert_eq!(current.definition().reference().revision, 2);
    assert_eq!(current.record().surface.specular_roughness, 0.6);
    assert_eq!(old.definition().reference().revision, 1);
    assert_eq!(old.record().surface.specular_roughness, 0.2);
    assert_eq!(
        old.definition().program_key(),
        current.definition().program_key()
    );
}

#[test]
fn permission_checks_apply_to_resets_and_preserve_omitted_overrides() {
    let mut descriptor = descriptor(false);
    descriptor
        .override_schema
        .set_permissions("channel:damage", true, true)
        .unwrap();
    descriptor
        .override_schema
        .set_permissions("specular_ior", false, false)
        .unwrap();
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let prepared = store
        .prepare(
            &[request(
                1,
                1,
                vec![
                    scalar("specular_ior", 2.0),
                    scalar("specular_roughness", 0.8),
                ],
            )],
            &Resolver::default(),
        )
        .unwrap();
    store.commit(prepared).unwrap();
    let mut network = request(1, 2, vec![scalar("channel:damage", 0.3)]);
    network.source = InstanceUpdateSource::Network;
    let prepared = store.prepare(&[network], &Resolver::default()).unwrap();
    let current = store.commit(prepared).unwrap().published[0].clone();
    assert_eq!(current.record().surface.specular_ior, 2.0);
    assert_eq!(current.record().surface.specular_roughness, 0.8);
    assert_eq!(current.dynamic_channels().damage, 0.3);
    let mut reset = request(
        1,
        3,
        vec![InstanceOverride {
            field: "specular_roughness".into(),
            value: None,
        }],
    );
    reset.source = InstanceUpdateSource::Replay;
    assert!(matches!(
        reject(&store, reset.clone()),
        InstanceValidationError::NetworkUpdateDenied(_)
    ));
    reset.source = InstanceUpdateSource::Authoring;
    let prepared = store.prepare(&[reset], &Resolver::default()).unwrap();
    let current = store.commit(prepared).unwrap().published[0].clone();
    assert_eq!(current.record().surface.specular_roughness, 0.3);
    assert!(!current.overrides().contains_key("specular_roughness"));
    let mut runtime = request(1, 4, vec![scalar("specular_ior", 1.5)]);
    runtime.source = InstanceUpdateSource::Runtime;
    assert!(matches!(
        reject(&store, runtime),
        InstanceValidationError::DynamicUpdateDenied(_)
    ));
}

#[test]
fn static_layout_and_lobe_activation_are_definition_changes() {
    let store = store(false);
    for field in ["glint_weight", "anisotropy", "thin_film_weight"] {
        assert!(matches!(
            reject(&store, request(1, 1, vec![scalar(field, 0.5)])),
            InstanceValidationError::DefinitionChangeRequired(_)
        ));
    }
    let boolean = InstanceOverride {
        field: "thin_walled".into(),
        value: Some(InstanceOverrideValue::Boolean(true)),
    };
    assert!(matches!(
        reject(&store, request(1, 1, vec![boolean])),
        InstanceValidationError::DefinitionChangeRequired(_)
    ));
    let mut descriptor = descriptor(false);
    descriptor.template.surface.glint_weight = 0.5;
    descriptor.override_schema =
        InstanceOverrideSchema::from_surface(&descriptor.template, &[]).unwrap();
    let mut active = MaterialInstanceStore::new(context()).unwrap();
    active
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    assert!(matches!(
        reject(&active, request(1, 1, vec![scalar("glint_weight", 0.0)])),
        InstanceValidationError::DefinitionChangeRequired(_)
    ));
}

#[test]
fn bad_texture_generation_or_residency_only_rejects_its_instance() {
    let mut store = store(true);
    let replacement = InstanceOverride {
        field: "texture:0".into(),
        value: Some(InstanceOverrideValue::Texture(texture_ref(2))),
    };
    let resolver = Resolver {
        fail_generation: Some(2),
        ..Default::default()
    };
    let prepared = store
        .prepare(
            &[
                request(1, 1, vec![replacement.clone()]),
                request(2, 1, vec![]),
            ],
            &resolver,
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1);
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Texture {
            reason: InstanceTextureError::NotResident,
            ..
        }
    ));
    store.commit(prepared).unwrap();
    let resolver = Resolver {
        row_generation: Some(8),
        ..Default::default()
    };
    let prepared = store
        .prepare(&[request(1, 1, vec![replacement])], &resolver)
        .unwrap();
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Texture {
            reason: InstanceTextureError::GenerationMismatch,
            ..
        }
    ));
}

#[test]
fn resource_generations_split_cpu_groups_without_changing_programs() {
    let mut store = store(true);
    let prepared = store
        .prepare(
            &[
                request(1, 1, vec![]),
                request(
                    2,
                    1,
                    vec![InstanceOverride {
                        field: "texture:0".into(),
                        value: Some(InstanceOverrideValue::Texture(texture_ref(2))),
                    }],
                ),
            ],
            &Resolver::default(),
        )
        .unwrap();
    let report = store.commit(prepared).unwrap();
    assert_eq!(report.published.len(), 2);
    assert_eq!(report.groups().len(), 2);
    assert_eq!(
        report.published[0].definition().program_key(),
        report.published[1].definition().program_key()
    );
}

#[test]
fn resource_context_mismatch_and_invalid_vt_metadata_fail_closed() {
    let store = store(true);
    let resolver = Resolver {
        context: InstanceResourceContext {
            resource_epoch: 2,
            ..context()
        },
        ..Default::default()
    };
    let prepared = store.prepare(&[request(1, 1, vec![])], &resolver).unwrap();
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Texture {
            reason: InstanceTextureError::ContextMismatch,
            ..
        }
    ));
    let resolver = Resolver {
        vt_generation: 1,
        ..Default::default()
    };
    let prepared = store.prepare(&[request(1, 1, vec![])], &resolver).unwrap();
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Texture {
            reason: InstanceTextureError::InvalidVirtualTexture,
            ..
        }
    ));
}

#[test]
fn snapshots_pin_resource_leases_after_replacement_and_retirement() {
    let mut store = store(true);
    let lease = Arc::new(());
    let weak = Arc::downgrade(&lease);
    let resolver = Resolver {
        lease: lease.clone(),
        ..Default::default()
    };
    let prepared = store.prepare(&[request(1, 1, vec![])], &resolver).unwrap();
    let old = store.commit(prepared).unwrap().published[0].clone();
    drop(resolver);
    drop(lease);
    let prepared = store
        .prepare(&[request(1, 2, vec![])], &Resolver::default())
        .unwrap();
    store.commit(prepared).unwrap();
    store.retire(old.record().handle, 2).unwrap();
    assert!(weak.upgrade().is_some());
    drop(old);
    assert!(weak.upgrade().is_none());
}

#[test]
fn duplicate_indices_and_fields_have_order_independent_rejection() {
    let store = store(false);
    let prepared = store
        .prepare(
            &[
                request(1, 1, vec![]),
                request(1, 2, vec![]),
                request(2, 1, vec![]),
            ],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1);
    assert_eq!(prepared.rejected().len(), 2);
    assert!(prepared
        .rejected()
        .iter()
        .all(|entry| entry.reason == InstanceValidationError::DuplicateInstance));
    assert!(matches!(
        reject(
            &store,
            request(
                1,
                1,
                vec![scalar("specular_ior", 1.5), scalar("specular_ior", 1.6)]
            )
        ),
        InstanceValidationError::DuplicateField(_)
    ));
}

#[test]
fn retirement_prevents_stale_generation_resurrection() {
    let mut store = store(false);
    let prepared = store
        .prepare(&[request(1, u32::MAX, vec![])], &Resolver::default())
        .unwrap();
    let current = store.commit(prepared).unwrap().published[0].clone();
    assert!(matches!(
        reject(&store, request(1, u32::MAX, vec![])),
        InstanceValidationError::StaleRevision
    ));
    store.retire(current.record().handle, u32::MAX).unwrap();
    assert!(matches!(
        reject(&store, request(1, 1, vec![])),
        InstanceValidationError::InvalidHandle
    ));
    let mut next = request(1, 1, vec![]);
    next.handle.generation = 2;
    let prepared = store.prepare(&[next], &Resolver::default()).unwrap();
    assert_eq!(
        store.commit(prepared).unwrap().published[0]
            .record()
            .handle
            .generation,
        2
    );
}

#[test]
fn malicious_input_is_bounded_before_field_resolution() {
    let store = store(false);
    let request = request(
        1,
        1,
        vec![scalar("specular_ior", 1.5); MAX_INSTANCE_OVERRIDES + 1],
    );
    assert_eq!(reject(&store, request), InstanceValidationError::InputLimit);
    let instances = vec![super::tests::request(1, 1, vec![]); MAX_INSTANCE_BATCH + 1];
    assert!(matches!(
        store.prepare(&instances, &Resolver::default()),
        Err(InstanceValidationError::InputLimit)
    ));
}

#[test]
fn declared_parameter_slots_and_seed_state_have_deterministic_replay() {
    let mut descriptor = descriptor(false);
    descriptor.graph.nodes.insert(
        MaterialNodeId(0),
        MaterialNode::Parameter {
            slot: 8,
            default: MaterialValue::Scalar(0.5),
        },
    );
    let metadata = super::schema::numeric_metadata(
        InstanceValueType::Scalar,
        InstanceValueRange { min: 0.0, max: 1.0 },
        InstanceUnit::Unitless,
    );
    descriptor
        .override_schema
        .declare_parameter(
            8,
            MaterialValue::Scalar(0.5),
            InstanceOverrideMetadata {
                network_sync: true,
                ..metadata
            },
        )
        .unwrap();
    descriptor
        .override_schema
        .declare_seed("wear", 123, true)
        .unwrap();
    let definition = MaterialDefinition::new(descriptor).unwrap();
    let mut first = MaterialInstanceStore::new(context()).unwrap();
    let mut second = MaterialInstanceStore::new(context()).unwrap();
    first.publish_definition(definition.clone()).unwrap();
    second.publish_definition(definition).unwrap();
    let overrides = vec![
        scalar("parameter:8", 0.8),
        InstanceOverride {
            field: "state:wear".into(),
            value: Some(InstanceOverrideValue::Seed(987)),
        },
    ];
    let mut authoring = request(1, 1, overrides.clone());
    authoring.source = InstanceUpdateSource::Network;
    let mut replay = request(9, 64, overrides);
    replay.source = InstanceUpdateSource::Replay;
    let a = first.prepare(&[authoring], &Resolver::default()).unwrap();
    let b = second.prepare(&[replay], &Resolver::default()).unwrap();
    assert_eq!(
        a.accepted()[0].content_hash(),
        b.accepted()[0].content_hash()
    );
    assert_eq!(
        a.accepted()[0].parameters().get(&8),
        Some(&MaterialValue::Scalar(0.8))
    );
    assert_eq!(a.accepted()[0].seeds().get("state:wear"), Some(&987));
}

#[test]
fn undeclared_graph_parameters_and_unknown_definition_versions_are_rejected() {
    let mut descriptor = descriptor(false);
    descriptor.graph.nodes.insert(
        MaterialNodeId(0),
        MaterialNode::Parameter {
            slot: 8,
            default: MaterialValue::Scalar(0.5),
        },
    );
    assert!(matches!(
        MaterialDefinition::new(descriptor),
        Err(InstanceValidationError::SchemaMismatch)
    ));
    let mut unknown = super::tests::descriptor(false);
    unknown.version += 1;
    assert!(matches!(
        MaterialDefinition::new(unknown),
        Err(InstanceValidationError::UnsupportedVersion(_))
    ));
}

#[test]
fn vt_publication_generation_is_pinned_and_splits_runtime_groups() {
    // A page-table generation belongs to the resource snapshot, not the
    // executable program. Keep the whole VT row and lease together.
    struct VtResolver;
    impl InstanceTextureResolver for VtResolver {
        fn resolve(
            &self,
            reference: &InstanceTextureRef,
        ) -> Result<ResolvedInstanceTexture, InstanceTextureError> {
            Ok(ResolvedInstanceTexture {
                reference: reference.clone(),
                row: crate::GpuMaterialTexture::with_virtual_texture(
                    11,
                    reference.generation,
                    3,
                    2,
                    21,
                    1024,
                    1024,
                    128,
                ),
                context: context(),
                vt_generation: u64::from(reference.generation),
                required_capabilities: CapabilitySet::of(
                    prism_material_pcm::Capability::VirtualTexture,
                ),
                resident: true,
                lease: Arc::new(()),
            })
        }
    }
    let mut descriptor = descriptor(true);
    descriptor.template.textures[0] =
        crate::GpuMaterialTexture::with_virtual_texture(11, 1, 3, 2, 21, 1024, 1024, 128);
    descriptor.override_schema =
        InstanceOverrideSchema::from_surface(&descriptor.template, &descriptor.default_textures)
            .unwrap();
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let prepared = store
        .prepare(
            &[
                request(1, 1, vec![]),
                request(
                    2,
                    1,
                    vec![InstanceOverride {
                        field: "texture:0".into(),
                        value: Some(InstanceOverrideValue::Texture(texture_ref(2))),
                    }],
                ),
            ],
            &VtResolver,
        )
        .unwrap();
    assert!(prepared.rejected().is_empty());
    let report = store.commit(prepared).unwrap();
    assert_eq!(report.groups().len(), 2);
    assert_eq!(report.published[0].textures()[0].vt_generation, 1);
    assert_eq!(report.published[1].textures()[0].vt_generation, 2);
    assert_eq!(
        report.published[0].record().textures[0].virtual_texture_id,
        21
    );
}

#[test]
fn recovery_never_uses_a_previous_devices_snapshot_as_fallback() {
    let mut store = store(true);
    let prepared = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    let old = store.commit(prepared).unwrap().published[0].clone();
    store
        .set_resource_context(InstanceResourceContext {
            device_generation: 2,
            resource_epoch: 2,
            ..context()
        })
        .unwrap();
    let prepared = store
        .prepare(&[request(1, 2, vec![])], &Resolver::default())
        .unwrap();
    assert!(prepared.rejected()[0].previous.is_none());
    assert_eq!(old.batch_key().device_generation, 1);
    let resolver = Resolver {
        context: store.resource_context(),
        ..Default::default()
    };
    let prepared = store.prepare(&[request(1, 2, vec![])], &resolver).unwrap();
    let current = store.commit(prepared).unwrap().published[0].clone();
    assert_eq!(current.batch_key().device_generation, 2);
    assert_eq!(old.content_hash(), current.content_hash());
}

#[test]
fn hot_reload_keeps_old_instances_updatable_until_explicit_migration() {
    let mut store = store(false);
    let prepared = store
        .prepare(&[request(1, 1, vec![])], &Resolver::default())
        .unwrap();
    store.commit(prepared).unwrap();
    let mut descriptor = descriptor(false);
    descriptor.reference.revision = 2;
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let mut runtime = request(1, 2, vec![scalar("specular_roughness", 0.7)]);
    runtime.source = InstanceUpdateSource::Runtime;
    let prepared = store.prepare(&[runtime], &Resolver::default()).unwrap();
    assert!(prepared.rejected().is_empty());
    assert_eq!(
        store.commit(prepared).unwrap().published[0]
            .definition()
            .reference()
            .revision,
        1
    );
    let mut unauthorized_migration = request(1, 3, vec![]);
    unauthorized_migration.definition.revision = 2;
    unauthorized_migration.source = InstanceUpdateSource::Network;
    assert!(matches!(
        reject(&store, unauthorized_migration),
        InstanceValidationError::DefinitionChangeRequired(_)
    ));
}

#[test]
fn capability_denial_is_explicit_and_failed_only_batches_do_not_publish() {
    let mut store = store(false);
    store
        .set_resource_context(InstanceResourceContext {
            resource_epoch: 2,
            capabilities: CapabilitySet::EMPTY,
            ..context()
        })
        .unwrap();
    let epoch = store.epoch();
    let prepared = store
        .prepare(
            &[request(1, 1, vec![scalar("channel:wetness", 0.5)])],
            &Resolver::default(),
        )
        .unwrap();
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::MissingCapability(_)
    ));
    assert_eq!(store.commit(prepared).unwrap().epoch, epoch);
    assert!(matches!(
        reject(&store, request(u32::MAX, 1, vec![])),
        InstanceValidationError::InvalidHandle
    ));
}

#[test]
fn runtime_addresses_never_enter_persistent_program_keys() {
    let baseline = MaterialDefinition::new(descriptor(true)).unwrap();
    let mut changed = descriptor(true);
    changed.template.textures[0].index = 890;
    changed.template.textures[0].generation = 789;
    changed.template.textures[0].sampler_index = 456;
    changed.template.textures[0].sampler_flags = crate::MaterialSamplerPolicy::MAG_LINEAR;
    let changed = MaterialDefinition::new(changed).unwrap();
    assert_eq!(baseline.program_key(), changed.program_key());
    let mut static_switch = descriptor(false);
    static_switch.template.surface.thin_walled = 1.0;
    static_switch.override_schema =
        InstanceOverrideSchema::from_surface(&static_switch.template, &[]).unwrap();
    assert_ne!(
        MaterialDefinition::new(descriptor(false))
            .unwrap()
            .program_key(),
        MaterialDefinition::new(static_switch)
            .unwrap()
            .program_key()
    );
}

struct PolicyResolver {
    policy: crate::MaterialSamplerPolicy,
    heap_index: u32,
}

impl InstanceTextureResolver for PolicyResolver {
    fn resolve(
        &self,
        reference: &InstanceTextureRef,
    ) -> Result<ResolvedInstanceTexture, InstanceTextureError> {
        let mut texture = Resolver::default().resolve(reference)?;
        texture.row.index = self.heap_index;
        texture.row = texture.row.with_sampler_policy(self.policy);
        Ok(texture)
    }
}

#[test]
fn sampler_words_split_batches_content_hashes_and_invalidate_shading() {
    use crate::MaterialSamplerPolicy as Policy;
    let mut store = store(true);
    let baseline_policy = Policy {
        flags: Policy::LINEAR_FILTER_MASK,
        ..Policy::DEFAULT
    };
    let resolver = PolicyResolver {
        policy: baseline_policy,
        heap_index: 11,
    };
    let prepared = store.prepare(&[request(1, 1, vec![])], &resolver).unwrap();
    let baseline = store.commit(prepared).unwrap().published[0].clone();
    assert_eq!(baseline.batch_key().resources[0].row.len(), 12);
    let encoded: &[u32] =
        bytemuck::cast_slice(core::slice::from_ref(&baseline.record().textures[0]));
    assert_eq!(&baseline.batch_key().resources[0].row[..], encoded);

    for policy in [
        Policy {
            flags: baseline_policy.flags | Policy::ADDRESS_REPEAT,
            ..baseline_policy
        },
        Policy {
            lod_min_bits: 0.5f32.to_bits(),
            ..baseline_policy
        },
        Policy {
            lod_max_bits: 8.0f32.to_bits(),
            ..baseline_policy
        },
        Policy {
            anisotropy: 16,
            ..baseline_policy
        },
    ] {
        let resolver = PolicyResolver {
            policy,
            heap_index: 11,
        };
        let prepared = store.prepare(&[request(1, 2, vec![])], &resolver).unwrap();
        let current = &prepared.accepted()[0];
        assert_ne!(baseline.batch_key(), current.batch_key());
        assert_ne!(baseline.content_hash(), current.content_hash());
        assert_eq!(
            baseline.definition().program_key(),
            current.definition().program_key()
        );
        assert_eq!(current.record().textures[0].sampler_policy(), policy);
        assert!(current
            .invalidation()
            .contains(InstanceInvalidation::RESOURCES));
        assert!(current
            .invalidation()
            .contains(InstanceInvalidation::SHADING_CACHE));
        assert!(current
            .invalidation()
            .contains(InstanceInvalidation::TEMPORAL_HISTORY));
    }
    // Runtime heap placement splits batches without changing content.
    let relocated = PolicyResolver {
        policy: baseline_policy,
        heap_index: 101,
    };
    let prepared = store.prepare(&[request(1, 2, vec![])], &relocated).unwrap();
    let current = &prepared.accepted()[0];
    assert_ne!(baseline.batch_key(), current.batch_key());
    assert_eq!(baseline.content_hash(), current.content_hash());
}

#[test]
fn invalid_sampler_policy_is_rejected_by_definitions_and_instance_resolution() {
    let mut descriptor = descriptor(true);
    descriptor.template.textures[0].sampler_anisotropy = 0;
    assert!(matches!(
        MaterialDefinition::new(descriptor),
        Err(InstanceValidationError::InvalidDefinition)
    ));
    let store = store(true);
    let resolver = PolicyResolver {
        policy: crate::MaterialSamplerPolicy {
            anisotropy: 0,
            ..Default::default()
        },
        heap_index: 11,
    };
    let prepared = store.prepare(&[request(1, 1, vec![])], &resolver).unwrap();
    assert!(prepared.accepted().is_empty());
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Texture {
            slot: 0,
            reason: InstanceTextureError::InvalidSamplerPolicy,
        }
    ));
}

#[test]
fn patch_order_and_signed_zero_do_not_change_content_fingerprints() {
    let store = store(false);
    let a = request(
        1,
        1,
        vec![
            scalar("specular_roughness", 0.6),
            scalar("channel:damage", -0.0),
        ],
    );
    let b = request(
        2,
        9,
        vec![
            scalar("channel:damage", 0.0),
            scalar("specular_roughness", 0.6),
        ],
    );
    let prepared = store.prepare(&[a, b], &Resolver::default()).unwrap();
    assert_eq!(
        prepared.accepted()[0].content_hash(),
        prepared.accepted()[1].content_hash()
    );
}

#[test]
fn static_parameter_defaults_affect_topology_but_dynamic_defaults_do_not() {
    fn parameterized(default: f32, static_switch: bool) -> MaterialDefinition {
        let mut descriptor = descriptor(false);
        descriptor.graph.nodes.insert(
            MaterialNodeId(0),
            MaterialNode::Parameter {
                slot: 8,
                default: MaterialValue::Scalar(default),
            },
        );
        let mut metadata = super::schema::numeric_metadata(
            InstanceValueType::Scalar,
            InstanceValueRange { min: 0.0, max: 1.0 },
            InstanceUnit::Unitless,
        );
        metadata.affects_permutation = static_switch;
        metadata.dynamic = !static_switch;
        descriptor
            .override_schema
            .declare_parameter(8, MaterialValue::Scalar(default), metadata)
            .unwrap();
        MaterialDefinition::new(descriptor).unwrap()
    }
    assert_eq!(
        parameterized(0.2, false).program_key(),
        parameterized(0.8, false).program_key()
    );
    assert_ne!(
        parameterized(0.2, true).program_key(),
        parameterized(0.8, true).program_key()
    );
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store.publish_definition(parameterized(0.2, true)).unwrap();
    assert!(matches!(
        reject(&store, request(1, 1, vec![scalar("parameter:8", 0.8)])),
        InstanceValidationError::DefinitionChangeRequired(_)
    ));
}
