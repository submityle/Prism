use super::*;
use prism_render_architecture::{
    backend::capability::CapabilitySet,
    gpu_scene::SceneHandle,
    motion::MotionSource,
    render_fabric::{
        AccessKind, DeviceFabric, FeatureCatalog, FeatureDefinition, FeatureId, FeatureVariant,
        FrozenRoots, ObjectLayoutPolicy, ObjectResourceBinding, PassTemplate, PayloadRole,
        RenderDomain, RenderObjectId, RenderQualityTier, ResourceInput, ResourcePayload,
        ResourceScope, ResourceUse, ServiceSet, VariantId,
    },
};
use prism_render_graph::frame_graph::ResourceLifetime;

const FEATURE: FeatureId = FeatureId(0xf900);
const OBJECT: ResourceKey = ResourceKey::of(FEATURE, 0);
const SHARED: ResourceKey = ResourceKey::of(FEATURE, 1);
const PASS: PassKey = PassKey(0xf900);
const ROLE: PayloadRole = PayloadRole(5);

fn table<T>(items: Vec<T>) -> &'static [T] {
    Box::leak(items.into_boxed_slice())
}

fn compiled() -> (CompiledFeatureGraph, [ObjectResourceIdentity; 4]) {
    let usage = |key, access| ResourceUse {
        key,
        access,
        scope: ResourceScope::Whole,
        frame_lag: None,
        input: ResourceInput::Initial,
    };
    let scopes = [0, 1].map(|ordinal| ObjectResourceAccess {
        pass: PASS,
        ordinal,
        domain: None,
        role: ROLE,
        layout: ObjectLayoutPolicy::Exact,
    });
    let catalog = FeatureCatalog::new_with_object_accesses(
        table(vec![FeatureDefinition::subsystem(
            FEATURE,
            RenderDomain::Surface,
            ServiceSet::EMPTY,
            table(vec![FeatureVariant {
                id: VariantId(0xf900),
                rank: 0,
                min_quality: RenderQualityTier::Low,
                required_caps: CapabilitySet::EMPTY,
                requires_services_extra: ServiceSet::EMPTY,
                shader_permutation: None,
                passes: table(vec![PassTemplate {
                    id: PASS,
                    queue: QueueClass::Graphics,
                    depends_on: &[],
                    accesses: table(vec![
                        usage(OBJECT, AccessKind::IndexRead),
                        usage(OBJECT, AccessKind::IndirectRead),
                        usage(SHARED, AccessKind::UniformRead),
                    ]),
                }]),
            }]),
        )]),
        table(vec![OBJECT, SHARED]),
        &scopes,
    )
    .unwrap();
    let roots = FrozenRoots::from_build_profile(&catalog, &[FEATURE], &[]).unwrap();
    let fabric = DeviceFabric::new(
        catalog,
        roots,
        CapabilitySet::WEBGPU_BASELINE,
        RenderQualityTier::High,
    )
    .unwrap();
    let object = ResourceTemplate {
        key: OBJECT,
        lifetime: ResourceLifetime::Imported,
        alignment: 4,
        layout: ResourceLayout::Buffer {
            bytes: 64,
            usage: BufferUsages::INDEX | BufferUsages::INDIRECT,
        },
    };
    let shared = ResourceTemplate {
        key: SHARED,
        layout: ResourceLayout::Buffer {
            bytes: 16,
            usage: BufferUsages::UNIFORM,
        },
        ..object
    };
    let identities =
        [(7, 3, 11), (7, 4, 11), (7, 3, 12), (8, 3, 11)].map(|(index, generation, history)| {
            ObjectResourceIdentity::new(
                RenderObjectId::Surface(SceneHandle::new(index, generation)),
                history,
                ROLE,
            )
        });
    let items: Vec<_> = identities
        .iter()
        .map(|identity| FrameRenderItem {
            object_id: identity.object(),
            domain: identity.domain(),
            history_key: identity.history_key(),
            motion_source: MotionSource::Rigid,
            payload: DomainPayload::Resource(ResourcePayload {
                resource: OBJECT,
                lifetime: object.lifetime,
                layout: object.layout,
                size: 64,
                alignment: 4,
                role: ROLE,
            }),
        })
        .collect();
    // Compile-only metadata. Execution against real native allocations is
    // covered by graphics_gpu_tests, not simulated by these IDs.
    let bindings: Vec<_> = identities
        .iter()
        .enumerate()
        .map(|(i, &identity)| ObjectResourceBinding {
            identity,
            binding: FrameResourceBinding {
                key: OBJECT,
                frame: 23,
                version: i as u32,
                physical: PhysicalResource::Buffer {
                    id: prism_render_driver::BufferId::from_parts(i as u32, 1),
                    offset: 16 + i as u64 * 16,
                },
                layout: object.layout,
                alignment: 4,
            },
        })
        .collect();
    let graph = fabric
        .compile_active_instanced(
            &[object, shared],
            &scopes,
            23,
            &[FrameResourceBinding {
                key: SHARED,
                frame: 23,
                version: 0,
                physical: PhysicalResource::Buffer {
                    id: prism_render_driver::BufferId::from_parts(4, 1),
                    offset: 0,
                },
                layout: shared.layout,
                alignment: 4,
            }],
            &bindings,
            &items,
            &[PASS],
            &[],
            GraphLimits::default(),
        )
        .unwrap();
    (graph, identities)
}

#[test]
fn compiled_access_uses_exact_object_generation_history_role_and_shared_scope() {
    let (graph, identities) = compiled();
    let pass = &graph.passes()[0];
    for (i, identity) in identities.into_iter().enumerate() {
        let slice = SceneFabricBufferSlice {
            access: SceneFabricAccess {
                ordinal: 0,
                identity: Some(identity),
            },
            offset: 8,
            bytes: 24,
        };
        let (resource, absolute) = buffer_slice(
            pass,
            graph.resources(),
            i,
            slice,
            BufferUse::Index,
            BufferUsages::INDEX,
        )
        .unwrap();
        assert_eq!(resource.identity, Some(identity));
        assert_eq!(resource.frame, 23);
        assert_eq!(absolute, 24 + i as u64 * 16);
        assert!(buffer_slice(
            pass,
            graph.resources(),
            i,
            slice,
            BufferUse::Indirect,
            BufferUsages::INDIRECT
        )
        .is_err());
        assert!(buffer_slice(
            pass,
            graph.resources(),
            i,
            slice,
            BufferUse::Vertex,
            BufferUsages::VERTEX
        )
        .is_err());
        for wrong in [
            SceneFabricAccess {
                ordinal: 0,
                identity: None,
            },
            SceneFabricAccess {
                ordinal: 2,
                identity: Some(identity),
            },
            SceneFabricAccess {
                ordinal: usize::MAX,
                identity: Some(identity),
            },
            SceneFabricAccess {
                ordinal: 0,
                identity: Some(ObjectResourceIdentity::new(
                    identity.object(),
                    identity.history_key(),
                    PayloadRole(9),
                )),
            },
            SceneFabricAccess {
                ordinal: 0,
                identity: Some(ObjectResourceIdentity::new(identity.object(), 99, ROLE)),
            },
            SceneFabricAccess {
                ordinal: 0,
                identity: Some(ObjectResourceIdentity::new(
                    RenderObjectId::Surface(SceneHandle::new(7, 99)),
                    identity.history_key(),
                    ROLE,
                )),
            },
        ] {
            assert!(matches!(
                buffer_slice(
                    pass,
                    graph.resources(),
                    i,
                    SceneFabricBufferSlice {
                        access: wrong,
                        ..slice
                    },
                    BufferUse::Index,
                    BufferUsages::INDEX
                ),
                Err(SceneFabricRuntimeError::CommandAccess { .. })
            ));
        }
    }
    let shared = SceneFabricBufferSlice {
        access: SceneFabricAccess {
            ordinal: 2,
            identity: None,
        },
        offset: 0,
        bytes: 16,
    };
    assert!(buffer_slice(
        pass,
        graph.resources(),
        0,
        shared,
        BufferUse::Uniform,
        BufferUsages::UNIFORM
    )
    .is_ok());
    assert_eq!(
        graph.resources().len(),
        5,
        "one shared allocation, not one per object"
    );
    assert_eq!(graph.passes().len(), 1, "one domain-batch recorder");
}

#[test]
fn slices_reject_zero_overflow_and_out_of_allocation_bounds() {
    for (offset, bytes) in [(0, 0), (64, 1), (63, 2), (u64::MAX, 1), (1, u64::MAX)] {
        assert!(validate_slice_range(PASS, 0, 64, offset, bytes).is_err());
    }
    assert!(validate_slice_range(PASS, 0, 64, 0, 64).is_ok());
    assert!(validate_slice_range(PASS, 0, 64, 60, 4).is_ok());
    let (graph, identities) = compiled();
    let mut resources = graph.resources().to_vec();
    let access = graph.passes()[0].access(Some(identities[0]), 0).unwrap();
    resources[access.resource.0 as usize]
        .external
        .as_mut()
        .unwrap()
        .physical = PhysicalResource::Buffer {
        id: prism_render_driver::BufferId::from_parts(0, 1),
        offset: u64::MAX - 3,
    };
    let slice = SceneFabricBufferSlice {
        access: SceneFabricAccess {
            ordinal: 0,
            identity: Some(identities[0]),
        },
        offset: 8,
        bytes: 4,
    };
    assert!(buffer_slice(
        &graph.passes()[0],
        &resources,
        0,
        slice,
        BufferUse::Index,
        BufferUsages::INDEX
    )
    .is_err());
}

#[test]
fn bounded_suballocations_preserve_exact_object_base_offset_and_binding_size() {
    let (graph, identities) = compiled();
    for (i, identity) in identities.into_iter().enumerate() {
        let slice = SceneFabricBufferSlice {
            access: SceneFabricAccess {
                ordinal: 0,
                identity: Some(identity),
            },
            offset: 8,
            bytes: 24,
        };
        let (resource, offset) = buffer_slice(
            &graph.passes()[0],
            graph.resources(),
            i,
            slice,
            BufferUse::Index,
            BufferUsages::INDEX,
        )
        .unwrap();
        assert_eq!(resource.identity, Some(identity));
        assert_eq!(offset, 24 + i as u64 * 16);
        assert_eq!(binding_size(slice).get(), 24);
        assert!(slice.offset + binding_size(slice).get() < 64);
    }
}

#[test]
fn draw_ranges_and_vertex_stride_arithmetic_are_checked() {
    assert!(validate_range(PASS, 0, &(2..5)).is_ok());
    assert!(validate_range(PASS, 0, &(5..5)).is_err());
    let reversed = std::ops::Range { start: 5, end: 2 };
    assert!(validate_range(PASS, 0, &reversed).is_err());
    assert_eq!(vertex_required(3, 16, 12), Some(44));
    assert_eq!(vertex_required(99, 0, 16), Some(16));
    assert_eq!(vertex_required(0, 16, 12), None);
    assert_eq!(vertex_required(3, u64::MAX, 4), None);
    assert_eq!(index_width(IndexFormat::Uint16), 2);
    assert_eq!(index_width(IndexFormat::Uint32), 4);
}

#[test]
fn typed_recorders_require_their_declared_queue() {
    let compute = SceneFabricPass::Compute {
        pass: PASS,
        dispatches: vec![],
    };
    let graphics = SceneFabricPass::Graphics {
        pass: PASS,
        draws: vec![],
    };
    for queue in [
        QueueClass::Graphics,
        QueueClass::Compute,
        QueueClass::Transfer,
    ] {
        assert_eq!(
            validate_queue(PASS, queue, &compute).is_ok(),
            queue == QueueClass::Compute
        );
        assert_eq!(
            validate_queue(PASS, queue, &graphics).is_ok(),
            queue == QueueClass::Graphics
        );
    }
}

#[test]
fn typed_coverage_rejects_missing_foreign_and_empty_recorders_without_native_handles() {
    use prism_render_architecture::render_fabric::FabricRuntimeError;
    assert!(matches!(
        typed::validate_passes(&[], &[]),
        Err(SceneFabricRuntimeError::EmptyActivePasses)
    ));
    assert!(matches!(
        typed::validate_passes(&[PASS, PASS], &[]),
        Err(SceneFabricRuntimeError::Compile(
            FabricCompileError::DuplicateActivePass(PASS)
        ))
    ));
    assert!(matches!(
        typed::validate_passes(&[PASS], &[]),
        Err(SceneFabricRuntimeError::Runtime(
            FabricRuntimeError::MissingRecorder(PASS)
        ))
    ));
    assert!(matches!(
        typed::validate_passes(
            &[PASS],
            &[SceneFabricPass::Graphics {
                pass: PassKey(0),
                draws: vec![]
            }]
        ),
        Err(SceneFabricRuntimeError::Runtime(
            FabricRuntimeError::UnexpectedRecorder(_)
        ))
    ));
    assert!(matches!(
        typed::validate_passes(
            &[PASS],
            &[SceneFabricPass::Graphics {
                pass: PASS,
                draws: vec![]
            }]
        ),
        Err(SceneFabricRuntimeError::Command { pass: PASS, .. })
    ));
    assert!(matches!(
        typed::validate_passes(
            &[PASS],
            &[SceneFabricPass::Compute {
                pass: PASS,
                dispatches: vec![]
            }]
        ),
        Err(SceneFabricRuntimeError::EmptyDispatches(PASS))
    ));
}
