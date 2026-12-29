//! Real Fabric water dispatch adapter.
//!
//! The water prepare path supplies the already-resident Bevy buffers, compute
//! pipelines, bind groups and workgroup counts. The adapter owns the Fabric
//! lowering and RHI hand-off, but never allocates a substitute resource or
//! invents a zero dispatch.

use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{BindGroup, Buffer, ComputePipeline, PipelineCache},
    renderer::RenderContext,
};
use prism_render_architecture::{
    backend::capability::CapabilitySet,
    render_fabric::{
        AccessKind, DeviceFabric, FeatureCatalog, FeatureDefinition, FeatureVariant, FrameLag,
        DomainPayload, FrameRenderItem, FrameResourceBinding, FrozenRoots, ObjectResourceIdentity,
        PassKey, PassTemplate, PayloadRole, PhysicalResource, QueueClass, RenderDomain,
        RenderQualityTier, ResourceInput, ResourceKey, ResourceLayout, ResourcePayload,
        ResourceScope, ResourceTemplate, ResourceUse, RuntimeFeatureGraph, RuntimeImport,
        RuntimePassBinding, PARTICLE_SPRAY_RESOURCE, SPRAY_FEEDBACK_FEATURE_ID, WATER_FEATURE_ID,
        WATER_FOAM_RESOURCE, WATER_SURFACE_RESOURCE, WATER_VARIANT_ID,
    },
};
use prism_render_architecture::motion::MotionSource;
use prism_render_driver::{BindGroupId, BufferState, ComputePipelineId, Extent3d};
use prism_render_graph::frame_graph::ResourceLifetime;
use prism_render_graph::{capacity::GraphLimits, ImportedBuffer, RecordedGraph};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

use crate::fabric_runtime::{
    SceneFabricCoordinatorInput, SceneFabricCoordinatorInputError, SceneFabricDispatch,
    SceneFabricPass, SceneFabricRequest, SceneFabricResource,
};
use crate::gpu::fabric_history::{FabricHistoryBinding, FabricHistoryOwner};
use crate::gpu::{fabric::SceneFabric, rhi::SceneRhi};
use crate::water::{
    spray_history::{PreparedSpray, SprayPipelines},
    wesl_group, WaterBodyBindGroups, WaterComputePipelines, WaterGpuBodies, WaterGpuBody,
};
use prism_render_architecture::water::gpu::{plan_inverse_fft2, FftEntry};
use prism_render_architecture::water::kernels::WaterKernel;

const ADAPTER_WATER_ACCESSES: &[ResourceUse] = &[
    ResourceUse {
        input: ResourceInput::Automatic,
        key: WATER_SURFACE_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Automatic,
        key: WATER_FOAM_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
];

const ADAPTER_SPRAY_ACCESSES: &[ResourceUse] = &[
    ResourceUse {
        input: ResourceInput::Automatic,
        key: PARTICLE_SPRAY_RESOURCE,
        access: AccessKind::StorageRead,
        scope: ResourceScope::Whole,
        frame_lag: FrameLag::new(1),
    },
    ResourceUse {
        input: ResourceInput::Automatic,
        key: PARTICLE_SPRAY_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
];

const ADAPTER_SPRAY_PASSES: &[PassTemplate] = &[PassTemplate {
    depends_on: &[],
    id: PassKey(0x6020),
    accesses: ADAPTER_SPRAY_ACCESSES,
    queue: QueueClass::Compute,
}];

const ADAPTER_SPRAY_VARIANTS: &[FeatureVariant] = &[FeatureVariant {
    id: prism_render_architecture::render_fabric::VariantId(0x6020),
    rank: 0,
    min_quality: RenderQualityTier::Low,
    required_caps: CapabilitySet::EMPTY,
    requires_services_extra: prism_render_architecture::render_fabric::ServiceSet::EMPTY,
    passes: ADAPTER_SPRAY_PASSES,
    shader_permutation: None,
}];

const ADAPTER_SPRAY_FEATURES: &[FeatureDefinition] = &[FeatureDefinition::subsystem(
    SPRAY_FEEDBACK_FEATURE_ID,
    RenderDomain::Particle,
    prism_render_architecture::render_fabric::ServiceSet::EMPTY,
    ADAPTER_SPRAY_VARIANTS,
)];

const ADAPTER_SPRAY_KEYS: &[ResourceKey] = &[PARTICLE_SPRAY_RESOURCE];

const ADAPTER_WATER_PASSES: &[PassTemplate] = &[PassTemplate {
    depends_on: &[],
    id: PassKey(0x5000),
    accesses: ADAPTER_WATER_ACCESSES,
    queue: QueueClass::Compute,
}];

const ADAPTER_WATER_VARIANTS: &[FeatureVariant] = &[FeatureVariant {
    id: WATER_VARIANT_ID,
    rank: 0,
    min_quality: RenderQualityTier::Low,
    required_caps: CapabilitySet::EMPTY,
    requires_services_extra: prism_render_architecture::render_fabric::ServiceSet::EMPTY,
    passes: ADAPTER_WATER_PASSES,
    shader_permutation: None,
}];

const ADAPTER_WATER_FEATURES: &[FeatureDefinition] = &[FeatureDefinition::subsystem(
    WATER_FEATURE_ID,
    RenderDomain::Surface,
    prism_render_architecture::render_fabric::ServiceSet::EMPTY,
    ADAPTER_WATER_VARIANTS,
)];

const ADAPTER_WATER_KEYS: &[ResourceKey] = &[WATER_SURFACE_RESOURCE, WATER_FOAM_RESOURCE];

/// The frozen built-in water simulation pass. The ID is deliberately kept
/// next to the adapter instead of being inferred from a display name: the
/// coordinator authenticates the typed recorder against this stable identity.
const WATER_SIMULATION_PASS: PassKey = PassKey(0x5000);
/// The frozen built-in spray-feedback producer pass.
const SPRAY_FEEDBACK_PASS: PassKey = PassKey(0x6020);
const WATER_AND_SPRAY_ACTIVE_PASSES: &[PassKey] = &[WATER_SIMULATION_PASS, SPRAY_FEEDBACK_PASS];

fn water_resource_templates(bytes: [u64; 2]) -> [ResourceTemplate; 2] {
    [
        ResourceTemplate {
            key: WATER_SURFACE_RESOURCE,
            lifetime: ResourceLifetime::Persistent,
            layout: ResourceLayout::Buffer {
                bytes: bytes[0],
                usage: prism_render_architecture::render_fabric::BufferUsages::STORAGE,
            },
            alignment: 16,
        },
        ResourceTemplate {
            key: WATER_FOAM_RESOURCE,
            lifetime: ResourceLifetime::Persistent,
            layout: ResourceLayout::Buffer {
                bytes: bytes[1],
                usage: prism_render_architecture::render_fabric::BufferUsages::STORAGE,
            },
            alignment: 16,
        },
    ]
}

fn adapter_water_fabric() -> &'static DeviceFabric {
    static FABRIC: OnceLock<DeviceFabric> = OnceLock::new();
    FABRIC.get_or_init(|| {
        let catalog = prism_render_architecture::render_fabric::FeatureCatalog::new(
            ADAPTER_WATER_FEATURES,
            ADAPTER_WATER_KEYS,
        )
        .expect("water adapter catalog must be valid");
        let roots = FrozenRoots::from_build_profile(&catalog, &[WATER_FEATURE_ID], &[])
            .expect("water adapter roots must be valid");
        DeviceFabric::new(
            catalog,
            roots,
            CapabilitySet::WEBGPU_BASELINE,
            RenderQualityTier::High,
        )
        .expect("water adapter selection must be valid")
    })
}

fn adapter_spray_fabric() -> &'static DeviceFabric {
    static FABRIC: OnceLock<DeviceFabric> = OnceLock::new();
    FABRIC.get_or_init(|| {
        let catalog = FeatureCatalog::new(ADAPTER_SPRAY_FEATURES, ADAPTER_SPRAY_KEYS)
            .expect("spray adapter catalog must be valid");
        let roots = FrozenRoots::from_build_profile(&catalog, &[SPRAY_FEEDBACK_FEATURE_ID], &[])
            .expect("spray adapter roots must be valid");
        DeviceFabric::new(
            catalog,
            roots,
            CapabilitySet::WEBGPU_BASELINE,
            RenderQualityTier::High,
        )
        .expect("spray adapter selection must be valid")
    })
}

/// One real compute command supplied by the resident water prepare path.
#[derive(Clone)]
pub(crate) struct FabricWaterDispatch {
    pub(crate) pipeline: ComputePipeline,
    pub(crate) bind_group: BindGroup,
    pub(crate) bind_group_index: u32,
    pub(crate) workgroups: [u32; 3],
}

/// Real water resources handed from the resident water prepare path.
///
/// No default value exists on purpose. A packet is admitted only when all
/// two buffers are real, large enough for the declared Fabric window, and at
/// least one real pipeline/bind-group dispatch is present.
pub(crate) struct FabricWaterDispatchInput {
    pub(crate) frame: u64,
    pub(crate) buffers: [Buffer; 2],
    pub(crate) buffer_bytes: [u64; 2],
    pub(crate) dispatches: Vec<FabricWaterDispatch>,
}

/// Result of appending one real water producer slice to a shared coordinator
/// batch. The caller must perform `history_reset` before the batch is encoded
/// when the producer reports `requires_history_reset`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FabricWaterBatchAppendResult {
    pub(crate) pass_count: usize,
    pub(crate) resource_count: usize,
    pub(crate) dispatch_count: usize,
    pub(crate) requires_history_reset: bool,
}

#[derive(Debug, Error)]
pub(crate) enum FabricWaterBatchAppendError {
    #[error("SceneFabric water adapter requires a real spray producer history")]
    MissingSprayHistory,
    #[error("SceneFabric water adapter rejected a non-surface object identity")]
    InvalidObjectIdentity,
    #[error("SceneFabric water adapter rejected an incomplete water Fabric plan")]
    IncompleteFabricPlan,
    #[error("SceneFabric water adapter rejected a spray history before frame zero")]
    SprayHistoryBeforeFrameZero,
    #[error("SceneFabric water adapter rejected an invalid spray history binding")]
    InvalidSprayHistoryBinding,
    #[error("SceneFabric water adapter pipeline is not ready for {kernel:?}")]
    WaterPipelineNotReady { kernel: WaterKernel },
    #[error("SceneFabric spray adapter pipeline {index} is not ready")]
    SprayPipelineNotReady { index: usize },
    #[error("SceneFabric water adapter rejected a zero workgroup count")]
    ZeroDispatch,
    #[error("SceneFabric water producer template {key:?} conflicts with an existing template")]
    TemplateConflict { key: ResourceKey },
    #[error(transparent)]
    CoordinatorInput(#[from] SceneFabricCoordinatorInputError),
}

impl FabricWaterDispatchInput {
    pub(crate) fn new(
        frame: u64,
        buffers: [Buffer; 2],
        buffer_bytes: [u64; 2],
        dispatches: Vec<FabricWaterDispatch>,
    ) -> Self {
        Self {
            frame,
            buffers,
            buffer_bytes,
            dispatches,
        }
    }
}

fn validate_template_append(
    existing: &[ResourceTemplate],
    incoming: &[ResourceTemplate],
) -> Result<(), FabricWaterBatchAppendError> {
    for template in incoming {
        if let Some(previous) = existing
            .iter()
            .find(|candidate| candidate.key == template.key)
            && previous != template
        {
            return Err(FabricWaterBatchAppendError::TemplateConflict { key: template.key });
        }
    }
    Ok(())
}

fn append_missing_templates(existing: &mut Vec<ResourceTemplate>, incoming: &[ResourceTemplate]) {
    for template in incoming {
        if !existing
            .iter()
            .any(|candidate| candidate.key == template.key)
        {
            existing.push(*template);
        }
    }
}

fn validate_spray_history_bindings(
    frame: u64,
    owner: FabricHistoryOwner,
    producer: FabricHistoryBinding,
    previous: Option<FabricHistoryBinding>,
    expected_previous: PhysicalResource,
    expected_producer: PhysicalResource,
) -> Result<FabricHistoryBinding, FabricWaterBatchAppendError> {
    let previous = previous.ok_or(FabricWaterBatchAppendError::SprayHistoryBeforeFrameZero)?;
    if producer.owner != owner
        || previous.owner != owner
        || producer.binding.key != PARTICLE_SPRAY_RESOURCE
        || previous.binding.key != PARTICLE_SPRAY_RESOURCE
        || producer.binding.frame != frame
        || previous.binding.frame.checked_add(1) != Some(producer.binding.frame)
        || producer.template != previous.template
        || producer.binding.layout != producer.template.layout
        || previous.binding.layout != previous.template.layout
        || previous.binding.physical != expected_previous
        || producer.binding.physical != expected_producer
    {
        return Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding);
    }
    Ok(previous)
}

fn validate_prepared_spray(
    frame: u64,
    spray: &PreparedSpray,
) -> Result<
    (
        &bevy_render::render_resource::Buffer,
        &bevy_render::render_resource::Buffer,
        ResourceTemplate,
    ),
    FabricWaterBatchAppendError,
> {
    let producer = spray.producer_binding;
    let _previous = validate_spray_history_bindings(
        frame,
        spray.owner,
        producer,
        spray.previous_binding,
        PhysicalResource::Buffer {
            id: spray.feedback_leases[0].id(),
            offset: 0,
        },
        PhysicalResource::Buffer {
            id: spray.feedback_leases[1].id(),
            offset: 0,
        },
    )?;
    let previous_buffer = spray.feedback_leases[0].buffer();
    let producer_buffer = spray.feedback_leases[1].buffer();
    let ResourceLayout::Buffer { bytes, .. } = producer.template.layout else {
        return Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding);
    };
    if bytes == 0 || bytes > previous_buffer.size() || bytes > producer_buffer.size() {
        return Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding);
    }
    Ok((previous_buffer, producer_buffer, producer.template))
}

fn validate_workgroups(workgroups: [u32; 3]) -> Result<(), FabricWaterBatchAppendError> {
    if workgroups.contains(&0) {
        Err(FabricWaterBatchAppendError::ZeroDispatch)
    } else {
        Ok(())
    }
}

fn validate_dispatch_count(count: usize) -> Result<(), FabricWaterBatchAppendError> {
    if count == 0 {
        Err(FabricWaterBatchAppendError::ZeroDispatch)
    } else {
        Ok(())
    }
}

const fn history_reset_required(completed_history: bool) -> bool {
    !completed_history
}

fn water_object_item(
    body: &WaterGpuBody,
    key: ResourceKey,
    role: PayloadRole,
    layout: ResourceLayout,
    lifetime: ResourceLifetime,
    alignment: u64,
) -> FrameRenderItem {
    FrameRenderItem {
        object_id: body.object_id,
        domain: RenderDomain::Surface,
        history_key: body.history_key,
        motion_source: MotionSource::Rigid,
        payload: DomainPayload::Resource(ResourcePayload {
            resource: key,
            lifetime,
            size: layout.size().expect("water object resource must be sized"),
            alignment,
            layout,
            role,
        }),
    }
}

fn water_object_identity(
    body: &WaterGpuBody,
    role: PayloadRole,
) -> Result<ObjectResourceIdentity, FabricWaterBatchAppendError> {
    if body.object_id.domain() != RenderDomain::Surface {
        return Err(FabricWaterBatchAppendError::InvalidObjectIdentity);
    }
    Ok(ObjectResourceIdentity::new(
        body.object_id,
        body.history_key,
        role,
    ))
}

fn push_typed_water_dispatch<'a>(
    dispatches: &mut Vec<SceneFabricDispatch<'a>>,
    cache: &'a PipelineCache,
    pipelines: &WaterComputePipelines,
    kernel: WaterKernel,
    bind_group: &'a BindGroup,
    bind_group_index: u32,
    workgroups: [u32; 3],
) -> Result<(), FabricWaterBatchAppendError> {
    validate_workgroups(workgroups)?;
    let pipeline = cache
        .get_compute_pipeline(pipelines.pipeline(kernel))
        .ok_or(FabricWaterBatchAppendError::WaterPipelineNotReady { kernel })?;
    dispatches.push(SceneFabricDispatch {
        pipeline,
        bind_group,
        bind_group_index,
        workgroups,
        push_constants: None,
    });
    Ok(())
}

fn build_typed_water_dispatches<'a>(
    body: &'a WaterGpuBody,
    pipelines: &WaterComputePipelines,
    cache: &'a PipelineCache,
) -> Result<Vec<SceneFabricDispatch<'a>>, FabricWaterBatchAppendError> {
    let mut dispatches = Vec::new();
    let mut cascade = 0usize;
    for planned in &body.dispatches {
        if planned.kernel == WaterKernel::SpectrumIfft {
            let plan = plan_inverse_fft2(body.bind_groups.ocean_n);
            let full = body.bind_groups.ocean_n.div_ceil(8);
            let Some(spectrum_group) = body.bind_groups.spectrum_fft.get(cascade) else {
                return Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding);
            };
            push_typed_water_dispatch(
                &mut dispatches,
                cache,
                pipelines,
                WaterKernel::SpectrumEvolve,
                spectrum_group,
                wesl_group(WaterKernel::SpectrumEvolve),
                [full, full, 1],
            )?;
            for (ordinal, fft_pass) in plan.iter().enumerate() {
                let kernel = match fft_pass.entry {
                    FftEntry::BitReversal => WaterKernel::FftBitReverse,
                    FftEntry::Butterfly => WaterKernel::FftStage,
                    FftEntry::Normalize => WaterKernel::FftNormalize,
                };
                let groups_x = match fft_pass.entry {
                    FftEntry::Butterfly => (body.bind_groups.ocean_n / 2).div_ceil(8),
                    FftEntry::BitReversal | FftEntry::Normalize => full,
                };
                let Some(group_row) = body.bind_groups.butterfly_passes.get(ordinal) else {
                    return Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding);
                };
                for group in group_row.iter().take(4) {
                    push_typed_water_dispatch(
                        &mut dispatches,
                        cache,
                        pipelines,
                        kernel,
                        group,
                        wesl_group(kernel),
                        [groups_x, full, 1],
                    )?;
                }
            }
            push_typed_water_dispatch(
                &mut dispatches,
                cache,
                pipelines,
                WaterKernel::SpectrumAssemble,
                spectrum_group,
                wesl_group(WaterKernel::SpectrumAssemble),
                [full, full, 1],
            )?;
            cascade += 1;
        } else {
            push_typed_water_dispatch(
                &mut dispatches,
                cache,
                pipelines,
                planned.kernel,
                bind_group_for(planned.kernel, &body.bind_groups),
                wesl_group(planned.kernel),
                [planned.groups, 1, 1],
            )?;
        }
    }
    validate_dispatch_count(dispatches.len())?;
    Ok(dispatches)
}

fn build_typed_spray_dispatches<'a>(
    spray: &'a PreparedSpray,
    pipelines: &SprayPipelines,
    cache: &'a PipelineCache,
) -> Result<Vec<SceneFabricDispatch<'a>>, FabricWaterBatchAppendError> {
    let pipeline_ids = [pipelines.apply, pipelines.simulate, pipelines.publish];
    let workgroups = [spray.cells.div_ceil(64), 1, spray.cells.div_ceil(64)];
    let mut dispatches = Vec::with_capacity(pipeline_ids.len());
    for (index, id) in pipeline_ids.into_iter().enumerate() {
        let pipeline = cache
            .get_compute_pipeline(id)
            .ok_or(FabricWaterBatchAppendError::SprayPipelineNotReady { index })?;
        let groups = [workgroups[index], 1, 1];
        validate_workgroups(groups)?;
        dispatches.push(SceneFabricDispatch {
            pipeline,
            bind_group: &spray.bind_group,
            bind_group_index: 0,
            workgroups: groups,
            push_constants: None,
        });
    }
    validate_dispatch_count(dispatches.len())?;
    Ok(dispatches)
}

/// Builds and appends one real water/spray producer request to a shared
/// coordinator input. The request uses the frozen SceneFabric pass identities;
/// the small adapter catalog below is retained only for the legacy compatibility
/// runtime and is never used by this append path.
pub(crate) fn append_water_batch<'a, 'lease>(
    input: &mut SceneFabricCoordinatorInput<'a, 'lease>,
    producer_templates: &mut Vec<ResourceTemplate>,
    frame: u64,
    bodies: &'a WaterGpuBodies,
    pipelines: &WaterComputePipelines,
    cache: &'a PipelineCache,
    spray_pipelines: &'a SprayPipelines,
) -> Result<FabricWaterBatchAppendResult, FabricWaterBatchAppendError> {
    if bodies.bodies.is_empty() {
        return Err(FabricWaterBatchAppendError::ZeroDispatch);
    }

    // Build every body locally first. The coordinator input is mutated only
    // after all physical bindings, identities and dispatches are valid.
    let mut items = Vec::new();
    let mut object_resources = Vec::new();
    let mut water_dispatches = Vec::new();
    let mut spray_dispatches = Vec::new();
    let mut max_surface_bytes = 0;
    let mut max_foam_bytes = 0;
    let mut max_spray_bytes = 0;
    let mut extent_size = 1;
    let mut requires_history_reset = false;

    for body in &bodies.bodies {
        if !body.fabric.is_link_complete() {
            return Err(FabricWaterBatchAppendError::IncompleteFabricPlan);
        }
        let spray = body
            .spray
            .as_ref()
            .ok_or(FabricWaterBatchAppendError::MissingSprayHistory)?;
        let (previous_spray, producer_spray, spray_template) =
            validate_prepared_spray(frame, spray)?;
        let body_water_dispatches = build_typed_water_dispatches(body, pipelines, cache)?;
        let body_spray_dispatches = build_typed_spray_dispatches(spray, spray_pipelines, cache)?;
        water_dispatches.extend(body_water_dispatches);
        spray_dispatches.extend(body_spray_dispatches);
        extent_size = extent_size.max(body.bind_groups.ocean_n.max(1));
        requires_history_reset |= history_reset_required(spray.completed_history);

        let water_templates = water_resource_templates([
            body.buffers.surface_mesh_displacement.size(),
            body.buffers.foam_out.size(),
        ]);
        max_surface_bytes = max_surface_bytes.max(body.buffers.surface_mesh_displacement.size());
        max_foam_bytes = max_foam_bytes.max(body.buffers.foam_out.size());
        max_spray_bytes = max_spray_bytes.max(
            spray_template
                .layout
                .size()
                .expect("spray template must be sized"),
        );

        let surface_identity = water_object_identity(
            body,
            prism_render_architecture::water::fabric::WATER_SURFACE_RESOURCE_ROLE,
        )?;
        let foam_identity = water_object_identity(
            body,
            prism_render_architecture::water::fabric::WATER_FOAM_RESOURCE_ROLE,
        )?;
        let spray_identity = water_object_identity(
            body,
            prism_render_architecture::water::fabric::WATER_SPRAY_RESOURCE_ROLE,
        )?;
        let surface_layout = water_templates[0].layout;
        let foam_layout = water_templates[1].layout;
        let spray_layout = spray_template.layout;

        items.extend([
            water_object_item(
                body,
                WATER_SURFACE_RESOURCE,
                surface_identity.role(),
                surface_layout,
                water_templates[0].lifetime,
                water_templates[0].alignment,
            ),
            water_object_item(
                body,
                WATER_FOAM_RESOURCE,
                foam_identity.role(),
                foam_layout,
                water_templates[1].lifetime,
                water_templates[1].alignment,
            ),
            water_object_item(
                body,
                PARTICLE_SPRAY_RESOURCE,
                spray_identity.role(),
                spray_layout,
                spray_template.lifetime,
                spray_template.alignment,
            ),
        ]);
        let previous = spray.previous_binding.expect("validated previous spray binding");
        object_resources.extend([
            crate::fabric_runtime::SceneFabricObjectResource {
                identity: surface_identity,
                resource: SceneFabricResource::ImportedBuffer {
                    key: WATER_SURFACE_RESOURCE,
                    frame,
                    version: 0,
                    buffer: &body.buffers.surface_mesh_displacement,
                    offset: 0,
                    entry_state: BufferState::initial(),
                },
                layout: surface_layout,
            },
            crate::fabric_runtime::SceneFabricObjectResource {
                identity: foam_identity,
                resource: SceneFabricResource::ImportedBuffer {
                    key: WATER_FOAM_RESOURCE,
                    frame,
                    version: 0,
                    buffer: &body.buffers.foam_out,
                    offset: 0,
                    entry_state: BufferState::initial(),
                },
                layout: foam_layout,
            },
            crate::fabric_runtime::SceneFabricObjectResource {
                identity: spray_identity,
                resource: SceneFabricResource::ImportedBuffer {
                    key: PARTICLE_SPRAY_RESOURCE,
                    frame: previous.binding.frame,
                    version: previous.binding.version,
                    buffer: previous_spray,
                    offset: 0,
                    entry_state: BufferState::initial(),
                },
                layout: spray_layout,
            },
            crate::fabric_runtime::SceneFabricObjectResource {
                identity: spray_identity,
                resource: SceneFabricResource::ImportedBuffer {
                    key: PARTICLE_SPRAY_RESOURCE,
                    frame,
                    version: spray.producer_binding.binding.version,
                    buffer: producer_spray,
                    offset: 0,
                    entry_state: BufferState::initial(),
                },
                layout: spray_layout,
            },
        ]);
    }

    validate_dispatch_count(water_dispatches.len())?;
    validate_dispatch_count(spray_dispatches.len())?;
    let dispatch_count = water_dispatches.len() + spray_dispatches.len();
    let templates = [
        ResourceTemplate {
            key: WATER_SURFACE_RESOURCE,
            lifetime: ResourceLifetime::Persistent,
            layout: ResourceLayout::Buffer {
                bytes: max_surface_bytes,
                usage: prism_render_architecture::render_fabric::BufferUsages::STORAGE,
            },
            alignment: 16,
        },
        ResourceTemplate {
            key: WATER_FOAM_RESOURCE,
            lifetime: ResourceLifetime::Persistent,
            layout: ResourceLayout::Buffer {
                bytes: max_foam_bytes,
                usage: prism_render_architecture::render_fabric::BufferUsages::STORAGE,
            },
            alignment: 16,
        },
        ResourceTemplate {
            key: PARTICLE_SPRAY_RESOURCE,
            lifetime: ResourceLifetime::Persistent,
            layout: ResourceLayout::Buffer {
                bytes: max_spray_bytes,
                usage: prism_render_architecture::render_fabric::BufferUsages::STORAGE,
            },
            alignment: 16,
        },
    ];
    validate_template_append(producer_templates, &templates)?;
    input.append_owned_parts(
        frame,
        Extent3d::new_2d(extent_size, extent_size),
        items,
        WATER_AND_SPRAY_ACTIVE_PASSES,
        &[],
        Vec::new(),
        prism_render_architecture::water::fabric::WATER_ADAPTER_OBJECT_ACCESSES,
        object_resources,
        vec![
            SceneFabricPass::Compute {
                pass: WATER_SIMULATION_PASS,
                dispatches: water_dispatches,
            },
            SceneFabricPass::Compute {
                pass: SPRAY_FEEDBACK_PASS,
                dispatches: spray_dispatches,
            },
        ],
    )?;
    append_missing_templates(producer_templates, &templates);
    Ok(FabricWaterBatchAppendResult {
        pass_count: WATER_AND_SPRAY_ACTIVE_PASSES.len(),
        resource_count: bodies.bodies.len() * 4,
        dispatch_count,
        requires_history_reset,
    })
}

impl SceneFabric {
    /// Exposes the water producer boundary through the already-public scene
    /// fabric handle without widening the shading module itself.
    pub(crate) fn append_water_batch<'a, 'lease>(
        &self,
        input: &mut SceneFabricCoordinatorInput<'a, 'lease>,
        producer_templates: &mut Vec<ResourceTemplate>,
        frame: u64,
        bodies: &'a WaterGpuBodies,
        pipelines: &WaterComputePipelines,
        cache: &'a PipelineCache,
        spray_pipelines: &'a SprayPipelines,
    ) -> Result<FabricWaterBatchAppendResult, FabricWaterBatchAppendError> {
        append_water_batch(
            input,
            producer_templates,
            frame,
            bodies,
            pipelines,
            cache,
            spray_pipelines,
        )
    }
}

/// The prepared Fabric packet. Its RHI leases live through native encoding.
pub(crate) struct FabricWaterRuntime {
    graph: RuntimeFeatureGraph,
    _buffers: [crate::gpu::rhi::SceneRhiImportedBuffer; 2],
    _pipelines: Vec<crate::gpu::rhi::SceneRhiImportedComputePipeline>,
    _bind_groups: Vec<crate::gpu::rhi::SceneRhiImportedBindGroup>,
    dispatch_count: usize,
    frame: u64,
}

impl FabricWaterRuntime {
    pub(crate) const fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    pub(crate) const fn frame(&self) -> u64 {
        self.frame
    }

    #[cfg(test)]
    pub(crate) fn record_into(
        self,
        rhi: &SceneRhi,
        context: &mut RenderContext,
    ) -> Result<RecordedGraph, FabricWaterRuntimeError> {
        let recorded = self.graph.record(rhi.device().as_ref());
        let native = rhi.queue().encode(recorded.commands());
        context.add_command_buffer(native);
        Ok(recorded)
    }
}

/// Fabric runtime for the actual per-instance particle feedback dispatch.
/// The two imported graph resources are the exact lagged read candidate and
/// current-frame producer backing allocations retained by `SprayHistory`.
pub(crate) struct FabricSprayRuntime {
    graph: RuntimeFeatureGraph,
    _feedback_leases: [Arc<crate::gpu::rhi::SceneRhiImportedBuffer>; 2],
    _pipelines: Vec<crate::gpu::rhi::SceneRhiImportedComputePipeline>,
    _bind_groups: Vec<crate::gpu::rhi::SceneRhiImportedBindGroup>,
    frame: u64,
    completed_history: bool,
}

impl FabricSprayRuntime {
    pub(crate) const fn frame(&self) -> u64 {
        self.frame
    }

    pub(crate) const fn used_completed_history(&self) -> bool {
        self.completed_history
    }

    #[cfg(test)]
    pub(crate) fn record_into(
        self,
        rhi: &SceneRhi,
        context: &mut RenderContext,
    ) -> Result<RecordedGraph, FabricWaterRuntimeError> {
        let recorded = self.graph.record(rhi.device().as_ref());
        let native = rhi.queue().encode(recorded.commands());
        context.add_command_buffer(native);
        Ok(recorded)
    }
}

pub(crate) fn prepare_spray_feedback_runtime(
    scene_fabric: &SceneFabric,
    spray: &PreparedSpray,
    pipelines: &SprayPipelines,
    cache: &PipelineCache,
    rhi: &SceneRhi,
) -> Result<FabricSprayRuntime, FabricWaterRuntimeError> {
    let selected = scene_fabric
        .0
        .admit(SPRAY_FEEDBACK_FEATURE_ID)
        .map_err(|error| FabricWaterRuntimeError::FrozenSelection(error.to_string()))?;
    if selected.variant_id() != prism_render_architecture::render_fabric::VariantId(0x6020)
        || !selected
            .passes()
            .iter()
            .any(|pass| pass.id == ADAPTER_SPRAY_PASSES[0].id)
    {
        return Err(FabricWaterRuntimeError::FrozenSprayPassUnavailable);
    }

    let producer = spray.producer_binding;
    let previous = spray
        .previous_binding
        .ok_or(FabricWaterRuntimeError::SprayHistoryBeforeFrameZero)?;
    if producer.owner != spray.owner
        || previous.owner != spray.owner
        || producer.binding.key != PARTICLE_SPRAY_RESOURCE
        || previous.binding.key != PARTICLE_SPRAY_RESOURCE
        || previous.binding.frame.checked_add(1) != Some(producer.binding.frame)
        || producer.template != previous.template
        || producer.binding.layout != producer.template.layout
        || previous.binding.layout != previous.template.layout
    {
        return Err(FabricWaterRuntimeError::InvalidSprayHistoryBinding);
    }

    let buffer_id = |binding: FrameResourceBinding| match binding.physical {
        PhysicalResource::Buffer { id, offset: 0 } => Some(id),
        _ => None,
    };
    if buffer_id(previous.binding) != Some(spray.feedback_leases[0].id())
        || buffer_id(producer.binding) != Some(spray.feedback_leases[1].id())
    {
        return Err(FabricWaterRuntimeError::InvalidSprayHistoryBinding);
    }

    let frame = producer.binding.frame;
    let templates = [producer.template];
    let bindings = [previous.binding, producer.binding];
    let compiled = adapter_spray_fabric().compile(
        &templates,
        frame,
        &bindings,
        &[] as &[FrameRenderItem],
        GraphLimits::default(),
    )?;
    let previous_id = buffer_id(previous.binding).expect("validated spray history buffer");
    let producer_id = buffer_id(producer.binding).expect("validated spray producer buffer");
    let imported = [
        RuntimeImport::Buffer {
            resource: compiled
                .resource_id(PARTICLE_SPRAY_RESOURCE, previous.binding.frame)
                .expect("compiled lagged spray resource"),
            imported: ImportedBuffer {
                buffer: previous_id,
                entry_state: BufferState::initial(),
            },
        },
        RuntimeImport::Buffer {
            resource: compiled
                .resource_id(PARTICLE_SPRAY_RESOURCE, frame)
                .expect("compiled current spray resource"),
            imported: ImportedBuffer {
                buffer: producer_id,
                entry_state: BufferState::initial(),
            },
        },
    ];

    let pipeline_ids = [pipelines.apply, pipelines.simulate, pipelines.publish];
    let workgroups = [spray.cells.div_ceil(64), 1, spray.cells.div_ceil(64)];
    let mut commands = Vec::with_capacity(pipeline_ids.len());
    let mut pipeline_leases = Vec::with_capacity(pipeline_ids.len());
    let mut bind_group_leases = Vec::with_capacity(pipeline_ids.len());
    for (index, id) in pipeline_ids.into_iter().enumerate() {
        let pipeline = cache
            .get_compute_pipeline(id)
            .ok_or(FabricWaterRuntimeError::SprayPipelineNotReady { index })?;
        let pipeline = rhi.import_compute_pipeline(pipeline);
        let bind_group = rhi.import_bind_group(&spray.bind_group);
        commands.push(DispatchCommand {
            pipeline: pipeline.id(),
            bind_group: bind_group.id(),
            bind_group_index: 0,
            workgroups: [workgroups[index.min(2)], 1, 1],
        });
        pipeline_leases.push(pipeline);
        bind_group_leases.push(bind_group);
    }

    let recorders = vec![RuntimePassBinding::new(
        ADAPTER_SPRAY_PASSES[0].id,
        move |context| {
            for command in commands {
                context
                    .commands()
                    .set_compute_pipeline(command.pipeline)
                    .set_compute_bind_group(
                        command.bind_group_index,
                        command.bind_group,
                        Vec::new(),
                    )
                    .dispatch(
                        command.workgroups[0],
                        command.workgroups[1],
                        command.workgroups[2],
                    );
            }
        },
    )];
    let graph = compiled.prepare_runtime(Extent3d::new_2d(1, 1), &imported, recorders)?;
    Ok(FabricSprayRuntime {
        graph,
        _feedback_leases: spray.feedback_leases.clone(),
        _pipelines: pipeline_leases,
        _bind_groups: bind_group_leases,
        frame,
        completed_history: spray.completed_history,
    })
}

pub(crate) fn prepare_water_runtime_from_input(
    scene_fabric: &SceneFabric,
    input: &FabricWaterDispatchInput,
    rhi: &SceneRhi,
) -> Result<FabricWaterRuntime, FabricWaterRuntimeError> {
    admit_frozen_water(scene_fabric)?;
    if input.dispatches.is_empty() {
        return Err(FabricWaterRuntimeError::EmptyDispatchSchedule);
    }
    if input.buffer_bytes.contains(&0) {
        return Err(FabricWaterRuntimeError::BufferTooSmall);
    }
    if input
        .dispatches
        .iter()
        .any(|dispatch| dispatch.workgroups.iter().any(|&count| count == 0))
    {
        return Err(FabricWaterRuntimeError::ZeroDispatch);
    }

    let surface = rhi.import_buffer(&input.buffers[0]);
    let foam = rhi.import_buffer(&input.buffers[1]);
    let templates = water_resource_templates(input.buffer_bytes);
    let bindings = [
        FrameResourceBinding {
            key: WATER_SURFACE_RESOURCE,
            frame: input.frame,
            version: 0,
            physical: PhysicalResource::Buffer {
                id: surface.id(),
                offset: 0,
            },
            layout: templates[0].layout,
            alignment: templates[0].alignment,
        },
        FrameResourceBinding {
            key: WATER_FOAM_RESOURCE,
            frame: input.frame,
            version: 0,
            physical: PhysicalResource::Buffer {
                id: foam.id(),
                offset: 0,
            },
            layout: templates[1].layout,
            alignment: templates[1].alignment,
        },
    ];

    // This catalog only lowers the already-admitted water pass. It does not
    // choose a second scene/composition implementation; SceneFabric admission
    // above remains the source of truth for the device-lifetime selection.
    let compiled = adapter_water_fabric().compile(
        &templates,
        input.frame,
        &bindings,
        &[] as &[FrameRenderItem],
        GraphLimits::default(),
    )?;

    let imported = [
        RuntimeImport::Buffer {
            resource: compiled
                .resource_id(WATER_SURFACE_RESOURCE, input.frame)
                .expect("compiled water surface resource"),
            imported: ImportedBuffer {
                buffer: surface.id(),
                entry_state: BufferState::initial(),
            },
        },
        RuntimeImport::Buffer {
            resource: compiled
                .resource_id(WATER_FOAM_RESOURCE, input.frame)
                .expect("compiled water foam resource"),
            imported: ImportedBuffer {
                buffer: foam.id(),
                entry_state: BufferState::initial(),
            },
        },
    ];

    let mut commands = Vec::with_capacity(input.dispatches.len());
    let mut pipelines = Vec::with_capacity(input.dispatches.len());
    let mut bind_groups = Vec::with_capacity(input.dispatches.len());
    for dispatch in &input.dispatches {
        let pipeline = rhi.import_compute_pipeline(&dispatch.pipeline);
        let bind_group = rhi.import_bind_group(&dispatch.bind_group);
        commands.push(DispatchCommand {
            pipeline: pipeline.id(),
            bind_group: bind_group.id(),
            bind_group_index: dispatch.bind_group_index,
            workgroups: dispatch.workgroups,
        });
        pipelines.push(pipeline);
        bind_groups.push(bind_group);
    }
    if commands.is_empty() {
        return Err(FabricWaterRuntimeError::EmptyRecordedCommands);
    }

    let recorders = vec![RuntimePassBinding::new(PassKey(0x5000), move |context| {
        for command in commands {
            context
                .commands()
                .set_compute_pipeline(command.pipeline)
                .set_compute_bind_group(command.bind_group_index, command.bind_group, Vec::new())
                .dispatch(
                    command.workgroups[0],
                    command.workgroups[1],
                    command.workgroups[2],
                );
        }
    })];
    let graph = compiled.prepare_runtime(Extent3d::new_2d(1, 1), &imported, recorders)?;
    Ok(FabricWaterRuntime {
        graph,
        _buffers: [surface, foam],
        _pipelines: pipelines,
        _bind_groups: bind_groups,
        dispatch_count: input.dispatches.len(),
        frame: input.frame,
    })
}

/// Adapts the resident production water body into the narrow Fabric packet.
///
/// This is the call used by the existing water Core3d recorder. Every command
/// below comes from the body's golden schedule and Bevy's live pipeline cache;
/// the adapter does not create a parallel water schedule.
pub(crate) fn prepare_water_runtime(
    scene_fabric: &SceneFabric,
    frame: u64,
    body: &WaterGpuBody,
    pipelines: &WaterComputePipelines,
    cache: &PipelineCache,
    rhi: &SceneRhi,
) -> Result<FabricWaterRuntime, FabricWaterRuntimeError> {
    let dispatches = build_real_dispatches(body, pipelines, cache)?;
    let input = FabricWaterDispatchInput::new(
        frame,
        [
            body.buffers.surface_mesh_displacement.clone(),
            body.buffers.foam_out.clone(),
        ],
        [
            body.buffers.surface_mesh_displacement.size(),
            body.buffers.foam_out.size(),
        ],
        dispatches,
    );
    prepare_water_runtime_from_input(scene_fabric, &input, rhi)
}

fn build_real_dispatches(
    body: &WaterGpuBody,
    pipelines: &WaterComputePipelines,
    cache: &PipelineCache,
) -> Result<Vec<FabricWaterDispatch>, FabricWaterRuntimeError> {
    let mut commands = Vec::new();
    let mut cascade = 0usize;
    for dispatch in &body.dispatches {
        if dispatch.kernel == WaterKernel::SpectrumIfft {
            let plan = plan_inverse_fft2(body.bind_groups.ocean_n);
            let full = body.bind_groups.ocean_n.div_ceil(8);
            let Some(spectrum_group) = body.bind_groups.spectrum_fft.get(cascade) else {
                return Err(FabricWaterRuntimeError::MissingSpectrumGroup { cascade });
            };
            push_dispatch(
                &mut commands,
                cache,
                pipelines,
                WaterKernel::SpectrumEvolve,
                wesl_group(WaterKernel::SpectrumEvolve),
                spectrum_group,
                full,
                full,
                1,
            )?;
            for grid in 0..4 {
                for (ordinal, fft_pass) in plan.iter().enumerate() {
                    let kernel = match fft_pass.entry {
                        FftEntry::BitReversal => WaterKernel::FftBitReverse,
                        FftEntry::Butterfly => WaterKernel::FftStage,
                        FftEntry::Normalize => WaterKernel::FftNormalize,
                    };
                    let groups_x = match fft_pass.entry {
                        FftEntry::Butterfly => (body.bind_groups.ocean_n / 2).div_ceil(8),
                        FftEntry::BitReversal | FftEntry::Normalize => full,
                    };
                    let Some(group_row) = body.bind_groups.butterfly_passes.get(ordinal) else {
                        return Err(FabricWaterRuntimeError::MissingButterflyGroup { ordinal });
                    };
                    let Some(group) = group_row.get(grid) else {
                        return Err(FabricWaterRuntimeError::MissingButterflyGrid { grid });
                    };
                    push_dispatch(
                        &mut commands,
                        cache,
                        pipelines,
                        kernel,
                        wesl_group(kernel),
                        group,
                        groups_x,
                        full,
                        1,
                    )?;
                }
            }
            push_dispatch(
                &mut commands,
                cache,
                pipelines,
                WaterKernel::SpectrumAssemble,
                wesl_group(WaterKernel::SpectrumAssemble),
                spectrum_group,
                full,
                full,
                1,
            )?;
            cascade += 1;
            continue;
        }

        let kernel = dispatch.kernel;
        let group = bind_group_for(kernel, &body.bind_groups);
        push_dispatch(
            &mut commands,
            cache,
            pipelines,
            kernel,
            wesl_group(kernel),
            group,
            dispatch.groups,
            1,
            1,
        )?;
    }
    Ok(commands)
}

fn push_dispatch(
    commands: &mut Vec<FabricWaterDispatch>,
    cache: &PipelineCache,
    pipelines: &WaterComputePipelines,
    kernel: WaterKernel,
    bind_group_index: u32,
    bind_group: &BindGroup,
    x: u32,
    y: u32,
    z: u32,
) -> Result<(), FabricWaterRuntimeError> {
    let pipeline = cache
        .get_compute_pipeline(pipelines.pipeline(kernel))
        .ok_or(FabricWaterRuntimeError::PipelineNotReady { kernel })?;
    commands.push(FabricWaterDispatch {
        pipeline: pipeline.clone(),
        bind_group: bind_group.clone(),
        bind_group_index,
        workgroups: [x, y, z],
    });
    Ok(())
}

fn bind_group_for(kernel: WaterKernel, groups: &WaterBodyBindGroups) -> &BindGroup {
    match kernel {
        WaterKernel::SpectrumIfft | WaterKernel::GerstnerDisplace => &groups.ocean,
        WaterKernel::SurfaceReconstruct => &groups.surface_reconstruct,
        WaterKernel::PbfComputeLambda | WaterKernel::PbfDensitySolve => &groups.pbf,
        WaterKernel::SprayEmit => &groups.spray,
        WaterKernel::SweStep => &groups.swe,
        WaterKernel::FoamAdvect => &groups.foam,
        WaterKernel::WaterlineMask => &groups.waterline,
        WaterKernel::CausticsProject => &groups.caustics,
        WaterKernel::DispersionRefract => &groups.dispersion,
        WaterKernel::UnderwaterVolume => &groups.underwater,
        WaterKernel::WetnessStep => &groups.wetness,
        WaterKernel::CouplingReadback => &groups.coupling,
        WaterKernel::SurfaceMesh => &groups.surface_mesh,
        WaterKernel::FlipMacP2G | WaterKernel::FlipMacFacesNormalize => &groups.mac_p2g,
        WaterKernel::FlipMacDivergence
        | WaterKernel::FlipMacPressure
        | WaterKernel::FlipMacProject => &groups.mac_solve,
        WaterKernel::FlipMacG2P => &groups.mac_g2p,
        WaterKernel::FlipCellHistogram => &groups.cell_histogram,
        WaterKernel::FlipCellScan => &groups.cell_scan,
        WaterKernel::FlipCellScatter => &groups.cell_scatter,
        WaterKernel::FlipParticleReorder => &groups.particle_reorder,
        WaterKernel::SpectrumEvolve
        | WaterKernel::SpectrumAssemble
        | WaterKernel::FftBitReverse
        | WaterKernel::FftStage
        | WaterKernel::FftNormalize => &groups.spectrum_fft[0],
    }
}

#[derive(Clone, Copy)]
struct DispatchCommand {
    pipeline: ComputePipelineId,
    bind_group: BindGroupId,
    bind_group_index: u32,
    workgroups: [u32; 3],
}

fn admit_frozen_water(scene_fabric: &SceneFabric) -> Result<(), FabricWaterRuntimeError> {
    let selected = scene_fabric
        .0
        .admit(WATER_FEATURE_ID)
        .map_err(|error| FabricWaterRuntimeError::FrozenSelection(error.to_string()))?;
    if selected.variant_id() != WATER_VARIANT_ID {
        return Err(FabricWaterRuntimeError::FrozenWaterVariant {
            expected: WATER_VARIANT_ID,
            actual: selected.variant_id(),
        });
    }
    if !selected
        .passes()
        .iter()
        .any(|pass| pass.id == ADAPTER_WATER_PASSES[0].id)
    {
        return Err(FabricWaterRuntimeError::FrozenWaterPassUnavailable);
    }
    Ok(())
}

#[derive(Debug, Error)]
pub(crate) enum FabricWaterRuntimeError {
    #[error("frozen SceneFabric water admission failed: {0}")]
    FrozenSelection(String),
    #[error("frozen SceneFabric selected water variant {actual:?}, expected {expected:?}")]
    FrozenWaterVariant {
        expected: prism_render_architecture::render_fabric::VariantId,
        actual: prism_render_architecture::render_fabric::VariantId,
    },
    #[error("frozen SceneFabric water selection has no adapter-compatible compute pass")]
    FrozenWaterPassUnavailable,
    #[error("frozen SceneFabric selection has no spray-feedback producer pass")]
    FrozenSprayPassUnavailable,
    #[error("spray Fabric history cannot import a frame before frame zero")]
    SprayHistoryBeforeFrameZero,
    #[error("spray Fabric history binding does not match its stable allocation lease")]
    InvalidSprayHistoryBinding,
    #[error("spray feedback compute pipeline {index} is not ready")]
    SprayPipelineNotReady { index: usize },
    #[error("water adapter has no real dispatch schedule")]
    EmptyDispatchSchedule,
    #[error("water adapter imported buffer is smaller than its declared Fabric window")]
    BufferTooSmall,
    #[error("water adapter rejected a zero workgroup count")]
    ZeroDispatch,
    #[error("water adapter has no real RHI commands")]
    EmptyRecordedCommands,
    #[error("water compute pipeline is not ready: {kernel:?}")]
    PipelineNotReady { kernel: WaterKernel },
    #[error("water body has no spectrum bind group for cascade {cascade}")]
    MissingSpectrumGroup { cascade: usize },
    #[error("water body has no FFT butterfly bind group for ordinal {ordinal}")]
    MissingButterflyGroup { ordinal: usize },
    #[error("water body has no FFT butterfly bind group for grid {grid}")]
    MissingButterflyGrid { grid: usize },
    #[error("Fabric compile failed: {0}")]
    Compile(#[from] prism_render_architecture::render_fabric::FabricCompileError),
    #[error("Fabric runtime preparation failed: {0}")]
    Runtime(#[from] prism_render_architecture::render_fabric::FabricRuntimeError),
}

#[cfg(test)]
mod spray_history_tests {
    use super::*;
    use prism_render_architecture::{
        frame_graph::ResourceLifetime,
        render_fabric::{BufferId, BufferUsages},
    };

    fn spray_template() -> ResourceTemplate {
        ResourceTemplate {
            key: PARTICLE_SPRAY_RESOURCE,
            lifetime: ResourceLifetime::Persistent,
            layout: ResourceLayout::Buffer {
                bytes: 256,
                usage: BufferUsages::STORAGE,
            },
            alignment: 16,
        }
    }

    fn binding(frame: u64, id: u32) -> FrameResourceBinding {
        let template = spray_template();
        FrameResourceBinding {
            key: PARTICLE_SPRAY_RESOURCE,
            frame,
            version: 7,
            physical: PhysicalResource::Buffer {
                id: BufferId::from_parts(id, 1),
                offset: 0,
            },
            layout: template.layout,
            alignment: template.alignment,
        }
    }

    fn history_binding(frame: u64, id: u32) -> FabricHistoryBinding {
        let template = spray_template();
        FabricHistoryBinding {
            owner: FabricHistoryOwner::Instance(
                crate::gpu::fabric_history::FabricHistoryInstanceId::new(7),
            ),
            template,
            binding: binding(frame, id),
        }
    }

    #[test]
    fn spray_history_requires_exact_lag_one_and_matching_physical_leases() {
        let owner = FabricHistoryOwner::Instance(
            crate::gpu::fabric_history::FabricHistoryInstanceId::new(7),
        );
        let previous = history_binding(10, 31);
        let producer = history_binding(11, 32);
        assert!(validate_spray_history_bindings(
            11,
            owner,
            producer,
            Some(previous),
            previous.binding.physical,
            producer.binding.physical,
        )
        .is_ok());

        let wrong_frame = history_binding(9, 31);
        assert!(matches!(
            validate_spray_history_bindings(
                11,
                owner,
                producer,
                Some(wrong_frame),
                wrong_frame.binding.physical,
                producer.binding.physical,
            ),
            Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding)
        ));

        let mut wrong_key = previous;
        wrong_key.binding.key = ResourceKey::engine(0xdead);
        assert!(matches!(
            validate_spray_history_bindings(
                11,
                owner,
                producer,
                Some(wrong_key),
                wrong_key.binding.physical,
                producer.binding.physical,
            ),
            Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding)
        ));

        let mut wrong_layout = producer;
        wrong_layout.template.layout = ResourceLayout::Buffer {
            bytes: 512,
            usage: BufferUsages::STORAGE,
        };
        assert!(matches!(
            validate_spray_history_bindings(
                11,
                owner,
                wrong_layout,
                Some(previous),
                previous.binding.physical,
                wrong_layout.binding.physical,
            ),
            Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding)
        ));

        assert!(matches!(
            validate_spray_history_bindings(
                11,
                owner,
                producer,
                Some(previous),
                previous.binding.physical,
                PhysicalResource::Buffer {
                    id: BufferId::from_parts(99, 1),
                    offset: 0,
                },
            ),
            Err(FabricWaterBatchAppendError::InvalidSprayHistoryBinding)
        ));
    }

    #[test]
    fn incomplete_history_requests_reset_without_fabricating_a_binding() {
        assert!(history_reset_required(false));
        assert!(!history_reset_required(true));
        let owner = FabricHistoryOwner::Instance(
            crate::gpu::fabric_history::FabricHistoryInstanceId::new(7),
        );
        let producer = history_binding(1, 32);
        assert!(matches!(
            validate_spray_history_bindings(
                1,
                owner,
                producer,
                None,
                producer.binding.physical,
                producer.binding.physical,
            ),
            Err(FabricWaterBatchAppendError::SprayHistoryBeforeFrameZero)
        ));
    }

    #[test]
    fn conflicting_templates_are_rejected_before_append_mutation() {
        let existing = vec![spray_template()];
        let mut incoming = spray_template();
        incoming.layout = ResourceLayout::Buffer {
            bytes: 512,
            usage: BufferUsages::STORAGE,
        };
        assert!(matches!(
            validate_template_append(&existing, &[incoming]),
            Err(FabricWaterBatchAppendError::TemplateConflict {
                key: PARTICLE_SPRAY_RESOURCE
            })
        ));
    }

    #[test]
    fn empty_or_zero_dispatch_shapes_are_rejected() {
        assert!(matches!(
            validate_dispatch_count(0),
            Err(FabricWaterBatchAppendError::ZeroDispatch)
        ));
        assert!(matches!(
            validate_workgroups([1, 0, 1]),
            Err(FabricWaterBatchAppendError::ZeroDispatch)
        ));
        assert!(validate_dispatch_count(5).is_ok());
        assert!(validate_workgroups([1, 2, 1]).is_ok());
    }

    #[test]
    fn production_spray_pass_lowers_exact_lag_one_and_current_bindings() {
        let pass = ADAPTER_SPRAY_PASSES[0];
        assert_eq!(pass.accesses.len(), 2);
        assert_eq!(pass.accesses[0].key, PARTICLE_SPRAY_RESOURCE);
        assert_eq!(pass.accesses[0].access, AccessKind::StorageRead);
        assert_eq!(pass.accesses[0].frame_lag.unwrap().frames(), 1);
        assert_eq!(pass.accesses[1].key, PARTICLE_SPRAY_RESOURCE);
        assert_eq!(pass.accesses[1].access, AccessKind::StorageWrite);
        assert_eq!(pass.accesses[1].frame_lag, None);

        let previous = binding(10, 31);
        let current = binding(11, 32);
        let compiled = adapter_spray_fabric()
            .compile(
                &[spray_template()],
                11,
                &[previous, current],
                &[] as &[FrameRenderItem],
                GraphLimits::default(),
            )
            .unwrap();
        let previous_resource = compiled.resource_id(PARTICLE_SPRAY_RESOURCE, 10).unwrap();
        let current_resource = compiled.resource_id(PARTICLE_SPRAY_RESOURCE, 11).unwrap();
        assert_ne!(previous_resource, current_resource);
        assert_eq!(compiled.resources().len(), 2);
    }
}
