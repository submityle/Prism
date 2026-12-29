//! Resident response composition resources and command recording.
//!
//! The shading resolve producer writes the left response plane after shared
//! geometry, shadow and lighting terms have been evaluated. The resident
//! compositor then consumes a current-frame token once; an old frame is never
//! blended again and a missing token is a no-op, not a graph-topology change.
//!
//! Split-arm producers may replace the right plane and controls before calling
//! [`ViewResponseComposition::publish`]. The built-in resolve path supplies a
//! neutral right/control state, so ordinary materials retain the exact resolve
//! radiance while the same resident pass remains available for split plans.

#![deny(missing_docs)]

use bevy_ecs::prelude::*;
use bevy_log::error;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, BindGroupLayout, Buffer, BufferDescriptor, BufferId,
        BufferInitDescriptor, BufferUsages, CommandBuffer, CommandEncoder, ComputePipeline,
        ComputePipelineId, PipelineCompilationOptions, RawComputePipelineDescriptor,
        ShaderModuleDescriptor, ShaderSource, Texture, TextureDimension, TextureFormat, TextureId,
        TextureUsages,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
};
use bytemuck::cast_slice;
use prism_render_architecture::{
    backend::capability::CapabilitySet,
    render_fabric::{
        AccessKind, DeviceFabric, FeatureCatalog, FeatureDefinition, FeatureId, FeatureVariant,
        FrozenRoots, PassTemplate, QueueClass, RenderQualityTier, ResourceInput, ResourceKey,
        ResourceLayout, ResourceScope, ResourceTemplate, ResourceUse,
    },
    water::fabric::{
        response_composition_templates, ResponseCompositionPlane, RESPONSE_AUXILIARY_RESOURCE,
        RESPONSE_CONTROLS_RESOURCE, RESPONSE_LEFT_RESOURCE, RESPONSE_RIGHT_RESOURCE,
        WATER_COMPOSITION_PASS, WATER_COVERAGE_RESOURCE,
    },
};
use prism_render_driver::{Extent3d, TextureState};
use prism_render_graph::frame_graph::ResourceLifetime;
use thiserror::Error;
use wgpu_types::Limits;

use crate::{
    fabric_frame::RenderFabricFrame,
    fabric_runtime::{
        self, SceneFabricCoordinatorInput, SceneFabricDispatch, SceneFabricPass,
        SceneFabricRequest, SceneFabricResource,
    },
    gpu::{fabric::SceneFabric, rhi::SceneRhi},
};

use super::{
    resources::{ViewVisibilityBuffer, SCENE_COLOR_FORMAT, VISIBILITY_ID_FORMAT},
    response_gpu::{
        GpuAuxiliaryMerge, GpuCompositionControl, GpuResponseOutput, GpuWaterCoverage,
        ResponseCompositionPipelines, RESPONSE_COMPOSITION_WORKGROUP_SIZE,
    },
    runtime::PrismShadingSettings,
};

pub(crate) const COMPOSITION_PASS_NAME: &str = "response_composition";
const HDR_WORKGROUP_SIZE: u32 = 8;
const HDR_BRIDGE_SHADER: &str = include_str!("../shaders/response_to_hdr.wgsl");

pub(crate) const COMPOSITION_FEATURE_ID: FeatureId = FeatureId(0x1103);
const COMPOSITION_VARIANT_ID: prism_render_architecture::render_fabric::VariantId =
    prism_render_architecture::render_fabric::VariantId(0x5008);
pub(crate) const COMPOSITION_HDR_RESOURCE: ResourceKey = ResourceKey::engine(0x7205);
const COMPOSITION_IDS_RESOURCE: ResourceKey = ResourceKey::engine(0x7206);
const COMPOSITION_METADATA_RESOURCE: ResourceKey = ResourceKey::engine(0x7207);

const COMPOSITION_RESOURCES: &[ResourceKey] = &[
    RESPONSE_LEFT_RESOURCE,
    RESPONSE_RIGHT_RESOURCE,
    RESPONSE_CONTROLS_RESOURCE,
    RESPONSE_AUXILIARY_RESOURCE,
    WATER_COVERAGE_RESOURCE,
    COMPOSITION_HDR_RESOURCE,
    COMPOSITION_IDS_RESOURCE,
    COMPOSITION_METADATA_RESOURCE,
];

const COMPOSITION_ACCESSES: &[ResourceUse] = &[
    ResourceUse {
        input: ResourceInput::Initial,
        key: RESPONSE_LEFT_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: RESPONSE_RIGHT_RESOURCE,
        access: AccessKind::StorageRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: RESPONSE_CONTROLS_RESOURCE,
        access: AccessKind::StorageRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: RESPONSE_AUXILIARY_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: WATER_COVERAGE_RESOURCE,
        access: AccessKind::StorageRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: COMPOSITION_HDR_RESOURCE,
        access: AccessKind::StorageWrite,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: COMPOSITION_IDS_RESOURCE,
        access: AccessKind::SampledRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
    ResourceUse {
        input: ResourceInput::Initial,
        key: COMPOSITION_METADATA_RESOURCE,
        access: AccessKind::SampledRead,
        scope: ResourceScope::Whole,
        frame_lag: None,
    },
];

const COMPOSITION_PASSES: &[PassTemplate] = &[PassTemplate {
    depends_on: &[],
    id: WATER_COMPOSITION_PASS,
    accesses: COMPOSITION_ACCESSES,
    queue: QueueClass::Compute,
}];

const COMPOSITION_VARIANTS: &[FeatureVariant] = &[FeatureVariant {
    id: COMPOSITION_VARIANT_ID,
    rank: 0,
    min_quality: RenderQualityTier::Low,
    required_caps: CapabilitySet::EMPTY,
    requires_services_extra: prism_render_architecture::render_fabric::ServiceSet::EMPTY,
    passes: COMPOSITION_PASSES,
    shader_permutation: None,
}];

// Composition is Surface infrastructure, not a material response arm admitted
// by the Lit/NPR/Custom resolve executor.
const COMPOSITION_FEATURES: &[FeatureDefinition] = &[FeatureDefinition::subsystem(
    COMPOSITION_FEATURE_ID,
    prism_render_architecture::render_fabric::RenderDomain::Surface,
    prism_render_architecture::render_fabric::ServiceSet::EMPTY,
    COMPOSITION_VARIANTS,
)];

/// Hardware acceptance owner of the same full scene selection as production.
/// This is not installed as an ECS resource; production uses `SceneFabric`.
pub struct CompositionFabric {
    device: SceneFabric,
}

impl CompositionFabric {
    /// Creates the full scene selection for the standalone acceptance harness.
    pub fn new() -> Self {
        Self {
            device: scene_fabric(CapabilitySet::WEBGPU_BASELINE),
        }
    }
}

/// Extend declarations once at device startup, before any consumer observes
/// the frozen selection. Neither visibility nor view allocation changes roots.
pub(crate) fn scene_fabric(caps: CapabilitySet) -> SceneFabric {
    use prism_render_architecture::render_fabric::{builtin_catalog, builtin_roots};
    use std::sync::OnceLock;
    type Declarations = (
        Vec<FeatureDefinition>,
        Vec<ResourceKey>,
        Vec<FeatureId>,
        Vec<FeatureId>,
    );
    static DECLARATIONS: OnceLock<Declarations> = OnceLock::new();
    let builtin = builtin_catalog().expect("scene declarations");
    let roots = builtin_roots(&builtin).expect("scene roots");
    let (features, resources, subsystems, responses) = DECLARATIONS.get_or_init(|| {
        let mut features: Vec<_> = builtin.features().copied().collect();
        features.extend_from_slice(COMPOSITION_FEATURES);
        features.extend_from_slice(super::taa::fabric::TAA_FEATURES);
        let mut resources: Vec<_> = builtin.resources().collect();
        resources.extend_from_slice(COMPOSITION_RESOURCES);
        resources.extend_from_slice(super::taa::fabric::TAA_RESOURCES);
        resources.sort_unstable();
        resources.dedup();
        let mut subsystems = roots.subsystems().to_vec();
        subsystems.push(COMPOSITION_FEATURE_ID);
        subsystems.push(super::taa::fabric::TAA_FEATURE_ID);
        (features, resources, subsystems, roots.responses().to_vec())
    });
    let catalog = FeatureCatalog::new_with_object_accesses(
        features,
        resources,
        crate::decal::fabric::DECAL_OBJECT_ACCESSES,
    )
    .expect("shared scene catalog");
    let roots = FrozenRoots::from_build_profile(&catalog, subsystems, responses)
        .expect("shared scene roots");
    SceneFabric(
        DeviceFabric::new(catalog, roots, caps, RenderQualityTier::High)
            .expect("device cannot satisfy scene features"),
    )
}

pub(crate) fn default_composition_templates() -> [ResourceTemplate; 8] {
    let layout = ResponseCompositionLayout::new(UVec2::ONE, 0, &Limits::default())
        .expect("minimum composition layout");
    composition_templates(layout, layout.size)
}

/// Typed mappings shared by the graph declaration and GPU allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionPlane {
    /// Left response, overwritten by the compositor, one 64-byte value per pixel.
    Left,
    /// Right response, one read-only 64-byte value per pixel.
    Right,
    /// One 16-byte composition control per pixel.
    Controls,
    /// Independent 64-byte typed auxiliary jobs, not a radiance channel.
    Auxiliary,
    /// One `u32` coverage flag per pixel for raster response producers.
    WaterCoverage,
}

impl CompositionPlane {
    /// Every resident composition plane, including planes not bound by the
    /// current compositor entry point.
    pub const ALL: [Self; 5] = [
        Self::Left,
        Self::Right,
        Self::Controls,
        Self::Auxiliary,
        Self::WaterCoverage,
    ];

    /// Stable resource name in the authoritative graph.
    pub const fn graph_name(self) -> &'static str {
        self.fabric_plane().graph_name()
    }

    /// Stable Render Fabric key owned by this concrete plane.
    pub const fn resource_key(self) -> ResourceKey {
        self.fabric_plane().key()
    }

    const fn fabric_plane(self) -> ResponseCompositionPlane {
        match self {
            Self::Left => ResponseCompositionPlane::Left,
            Self::Right => ResponseCompositionPlane::Right,
            Self::Controls => ResponseCompositionPlane::Controls,
            Self::Auxiliary => ResponseCompositionPlane::Auxiliary,
            Self::WaterCoverage => ResponseCompositionPlane::WaterCoverage,
        }
    }

    /// Actual production storage stride; no padded `vec3` ABI is inferred.
    pub const fn stride(self) -> u64 {
        match self {
            Self::Left | Self::Right => size_of::<GpuResponseOutput>() as u64,
            Self::Controls => size_of::<GpuCompositionControl>() as u64,
            Self::Auxiliary => size_of::<GpuAuxiliaryMerge>() as u64,
            Self::WaterCoverage => size_of::<GpuWaterCoverage>() as u64,
        }
    }

    /// Builds the exact imported template for this view-owned buffer.
    pub const fn template(self, bytes: u64) -> ResourceTemplate {
        self.fabric_plane().template(bytes)
    }
}

/// A semantic plane key paired with the exact Bevy buffer allocated for it.
///
/// This is the ownership seam consumed by a Fabric importer. It deliberately
/// carries Bevy's real `BufferId`; no synthetic driver ID or observation-only
/// placeholder can satisfy the binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResponseCompositionBufferBinding {
    /// Typed response plane.
    pub plane: CompositionPlane,
    /// Stable Render Fabric identity.
    pub key: ResourceKey,
    /// Exact Bevy buffer identity owned by the view allocation.
    pub buffer: BufferId,
    /// Exact imported template for this allocation.
    pub template: ResourceTemplate,
}

/// Admission or target validation failure, always detected before recording work.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CompositionResourceError {
    /// Empty views cannot own storage planes.
    #[error("composition extent is empty")]
    EmptyExtent,
    /// The response shader's linear pixel index is a `u32`.
    #[error("composition pixel count exceeds u32")]
    PixelCountOverflow,
    /// The HDR and visibility targets exceed the device's 2D texture limit.
    #[error("composition extent {size:?} exceeds 2D texture limit {limit}")]
    ExtentLimit {
        /// Requested extent.
        size: UVec2,
        /// Device limit.
        limit: u32,
    },
    /// A plane exceeds either storage binding or buffer allocation capacity.
    #[error("{plane:?} needs {requested} bytes; device limit is {limit}")]
    BufferLimit {
        /// Typed plane that failed admission.
        plane: CompositionPlane,
        /// Exact byte count, without saturation or truncation.
        requested: u64,
        /// Smaller of the device's allocation and storage-binding limits.
        limit: u64,
    },
    /// The production kernel indexes only the X dimension of its dispatch.
    #[error("{plane:?} needs {requested} workgroups; X limit is {limit}")]
    DispatchLimit {
        /// Plane whose jobs exceeded the dispatch range.
        plane: CompositionPlane,
        /// Requested X workgroups.
        requested: u32,
        /// Device X workgroup-count limit.
        limit: u32,
    },
    /// The production kernels require 64 invocations, including an 8x8 HDR bridge.
    #[error("device cannot execute the composition workgroup shapes")]
    WorkgroupShape,
    /// Only full, single-sample, single-mip 2D textures of the specified ABI bind.
    #[error("invalid composition target {target}: {reason}")]
    InvalidTarget {
        /// Target's graph name.
        target: &'static str,
        /// Invariant violated by the supplied texture.
        reason: &'static str,
    },
    /// Bind groups must belong to the current left plane and extent.
    #[error("composition target belongs to another response allocation")]
    TargetMismatch,
    /// Auto-layout bind groups are tied to the exact pipelines that created them.
    #[error("composition bindings belong to another pipeline allocation")]
    PipelineMismatch,
}

/// Checked capacity mapping for five real storage planes and auxiliary work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponseCompositionLayout {
    size: UVec2,
    pixels: u32,
    auxiliary_jobs: u32,
}

impl ResponseCompositionLayout {
    /// Validates every dimension, byte count and dispatch before any GPU allocation.
    ///
    /// The parent kernel is one-dimensional. Oversized jobs are rejected rather
    /// than dispatched in Y (which would silently repeat its X-only indices).
    pub fn new(
        size: UVec2,
        auxiliary_jobs: u32,
        limits: &Limits,
    ) -> Result<Self, CompositionResourceError> {
        if size.x == 0 || size.y == 0 {
            return Err(CompositionResourceError::EmptyExtent);
        }
        let pixels = u32::try_from(u64::from(size.x) * u64::from(size.y))
            .map_err(|_| CompositionResourceError::PixelCountOverflow)?;
        if size.max_element() > limits.max_texture_dimension_2d {
            return Err(CompositionResourceError::ExtentLimit {
                size,
                limit: limits.max_texture_dimension_2d,
            });
        }
        if limits.max_compute_invocations_per_workgroup < RESPONSE_COMPOSITION_WORKGROUP_SIZE
            || limits.max_compute_workgroup_size_x < RESPONSE_COMPOSITION_WORKGROUP_SIZE
            || limits.max_compute_workgroup_size_y < HDR_WORKGROUP_SIZE
        {
            return Err(CompositionResourceError::WorkgroupShape);
        }
        let layout = Self {
            size,
            pixels,
            auxiliary_jobs,
        };
        let byte_limit = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        for plane in CompositionPlane::ALL {
            let requested = layout.bytes(plane);
            if requested > byte_limit {
                return Err(CompositionResourceError::BufferLimit {
                    plane,
                    requested,
                    limit: byte_limit,
                });
            }
        }
        for (plane, count) in [
            (CompositionPlane::Left, pixels),
            (CompositionPlane::Auxiliary, auxiliary_jobs),
        ] {
            let requested = count.div_ceil(RESPONSE_COMPOSITION_WORKGROUP_SIZE);
            if requested > limits.max_compute_workgroups_per_dimension {
                return Err(CompositionResourceError::DispatchLimit {
                    plane,
                    requested,
                    limit: limits.max_compute_workgroups_per_dimension,
                });
            }
        }
        // A very narrow/tall view can fit the linear kernel yet exceed the
        // bridge's Y dispatch limit. Validate both spatial axes as well.
        let bridge_groups = size.max_element().div_ceil(HDR_WORKGROUP_SIZE);
        if bridge_groups > limits.max_compute_workgroups_per_dimension {
            return Err(CompositionResourceError::DispatchLimit {
                plane: CompositionPlane::Left,
                requested: bridge_groups,
                limit: limits.max_compute_workgroups_per_dimension,
            });
        }
        Ok(layout)
    }

    /// Full response/HDR extent.
    pub const fn size(self) -> UVec2 {
        self.size
    }

    /// Exactly one response and control element is allocated for each pixel.
    pub const fn pixel_count(self) -> u32 {
        self.pixels
    }

    /// Number of independently typed auxiliary jobs; zero means no dispatch,
    /// while the plane still owns a one-element real buffer.
    pub const fn auxiliary_jobs(self) -> u32 {
        self.auxiliary_jobs
    }

    /// Exact allocation/binding length for a typed plane, computed without narrowing.
    pub const fn bytes(self, plane: CompositionPlane) -> u64 {
        let count = match plane {
            CompositionPlane::Auxiliary => {
                if self.auxiliary_jobs == 0 {
                    1
                } else {
                    self.auxiliary_jobs
                }
            }
            _ => self.pixels,
        };
        count as u64 * plane.stride()
    }
}

/// Production compositor plus an HDR export, installed regardless of scene contents.
#[derive(Resource)]
pub struct ResidentCompositionPipelines {
    kernels: ResponseCompositionPipelines,
    to_hdr: ComputePipeline,
}

impl ResidentCompositionPipelines {
    fn identities(&self) -> [ComputePipelineId; 3] {
        [
            self.kernels.radiance.id(),
            self.kernels.auxiliary.id(),
            self.to_hdr.id(),
        ]
    }

    /// Reuses the authoritative compositor. The extra shader only sums its five
    /// already-composed RGB channels and exports alpha to the shared HDR target.
    pub fn new(device: &RenderDevice) -> Self {
        let module = device
            .wgpu_device()
            .create_shader_module(ShaderModuleDescriptor {
                label: Some("prism response HDR export"),
                source: ShaderSource::Wgsl(HDR_BRIDGE_SHADER.into()),
            });
        let to_hdr = device.create_compute_pipeline(&RawComputePipelineDescriptor {
            label: Some("prism response HDR export"),
            layout: None,
            module: &module,
            entry_point: Some("response_to_hdr"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            kernels: ResponseCompositionPipelines::new(device),
            to_hdr,
        }
    }
}

#[derive(Default)]
struct Publication(Option<u32>);

impl Publication {
    fn is_current(&self, frame: u32) -> bool {
        self.0 == Some(frame)
    }

    fn take(&mut self, frame: u32) -> bool {
        self.0.take() == Some(frame)
    }
}

#[derive(Debug, Error)]
/// Errors produced while compiling or recording the response composition graph.
pub enum CompositionFabricError {
    /// A resident resource failed composition validation.
    #[error(transparent)]
    Resource(#[from] CompositionResourceError),
    /// Fabric rejected the frame graph or its imported bindings.
    #[error("composition Fabric compile failed: {0}")]
    Compile(#[from] prism_render_architecture::render_fabric::FabricCompileError),
    /// Fabric could not prepare the graph against the live imports.
    #[error("composition Fabric runtime preparation failed: {0}")]
    Runtime(#[from] prism_render_architecture::render_fabric::FabricRuntimeError),
    /// Shared scene recorder rejected the live resources or dispatches.
    #[error(transparent)]
    Scene(#[from] fabric_runtime::SceneFabricRuntimeError),
    /// The aggregate rejected a frame, pass, resource, or extent collision.
    #[error(transparent)]
    Input(#[from] fabric_runtime::SceneFabricCoordinatorInputError),
    /// The aggregate already contains an incompatible producer template.
    #[error("composition producer template {0:?} conflicts with the aggregate")]
    TemplateConflict(ResourceKey),
}

/// Resident GPU resources attached to a render-view entity by a real split producer.
///
/// Allocation is opt-in data, not installation of a pass. Buffer usage supports
/// storage producers, explicit uploads and diagnostic readback. No CPU response
/// evaluator is called from this execution path.
#[derive(Component)]
pub struct ViewResponseComposition {
    layout: ResponseCompositionLayout,
    pipelines: [ComputePipelineId; 3],
    left: Buffer,
    right: Buffer,
    controls: Buffer,
    auxiliary: Buffer,
    water_coverage: Buffer,
    radiance_group: BindGroup,
    auxiliary_group: BindGroup,
    publication: Publication,
    last_error: Option<CompositionResourceError>,
}

impl ViewResponseComposition {
    /// Creates exactly sized planes after checking the complete request.
    pub fn new(
        device: &RenderDevice,
        pipelines: &ResidentCompositionPipelines,
        size: UVec2,
        auxiliary_jobs: u32,
    ) -> Result<Self, CompositionResourceError> {
        let layout = ResponseCompositionLayout::new(size, auxiliary_jobs, &device.limits())?;
        let allocate = |plane: CompositionPlane| {
            device.create_buffer(&BufferDescriptor {
                label: Some(plane.graph_name()),
                size: layout.bytes(plane),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let left = allocate(CompositionPlane::Left);
        let right = allocate(CompositionPlane::Right);
        let neutral_control = GpuCompositionControl {
            mask: 0.0,
            channels: 0,
            shared_alpha: 1.0,
            // Preserve the producer's alpha. This is the neutral rule for the
            // built-in single-arm path and remains valid for split producers
            // that explicitly rewrite controls before publication.
            alpha_rule: 1,
        };
        let controls = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some(CompositionPlane::Controls.graph_name()),
            contents: cast_slice(&vec![neutral_control; layout.pixel_count() as usize]),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });
        let auxiliary = allocate(CompositionPlane::Auxiliary);
        let water_coverage = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some(CompositionPlane::WaterCoverage.graph_name()),
            contents: cast_slice(&vec![
                GpuWaterCoverage::default();
                layout.pixel_count() as usize
            ]),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });
        let radiance_group = device.create_bind_group(
            "prism response composition radiance",
            &BindGroupLayout::from(pipelines.kernels.radiance.get_bind_group_layout(0)),
            &BindGroupEntries::sequential((
                left.as_entire_binding(),
                right.as_entire_binding(),
                controls.as_entire_binding(),
                water_coverage.as_entire_binding(),
            )),
        );
        // Auto layouts are entry-point specific. Auxiliary uses binding 4 in
        // its own entry point; it is not part of the radiance bind group.
        let auxiliary_group = device.create_bind_group(
            "prism response composition auxiliary",
            &BindGroupLayout::from(pipelines.kernels.auxiliary.get_bind_group_layout(0)),
            &BindGroupEntries::with_indices(((4, auxiliary.as_entire_binding()),)),
        );
        Ok(Self {
            layout,
            pipelines: pipelines.identities(),
            left,
            right,
            controls,
            auxiliary,
            water_coverage,
            radiance_group,
            auxiliary_group,
            publication: Publication::default(),
            last_error: None,
        })
    }

    /// Immutable checked dimensions and plane-to-byte mappings.
    pub const fn layout(&self) -> ResponseCompositionLayout {
        self.layout
    }

    /// The left response plane written by the shading resolve producer.
    pub(crate) fn left_buffer(&self) -> &Buffer {
        &self.left
    }

    /// The right response plane written by a split raster producer.
    pub(crate) fn right_buffer(&self) -> &Buffer {
        &self.right
    }

    /// The per-pixel composition controls written by a split raster producer.
    pub(crate) fn controls_buffer(&self) -> &Buffer {
        &self.controls
    }

    /// The per-pixel coverage flags written by a raster producer.
    pub(crate) fn water_coverage_buffer(&self) -> &Buffer {
        &self.water_coverage
    }

    /// Clears coverage before the opaque resolve publishes its response.
    pub(crate) fn clear_water_coverage(&self, encoder: &mut CommandEncoder) {
        encoder.clear_buffer(&self.water_coverage, 0, None);
    }

    /// Clears per-frame producer outputs that are not guaranteed to be
    /// overwritten for uncovered pixels. In particular, composition controls
    /// must not retain a prior split plan when the current visibility buffer
    /// contains a single-arm or background pixel.
    pub(crate) fn clear_frame_outputs(&self, encoder: &mut CommandEncoder) {
        encoder.clear_buffer(&self.right, 0, None);
        encoder.clear_buffer(&self.controls, 0, None);
        encoder.clear_buffer(&self.water_coverage, 0, None);
    }

    /// Typed storage buffers filled by GPU producers. Every plane has a real
    /// Bevy allocation, including the one-element auxiliary buffer for zero
    /// jobs.
    pub fn plane(&self, plane: CompositionPlane) -> Option<&Buffer> {
        match plane {
            CompositionPlane::Left => Some(&self.left),
            CompositionPlane::Right => Some(&self.right),
            CompositionPlane::Controls => Some(&self.controls),
            CompositionPlane::Auxiliary => Some(&self.auxiliary),
            CompositionPlane::WaterCoverage => Some(&self.water_coverage),
        }
    }

    /// Returns all five semantic planes paired with their concrete Bevy
    /// buffers and allocation-sized imported templates.
    pub fn resource_bindings(&self) -> [ResponseCompositionBufferBinding; 5] {
        CompositionPlane::ALL.map(|plane| ResponseCompositionBufferBinding {
            plane,
            key: plane.resource_key(),
            buffer: self
                .plane(plane)
                .expect("every resident composition plane has a buffer")
                .id(),
            template: plane.template(self.layout.bytes(plane)),
        })
    }

    /// Returns the five imported templates in the same order as
    /// [`CompositionPlane::ALL`].
    pub fn resource_templates(&self) -> [ResourceTemplate; 5] {
        response_composition_templates(
            self.layout.bytes(CompositionPlane::Left),
            self.layout.bytes(CompositionPlane::Right),
            self.layout.bytes(CompositionPlane::Controls),
            self.layout.bytes(CompositionPlane::Auxiliary),
            self.layout.bytes(CompositionPlane::WaterCoverage),
        )
    }

    /// Publishes GPU work recorded before the composition system for this frame.
    ///
    /// Both arms and every control must have been rewritten in full; auxiliary
    /// jobs must contain their typed merge rules. The arms must use the same
    /// already-shadowed lighting. Publishing is not GPU completion notification:
    /// the command-order dependency makes those writes visible to this pass.
    /// A token is consumed once, even if the frame index has not advanced.
    pub fn publish(&mut self, frame_index: u32) {
        self.publication.0 = Some(frame_index);
        self.last_error = None;
    }

    /// Consumes a publication after the shared coordinator has recorded the
    /// real composition pass into its aggregate command buffer.
    pub(crate) fn consume_publication(&mut self, frame_index: u32) -> bool {
        self.publication.take(frame_index)
    }

    /// Most recent resident target/recording validation error, exposed to producers.
    pub fn last_error(&self) -> Option<&CompositionResourceError> {
        self.last_error.as_ref()
    }
}

/// Cached full-view HDR/visibility bindings, invalidated by any allocation change.
#[derive(Component)]
pub struct ResponseCompositionTarget {
    group: BindGroup,
    hdr_texture: Texture,
    hdr_view: bevy_render::render_resource::TextureView,
    ids_texture: Texture,
    ids_view: bevy_render::render_resource::TextureView,
    metadata_texture: Texture,
    metadata_view: bevy_render::render_resource::TextureView,
    left: BufferId,
    water_coverage: BufferId,
    hdr: TextureId,
    ids: TextureId,
    metadata: TextureId,
    size: UVec2,
}

impl ResponseCompositionTarget {
    /// Checks full textures before creating views or bind groups. Only matching
    /// single-mip, single-layer, single-sample 2D targets are accepted.
    pub fn new(
        device: &RenderDevice,
        pipelines: &ResidentCompositionPipelines,
        responses: &ViewResponseComposition,
        hdr: &Texture,
        ids: &Texture,
        metadata: &Texture,
    ) -> Result<Self, CompositionResourceError> {
        if responses.pipelines != pipelines.identities() {
            return Err(CompositionResourceError::PipelineMismatch);
        }
        for (name, texture, format, usage) in [
            (
                "hdr_scene_color",
                hdr,
                SCENE_COLOR_FORMAT,
                TextureUsages::STORAGE_BINDING,
            ),
            (
                "visibility_ids",
                ids,
                VISIBILITY_ID_FORMAT,
                TextureUsages::TEXTURE_BINDING,
            ),
            (
                "visibility_metadata",
                metadata,
                VISIBILITY_ID_FORMAT,
                TextureUsages::TEXTURE_BINDING,
            ),
        ] {
            validate_target(name, texture, responses.layout.size, format, usage)?;
        }
        let hdr_view = hdr.create_view(&Default::default());
        let ids_view = ids.create_view(&Default::default());
        let metadata_view = metadata.create_view(&Default::default());
        let group = device.create_bind_group(
            "prism response HDR export",
            &BindGroupLayout::from(pipelines.to_hdr.get_bind_group_layout(0)),
            &BindGroupEntries::sequential((
                responses.left.as_entire_binding(),
                &hdr_view,
                &ids_view,
                &metadata_view,
            )),
        );
        Ok(Self {
            group,
            hdr_texture: hdr.clone(),
            hdr_view,
            ids_texture: ids.clone(),
            ids_view,
            metadata_texture: metadata.clone(),
            metadata_view,
            left: responses.left.id(),
            water_coverage: responses.water_coverage.id(),
            hdr: hdr.id(),
            ids: ids.id(),
            metadata: metadata.id(),
            size: responses.layout.size,
        })
    }

    fn matches(
        &self,
        responses: &ViewResponseComposition,
        visibility: &ViewVisibilityBuffer,
    ) -> bool {
        let (ids, metadata, size) = visibility.feedback_sources();
        self.left == responses.left.id()
            && self.water_coverage == responses.water_coverage.id()
            && self.hdr == visibility.scene_color_texture().id()
            && self.ids == ids.id()
            && self.metadata == metadata.id()
            && self.size == size
            && self.size == responses.layout.size
    }
}

/// Appends the real response-composition producer and HDR export to the
/// shared coordinator input. The publication token is only consumed by the
/// caller after the coordinator has successfully recorded the aggregate.
pub(crate) fn append_composition_fabric_parts<'a, 'lease>(
    responses: &'a ViewResponseComposition,
    pipelines: &'a ResidentCompositionPipelines,
    target: &'a ResponseCompositionTarget,
    fabric_frame: &'a RenderFabricFrame,
    input: &mut SceneFabricCoordinatorInput<'a, 'lease>,
    producer_templates: &mut Vec<ResourceTemplate>,
    frame_index: u32,
) -> Result<bool, CompositionFabricError> {
    if responses.pipelines != pipelines.identities() {
        return Err(CompositionResourceError::PipelineMismatch.into());
    }
    if target.left != responses.left.id()
        || target.water_coverage != responses.water_coverage.id()
        || target.size != responses.layout.size
    {
        return Err(CompositionResourceError::TargetMismatch.into());
    }
    if !responses.publication.is_current(frame_index) {
        return Ok(false);
    }

    let templates = composition_templates(responses.layout, target.size);
    let mut resources = Vec::with_capacity(COMPOSITION_RESOURCES.len());
    for plane in CompositionPlane::ALL {
        resources.push(SceneFabricResource::Buffer {
            key: plane.resource_key(),
            frame: fabric_frame.frame(),
            version: 0,
            buffer: responses.plane(plane).expect("resident composition plane"),
            offset: 0,
        });
    }
    for (key, texture, view) in [
        (COMPOSITION_HDR_RESOURCE, &target.hdr_texture, &target.hdr_view),
        (COMPOSITION_IDS_RESOURCE, &target.ids_texture, &target.ids_view),
        (
            COMPOSITION_METADATA_RESOURCE,
            &target.metadata_texture,
            &target.metadata_view,
        ),
    ] {
        resources.push(SceneFabricResource::Texture {
            key,
            frame: fabric_frame.frame(),
            version: 0,
            texture,
            default_view: view,
            entry_state: TextureState::initial(),
            exit_state: TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        });
    }
    let mut dispatches = vec![SceneFabricDispatch {
        push_constants: None,
        pipeline: &pipelines.kernels.radiance,
        bind_group: &responses.radiance_group,
        bind_group_index: 0,
        workgroups: [
            responses.layout.pixels.div_ceil(RESPONSE_COMPOSITION_WORKGROUP_SIZE),
            1,
            1,
        ],
    }];
    let auxiliary_groups = responses
        .layout
        .auxiliary_jobs
        .div_ceil(RESPONSE_COMPOSITION_WORKGROUP_SIZE);
    if auxiliary_groups != 0 {
        dispatches.push(SceneFabricDispatch {
            push_constants: None,
            pipeline: &pipelines.kernels.auxiliary,
            bind_group: &responses.auxiliary_group,
            bind_group_index: 0,
            workgroups: [auxiliary_groups, 1, 1],
        });
    }
    dispatches.push(SceneFabricDispatch {
        push_constants: None,
        pipeline: &pipelines.to_hdr,
        bind_group: &target.group,
        bind_group_index: 0,
        workgroups: [
            target.size.x.div_ceil(HDR_WORKGROUP_SIZE),
            target.size.y.div_ceil(HDR_WORKGROUP_SIZE),
            1,
        ],
    });
    for template in templates {
        if let Some(existing) = producer_templates.iter().find(|item| item.key == template.key) {
            if *existing != template {
                return Err(CompositionFabricError::TemplateConflict(template.key));
            }
        } else {
            producer_templates.push(template);
        }
    }
    input.append_parts(
        fabric_frame.frame(),
        Extent3d::new_2d(target.size.x, target.size.y),
        fabric_frame.items(),
        &[WATER_COMPOSITION_PASS],
        &[],
        resources,
        vec![SceneFabricPass::Compute {
            pass: WATER_COMPOSITION_PASS,
            dispatches,
        }],
    )?;
    Ok(true)
}

fn composition_templates(layout: ResponseCompositionLayout, size: UVec2) -> [ResourceTemplate; 8] {
    let buffer = |key, bytes| ResourceTemplate {
        key,
        lifetime: ResourceLifetime::Imported,
        layout: ResourceLayout::Buffer {
            bytes,
            usage: prism_render_architecture::render_fabric::BufferUsages::STORAGE,
        },
        alignment: 16,
    };
    let texture = |key, format, usage| ResourceTemplate {
        key,
        lifetime: ResourceLifetime::Imported,
        layout: ResourceLayout::Texture {
            extent: [size.x, size.y, 1],
            dimension: prism_render_architecture::render_fabric::TextureDimension::D2,
            format,
            mip_levels: 1,
            samples: 1,
            usage,
        },
        alignment: 16,
    };
    [
        buffer(RESPONSE_LEFT_RESOURCE, layout.bytes(CompositionPlane::Left)),
        buffer(
            RESPONSE_RIGHT_RESOURCE,
            layout.bytes(CompositionPlane::Right),
        ),
        buffer(
            RESPONSE_CONTROLS_RESOURCE,
            layout.bytes(CompositionPlane::Controls),
        ),
        buffer(
            RESPONSE_AUXILIARY_RESOURCE,
            layout.bytes(CompositionPlane::Auxiliary),
        ),
        buffer(
            WATER_COVERAGE_RESOURCE,
            layout.bytes(CompositionPlane::WaterCoverage),
        ),
        texture(
            COMPOSITION_HDR_RESOURCE,
            prism_render_architecture::render_fabric::TextureFormat::Rgba16Float,
            prism_render_architecture::render_fabric::TextureUsages::STORAGE_BINDING
                | prism_render_architecture::render_fabric::TextureUsages::TEXTURE_BINDING,
        ),
        texture(
            COMPOSITION_IDS_RESOURCE,
            prism_render_architecture::render_fabric::TextureFormat::Rgba32Uint,
            prism_render_architecture::render_fabric::TextureUsages::TEXTURE_BINDING,
        ),
        texture(
            COMPOSITION_METADATA_RESOURCE,
            prism_render_architecture::render_fabric::TextureFormat::Rgba32Uint,
            prism_render_architecture::render_fabric::TextureUsages::TEXTURE_BINDING,
        ),
    ]
}

fn record_composition_fabric_commands(
    responses: &mut ViewResponseComposition,
    pipelines: &ResidentCompositionPipelines,
    target: &ResponseCompositionTarget,
    fabric: &SceneFabric,
    frame: &RenderFabricFrame,
    rhi: &SceneRhi,
    frame_index: u32,
) -> Result<Option<CommandBuffer>, CompositionFabricError> {
    if responses.pipelines != pipelines.identities() {
        return Err(CompositionResourceError::PipelineMismatch.into());
    }
    if target.left != responses.left.id()
        || target.water_coverage != responses.water_coverage.id()
        || target.size != responses.layout.size
    {
        return Err(CompositionResourceError::TargetMismatch.into());
    }
    if !responses.publication.is_current(frame_index) {
        return Ok(None);
    }

    // Publication belongs to the shading producer's clock. Physical bindings
    // and items belong to the shared Fabric frame, whose clock is independent.
    let templates = composition_templates(responses.layout, target.size);
    let mut resources = Vec::with_capacity(COMPOSITION_RESOURCES.len());
    for plane in CompositionPlane::ALL {
        resources.push(SceneFabricResource::Buffer {
            key: plane.resource_key(),
            frame: frame.frame(),
            version: 0,
            buffer: responses.plane(plane).expect("resident composition plane"),
            offset: 0,
        });
    }
    let hdr_view = target.hdr_texture.create_view(&Default::default());
    let ids_view = target.ids_texture.create_view(&Default::default());
    let metadata_view = target.metadata_texture.create_view(&Default::default());
    for (key, texture, view) in [
        (COMPOSITION_HDR_RESOURCE, &target.hdr_texture, &hdr_view),
        (COMPOSITION_IDS_RESOURCE, &target.ids_texture, &ids_view),
        (
            COMPOSITION_METADATA_RESOURCE,
            &target.metadata_texture,
            &metadata_view,
        ),
    ] {
        resources.push(SceneFabricResource::Texture {
            key,
            frame: frame.frame(),
            version: 0,
            texture,
            default_view: view,
            entry_state: TextureState::initial(),
            exit_state: TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        });
    }
    let mut dispatches = vec![SceneFabricDispatch {
        push_constants: None,
        pipeline: &pipelines.kernels.radiance,
        bind_group: &responses.radiance_group,
        bind_group_index: 0,
        workgroups: [
            responses
                .layout
                .pixels
                .div_ceil(RESPONSE_COMPOSITION_WORKGROUP_SIZE),
            1,
            1,
        ],
    }];
    let auxiliary_groups = responses
        .layout
        .auxiliary_jobs
        .div_ceil(RESPONSE_COMPOSITION_WORKGROUP_SIZE);
    if auxiliary_groups != 0 {
        dispatches.push(SceneFabricDispatch {
            push_constants: None,
            pipeline: &pipelines.kernels.auxiliary,
            bind_group: &responses.auxiliary_group,
            bind_group_index: 0,
            workgroups: [auxiliary_groups, 1, 1],
        });
    }
    dispatches.push(SceneFabricDispatch {
        push_constants: None,
        pipeline: &pipelines.to_hdr,
        bind_group: &target.group,
        bind_group_index: 0,
        workgroups: [
            target.size.x.div_ceil(HDR_WORKGROUP_SIZE),
            target.size.y.div_ceil(HDR_WORKGROUP_SIZE),
            1,
        ],
    });
    let runtime = fabric_runtime::prepare_with_templates(
        fabric,
        rhi,
        SceneFabricRequest {
            frame: frame.frame(),
            extent: Extent3d::new_2d(target.size.x, target.size.y),
            items: frame.items(),
            active_passes: &[WATER_COMPOSITION_PASS],
            fulfilled_dependencies: &[],
            resources,
            recorders: vec![SceneFabricPass::Compute {
                pass: WATER_COMPOSITION_PASS,
                dispatches,
            }],
        },
        &templates,
    )?;
    let (native, recorded) = runtime.encode(rhi);
    // This slice imports every allocation. No graph-created history/transient
    // allocation can be abandoned when the host takes the native command buffer.
    assert!(
        recorded.allocations().is_empty(),
        "composition must remain imported-only"
    );
    let _ = responses.publication.take(frame_index);
    responses.last_error = None;
    Ok(Some(native))
}

/// Records one published response through the production Fabric compile,
/// runtime preparation, SceneRhi imports, and command encoding path.
///
/// This is exposed for the hardware acceptance harness so it can submit the
/// exact native command buffer and read back the imported HDR target. Runtime
/// composition continues to call the same recorder and hands the buffer to
/// Bevy's `RenderContext` for host submission.
#[doc(hidden)]
pub fn record_composition_fabric_for_gpu_acceptance(
    responses: &mut ViewResponseComposition,
    pipelines: &ResidentCompositionPipelines,
    target: &ResponseCompositionTarget,
    fabric: &CompositionFabric,
    adapter: &bevy_render::renderer::RenderAdapter,
    device: &RenderDevice,
    queue: &bevy_render::renderer::RenderQueue,
    frame_index: u32,
) -> Result<Option<CommandBuffer>, CompositionFabricError> {
    let rhi = SceneRhi::from_bevy(adapter, device, queue);
    let frame = RenderFabricFrame::from_instances(
        u64::from(frame_index),
        [],
        &crate::scene::RenderGpuScene::new(1),
        &crate::geometry::RenderGeometryRegistry::default(),
    )
    .expect("standalone acceptance frame");
    record_composition_fabric_commands(
        responses,
        pipelines,
        target,
        &fabric.device,
        &frame,
        &rhi,
        frame_index,
    )
}

fn validate_target(
    target: &'static str,
    texture: &Texture,
    size: UVec2,
    format: TextureFormat,
    usage: TextureUsages,
) -> Result<(), CompositionResourceError> {
    let reason = if texture.dimension() != TextureDimension::D2
        || texture.depth_or_array_layers() != 1
        || texture.sample_count() != 1
        || texture.mip_level_count() != 1
    {
        "requires single-layer, single-sample, single-mip 2D texture"
    } else if texture.width() != size.x || texture.height() != size.y {
        "extent differs from response planes"
    } else if texture.format() != format {
        "format differs from HDR/visibility ABI"
    } else if !texture.usage().contains(usage) {
        "required storage/sampled usage is absent"
    } else {
        return Ok(());
    };
    Err(CompositionResourceError::InvalidTarget { target, reason })
}

pub(crate) fn init_response_composition(mut commands: Commands, device: Res<RenderDevice>) {
    commands.insert_resource(ResidentCompositionPipelines::new(&device));
}

/// Gives every visibility view a resident response allocation. The allocation
/// is sized from the actual view target, not from a fixed screen limit, and is
/// replaced atomically when a camera changes resolution.
pub(crate) fn prepare_response_composition_resources(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipelines: Res<ResidentCompositionPipelines>,
    views: Query<(
        Entity,
        &ViewVisibilityBuffer,
        Option<&ViewResponseComposition>,
    )>,
) {
    for (entity, visibility, existing) in &views {
        if existing.is_some_and(|responses| responses.layout().size() == visibility.size) {
            continue;
        }
        match ViewResponseComposition::new(&device, &pipelines, visibility.size, 0) {
            Ok(responses) => {
                commands.entity(entity).insert(responses);
            }
            Err(error) => {
                commands
                    .entity(entity)
                    .remove::<ViewResponseComposition>()
                    .remove::<ResponseCompositionTarget>();
                error!(
                    "failed to allocate resident response composition for view {:?}: {error}",
                    entity
                );
            }
        }
    }
}

pub(crate) fn prepare_response_composition_targets(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipelines: Res<ResidentCompositionPipelines>,
    mut views: Query<(
        Entity,
        &mut ViewResponseComposition,
        &ViewVisibilityBuffer,
        Option<&ResponseCompositionTarget>,
    )>,
) {
    for (entity, mut responses, visibility, old_target) in &mut views {
        if old_target.is_some_and(|target| target.matches(&responses, visibility)) {
            continue;
        }
        let (ids, metadata, _) = visibility.feedback_sources();
        match ResponseCompositionTarget::new(
            &device,
            &pipelines,
            &responses,
            visibility.scene_color_texture(),
            ids,
            metadata,
        ) {
            Ok(target) => {
                commands.entity(entity).insert(target);
                responses.last_error = None;
            }
            Err(error) => {
                commands
                    .entity(entity)
                    .remove::<ResponseCompositionTarget>();
                responses.last_error = Some(error);
            }
        }
    }
}

/// Stable scheduling anchors installed even when no view has split data.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResponseCompositionSystems {
    /// GPU arm producers must finish before this set; HDR consumers run after it.
    Compose,
}

pub(crate) fn response_composition_pass(
    settings: Res<PrismShadingSettings>,
    view: ViewQuery<(
        Option<&mut ViewResponseComposition>,
        Option<&ResponseCompositionTarget>,
        &ViewVisibilityBuffer,
    )>,
    pipelines: Res<ResidentCompositionPipelines>,
    fabric: Res<SceneFabric>,
    frame: Res<RenderFabricFrame>,
    scene_rhi: Option<Res<SceneRhi>>,
    mut context: RenderContext,
) {
    if !settings.enable_visibility_buffer {
        return;
    }
    let (Some(mut responses), target, visibility) = view.into_inner() else {
        return;
    };
    let Some(target) = target.filter(|target| target.matches(&responses, visibility)) else {
        return;
    };
    // Do not even request the lazy encoder for empty/stale input. The kernel
    // overwrites left, so a missed publication is consumed rather than replayed.
    if responses.publication.0 != Some(settings.frame_index) {
        responses.publication.0 = None;
        return;
    }
    let Some(scene_rhi) = scene_rhi else {
        error!("response composition requires the SceneRhi bridge");
        return;
    };
    match record_composition_fabric_commands(
        &mut responses,
        &pipelines,
        target,
        &fabric,
        &frame,
        &scene_rhi,
        settings.frame_index,
    ) {
        Ok(Some(command_buffer)) => context.add_command_buffer(command_buffer),
        Ok(None) => {}
        Err(error) => match error {
            CompositionFabricError::Resource(error) => responses.last_error = Some(error),
            error => error!("response composition Fabric recording failed: {error}"),
        },
    }
}

#[cfg(test)]
#[path = "../../text/unit/shading/composition.rs"]
mod tests;

#[cfg(test)]
#[path = "../../text/unit/shading/composition_ecs.rs"]
mod ecs_tests;
