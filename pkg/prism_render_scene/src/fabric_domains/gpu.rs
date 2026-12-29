//! Renderer-owned physical bindings for Hair, Volume, Particle, and Decal Fabric resources.
//!
//! Semantic [`ResourcePayload`] declarations are authenticated against the
//! canonical domain contract, then paired with live [`SceneRhi`] leases. Raw
//! table-local buffer/texture IDs are never accepted as ownership evidence.
//! The resulting view retains every lease through recording and requires the
//! compiled graph's exact [`ResourceId`] before producing a [`RuntimeImport`].

#![cfg(feature = "legacy-bevy")]

use std::{collections::HashSet, ops::Deref, sync::Arc};

use prism_render_architecture::render_fabric::{
    DomainObjectHandle, DomainPayload, FrameRenderItem, FrameResourceBinding, PayloadRole,
    PhysicalResource, RenderDomain, RenderObjectId, ResourceKey, ResourceLayout, ResourcePayload,
    ResourceTemplate, RuntimeImport,
};
use prism_render_driver::{
    BufferId, BufferState, BufferUsages, Limits, RenderDevice as _, TextureDimension,
    TextureFormat, TextureId, TextureState, TextureUsages,
};
use prism_render_graph::{frame_graph::ResourceId, ImportedBuffer, ImportedTexture};
use thiserror::Error;
use wgpu_types::{
    BufferUsages as NativeBufferUsages, TextureDimension as NativeTextureDimension,
    TextureFormat as NativeTextureFormat, TextureUsages as NativeTextureUsages,
};

use crate::gpu::rhi::{
    SceneRhi, SceneRhiBuffer, SceneRhiImportedBuffer, SceneRhiTexture, SceneRhiTextureView,
};

use super::{
    resources::{contract, template, DomainResourceError},
    FabricDomainFrame,
};

/// Exact semantic identity of one non-surface domain resource.
///
/// `ResourceKey` alone is insufficient because several objects and history
/// streams can declare the same canonical resource in one frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DomainResourceIdentity {
    domain: RenderDomain,
    object: DomainObjectHandle,
    history_key: u32,
    role: PayloadRole,
}

impl DomainResourceIdentity {
    /// Creates an identity only for a canonical supported domain resource role.
    pub fn new(
        domain: RenderDomain,
        object: DomainObjectHandle,
        history_key: u32,
        role: PayloadRole,
    ) -> Result<Self, DomainGpuResourceError> {
        let domain_contract = contract(domain)?;
        if !domain_contract
            .requirements
            .iter()
            .any(|requirement| requirement.role == role)
        {
            return Err(DomainGpuResourceError::UnexpectedResourceRole { domain, role });
        }
        Ok(Self {
            domain,
            object,
            history_key,
            role,
        })
    }

    #[must_use]
    pub const fn domain(self) -> RenderDomain {
        self.domain
    }

    #[must_use]
    pub const fn object(self) -> DomainObjectHandle {
        self.object
    }

    #[must_use]
    pub const fn history_key(self) -> u32 {
        self.history_key
    }

    #[must_use]
    pub const fn role(self) -> PayloadRole {
        self.role
    }
}

/// A live buffer table lease. Both variants authenticate their ID against the
/// exact [`SceneRhi`] table and retain the native allocation through recording.
#[derive(Clone)]
pub enum DomainBufferOwner {
    Allocated(Arc<SceneRhiBuffer>),
    Imported(Arc<SceneRhiImportedBuffer>),
}

impl DomainBufferOwner {
    pub(crate) fn id(&self) -> BufferId {
        match self {
            Self::Allocated(owner) => owner.id(),
            Self::Imported(owner) => owner.id(),
        }
    }

    pub(crate) fn belongs_to(&self, rhi: &SceneRhi) -> bool {
        match self {
            Self::Allocated(owner) => Arc::ptr_eq(owner.device(), rhi.device()),
            Self::Imported(owner) => Arc::ptr_eq(owner.device(), rhi.device()),
        }
    }

    pub(crate) fn buffer(&self) -> &bevy_render::render_resource::Buffer {
        match self {
            Self::Allocated(owner) => owner.buffer(),
            Self::Imported(owner) => owner.buffer(),
        }
    }
}

/// Real renderer-owned storage and graph entry-state metadata.
///
/// Texture views must be table leases from the same `SceneRhi` and must refer
/// to the supplied texture. The native API does not expose a view descriptor,
/// so callers remain responsible for supplying a whole-resource default view;
/// parent texture, texture metadata, table ownership, and IDs are verified.
#[derive(Clone)]
pub enum DomainGpuResourceOwner {
    Buffer {
        owner: DomainBufferOwner,
        offset: u64,
        entry_state: BufferState,
    },
    Texture {
        texture: Arc<SceneRhiTexture>,
        default_view: Arc<SceneRhiTextureView>,
        entry_state: TextureState,
        exit_state: TextureState,
    },
}

impl DomainGpuResourceOwner {
    fn physical(&self) -> PhysicalResource {
        match self {
            Self::Buffer { owner, offset, .. } => PhysicalResource::Buffer {
                id: owner.id(),
                offset: *offset,
            },
            Self::Texture { texture, .. } => PhysicalResource::Texture(texture.id()),
        }
    }

    fn metadata(&self, rhi: &SceneRhi) -> OwnerMetadata {
        match self {
            Self::Buffer { owner, .. } => OwnerMetadata::Buffer {
                table_matches: owner.belongs_to(rhi),
                id: owner.id(),
                size: owner.buffer().size(),
                usage: owner.buffer().usage(),
                limits: rhi.device().capabilities().limits,
            },
            Self::Texture {
                texture,
                default_view,
                ..
            } => {
                let native_texture = texture.texture().deref();
                let native_view = default_view.view().deref();
                OwnerMetadata::Texture {
                    table_matches: Arc::ptr_eq(texture.device(), rhi.device())
                        && Arc::ptr_eq(default_view.device(), rhi.device()),
                    id: texture.id(),
                    extent: [
                        native_texture.width(),
                        native_texture.height(),
                        native_texture.depth_or_array_layers(),
                    ],
                    dimension: native_texture.dimension(),
                    format: native_texture.format(),
                    mip_levels: native_texture.mip_level_count(),
                    samples: native_texture.sample_count(),
                    usage: native_texture.usage(),
                    view_parent_matches: native_view.texture() == native_texture,
                }
            }
        }
    }
}

/// An authenticated semantic-to-physical binding that retains its real owner.
///
/// Construct with [`Self::new`] when no external `FrameResourceBinding` exists,
/// or [`Self::authenticate`] to verify an existing record. The latter rejects
/// forged physical IDs and metadata before retaining the binding.
pub struct DomainGpuBinding {
    identity: DomainResourceIdentity,
    binding: FrameResourceBinding,
    owner: DomainGpuResourceOwner,
}

impl DomainGpuBinding {
    /// Creates a canonical binding from the exact IDs carried by live owners.
    pub fn new(
        rhi: &SceneRhi,
        identity: DomainResourceIdentity,
        frame: u64,
        version: u32,
        owner: DomainGpuResourceOwner,
    ) -> Result<Self, DomainGpuResourceError> {
        let canonical = canonical_resource(identity)?;
        let binding = FrameResourceBinding {
            key: canonical.template.key,
            frame,
            version,
            physical: owner.physical(),
            layout: canonical.template.layout,
            alignment: canonical.template.alignment,
        };
        Self::authenticate(rhi, identity, binding, owner)
    }

    /// Authenticates an existing binding against canonical metadata and live leases.
    pub fn authenticate(
        rhi: &SceneRhi,
        identity: DomainResourceIdentity,
        binding: FrameResourceBinding,
        owner: DomainGpuResourceOwner,
    ) -> Result<Self, DomainGpuResourceError> {
        let canonical = canonical_resource(identity)?;
        validate_binding_metadata(identity, canonical.template, binding, owner.metadata(rhi))?;
        Ok(Self {
            identity,
            binding,
            owner,
        })
    }

    #[must_use]
    pub const fn identity(&self) -> DomainResourceIdentity {
        self.identity
    }

    #[must_use]
    pub const fn frame_binding(&self) -> FrameResourceBinding {
        self.binding
    }

    fn revalidate(&self, rhi: &SceneRhi) -> Result<(), DomainGpuResourceError> {
        let canonical = canonical_resource(self.identity)?;
        validate_binding_metadata(
            self.identity,
            canonical.template,
            self.binding,
            self.owner.metadata(rhi),
        )
    }
}

/// Borrowed typed owner exposed to a command recorder.
#[derive(Clone, Copy)]
pub enum DomainBufferOwnerRef<'a> {
    Allocated(&'a SceneRhiBuffer),
    Imported(&'a SceneRhiImportedBuffer),
}

impl<'a> DomainBufferOwnerRef<'a> {
    #[must_use]
    pub fn id(self) -> BufferId {
        match self {
            Self::Allocated(owner) => owner.id(),
            Self::Imported(owner) => owner.id(),
        }
    }

    #[must_use]
    pub fn buffer(self) -> &'a bevy_render::render_resource::Buffer {
        match self {
            Self::Allocated(owner) => owner.buffer(),
            Self::Imported(owner) => owner.buffer(),
        }
    }

    /// Checks resource-table identity, not just native-device identity.
    #[must_use]
    pub fn belongs_to(self, rhi: &SceneRhi) -> bool {
        match self {
            Self::Allocated(owner) => Arc::ptr_eq(owner.device(), rhi.device()),
            Self::Imported(owner) => Arc::ptr_eq(owner.device(), rhi.device()),
        }
    }
}

/// Physical resource view suitable for recorder-side binding without resolving
/// or manufacturing another table-local ID.
pub enum DomainRecordReadyResource<'a> {
    Buffer {
        identity: DomainResourceIdentity,
        binding: FrameResourceBinding,
        owner: DomainBufferOwnerRef<'a>,
        offset: u64,
        bytes: u64,
        entry_state: BufferState,
    },
    Texture {
        identity: DomainResourceIdentity,
        binding: FrameResourceBinding,
        texture: &'a SceneRhiTexture,
        default_view: &'a SceneRhiTextureView,
        entry_state: TextureState,
        exit_state: TextureState,
        mip_levels: u32,
        array_layers: u32,
    },
}

/// Owned physical resource view for a recorder that must outlive the borrowed
/// domain view which authenticated it. The underlying SceneRhi allocation is
/// shared by `Arc`; no buffer or texture is copied and no replacement ID is
/// minted.
pub enum DomainOwnedRecordReadyResource {
    Buffer {
        identity: DomainResourceIdentity,
        binding: FrameResourceBinding,
        owner: DomainBufferOwner,
        offset: u64,
        bytes: u64,
        entry_state: BufferState,
    },
    Texture {
        identity: DomainResourceIdentity,
        binding: FrameResourceBinding,
        texture: Arc<SceneRhiTexture>,
        default_view: Arc<SceneRhiTextureView>,
        entry_state: TextureState,
        exit_state: TextureState,
        mip_levels: u32,
        array_layers: u32,
    },
}

impl DomainRecordReadyResource<'_> {
    #[must_use]
    pub const fn identity(&self) -> DomainResourceIdentity {
        match self {
            Self::Buffer { identity, .. } | Self::Texture { identity, .. } => *identity,
        }
    }

    #[must_use]
    pub const fn frame_binding(&self) -> FrameResourceBinding {
        match self {
            Self::Buffer { binding, .. } | Self::Texture { binding, .. } => *binding,
        }
    }
}

/// One fully matched semantic declaration and authenticated physical binding.
pub struct DomainRuntimeResource {
    declaration: FrameRenderItem,
    binding: DomainGpuBinding,
}

impl DomainRuntimeResource {
    #[must_use]
    pub const fn identity(&self) -> DomainResourceIdentity {
        self.binding.identity
    }

    #[must_use]
    pub const fn declaration(&self) -> FrameRenderItem {
        self.declaration
    }

    #[must_use]
    pub const fn frame_binding(&self) -> FrameResourceBinding {
        self.binding.binding
    }

    /// Borrows the retained lease and exact physical subrange for recording.
    pub fn record_ready(&self) -> Result<DomainRecordReadyResource<'_>, DomainGpuResourceError> {
        match (&self.binding.owner, self.binding.binding.layout) {
            (
                DomainGpuResourceOwner::Buffer {
                    owner,
                    offset,
                    entry_state,
                },
                ResourceLayout::Buffer { bytes, .. },
            ) => {
                let owner = match owner {
                    DomainBufferOwner::Allocated(owner) => {
                        DomainBufferOwnerRef::Allocated(owner.as_ref())
                    }
                    DomainBufferOwner::Imported(owner) => {
                        DomainBufferOwnerRef::Imported(owner.as_ref())
                    }
                };
                Ok(DomainRecordReadyResource::Buffer {
                    identity: self.binding.identity,
                    binding: self.binding.binding,
                    owner,
                    offset: *offset,
                    bytes,
                    entry_state: *entry_state,
                })
            }
            (
                DomainGpuResourceOwner::Texture {
                    texture,
                    default_view,
                    entry_state,
                    exit_state,
                },
                ResourceLayout::Texture {
                    extent,
                    dimension,
                    mip_levels,
                    ..
                },
            ) => Ok(DomainRecordReadyResource::Texture {
                identity: self.binding.identity,
                binding: self.binding.binding,
                texture: texture.as_ref(),
                default_view: default_view.as_ref(),
                entry_state: *entry_state,
                exit_state: *exit_state,
                mip_levels,
                array_layers: texture_array_layers(extent, dimension),
            }),
            _ => Err(DomainGpuResourceError::ResourceKindMismatch {
                identity: self.binding.identity,
            }),
        }
    }

    /// Clones only the retained Arc-backed physical owner so a downstream
    /// recorder can transfer it into a completion-gated runtime without
    /// borrowing this `DomainRuntimeResource` or its parent view.
    pub fn record_ready_owned(
        &self,
    ) -> Result<DomainOwnedRecordReadyResource, DomainGpuResourceError> {
        match (&self.binding.owner, self.binding.binding.layout) {
            (
                DomainGpuResourceOwner::Buffer {
                    owner,
                    offset,
                    entry_state,
                },
                ResourceLayout::Buffer { bytes, .. },
            ) => Ok(DomainOwnedRecordReadyResource::Buffer {
                identity: self.binding.identity,
                binding: self.binding.binding,
                owner: owner.clone(),
                offset: *offset,
                bytes,
                entry_state: *entry_state,
            }),
            (
                DomainGpuResourceOwner::Texture {
                    texture,
                    default_view,
                    entry_state,
                    exit_state,
                },
                ResourceLayout::Texture {
                    extent,
                    dimension,
                    mip_levels,
                    ..
                },
            ) => Ok(DomainOwnedRecordReadyResource::Texture {
                identity: self.binding.identity,
                binding: self.binding.binding,
                texture: Arc::clone(texture),
                default_view: Arc::clone(default_view),
                entry_state: *entry_state,
                exit_state: *exit_state,
                mip_levels,
                array_layers: texture_array_layers(extent, dimension),
            }),
            _ => Err(DomainGpuResourceError::ResourceKindMismatch {
                identity: self.binding.identity,
            }),
        }
    }

    /// Lowers this owner to the graph import for an explicitly resolved resource ID.
    pub fn runtime_import(
        &self,
        resource: ResourceId,
    ) -> Result<RuntimeImport, DomainGpuResourceError> {
        runtime_import_from_owner(resource, self.binding.binding, &self.binding.owner)
    }
}

/// Explicit graph-resource assignment for one domain/object/history/role identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DomainRuntimeImportTarget {
    identity: DomainResourceIdentity,
    resource: ResourceId,
}

impl DomainRuntimeImportTarget {
    #[must_use]
    pub const fn new(identity: DomainResourceIdentity, resource: ResourceId) -> Self {
        Self { identity, resource }
    }

    #[must_use]
    pub const fn identity(self) -> DomainResourceIdentity {
        self.identity
    }

    #[must_use]
    pub const fn resource(self) -> ResourceId {
        self.resource
    }
}

/// Complete renderer-owned physical view of one supported domain frame.
///
/// Every canonical semantic resource must have exactly one binding. Bindings
/// for absent identities, duplicate bindings, aliases, and wrong source frames
/// are rejected before any runtime import is emitted.
pub struct DomainRecordReadyView {
    frame: u64,
    resources: Vec<DomainRuntimeResource>,
}

impl DomainRecordReadyView {
    /// Lowers a validated domain frame without copying or replacing its identities.
    pub fn from_frame(
        rhi: &SceneRhi,
        frame: &FabricDomainFrame,
        bindings: Vec<DomainGpuBinding>,
    ) -> Result<Self, DomainGpuResourceError> {
        Self::from_items(rhi, frame.frame(), frame.items(), bindings)
    }

    /// Lowers domain items when the caller owns the frame container separately.
    pub fn from_items(
        rhi: &SceneRhi,
        frame: u64,
        items: &[FrameRenderItem],
        bindings: Vec<DomainGpuBinding>,
    ) -> Result<Self, DomainGpuResourceError> {
        let semantics = semantic_resources(items)?;
        for binding in &bindings {
            binding.revalidate(rhi)?;
            if binding.binding.frame != frame {
                return Err(DomainGpuResourceError::BindingFrameMismatch {
                    identity: binding.identity,
                    expected: frame,
                    actual: binding.binding.frame,
                });
            }
        }

        let semantic_identities: Vec<_> =
            semantics.iter().map(|semantic| semantic.identity).collect();
        let binding_identities: Vec<_> = bindings.iter().map(|binding| binding.identity).collect();
        let order = match_identity_coverage(&semantic_identities, &binding_identities)?;

        let mut resources = Vec::with_capacity(semantics.len());
        for (semantic, binding_index) in semantics.into_iter().zip(order) {
            let Some(binding) = bindings.get(binding_index) else {
                return Err(DomainGpuResourceError::BindingIndexInvalid { binding_index });
            };
            validate_canonical_payload(semantic.identity, semantic.payload)?;
            resources.push(DomainRuntimeResource {
                declaration: semantic.item,
                binding: DomainGpuBinding {
                    identity: binding.identity,
                    binding: binding.binding,
                    owner: binding.owner.clone(),
                },
            });
        }
        validate_no_physical_aliases(&resources)?;
        Ok(Self { frame, resources })
    }

    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    #[must_use]
    pub fn resources(&self) -> &[DomainRuntimeResource] {
        &self.resources
    }

    /// Iterates the exact Fabric bindings accepted by this view.
    pub fn frame_bindings(&self) -> impl ExactSizeIterator<Item = FrameResourceBinding> + '_ {
        self.resources
            .iter()
            .map(DomainRuntimeResource::frame_binding)
    }

    /// Produces borrowed recorder resources while retaining all owners in this view.
    pub fn record_ready_resources(
        &self,
    ) -> Result<Vec<DomainRecordReadyResource<'_>>, DomainGpuResourceError> {
        self.resources
            .iter()
            .map(DomainRuntimeResource::record_ready)
            .collect()
    }

    /// Lowers all resources to imports using exact compiler-resolved IDs.
    ///
    /// Targets must cover the view exactly once. Reusing one graph `ResourceId`
    /// for two object/history resources is rejected rather than collapsing them.
    pub fn runtime_imports(
        &self,
        targets: &[DomainRuntimeImportTarget],
    ) -> Result<Vec<RuntimeImport>, DomainGpuResourceError> {
        let identities: Vec<_> = self
            .resources
            .iter()
            .map(DomainRuntimeResource::identity)
            .collect();
        let target_identities: Vec<_> = targets.iter().map(|target| target.identity).collect();
        let order = match_import_coverage(&identities, &target_identities)?;
        validate_runtime_resource_ids(targets)?;

        let mut imports = Vec::with_capacity(self.resources.len());
        for (runtime, target_index) in self.resources.iter().zip(order) {
            let Some(target) = targets.get(target_index) else {
                return Err(DomainGpuResourceError::ImportTargetIndexInvalid { target_index });
            };
            imports.push(runtime.runtime_import(target.resource)?);
        }
        Ok(imports)
    }
}

#[derive(Clone, Copy)]
struct CanonicalResource {
    template: ResourceTemplate,
}

#[derive(Clone, Copy)]
struct SemanticResource {
    identity: DomainResourceIdentity,
    item: FrameRenderItem,
    payload: ResourcePayload,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DomainResourceStream {
    domain: RenderDomain,
    object: DomainObjectHandle,
    history_key: u32,
}

#[derive(Clone, Copy)]
enum OwnerMetadata {
    Buffer {
        table_matches: bool,
        id: BufferId,
        size: u64,
        usage: NativeBufferUsages,
        limits: Limits,
    },
    Texture {
        table_matches: bool,
        id: TextureId,
        extent: [u32; 3],
        dimension: NativeTextureDimension,
        format: NativeTextureFormat,
        mip_levels: u32,
        samples: u32,
        usage: NativeTextureUsages,
        view_parent_matches: bool,
    },
}

fn canonical_resource(
    identity: DomainResourceIdentity,
) -> Result<CanonicalResource, DomainGpuResourceError> {
    let domain_contract = contract(identity.domain)?;
    let Some(requirement) = domain_contract
        .requirements
        .iter()
        .find(|requirement| requirement.role == identity.role)
    else {
        return Err(DomainGpuResourceError::UnexpectedResourceRole {
            domain: identity.domain,
            role: identity.role,
        });
    };
    let canonical_template = template(requirement.key)?;
    if canonical_template.layout.size().is_none()
        || canonical_template.alignment == 0
        || !canonical_template.alignment.is_power_of_two()
    {
        return Err(DomainGpuResourceError::InvalidCanonicalLayout {
            identity,
            key: requirement.key,
        });
    }
    Ok(CanonicalResource {
        template: canonical_template,
    })
}

fn semantic_resources(
    items: &[FrameRenderItem],
) -> Result<Vec<SemanticResource>, DomainGpuResourceError> {
    let mut resources = Vec::new();
    let mut streams = Vec::new();
    for &item in items {
        let domain_contract = match contract(item.domain) {
            Ok(domain_contract) => domain_contract,
            Err(error) => {
                if matches!(item.payload, DomainPayload::Resource(_)) {
                    return Err(error.into());
                }
                continue;
            }
        };
        let object = item_object(item)?;
        let stream = DomainResourceStream {
            domain: item.domain,
            object,
            history_key: item.history_key,
        };
        if !streams.contains(&stream) {
            streams.push(stream);
        }
        let role = item.payload_role();
        let canonical_role = domain_contract
            .requirements
            .iter()
            .any(|requirement| requirement.role == role);
        let payload = match item.payload {
            DomainPayload::Resource(payload) => payload,
            DomainPayload::Value(_) if canonical_role => {
                let identity = item_identity(item, role)?;
                return Err(DomainGpuResourceError::ResourcePayloadExpected { identity });
            }
            DomainPayload::Value(_) => continue,
        };
        if !canonical_role {
            return Err(DomainGpuResourceError::UnexpectedResourceRole {
                domain: item.domain,
                role,
            });
        }
        let identity = DomainResourceIdentity::new(item.domain, object, item.history_key, role)?;
        validate_canonical_payload(identity, payload)?;
        if resources
            .iter()
            .any(|resource: &SemanticResource| resource.identity == identity)
        {
            return Err(DomainGpuResourceError::DuplicateSemanticResource { identity });
        }
        resources.push(SemanticResource {
            identity,
            item,
            payload,
        });
    }
    validate_semantic_contract_coverage(&streams, &resources)?;
    Ok(resources)
}

fn item_object(item: FrameRenderItem) -> Result<DomainObjectHandle, DomainGpuResourceError> {
    let object = match (item.domain, item.object_id) {
        (RenderDomain::Hair, RenderObjectId::Hair(object))
        | (RenderDomain::Volume, RenderObjectId::Volume(object))
        | (RenderDomain::Particle, RenderObjectId::Particle(object))
        | (RenderDomain::Decal, RenderObjectId::Decal(object)) => object,
        (
            RenderDomain::Hair
            | RenderDomain::Volume
            | RenderDomain::Particle
            | RenderDomain::Decal,
            object,
        ) => {
            return Err(DomainGpuResourceError::ObjectDomainMismatch {
                domain: item.domain,
                object,
            });
        }
        (RenderDomain::Surface, _) => {
            return Err(DomainGpuResourceError::UnsupportedDomain {
                domain: item.domain,
            });
        }
    };
    Ok(object)
}

fn item_identity(
    item: FrameRenderItem,
    role: PayloadRole,
) -> Result<DomainResourceIdentity, DomainGpuResourceError> {
    DomainResourceIdentity::new(item.domain, item_object(item)?, item.history_key, role)
}

fn validate_semantic_contract_coverage(
    streams: &[DomainResourceStream],
    resources: &[SemanticResource],
) -> Result<(), DomainGpuResourceError> {
    for stream in streams {
        let domain_contract = contract(stream.domain)?;
        for requirement in domain_contract.requirements {
            let identity = DomainResourceIdentity {
                domain: stream.domain,
                object: stream.object,
                history_key: stream.history_key,
                role: requirement.role,
            };
            if !resources
                .iter()
                .any(|resource| resource.identity == identity)
            {
                return Err(DomainGpuResourceError::MissingSemanticResource { identity });
            }
        }
    }
    Ok(())
}

fn validate_canonical_payload(
    identity: DomainResourceIdentity,
    payload: ResourcePayload,
) -> Result<(), DomainGpuResourceError> {
    let canonical = canonical_resource(identity)?;
    let Some(expected_size) = canonical.template.layout.size() else {
        return Err(DomainGpuResourceError::InvalidCanonicalLayout {
            identity,
            key: canonical.template.key,
        });
    };
    if payload.resource != canonical.template.key
        || payload.lifetime != canonical.template.lifetime
        || payload.size != expected_size
        || payload.alignment != canonical.template.alignment
        || payload.layout != canonical.template.layout
        || payload.role != identity.role
    {
        return Err(DomainGpuResourceError::CanonicalPayloadMismatch {
            identity,
            expected: canonical.template.key,
            actual: payload.resource,
        });
    }
    Ok(())
}

fn validate_binding_metadata(
    identity: DomainResourceIdentity,
    canonical: ResourceTemplate,
    binding: FrameResourceBinding,
    owner: OwnerMetadata,
) -> Result<(), DomainGpuResourceError> {
    if binding.key != canonical.key {
        return Err(DomainGpuResourceError::BindingKeyMismatch {
            identity,
            expected: canonical.key,
            actual: binding.key,
        });
    }
    if binding.layout != canonical.layout {
        return Err(DomainGpuResourceError::BindingLayoutMismatch { identity });
    }
    if binding.alignment != canonical.alignment {
        return Err(DomainGpuResourceError::BindingAlignmentMismatch {
            identity,
            expected: canonical.alignment,
            actual: binding.alignment,
        });
    }

    match (canonical.layout, binding.physical, owner) {
        (
            ResourceLayout::Buffer { bytes, usage },
            PhysicalResource::Buffer { id, offset },
            OwnerMetadata::Buffer {
                table_matches,
                id: owner_id,
                size,
                usage: owner_usage,
                limits,
            },
        ) => {
            if !table_matches {
                return Err(DomainGpuResourceError::OwnerTableMismatch { identity });
            }
            if id != owner_id {
                return Err(DomainGpuResourceError::PhysicalIdentityMismatch { identity });
            }
            if !offset.is_multiple_of(canonical.alignment) {
                return Err(DomainGpuResourceError::BufferOffsetAlignment {
                    identity,
                    offset,
                    alignment: canonical.alignment,
                });
            }
            let Some(end) = offset.checked_add(bytes) else {
                return Err(DomainGpuResourceError::BufferRangeOverflow {
                    identity,
                    offset,
                    bytes,
                });
            };
            if end > size {
                return Err(DomainGpuResourceError::BufferTooSmall {
                    identity,
                    required_end: end,
                    actual_size: size,
                });
            }
            if !owner_usage.contains(buffer_usage(usage)) {
                return Err(DomainGpuResourceError::BufferUsageMismatch { identity });
            }
            validate_buffer_binding_limits(identity, offset, bytes, usage, limits)?;
        }
        (
            ResourceLayout::Texture {
                extent,
                dimension,
                format,
                mip_levels,
                samples,
                usage,
            },
            PhysicalResource::Texture(id),
            OwnerMetadata::Texture {
                table_matches,
                id: owner_id,
                extent: owner_extent,
                dimension: owner_dimension,
                format: owner_format,
                mip_levels: owner_mips,
                samples: owner_samples,
                usage: owner_usage,
                view_parent_matches,
                ..
            },
        ) => {
            if !table_matches {
                return Err(DomainGpuResourceError::OwnerTableMismatch { identity });
            }
            if id != owner_id {
                return Err(DomainGpuResourceError::PhysicalIdentityMismatch { identity });
            }
            let Some(expected_format) = texture_format(format) else {
                return Err(DomainGpuResourceError::UnsupportedTextureFormat { identity, format });
            };
            if owner_extent != extent
                || owner_dimension != texture_dimension(dimension)
                || owner_format != expected_format
                || owner_mips != mip_levels
                || owner_samples != samples
                || !owner_usage.contains(texture_usage(usage))
            {
                return Err(DomainGpuResourceError::TextureMetadataMismatch { identity });
            }
            if !view_parent_matches {
                return Err(DomainGpuResourceError::TextureViewMismatch { identity });
            }
        }
        _ => return Err(DomainGpuResourceError::ResourceKindMismatch { identity }),
    }
    Ok(())
}

fn match_identity_coverage(
    semantics: &[DomainResourceIdentity],
    bindings: &[DomainResourceIdentity],
) -> Result<Vec<usize>, DomainGpuResourceError> {
    let mut matched = vec![None; semantics.len()];
    for (binding_index, binding) in bindings.iter().copied().enumerate() {
        let Some(semantic_index) = semantics.iter().position(|semantic| *semantic == binding)
        else {
            return Err(DomainGpuResourceError::UnexpectedBinding { identity: binding });
        };
        if matched[semantic_index].replace(binding_index).is_some() {
            return Err(DomainGpuResourceError::DuplicateBinding { identity: binding });
        }
    }
    let mut order = Vec::with_capacity(semantics.len());
    for (semantic_index, binding_index) in matched.into_iter().enumerate() {
        let Some(binding_index) = binding_index else {
            return Err(DomainGpuResourceError::MissingBinding {
                identity: semantics[semantic_index],
            });
        };
        order.push(binding_index);
    }
    Ok(order)
}

fn match_import_coverage(
    resources: &[DomainResourceIdentity],
    targets: &[DomainResourceIdentity],
) -> Result<Vec<usize>, DomainGpuResourceError> {
    let mut matched = vec![None; resources.len()];
    for (target_index, target) in targets.iter().copied().enumerate() {
        let Some(resource_index) = resources.iter().position(|resource| *resource == target) else {
            return Err(DomainGpuResourceError::UnexpectedImportTarget { identity: target });
        };
        if matched[resource_index].replace(target_index).is_some() {
            return Err(DomainGpuResourceError::DuplicateImportTarget { identity: target });
        }
    }
    let mut order = Vec::with_capacity(resources.len());
    for (resource_index, target_index) in matched.into_iter().enumerate() {
        let Some(target_index) = target_index else {
            return Err(DomainGpuResourceError::MissingImportTarget {
                identity: resources[resource_index],
            });
        };
        order.push(target_index);
    }
    Ok(order)
}

fn validate_runtime_resource_ids(
    targets: &[DomainRuntimeImportTarget],
) -> Result<(), DomainGpuResourceError> {
    let mut resource_ids = HashSet::with_capacity(targets.len());
    for target in targets {
        if !resource_ids.insert(target.resource) {
            return Err(DomainGpuResourceError::DuplicateRuntimeResourceId {
                resource: target.resource,
            });
        }
    }
    Ok(())
}

fn validate_no_physical_aliases(
    resources: &[DomainRuntimeResource],
) -> Result<(), DomainGpuResourceError> {
    for (index, resource) in resources.iter().enumerate() {
        for previous in &resources[..index] {
            if physical_resources_overlap(previous, resource)? {
                return Err(DomainGpuResourceError::OverlappingPhysicalResources {
                    first: previous.identity(),
                    second: resource.identity(),
                });
            }
        }
    }
    Ok(())
}

fn physical_resources_overlap(
    first: &DomainRuntimeResource,
    second: &DomainRuntimeResource,
) -> Result<bool, DomainGpuResourceError> {
    match (&first.binding.owner, &second.binding.owner) {
        (
            DomainGpuResourceOwner::Buffer {
                owner: first_owner,
                offset: first_offset,
                ..
            },
            DomainGpuResourceOwner::Buffer {
                owner: second_owner,
                offset: second_offset,
                ..
            },
        ) => {
            let same_allocation = first_owner.id() == second_owner.id()
                || first_owner.buffer().deref() == second_owner.buffer().deref();
            if !same_allocation {
                return Ok(false);
            }
            buffer_ranges_overlap(
                first.identity(),
                *first_offset,
                binding_buffer_bytes(first)?,
                second.identity(),
                *second_offset,
                binding_buffer_bytes(second)?,
            )
        }
        (
            DomainGpuResourceOwner::Texture {
                texture: first_texture,
                ..
            },
            DomainGpuResourceOwner::Texture {
                texture: second_texture,
                ..
            },
        ) => Ok(first_texture.id() == second_texture.id()
            || first_texture.texture().deref() == second_texture.texture().deref()),
        _ => Ok(false),
    }
}

fn buffer_ranges_overlap(
    first: DomainResourceIdentity,
    first_offset: u64,
    first_bytes: u64,
    second: DomainResourceIdentity,
    second_offset: u64,
    second_bytes: u64,
) -> Result<bool, DomainGpuResourceError> {
    let Some(first_end) = first_offset.checked_add(first_bytes) else {
        return Err(DomainGpuResourceError::BufferRangeOverflow {
            identity: first,
            offset: first_offset,
            bytes: first_bytes,
        });
    };
    let Some(second_end) = second_offset.checked_add(second_bytes) else {
        return Err(DomainGpuResourceError::BufferRangeOverflow {
            identity: second,
            offset: second_offset,
            bytes: second_bytes,
        });
    };
    Ok(first_offset < second_end && second_offset < first_end)
}

fn binding_buffer_bytes(resource: &DomainRuntimeResource) -> Result<u64, DomainGpuResourceError> {
    match resource.binding.binding.layout {
        ResourceLayout::Buffer { bytes, .. } => Ok(bytes),
        ResourceLayout::Texture { .. } => Err(DomainGpuResourceError::ResourceKindMismatch {
            identity: resource.identity(),
        }),
    }
}

fn runtime_import_from_owner(
    resource: ResourceId,
    binding: FrameResourceBinding,
    owner: &DomainGpuResourceOwner,
) -> Result<RuntimeImport, DomainGpuResourceError> {
    match (binding.physical, owner) {
        (
            PhysicalResource::Buffer { id, offset },
            DomainGpuResourceOwner::Buffer {
                owner,
                offset: owner_offset,
                entry_state,
            },
        ) if id == owner.id() && offset == *owner_offset => Ok(RuntimeImport::Buffer {
            resource,
            imported: ImportedBuffer {
                buffer: owner.id(),
                entry_state: *entry_state,
            },
        }),
        (
            PhysicalResource::Texture(id),
            DomainGpuResourceOwner::Texture {
                texture,
                default_view,
                entry_state,
                exit_state,
            },
        ) if id == texture.id() => {
            let ResourceLayout::Texture {
                extent,
                dimension,
                mip_levels,
                ..
            } = binding.layout
            else {
                return Err(DomainGpuResourceError::RuntimeImportKindMismatch { key: binding.key });
            };
            Ok(RuntimeImport::Texture {
                resource,
                imported: ImportedTexture {
                    texture: texture.id(),
                    default_view: default_view.id(),
                    entry_state: *entry_state,
                    exit_state: *exit_state,
                    mip_levels,
                    array_layers: texture_array_layers(extent, dimension),
                },
            })
        }
        _ => Err(DomainGpuResourceError::RuntimeImportOwnerMismatch { key: binding.key }),
    }
}

const fn texture_array_layers(extent: [u32; 3], dimension: TextureDimension) -> u32 {
    match dimension {
        TextureDimension::D3 => 1,
        TextureDimension::D1 | TextureDimension::D2 => extent[2],
    }
}

fn validate_buffer_binding_limits(
    identity: DomainResourceIdentity,
    offset: u64,
    bytes: u64,
    usage: BufferUsages,
    limits: Limits,
) -> Result<(), DomainGpuResourceError> {
    // Canonical layout alignment describes the data, not the device's binding
    // offsets. Both must hold, including when a resource has both usages.
    for (binding_usage, alignment, maximum) in [
        (
            BufferUsages::STORAGE,
            limits.min_storage_buffer_offset_alignment,
            limits.max_storage_buffer_binding_size,
        ),
        (
            BufferUsages::UNIFORM,
            limits.min_uniform_buffer_offset_alignment,
            limits.max_uniform_buffer_binding_size,
        ),
    ] {
        if !usage.contains(binding_usage) {
            continue;
        }
        let alignment = u64::from(alignment);
        if alignment == 0 || !offset.is_multiple_of(alignment) {
            return Err(DomainGpuResourceError::BufferOffsetAlignment {
                identity,
                offset,
                alignment,
            });
        }
        if bytes > maximum {
            return Err(DomainGpuResourceError::BufferBindingTooLarge {
                identity,
                bytes,
                maximum,
            });
        }
    }
    Ok(())
}

fn buffer_usage(usage: BufferUsages) -> NativeBufferUsages {
    let mut mapped = NativeBufferUsages::empty();
    if usage.contains(BufferUsages::COPY_SRC) {
        mapped |= NativeBufferUsages::COPY_SRC;
    }
    if usage.contains(BufferUsages::COPY_DST) {
        mapped |= NativeBufferUsages::COPY_DST;
    }
    if usage.contains(BufferUsages::INDEX) {
        mapped |= NativeBufferUsages::INDEX;
    }
    if usage.contains(BufferUsages::VERTEX) {
        mapped |= NativeBufferUsages::VERTEX;
    }
    if usage.contains(BufferUsages::UNIFORM) {
        mapped |= NativeBufferUsages::UNIFORM;
    }
    if usage.contains(BufferUsages::STORAGE) {
        mapped |= NativeBufferUsages::STORAGE;
    }
    if usage.contains(BufferUsages::INDIRECT) {
        mapped |= NativeBufferUsages::INDIRECT;
    }
    mapped
}

const fn texture_dimension(dimension: TextureDimension) -> NativeTextureDimension {
    match dimension {
        TextureDimension::D1 => NativeTextureDimension::D1,
        TextureDimension::D2 => NativeTextureDimension::D2,
        TextureDimension::D3 => NativeTextureDimension::D3,
    }
}

fn texture_usage(usage: TextureUsages) -> NativeTextureUsages {
    let mut mapped = NativeTextureUsages::empty();
    if usage.contains(TextureUsages::COPY_SRC) {
        mapped |= NativeTextureUsages::COPY_SRC;
    }
    if usage.contains(TextureUsages::COPY_DST) {
        mapped |= NativeTextureUsages::COPY_DST;
    }
    if usage.contains(TextureUsages::TEXTURE_BINDING) {
        mapped |= NativeTextureUsages::TEXTURE_BINDING;
    }
    if usage.contains(TextureUsages::STORAGE_BINDING) {
        mapped |= NativeTextureUsages::STORAGE_BINDING;
    }
    if usage.contains(TextureUsages::RENDER_ATTACHMENT) {
        mapped |= NativeTextureUsages::RENDER_ATTACHMENT;
    }
    mapped
}

const fn texture_format(format: TextureFormat) -> Option<NativeTextureFormat> {
    match format {
        TextureFormat::R8Unorm => Some(NativeTextureFormat::R8Unorm),
        TextureFormat::R8Uint => Some(NativeTextureFormat::R8Uint),
        TextureFormat::R16Float => Some(NativeTextureFormat::R16Float),
        TextureFormat::R32Float => Some(NativeTextureFormat::R32Float),
        TextureFormat::R32Uint => Some(NativeTextureFormat::R32Uint),
        TextureFormat::Rg8Unorm => Some(NativeTextureFormat::Rg8Unorm),
        TextureFormat::Rg16Float => Some(NativeTextureFormat::Rg16Float),
        TextureFormat::Rg32Float => Some(NativeTextureFormat::Rg32Float),
        TextureFormat::Rgba8Unorm => Some(NativeTextureFormat::Rgba8Unorm),
        TextureFormat::Rgba8UnormSrgb => Some(NativeTextureFormat::Rgba8UnormSrgb),
        TextureFormat::Bgra8Unorm => Some(NativeTextureFormat::Bgra8Unorm),
        TextureFormat::Bgra8UnormSrgb => Some(NativeTextureFormat::Bgra8UnormSrgb),
        TextureFormat::Rgb10a2Unorm => Some(NativeTextureFormat::Rgb10a2Unorm),
        TextureFormat::Rg11b10Float => Some(NativeTextureFormat::Rg11b10Ufloat),
        TextureFormat::Rgba16Float => Some(NativeTextureFormat::Rgba16Float),
        TextureFormat::Rgba32Float => Some(NativeTextureFormat::Rgba32Float),
        TextureFormat::Depth32Float => Some(NativeTextureFormat::Depth32Float),
        TextureFormat::Depth24PlusStencil8 => Some(NativeTextureFormat::Depth24PlusStencil8),
        TextureFormat::Rgba32Uint => Some(NativeTextureFormat::Rgba32Uint),
        _ => None,
    }
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum DomainGpuResourceError {
    #[error(transparent)]
    Resource(#[from] DomainResourceError),
    #[error("Render Fabric domain {domain:?} is not supported by the GPU resource contract")]
    UnsupportedDomain { domain: RenderDomain },
    #[error("Render Fabric domain {domain:?} has no canonical resource role {role:?}")]
    UnexpectedResourceRole {
        domain: RenderDomain,
        role: PayloadRole,
    },
    #[error("object {object:?} does not belong to declared domain {domain:?}")]
    ObjectDomainMismatch {
        domain: RenderDomain,
        object: RenderObjectId,
    },
    #[error("resource identity {identity:?} uses a value payload")]
    ResourcePayloadExpected { identity: DomainResourceIdentity },
    #[error("resource identity {identity:?} is declared more than once")]
    DuplicateSemanticResource { identity: DomainResourceIdentity },
    #[error("canonical semantic resource {identity:?} is missing from its domain stream")]
    MissingSemanticResource { identity: DomainResourceIdentity },
    #[error("resource identity {identity:?} has invalid canonical layout for {key:?}")]
    InvalidCanonicalLayout {
        identity: DomainResourceIdentity,
        key: ResourceKey,
    },
    #[error(
        "resource identity {identity:?} payload does not match canonical key {expected:?}; actual key is {actual:?}"
    )]
    CanonicalPayloadMismatch {
        identity: DomainResourceIdentity,
        expected: ResourceKey,
        actual: ResourceKey,
    },
    #[error("binding for {identity:?} uses key {actual:?}, expected {expected:?}")]
    BindingKeyMismatch {
        identity: DomainResourceIdentity,
        expected: ResourceKey,
        actual: ResourceKey,
    },
    #[error("binding for {identity:?} is from frame {actual}, expected frame {expected}")]
    BindingFrameMismatch {
        identity: DomainResourceIdentity,
        expected: u64,
        actual: u64,
    },
    #[error("binding for {identity:?} does not use the canonical resource layout")]
    BindingLayoutMismatch { identity: DomainResourceIdentity },
    #[error(
        "binding for {identity:?} has alignment {actual}, expected canonical alignment {expected}"
    )]
    BindingAlignmentMismatch {
        identity: DomainResourceIdentity,
        expected: u64,
        actual: u64,
    },
    #[error("physical ID in binding for {identity:?} does not match its retained owner")]
    PhysicalIdentityMismatch { identity: DomainResourceIdentity },
    #[error("retained owner for {identity:?} belongs to a different SceneRhi table")]
    OwnerTableMismatch { identity: DomainResourceIdentity },
    #[error("binding and owner kinds differ for {identity:?}")]
    ResourceKindMismatch { identity: DomainResourceIdentity },
    #[error("buffer offset {offset} for {identity:?} is not aligned to {alignment}")]
    BufferOffsetAlignment {
        identity: DomainResourceIdentity,
        offset: u64,
        alignment: u64,
    },
    #[error("buffer range for {identity:?} overflows: offset {offset}, bytes {bytes}")]
    BufferRangeOverflow {
        identity: DomainResourceIdentity,
        offset: u64,
        bytes: u64,
    },
    #[error(
        "buffer owner for {identity:?} has size {actual_size}, but binding requires end {required_end}"
    )]
    BufferTooSmall {
        identity: DomainResourceIdentity,
        required_end: u64,
        actual_size: u64,
    },
    #[error("buffer binding for {identity:?} has {bytes} bytes, exceeding device limit {maximum}")]
    BufferBindingTooLarge {
        identity: DomainResourceIdentity,
        bytes: u64,
        maximum: u64,
    },
    #[error("buffer owner for {identity:?} lacks canonical usage flags")]
    BufferUsageMismatch { identity: DomainResourceIdentity },
    #[error("texture owner metadata does not match canonical layout for {identity:?}")]
    TextureMetadataMismatch { identity: DomainResourceIdentity },
    #[error("texture view for {identity:?} does not belong to the retained texture")]
    TextureViewMismatch { identity: DomainResourceIdentity },
    #[error("texture format {format:?} for {identity:?} has no wgpu mapping")]
    UnsupportedTextureFormat {
        identity: DomainResourceIdentity,
        format: TextureFormat,
    },
    #[error("missing physical binding for {identity:?}")]
    MissingBinding { identity: DomainResourceIdentity },
    #[error("duplicate physical binding for {identity:?}")]
    DuplicateBinding { identity: DomainResourceIdentity },
    #[error("physical binding does not correspond to a semantic resource: {identity:?}")]
    UnexpectedBinding { identity: DomainResourceIdentity },
    #[error("validated binding index {binding_index} is unavailable")]
    BindingIndexInvalid { binding_index: usize },
    #[error("physical resources overlap between {first:?} and {second:?}")]
    OverlappingPhysicalResources {
        first: DomainResourceIdentity,
        second: DomainResourceIdentity,
    },
    #[error("missing runtime ResourceId for {identity:?}")]
    MissingImportTarget { identity: DomainResourceIdentity },
    #[error("duplicate runtime ResourceId target for {identity:?}")]
    DuplicateImportTarget { identity: DomainResourceIdentity },
    #[error("runtime import target does not correspond to this view: {identity:?}")]
    UnexpectedImportTarget { identity: DomainResourceIdentity },
    #[error("runtime ResourceId {resource:?} is assigned to more than one domain resource")]
    DuplicateRuntimeResourceId { resource: ResourceId },
    #[error("validated import target index {target_index} is unavailable")]
    ImportTargetIndexInvalid { target_index: usize },
    #[error("runtime import kind does not match binding {key:?}")]
    RuntimeImportKindMismatch { key: ResourceKey },
    #[error("runtime import owner does not match binding {key:?}")]
    RuntimeImportOwnerMismatch { key: ResourceKey },
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::{
        frame_graph::ResourceLifetime,
        motion::MotionSource,
        render_fabric::{DomainPayload, PayloadValue, ValuePayload, HAIR_STRAND_RESOURCE},
    };

    use crate::fabric_domains::{
        resources::{
            resource_items, DECAL_INSTANCE_RESOURCE_ROLE, HAIR_STRAND_RESOURCE_ROLE,
            PARTICLE_STREAM_RESOURCE_ROLE, VOLUME_DENSITY_RESOURCE_ROLE,
        },
        DomainFrameIdentity,
    };

    fn identity(
        domain: RenderDomain,
        role: PayloadRole,
    ) -> Result<DomainResourceIdentity, DomainGpuResourceError> {
        DomainResourceIdentity::new(domain, DomainObjectHandle::new(7, 3), 11, role)
    }

    fn items(domain: RenderDomain) -> Result<Vec<FrameRenderItem>, DomainResourceError> {
        resource_items(
            domain,
            DomainFrameIdentity {
                object: DomainObjectHandle::new(7, 3),
                history_key: 11,
                motion_source: MotionSource::Rigid,
            },
        )
    }

    fn buffer_fixture() -> Result<
        (
            DomainResourceIdentity,
            ResourceTemplate,
            FrameResourceBinding,
            OwnerMetadata,
        ),
        DomainGpuResourceError,
    > {
        let identity = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let canonical = canonical_resource(identity)?.template;
        let id = BufferId::from_parts(5, 2);
        Ok((
            identity,
            canonical,
            FrameResourceBinding {
                key: canonical.key,
                frame: 19,
                version: 4,
                physical: PhysicalResource::Buffer { id, offset: 256 },
                layout: canonical.layout,
                alignment: canonical.alignment,
            },
            OwnerMetadata::Buffer {
                table_matches: true,
                id,
                size: 512,
                usage: NativeBufferUsages::STORAGE,
                limits: Limits::default(),
            },
        ))
    }

    #[test]
    fn canonical_supported_domain_resources_parse_without_scene_handles(
    ) -> Result<(), DomainGpuResourceError> {
        for domain in [
            RenderDomain::Hair,
            RenderDomain::Volume,
            RenderDomain::Particle,
            RenderDomain::Decal,
        ] {
            let items = items(domain)?;
            let resources = semantic_resources(&items)?;
            assert_eq!(
                resources.len(),
                if domain == RenderDomain::Particle {
                    2
                } else {
                    3
                }
            );
            assert!(items
                .iter()
                .all(|item| item.object_id.scene_handle().is_none()));
        }
        Ok(())
    }

    #[test]
    fn particle_resource_identity_uses_particle_object_and_canonical_role(
    ) -> Result<(), DomainGpuResourceError> {
        let particle = items(RenderDomain::Particle)?;
        let stream = particle
            .iter()
            .find(|item| item.payload_role() == PARTICLE_STREAM_RESOURCE_ROLE)
            .copied()
            .ok_or(DomainGpuResourceError::BindingIndexInvalid { binding_index: 0 })?;
        assert_eq!(stream.object_id.domain(), RenderDomain::Particle);
        let identity = item_identity(stream, stream.payload_role())?;
        assert_eq!(identity.domain(), RenderDomain::Particle);
        assert_eq!(identity.role(), PARTICLE_STREAM_RESOURCE_ROLE);
        Ok(())
    }

    #[test]
    fn object_domain_and_value_resource_spoofing_are_rejected() -> Result<(), DomainGpuResourceError>
    {
        let mut hair = items(RenderDomain::Hair)?;
        let Some(item) = hair.first_mut() else {
            return Err(DomainGpuResourceError::BindingIndexInvalid { binding_index: 0 });
        };
        item.object_id = RenderObjectId::Volume(DomainObjectHandle::new(7, 3));
        assert!(matches!(
            semantic_resources(&hair),
            Err(DomainGpuResourceError::ObjectDomainMismatch { .. })
        ));

        let spoof = FrameRenderItem {
            object_id: RenderObjectId::Hair(DomainObjectHandle::new(7, 3)),
            domain: RenderDomain::Hair,
            history_key: 11,
            motion_source: MotionSource::Rigid,
            payload: DomainPayload::Value(ValuePayload {
                value: PayloadValue::Scalar(1.0),
                role: HAIR_STRAND_RESOURCE_ROLE,
            }),
        };
        assert!(matches!(
            semantic_resources(&[spoof]),
            Err(DomainGpuResourceError::ResourcePayloadExpected { .. })
        ));
        Ok(())
    }

    #[test]
    fn canonical_payload_mutation_and_missing_role_are_rejected(
    ) -> Result<(), DomainGpuResourceError> {
        let mut hair = items(RenderDomain::Hair)?;
        let Some(item) = hair.first_mut() else {
            return Err(DomainGpuResourceError::BindingIndexInvalid { binding_index: 0 });
        };
        let identity = item_identity(*item, item.payload_role())?;
        let DomainPayload::Resource(mut payload) = item.payload else {
            return Err(DomainGpuResourceError::ResourcePayloadExpected { identity });
        };
        payload.size = payload.size.saturating_add(1);
        item.payload = DomainPayload::Resource(payload);
        assert!(matches!(
            semantic_resources(&hair),
            Err(DomainGpuResourceError::CanonicalPayloadMismatch { .. })
        ));

        let mut incomplete = items(RenderDomain::Hair)?;
        incomplete.pop();
        assert!(matches!(
            semantic_resources(&incomplete),
            Err(DomainGpuResourceError::MissingSemanticResource { .. })
        ));
        Ok(())
    }

    #[test]
    fn binding_coverage_rejects_missing_duplicate_and_unexpected_identities(
    ) -> Result<(), DomainGpuResourceError> {
        let hair = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let volume = identity(RenderDomain::Volume, VOLUME_DENSITY_RESOURCE_ROLE)?;
        let unexpected = DomainResourceIdentity::new(
            RenderDomain::Decal,
            DomainObjectHandle::new(9, 1),
            11,
            DECAL_INSTANCE_RESOURCE_ROLE,
        )?;
        let semantics = [hair, volume];
        assert!(matches!(
            match_identity_coverage(&semantics, &[hair]),
            Err(DomainGpuResourceError::MissingBinding { identity }) if identity == volume
        ));
        assert!(matches!(
            match_identity_coverage(&semantics, &[hair, hair, volume]),
            Err(DomainGpuResourceError::DuplicateBinding { identity }) if identity == hair
        ));
        assert!(matches!(
            match_identity_coverage(&semantics, &[hair, volume, unexpected]),
            Err(DomainGpuResourceError::UnexpectedBinding { identity }) if identity == unexpected
        ));
        Ok(())
    }

    #[test]
    fn buffer_binding_authenticates_table_id_range_alignment_and_usage(
    ) -> Result<(), DomainGpuResourceError> {
        let (identity, canonical, binding, metadata) = buffer_fixture()?;
        assert!(validate_binding_metadata(identity, canonical, binding, metadata).is_ok());

        let (id, size, usage, limits) = match metadata {
            OwnerMetadata::Buffer {
                id,
                size,
                usage,
                limits,
                ..
            } => (id, size, usage, limits),
            OwnerMetadata::Texture { .. } => {
                return Err(DomainGpuResourceError::ResourceKindMismatch { identity });
            }
        };
        let wrong_table = OwnerMetadata::Buffer {
            table_matches: false,
            id,
            size,
            usage,
            limits,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, wrong_table),
            Err(DomainGpuResourceError::OwnerTableMismatch { .. })
        ));

        let fake_id = OwnerMetadata::Buffer {
            table_matches: true,
            id: BufferId::from_parts(id.index().saturating_add(1), id.generation()),
            size,
            usage,
            limits,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, fake_id),
            Err(DomainGpuResourceError::PhysicalIdentityMismatch { .. })
        ));

        let mut unaligned = binding;
        unaligned.physical = PhysicalResource::Buffer { id, offset: 1 };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, unaligned, metadata),
            Err(DomainGpuResourceError::BufferOffsetAlignment { .. })
        ));

        let too_small = OwnerMetadata::Buffer {
            table_matches: true,
            id,
            size: 255,
            usage,
            limits,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, too_small),
            Err(DomainGpuResourceError::BufferTooSmall { .. })
        ));

        let wrong_usage = OwnerMetadata::Buffer {
            table_matches: true,
            id,
            size,
            usage: NativeBufferUsages::COPY_DST,
            limits,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, wrong_usage),
            Err(DomainGpuResourceError::BufferUsageMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn storage_binding_uses_enabled_device_alignment_without_hardcoded_floor(
    ) -> Result<(), DomainGpuResourceError> {
        let (identity, canonical, mut binding, _) = buffer_fixture()?;
        let id = BufferId::from_parts(5, 2);
        for alignment in [16, 64, 256, 1024] {
            let metadata = OwnerMetadata::Buffer {
                table_matches: true,
                id,
                size: 4096,
                usage: NativeBufferUsages::STORAGE,
                limits: Limits {
                    min_storage_buffer_offset_alignment: alignment,
                    ..Limits::default()
                },
            };
            binding.physical = PhysicalResource::Buffer {
                id,
                offset: u64::from(alignment),
            };
            validate_binding_metadata(identity, canonical, binding, metadata)?;
            if alignment > 16 {
                binding.physical = PhysicalResource::Buffer { id, offset: 16 };
                assert!(matches!(
                    validate_binding_metadata(identity, canonical, binding, metadata),
                    Err(DomainGpuResourceError::BufferOffsetAlignment {
                        alignment: actual, ..
                    }) if actual == u64::from(alignment)
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn allocated_capacity_does_not_bypass_storage_binding_size_limit(
    ) -> Result<(), DomainGpuResourceError> {
        let (identity, canonical, binding, mut metadata) = buffer_fixture()?;
        let ResourceLayout::Buffer { bytes, .. } = canonical.layout else {
            return Err(DomainGpuResourceError::ResourceKindMismatch { identity });
        };
        if let OwnerMetadata::Buffer { limits, size, .. } = &mut metadata {
            *size = 4096;
            limits.max_storage_buffer_binding_size = bytes;
        }
        validate_binding_metadata(identity, canonical, binding, metadata)?;
        if let OwnerMetadata::Buffer { limits, .. } = &mut metadata {
            limits.max_storage_buffer_binding_size = bytes - 1;
        }
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, metadata),
            Err(DomainGpuResourceError::BufferBindingTooLarge {
                bytes: actual, maximum, ..
            }) if actual == bytes && maximum == bytes - 1
        ));
        Ok(())
    }

    #[test]
    fn uniform_bindings_validate_their_own_alignment_and_size() -> Result<(), DomainGpuResourceError>
    {
        let identity = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let limits = Limits {
            min_storage_buffer_offset_alignment: 1024,
            max_storage_buffer_binding_size: 1,
            min_uniform_buffer_offset_alignment: 64,
            max_uniform_buffer_binding_size: 128,
            ..Limits::default()
        };
        validate_buffer_binding_limits(identity, 64, 128, BufferUsages::UNIFORM, limits)?;
        assert!(matches!(
            validate_buffer_binding_limits(identity, 16, 128, BufferUsages::UNIFORM, limits),
            Err(DomainGpuResourceError::BufferOffsetAlignment { alignment: 64, .. })
        ));
        assert!(matches!(
            validate_buffer_binding_limits(identity, 64, 129, BufferUsages::UNIFORM, limits),
            Err(DomainGpuResourceError::BufferBindingTooLarge { maximum: 128, .. })
        ));
        Ok(())
    }

    #[test]
    fn combined_binding_usages_must_satisfy_both_device_limits(
    ) -> Result<(), DomainGpuResourceError> {
        let identity = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let limits = Limits {
            min_storage_buffer_offset_alignment: 64,
            max_storage_buffer_binding_size: 512,
            min_uniform_buffer_offset_alignment: 256,
            max_uniform_buffer_binding_size: 128,
            ..Limits::default()
        };
        let usage = BufferUsages::STORAGE.union(BufferUsages::UNIFORM);
        validate_buffer_binding_limits(identity, 256, 128, usage, limits)?;
        assert!(matches!(
            validate_buffer_binding_limits(identity, 64, 128, usage, limits),
            Err(DomainGpuResourceError::BufferOffsetAlignment { alignment: 256, .. })
        ));
        assert!(matches!(
            validate_buffer_binding_limits(identity, 256, 129, usage, limits),
            Err(DomainGpuResourceError::BufferBindingTooLarge { maximum: 128, .. })
        ));
        Ok(())
    }

    #[test]
    fn zero_binding_alignment_fails_without_panicking_but_nonbinding_usage_is_exempt(
    ) -> Result<(), DomainGpuResourceError> {
        let identity = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let limits = Limits {
            min_storage_buffer_offset_alignment: 0,
            min_uniform_buffer_offset_alignment: 0,
            max_storage_buffer_binding_size: 0,
            max_uniform_buffer_binding_size: 0,
            ..Limits::default()
        };
        for usage in [BufferUsages::STORAGE, BufferUsages::UNIFORM] {
            assert!(matches!(
                validate_buffer_binding_limits(identity, 0, 16, usage, limits),
                Err(DomainGpuResourceError::BufferOffsetAlignment { alignment: 0, .. })
            ));
        }
        validate_buffer_binding_limits(
            identity,
            16,
            4096,
            BufferUsages::VERTEX.union(BufferUsages::COPY_DST),
            limits,
        )?;
        Ok(())
    }

    #[test]
    fn buffer_range_overflow_and_aliasing_are_explicit() -> Result<(), DomainGpuResourceError> {
        let (hair, canonical, mut binding, mut metadata) = buffer_fixture()?;
        let id = match metadata {
            OwnerMetadata::Buffer { id, .. } => id,
            OwnerMetadata::Texture { .. } => {
                return Err(DomainGpuResourceError::ResourceKindMismatch { identity: hair });
            }
        };
        binding.physical = PhysicalResource::Buffer {
            id,
            offset: u64::MAX - 255,
        };
        if let OwnerMetadata::Buffer { size, .. } = &mut metadata {
            *size = u64::MAX;
        }
        assert!(matches!(
            validate_binding_metadata(hair, canonical, binding, metadata),
            Err(DomainGpuResourceError::BufferRangeOverflow { .. })
        ));

        let volume = identity(RenderDomain::Volume, VOLUME_DENSITY_RESOURCE_ROLE)?;
        assert!(buffer_ranges_overlap(hair, 16, 256, volume, 256, 256)?);
        assert!(!buffer_ranges_overlap(hair, 16, 256, volume, 272, 256)?);
        Ok(())
    }

    #[test]
    fn texture_binding_validates_metadata_parent_view_and_physical_id(
    ) -> Result<(), DomainGpuResourceError> {
        let identity = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let layout = ResourceLayout::Texture {
            extent: [64, 32, 2],
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            mip_levels: 3,
            samples: 1,
            usage: TextureUsages::TEXTURE_BINDING.union(TextureUsages::STORAGE_BINDING),
        };
        let canonical = ResourceTemplate {
            key: HAIR_STRAND_RESOURCE,
            lifetime: ResourceLifetime::Imported,
            layout,
            alignment: 1,
        };
        let id = TextureId::from_parts(8, 4);
        let metadata = OwnerMetadata::Texture {
            table_matches: true,
            id,
            extent: [64, 32, 2],
            dimension: NativeTextureDimension::D2,
            format: NativeTextureFormat::Rgba16Float,
            mip_levels: 3,
            samples: 1,
            usage: NativeTextureUsages::TEXTURE_BINDING | NativeTextureUsages::STORAGE_BINDING,
            view_parent_matches: true,
        };
        let binding = FrameResourceBinding {
            key: canonical.key,
            frame: 3,
            version: 2,
            physical: PhysicalResource::Texture(id),
            layout,
            alignment: 1,
        };
        assert!(validate_binding_metadata(identity, canonical, binding, metadata).is_ok());

        let (table_matches, id, extent, dimension, format, mip_levels, samples, usage) =
            match metadata {
                OwnerMetadata::Texture {
                    table_matches,
                    id,
                    extent,
                    dimension,
                    format,
                    mip_levels,
                    samples,
                    usage,
                    ..
                } => (
                    table_matches,
                    id,
                    extent,
                    dimension,
                    format,
                    mip_levels,
                    samples,
                    usage,
                ),
                OwnerMetadata::Buffer { .. } => {
                    return Err(DomainGpuResourceError::ResourceKindMismatch { identity });
                }
            };
        let wrong_extent = OwnerMetadata::Texture {
            table_matches,
            id,
            extent: [63, extent[1], extent[2]],
            dimension,
            format,
            mip_levels,
            samples,
            usage,
            view_parent_matches: true,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, wrong_extent),
            Err(DomainGpuResourceError::TextureMetadataMismatch { .. })
        ));
        let wrong_parent = OwnerMetadata::Texture {
            table_matches,
            id,
            extent,
            dimension,
            format,
            mip_levels,
            samples,
            usage,
            view_parent_matches: false,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, wrong_parent),
            Err(DomainGpuResourceError::TextureViewMismatch { .. })
        ));
        let wrong_id = OwnerMetadata::Texture {
            table_matches,
            id: TextureId::from_parts(id.index().saturating_add(1), id.generation()),
            extent,
            dimension,
            format,
            mip_levels,
            samples,
            usage,
            view_parent_matches: true,
        };
        assert!(matches!(
            validate_binding_metadata(identity, canonical, binding, wrong_id),
            Err(DomainGpuResourceError::PhysicalIdentityMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn import_target_coverage_rejects_collapse_and_preserves_resource_ids(
    ) -> Result<(), DomainGpuResourceError> {
        let hair = identity(RenderDomain::Hair, HAIR_STRAND_RESOURCE_ROLE)?;
        let volume = identity(RenderDomain::Volume, VOLUME_DENSITY_RESOURCE_ROLE)?;
        let resource = ResourceId(27);
        assert_eq!(
            match_import_coverage(&[hair, volume], &[volume, hair]),
            Ok(vec![1, 0])
        );
        let duplicate = [
            DomainRuntimeImportTarget::new(hair, resource),
            DomainRuntimeImportTarget::new(volume, resource),
        ];
        assert!(matches!(
            validate_runtime_resource_ids(&duplicate),
            Err(DomainGpuResourceError::DuplicateRuntimeResourceId { resource: duplicate_id })
                if duplicate_id == resource
        ));
        Ok(())
    }
}
