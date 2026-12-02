//! The material stage: the render world's material registry, and the system
//! that keeps the ABI buffers in step with it.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use prism_asset::AssetId;
use prism_ecs::prelude::{Res, ResMut, Resource};
use prism_image::Image;
use prism_render_architecture::gpu_scene::{GpuCompletionValue, SceneMaterialHandle};
use prism_render_driver::{FrameSync, Instance, RenderDevice, RenderQueue};
use prism_render_material::{
    DynamicChannels, MaterialExecutionBinding, MaterialExecutionTables, MaterialRecord,
    MaterialRegistry, MaterialRegistryError, MaterialSnapshot, ShadingPlan,
};

/// The index of the permanent fallback material (slot zero).
pub const FALLBACK_MATERIAL_INDEX: u32 = 0;

use crate::runtime_resource::RenderRuntimeResource;
use crate::{ExtractedNativeMaterials, SceneRegistry};

use super::binding::NativeMaterialTextureBindings;
use super::buffers::{
    ExecutionTableSyncError, MaterialParameterBuffers, MaterialSyncReport,
    NativeExecutionTableBuffers,
};
use super::texture_heap::{
    BindlessSlot, TextureFallback, TextureHeapAcquireError, TextureSlotHeap,
};
use super::virtual_texture::{NativeMaterialVt, NativeVtError, NativeVtScheduler, NativeVtSources};

/// What a material's authored texture reference asks for.
///
/// The caller decides this per slot because it owns the *semantic vocabulary*
/// (`prism_render_material`'s texture semantics live with its Bevy bridge, which
/// the render side does not link): the renderer only has to know whether a slot
/// samples a real image — for which it acquires a bindless slot — or a reserved
/// fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureRequest {
    /// Sample this image; the registry acquires (or references) a bindless slot
    /// for it.
    Image(AssetId<Image>),
    /// Sample the reserved fallback texture this semantic calls for.
    Fallback(TextureFallback),
}

/// Why an authored texture update could not be resolved for a material.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextureResolutionError {
    /// The bounded texture heap had no free slot for this semantic.
    CapacityExhausted {
        /// Material row being prepared.
        material_index: u32,
        /// Texture semantic which could not be represented.
        semantic: u32,
    },
}

/// One successful acquisition, not an authored dependency or an overflow
/// fallback. Keep the lease's slot generation so cleanup cannot release a
/// different residency created through the mutable texture-heap API.
#[derive(Clone, PartialEq, Eq)]
struct HeldTexture {
    image: AssetId<Image>,
    slot: BindlessSlot,
}

/// Authored input is independent of the registry's mutable VT residency rows.
#[derive(Clone, PartialEq)]
struct NativeAuthoredMaterial {
    record: MaterialRecord,
    textures: Option<Vec<(u32, TextureRequest)>>,
}

#[derive(Debug)]
pub(super) enum NativeMaterialPublicationError {
    Registry(MaterialRegistryError),
    Texture(TextureResolutionError),
}

/// The render world's material registry.
///
/// The authoritative records live here, in the render world, because that is
/// where they are needed: the ABI buffers are built from them and a shader reads
/// them every frame. The simulation publishes into this registry through the
/// extract step (the same one-way seam as every other render input), which is
/// why the wrapper — and not a bare `MaterialRegistry` — is the resource: the
/// registry type belongs to `prism_render_material`, so the resource marker has
/// to be implemented on a type local to this crate.
pub struct RenderMaterials {
    registry: MaterialRegistry,
    /// Canonical builtin execution catalog used when extracted records carry
    /// a builtin response plan. Registered plans still require explicit
    /// validated publication and never alias this catalog.
    builtin_execution: Option<MaterialExecutionTables>,
    /// The bindless slot space this registry assigns material textures from.
    textures: TextureSlotHeap,
    /// The images each material currently holds a slot reference for, so a
    /// republish releases exactly what it took and a retirement releases the
    /// rest.
    held: BTreeMap<u32, Vec<HeldTexture>>,
    /// Publication number for the authored texture heap bindings.
    texture_binding_version: u64,
    native_authored: BTreeMap<SceneMaterialHandle, NativeAuthoredMaterial>,
    /// A retirement fence or heap pressure may outlive the extraction event.
    pending_native: Option<ExtractedNativeMaterials>,
}

impl RenderMaterials {
    /// A registry with room for `capacity` materials.
    #[must_use]
    pub fn new(capacity: u32) -> Self {
        Self {
            registry: MaterialRegistry::new(capacity),
            builtin_execution: None,
            textures: TextureSlotHeap::default(),
            held: BTreeMap::new(),
            texture_binding_version: 0,
            native_authored: BTreeMap::new(),
            pending_native: None,
        }
    }

    /// Creates the production Native material registry with the canonical
    /// builtin response catalog already installed. This removes the old test
    /// requirement to write SceneRegistry, material rows, and execution tables
    /// independently before the first extracted frame.
    #[must_use]
    pub fn new_with_builtin_execution(capacity: u32) -> Self {
        let mut registry = MaterialRegistry::new(capacity);
        let builtin_execution = MaterialExecutionTables::builtin_with_mask_blends();
        registry
            .install_execution_tables(&builtin_execution)
            .expect("canonical builtin execution catalog must validate");
        registry.bootstrap_fallback_publication();
        Self {
            registry,
            builtin_execution: Some(builtin_execution),
            textures: TextureSlotHeap::default(),
            held: BTreeMap::new(),
            texture_binding_version: 0,
            native_authored: BTreeMap::new(),
            pending_native: None,
        }
    }

    /// The bindless slot heap.
    #[must_use]
    pub const fn textures(&self) -> &TextureSlotHeap {
        &self.textures
    }

    /// The bindless slot heap, mutably (for a device-limit re-clamp at startup).
    pub fn textures_mut(&mut self) -> &mut TextureSlotHeap {
        &mut self.textures
    }

    /// Clamps the slot space to what the device's texture binding array can
    /// address.
    ///
    /// # Panics
    /// Panics while any image is resident: re-clamping under live rows would
    /// silently invalidate the slots they name. Call it at startup, before
    /// anything is published.
    pub fn set_texture_capacity(&mut self, capacity: u32) {
        self.textures.reset_with_capacity(capacity);
        self.texture_binding_version = self.texture_binding_version.wrapping_add(1);
    }

    /// Resolves a material's authored texture references into ABI rows.
    ///
    /// Each request acquires a bindless slot for its image (reference counted, so
    /// two materials sharing an image share a slot) or names the reserved
    /// fallback for its semantic. The returned rows are what the material's
    /// record carries, and `semantic` is the ABI's own number for the slot — this
    /// layer never interprets it.
    ///
    /// Resolution is transactional: if any authored image cannot acquire a
    /// slot, newly acquired leases are rolled back and the currently published
    /// rows/leases remain unchanged. Successful acquisitions are tracked with
    /// their slot generations; prepare reconciles them with final published rows.
    pub fn resolve_textures(
        &mut self,
        index: u32,
        requests: impl IntoIterator<Item = (u32, TextureRequest)>,
    ) -> Result<Vec<prism_render_material::GpuMaterialTexture>, TextureResolutionError> {
        // Reuse individual live leases, including repeated uses of one image.
        // Only surplus leases are released in the private candidate heap.
        // This both preserves generations on numeric updates and lets a full
        // heap replace images without mutating published state on overflow.
        let requests: Vec<_> = requests.into_iter().collect();
        let mut needed = BTreeMap::<AssetId<Image>, usize>::new();
        for (_, request) in &requests {
            if let TextureRequest::Image(image) = request {
                *needed.entry(*image).or_default() += 1;
            }
        }
        let previous = self.held.get(&index).cloned().unwrap_or_default();
        let mut heap = self.textures.clone();
        let mut retained = BTreeMap::<AssetId<Image>, Vec<BindlessSlot>>::new();
        for held in &previous {
            if heap.slot_of(held.image) != Some(held.slot) {
                continue;
            }
            let remaining = needed.entry(held.image).or_default();
            if *remaining != 0 {
                *remaining -= 1;
                retained.entry(held.image).or_default().push(held.slot);
            } else {
                heap.release(held.image);
            }
        }
        let mut rows = Vec::new();
        let mut images: Vec<HeldTexture> = Vec::new();
        for (semantic, request) in requests {
            let slot = match request {
                TextureRequest::Image(image) => {
                    let slot = match retained.get_mut(&image).and_then(Vec::pop) {
                        Some(slot) => slot,
                        None => heap.acquire(image).map_err(|error| match error {
                            TextureHeapAcquireError::CapacityExhausted => {
                                TextureResolutionError::CapacityExhausted {
                                    material_index: index,
                                    semantic,
                                }
                            }
                        })?,
                    };
                    images.push(HeldTexture { image, slot });
                    slot
                }
                TextureRequest::Fallback(fallback) => TextureSlotHeap::fallback_slot(fallback),
            };
            // The sampler heap is bound in parallel with the texture heap, so a
            // texture's sampler sits at the same bindless slot. The constructor
            // also explicitly disables virtual-texture metadata for this legacy
            // image request, keeping the ABI zero-initialized instead of relying
            // on a struct literal that can drift when the ABI grows.
            rows.push(prism_render_material::GpuMaterialTexture::non_virtual(
                slot.index,
                slot.generation,
                semantic,
                slot.index,
            ));
        }
        self.textures = heap;
        if previous != images {
            self.texture_binding_version = self.texture_binding_version.wrapping_add(1);
        }
        self.held.remove(&index);
        if !images.is_empty() {
            self.held.insert(index, images);
        }
        Ok(rows)
    }

    /// Resolve addresses before registry admission, and roll back ownership if
    /// admission fails. Keep an exact authored snapshot, never a VT-mutated row,
    /// for same-revision comparison.
    pub(super) fn publish_native_record(
        &mut self,
        authored: &MaterialRecord,
        requests: Option<&[(u32, TextureRequest)]>,
    ) -> Result<MaterialRecord, NativeMaterialPublicationError> {
        use NativeMaterialPublicationError::{Registry, Texture};
        if let Some(previous) = self.native_authored.get(&authored.handle) {
            if previous.record == *authored && previous.textures.as_deref() == requests {
                if let Some(current) = self.registry.get(authored.handle) {
                    return Ok(current.clone());
                }
            } else if authored.revision <= previous.record.revision {
                return Err(Registry(MaterialRegistryError::StaleRevision {
                    current: previous.record.revision,
                    incoming: authored.revision,
                }));
            }
            if previous.textures.as_deref() == requests
                && previous.record.textures == authored.textures
                && let Some(requests) = requests
                && let Some(current) = self.registry.get(authored.handle)
                && authored.revision > current.revision
                && self.native_texture_leases_live(
                    authored.handle.index,
                    requests,
                    &current.textures,
                )
            {
                // A numeric update has no heap transaction. Preserve the VT
                // owner's runtime metadata as well as stable address words;
                // compare the complete authored rows above so an authored
                // metadata edit can never be hidden by that runtime state.
                let mut resolved = authored.clone();
                resolved.textures.clone_from(&current.textures);
                self.registry.publish(resolved.clone()).map_err(Registry)?;
                self.native_authored.insert(
                    authored.handle,
                    NativeAuthoredMaterial {
                        record: authored.clone(),
                        textures: Some(requests.to_vec()),
                    },
                );
                return Ok(resolved);
            }
        }
        if let Some(current) = self.registry.get(authored.handle) {
            if current == authored && requests.is_none() {
                self.native_authored.insert(
                    authored.handle,
                    NativeAuthoredMaterial {
                        record: authored.clone(),
                        textures: None,
                    },
                );
                return Ok(current.clone());
            }
            if authored.revision <= current.revision {
                return Err(Registry(MaterialRegistryError::StaleRevision {
                    current: current.revision,
                    incoming: authored.revision,
                }));
            }
        }
        if let Some(requests) = requests {
            if requests.len() != authored.textures.len()
                || requests
                    .iter()
                    .zip(&authored.textures)
                    .any(|((semantic, _), row)| *semantic != row.semantic)
            {
                return Err(Registry(MaterialRegistryError::InvalidOpticalParameters));
            }
        }
        let index = authored.handle.index;
        let old_heap = self.textures.clone();
        let old_held = self.held.get(&index).cloned();
        let old_version = self.texture_binding_version;
        let mut resolved = authored.clone();
        if let Some(requests) = requests {
            let rows = self
                .resolve_textures(index, requests.iter().copied())
                .map_err(Texture)?;
            for (metadata, address) in resolved.textures.iter_mut().zip(rows) {
                // Layer UV/VT contracts belong to the authored input. Only
                // these heap-owned address words are allocated by rendering.
                metadata.index = address.index;
                metadata.generation = address.generation;
                metadata.sampler_index = address.sampler_index;
            }
        }
        let result = if self.registry.get(authored.handle).is_some() {
            self.registry.publish(resolved.clone())
        } else {
            self.registry.adopt_and_publish(resolved.clone())
        };
        if let Err(error) = result {
            self.textures = old_heap;
            self.texture_binding_version = old_version;
            self.held.remove(&index);
            if let Some(held) = old_held {
                self.held.insert(index, held);
            }
            return Err(Registry(error));
        }
        if requests.is_none() {
            self.release_textures(index);
        }
        self.native_authored.insert(
            authored.handle,
            NativeAuthoredMaterial {
                record: authored.clone(),
                textures: requests.map(|requests| requests.to_vec()),
            },
        );
        Ok(resolved)
    }

    fn native_texture_leases_live(
        &self,
        index: u32,
        requests: &[(u32, TextureRequest)],
        rows: &[prism_render_material::GpuMaterialTexture],
    ) -> bool {
        if requests.len() != rows.len() {
            return false;
        }
        let mut held = self.held.get(&index).into_iter().flatten();
        for ((semantic, request), row) in requests.iter().zip(rows) {
            let slot = match request {
                TextureRequest::Image(image) => {
                    let Some(lease) = held.next() else {
                        return false;
                    };
                    if lease.image != *image || self.textures.slot_of(*image) != Some(lease.slot) {
                        return false;
                    }
                    lease.slot
                }
                TextureRequest::Fallback(fallback) => TextureSlotHeap::fallback_slot(*fallback),
            };
            if row.semantic != *semantic
                || row.index != slot.index
                || row.generation != slot.generation
                || row.sampler_index != slot.index
            {
                return false;
            }
        }
        held.next().is_none()
    }

    /// The bindless slot an image currently occupies, if it is resident.
    #[must_use]
    pub fn texture_slot(&self, image: AssetId<Image>) -> Option<BindlessSlot> {
        self.textures.slot_of(image)
    }

    /// Images actually referenced by final published rows with a live held
    /// lease. Unpublished acquisitions, retired rows and stale generations do
    /// not create streaming demand. This reads only textured material records
    /// and never drains the registry's buffer-upload dirty queue.
    #[must_use]
    pub fn referenced_texture_images(&self) -> BTreeMap<AssetId<Image>, BindlessSlot> {
        self.referenced_texture_image_leases().collect()
    }

    /// Borrow live rows for admission without allocating another image map on
    /// every quiet frame. Repeated images intentionally retain their leases.
    fn referenced_texture_image_leases(
        &self,
    ) -> impl Iterator<Item = (AssetId<Image>, BindlessSlot)> + '_ {
        self.held.iter().flat_map(move |(&index, held)| {
            let record = self.registry.record_at(index);
            held.iter().filter_map(move |lease| {
                (record.is_some_and(|record| {
                    record.textures.iter().any(|row| {
                        row.index == lease.slot.index && row.generation == lease.slot.generation
                    })
                }) && self.textures.slot_of(lease.image) == Some(lease.slot))
                .then_some((lease.image, lease.slot))
            })
        })
    }

    /// Drops every tracked slot reference `index` holds, without releasing a
    /// replacement residency with a different generation. Returns the number
    /// of tracked leases removed, including leases that are already stale.
    pub fn release_textures(&mut self, index: u32) -> usize {
        let Some(images) = self.held.remove(&index) else {
            return 0;
        };
        for held in &images {
            if self.textures.slot_of(held.image) == Some(held.slot) {
                self.textures.release(held.image);
            }
        }
        if !images.is_empty() {
            self.texture_binding_version = self.texture_binding_version.wrapping_add(1);
        }
        images.len()
    }

    /// Reconcile ownership with the final published texture rows, rather than
    /// relying on observing an intermediate retirement. A dirty index can be
    /// retired, reclaimed and republished before a prepare pass sees it.
    fn reconcile_textures(&mut self, index: u32) {
        let Some(held) = self.held.remove(&index) else {
            return;
        };
        let mut referenced = BTreeMap::<(u32, u32), usize>::new();
        if let Some(record) = self.registry.record_at(index) {
            for texture in &record.textures {
                *referenced
                    .entry((texture.index, texture.generation))
                    .or_default() += 1;
            }
        }
        let mut retained = Vec::new();
        let mut residency_changed = false;
        for lease in held {
            if self.textures.slot_of(lease.image) != Some(lease.slot) {
                continue;
            }
            let remaining = referenced.get_mut(&(lease.slot.index, lease.slot.generation));
            if let Some(remaining) = remaining.filter(|count| **count != 0) {
                *remaining -= 1;
                retained.push(lease);
            } else {
                residency_changed |= self.textures.release(lease.image);
            }
        }
        if residency_changed {
            // Reconciliation is also the normal retirement path. A released
            // slot changes both the sampled view and its generation table, so
            // binding consumers must rebuild even when no explicit resolve or
            // release_textures call happened.
            self.texture_binding_version = self.texture_binding_version.wrapping_add(1);
        }
        if !retained.is_empty() {
            self.held.insert(index, retained);
        }
    }

    /// Publishes (or replaces) a material record, marking its row dirty.
    ///
    /// # Errors
    /// Propagates the registry's own errors: a handle outside the capacity, or a
    /// revision that would move backwards.
    pub fn publish(&mut self, record: MaterialRecord) -> Result<(), MaterialRegistryError> {
        self.registry.publish(record)
    }

    /// The registry's current epoch and live-material count.
    #[must_use]
    pub fn snapshot(&self) -> MaterialSnapshot {
        self.registry.snapshot()
    }

    /// The registry itself, for systems that only read it.
    #[must_use]
    pub fn registry(&self) -> &MaterialRegistry {
        &self.registry
    }

    /// The registry itself, mutably.
    pub fn registry_mut(&mut self) -> &mut MaterialRegistry {
        &mut self.registry
    }

    /// Resolves only builtin plans from the production catalog. A missing
    /// result is intentional for registered or malformed plans and must remain
    /// fail-closed at queue admission.
    #[must_use]
    pub fn builtin_execution_binding(
        &self,
        plan: &ShadingPlan,
    ) -> Option<MaterialExecutionBinding> {
        self.registry
            .execution_tables()
            .and_then(|tables| tables.binding_for_plan(plan))
    }

    /// Resolves a material only when its authored response and optical program
    /// describe the same immutable execution-table tuple. Any missing or
    /// mismatched optical half remains unbound so queue admission fails closed.
    #[must_use]
    pub fn execution_binding_for_record(
        &self,
        record: &MaterialRecord,
    ) -> Option<MaterialExecutionBinding> {
        self.registry.execution_tables().and_then(|tables| {
            tables.binding_for_plan_and_optical_program(
                &record.response_plan,
                record.optical_program.as_ref(),
            )
        })
    }

    /// Returns the canonical builtin table used when the scene has no custom
    /// execution publication. A scene-owned table is never silently merged into
    /// this catalog; its plan indices and registered link are one generation.
    fn builtin_execution_tables(&self) -> Option<&MaterialExecutionTables> {
        self.builtin_execution.as_ref()
    }

    /// Publication number for the current authored texture heap state.
    #[must_use]
    pub const fn texture_binding_version(&self) -> u64 {
        self.texture_binding_version
    }
}

impl Resource for RenderMaterials {}

/// Reconciles the authoritative main-world material snapshot into both render
/// registries before queue and material upload admission. Stable handles are
/// adopted verbatim; a generation replacement is retired and remains
/// unavailable until the old GPU references have completed.
pub(crate) fn reconcile_native_materials<I>(
    extracted: Res<ExtractedNativeMaterials>,
    mut materials: ResMut<RenderMaterials>,
    mut scene_registry: ResMut<SceneRegistry>,
    runtime: Res<RenderRuntimeResource<I>>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    let mut snapshot = if extracted.changed || extracted.execution_tables_changed {
        extracted.clone()
    } else if let Some(pending) = materials.pending_native.take() {
        pending
    } else {
        return;
    };
    materials.pending_native = None;

    if extracted.execution_tables_changed {
        let handles: Vec<_> = (1..materials.registry().capacity())
            .filter_map(|index| {
                materials
                    .registry()
                    .record_at(index)
                    .map(|record| record.handle)
            })
            .collect();
        for handle in handles {
            materials
                .registry_mut()
                .clear_execution_binding(handle)
                .unwrap_or_else(|error| panic!("native execution binding clear failed: {error:?}"));
        }
        let tables = extracted
            .execution_tables
            .clone()
            .or_else(|| materials.builtin_execution_tables().cloned())
            .unwrap_or_else(|| {
                panic!("native material execution tables changed without a verified replacement")
            });
        materials
            .registry_mut()
            .install_execution_tables(&tables)
            .unwrap_or_else(|error| panic!("native execution table install failed: {error:?}"));
    }

    let incoming: BTreeMap<_, _> = snapshot
        .records
        .iter()
        .map(|record| (record.handle.index, record))
        .collect();
    let incoming_dynamic: BTreeMap<_, _> = snapshot.dynamic.iter().copied().collect();
    let incoming_textures: BTreeMap<_, _> = snapshot
        .textures
        .iter()
        .map(|(handle, requests)| (*handle, requests.as_slice()))
        .collect();
    let completed = GpuCompletionValue(runtime.runtime().completed_value());
    materials.registry_mut().reclaim_completed(completed);

    // Retire rows absent from the authoritative snapshot, or rows whose stable
    // generation changed. Never replace a live generation in place.
    let current: Vec<_> = (1..materials.registry().capacity())
        .filter_map(|index| materials.registry().record_at(index).cloned())
        .collect();
    let mut retired = BTreeSet::new();
    for record in current {
        let replacement = incoming.get(&record.handle.index);
        if replacement.is_some_and(|next| next.handle == record.handle) {
            continue;
        }
        materials.release_textures(record.handle.index);
        materials.native_authored.remove(&record.handle);
        materials
            .registry_mut()
            .retire(
                record.handle,
                GpuCompletionValue(runtime.runtime().next_completion_value()),
            )
            .unwrap_or_else(|error| {
                panic!(
                    "native material retirement failed for {:?}: {error:?}",
                    record.handle
                )
            });
        retired.insert(record.handle.index);
        scene_registry.remove_material(record.handle);
    }

    // Publish only records whose exact handle can be admitted this frame. A
    // generation replacement that is still retiring stays fail-closed until a
    // later extraction observes completed GPU work.
    let mut pending = false;
    for record in &snapshot.records {
        if retired.contains(&record.handle.index) {
            pending = true;
            continue;
        }
        let record = match materials
            .publish_native_record(record, incoming_textures.get(&record.handle).copied())
        {
            Ok(record) => record,
            Err(NativeMaterialPublicationError::Texture(
                TextureResolutionError::CapacityExhausted { .. },
            ))
            | Err(NativeMaterialPublicationError::Registry(
                MaterialRegistryError::InvalidHandle(_),
            )) => {
                // Heap pressure and a still-retiring generation are retried
                // even when the authoritative scene has no newer extraction.
                pending = true;
                continue;
            }
            Err(error) => panic!("native material publication failed: {error:?}"),
        };
        if let Some(binding) = materials.execution_binding_for_record(&record) {
            materials
                .registry_mut()
                .set_execution_binding(record.handle, binding)
                .unwrap_or_else(|error| panic!("builtin execution binding failed: {error:?}"));
        } else {
            materials
                .registry_mut()
                .clear_execution_binding(record.handle)
                .unwrap_or_else(|error| panic!("native execution binding clear failed: {error:?}"));
        }
        let dynamic = incoming_dynamic
            .get(&record.handle)
            .copied()
            .unwrap_or(DynamicChannels::NONE);
        materials
            .registry_mut()
            .set_dynamic_channels(record.handle, dynamic)
            .unwrap_or_else(|error| panic!("native dynamic channel publication failed: {error:?}"));
        scene_registry.insert_material(record);
    }
    if pending {
        snapshot.execution_tables_changed = false;
        materials.pending_native = Some(snapshot);
    }
}

/// Publishes the bindless authored-image arrays after GPU images and material
/// rows have been prepared. Non-bindless devices intentionally publish no
/// direct heap; their shader path must consume a valid portable VT row.
pub(crate) fn prepare_native_texture_bindings<I>(
    mut bindings: ResMut<NativeMaterialTextureBindings>,
    materials: Res<RenderMaterials>,
    images: Res<crate::render_asset::RenderAssets<crate::GpuImage>>,
    runtime: Res<RenderRuntimeResource<I>>,
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    if materials
        .referenced_texture_images()
        .keys()
        .any(|image| images.get(*image).is_none())
    {
        // A dynamic slot backed by a default white view is not a prepared
        // authored image. Revoke the direct publication until preparation
        // supplies every referenced view; existing frame leases stay owned.
        if bindings.device_generation() != runtime.runtime().device_generation() {
            if let Some(owner) = bindings.snapshot() {
                owner.abandon_device();
            }
        }
        *bindings = NativeMaterialTextureBindings::default();
        return;
    }
    bindings.prepare(
        runtime.runtime().device_handle(),
        runtime.runtime().queue(),
        runtime.runtime().device_generation(),
        &materials,
        &images,
    );
}

/// The most recent upload pass's report.
#[derive(Resource, Default, Debug)]
pub struct MaterialUploadStats {
    /// What the last pass did.
    pub last: MaterialSyncReport,
    /// Whether the last VT prepare completed the publication/refresh gate.
    pub native_vt_ready: bool,
    /// Missing production owner/scheduler/sources is distinct from upload wait.
    pub native_vt_missing_resources: bool,
    /// Scheduler diagnostics from the last prepare; never silently discarded.
    pub native_vt_errors: Vec<NativeVtError>,
    /// Whether the registry execution-table version is published to GPU.
    pub execution_tables_ready: bool,
    /// Why execution-table publication was refused, if any.
    pub execution_tables_error: Option<ExecutionTableSyncError>,
}

/// Packs the registry's dirty materials into the ABI buffers.
///
/// Runs in [`RenderSystems::PrepareAssets`](crate::RenderSystems::PrepareAssets),
/// before Queue validates material identities and revisions against the header
/// mirror, and before any draw binds the buffers. Only dirty rows are touched,
/// so a frame where no material changed uploads nothing; a dirty index with no
/// record is a retirement, and its row is rewritten as an inactive tombstone
/// while its word run goes back to the heap.
pub(crate) fn sync_material_buffers<I>(
    mut buffers: ResMut<MaterialParameterBuffers>,
    mut execution_buffers: ResMut<NativeExecutionTableBuffers>,
    mut materials: ResMut<RenderMaterials>,
    mut stats: ResMut<MaterialUploadStats>,
    runtime: Res<RenderRuntimeResource<I>>,
    (config, mut scheduler, owner, sources): (
        Option<Res<crate::config::RenderAppConfig>>,
        Option<ResMut<NativeVtScheduler>>,
        Option<Res<NativeMaterialVt<I::Device>>>,
        Option<Res<NativeVtSources>>,
    ),
) where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    if let Some(sources) = sources.as_deref() {
        let missing: Vec<_> = materials
            .referenced_texture_image_leases()
            .filter_map(|(image, slot)| {
                sources
                    .get(slot.index)
                    .is_none_or(|source| source.image() != image)
                    .then_some(slot.index)
            })
            .collect();
        if !missing.is_empty() {
            // The extraction finalizer can precede this frame's reconcile.
            // An empty VT publication must not make new image rows ready.
            if let Some(scheduler) = scheduler.as_deref_mut() {
                scheduler.invalidate();
            }
            stats.native_vt_ready = false;
            stats
                .native_vt_errors
                .extend(missing.into_iter().map(NativeVtError::MissingSource));
            return;
        }
    }
    if !crate::plugin::native_vt_resources_ready(
        config.is_some(),
        scheduler.as_deref(),
        owner.is_some(),
        sources.is_some(),
    ) {
        // In particular, do not drain dirty rows while revocation/publication
        // has failed: the next successful prepare must upload those same rows.
        return;
    }
    let runtime_ref = runtime.runtime();
    buffers.set_vt_publication_generation(
        owner
            .as_ref()
            .map_or(0, |native_vt| native_vt.publication_generation()),
    );
    match execution_buffers.sync_registry(
        runtime_ref.device_handle(),
        runtime_ref.queue(),
        materials.registry(),
    ) {
        Ok(_) => {
            stats.execution_tables_ready = execution_buffers.execution_table_version().is_some();
            stats.execution_tables_error = None;
        }
        Err(ExecutionTableSyncError::TablesUnavailable) => {
            stats.execution_tables_ready = false;
            stats.execution_tables_error = None;
        }
        Err(ExecutionTableSyncError::RegisteredResponseSourceUnavailable) => {
            stats.execution_tables_ready = false;
            stats.execution_tables_error =
                Some(ExecutionTableSyncError::RegisteredResponseSourceUnavailable);
            // Do not upload headers for a new table generation when its
            // registered response cannot be linked. That would pair material
            // rows with the previous execution snapshot and admit a mixed ABI.
            buffers.set_execution_table_version(execution_buffers.execution_table_version());
            return;
        }
        Err(ExecutionTableSyncError::InvalidOpticalProgram) => {
            stats.execution_tables_ready = false;
            stats.execution_tables_error = Some(ExecutionTableSyncError::InvalidOpticalProgram);
            buffers.set_execution_table_version(execution_buffers.execution_table_version());
            return;
        }
    }
    // Execution tables have their own completion-published generation. They
    // may advance while all material bytes stay quiet, so keep the logical
    // material snapshot stamp paired with the latest completed table here.
    buffers.set_execution_table_version(execution_buffers.execution_table_version());
    if let Some(report) = sync_dirty_material_buffers(
        &mut buffers,
        &mut materials,
        runtime_ref.device(),
        runtime_ref.queue(),
    ) {
        stats.last = report;
    }
}

/// The production upload path, shared with headless regression tests without
/// constructing an ECS runtime or maintaining a second copy of runtime state.
fn sync_dirty_material_buffers<D: RenderDevice, Q: RenderQueue>(
    buffers: &mut MaterialParameterBuffers,
    materials: &mut RenderMaterials,
    device: &D,
    queue: &Q,
) -> Option<MaterialSyncReport> {
    let dirty = materials.registry_mut().take_dirty();
    if dirty.is_empty() {
        return None;
    }

    for &index in &dirty {
        materials.reconcile_textures(index);
    }
    let mut report =
        buffers.sync_registry(device, queue, materials.registry(), dirty.iter().copied());
    for index in dirty {
        if index == FALLBACK_MATERIAL_INDEX || materials.registry().record_at(index).is_some() {
            continue;
        }
        // The registry is authoritatively absent, but one or more generations
        // may have been published and retired since the last upload. Remove
        // the generation actually present in the GPU mirror, not a newer
        // registry generation which never reached that mirror.
        let Some(generation) = buffers.header(index).map(|row| row.generation) else {
            continue;
        };
        if buffers.remove(queue, index, generation) {
            report.headers_written += 1;
        }
    }
    Some(report)
}

#[cfg(test)]
#[path = "runtime_tail_tests.rs"]
mod runtime_tail_tests;
