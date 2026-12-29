//! The engine-neutral scene registry and work-item resolution.
//!
//! The visibility stage produces [`GpuRenderWorkItem`]s — "scene instance
//! `S` draws geometry `G` at LOD `L` with material `M`" — but a work item
//! carries only handles and classes, not the data a pipeline needs. This module
//! owns that data on the render side (the geometry / material records and the
//! vertex-buffer-class table) and resolves a work item into a [`DrawRequest`]
//! the queue can specialize and enqueue.
//!
//! It is the Prism-side replacement for the renderer's geometry/material
//! registries; because the records are the engine-neutral
//! `prism_render_architecture` / `prism_render_material` ones, no ECS or graphics
//! API types leak into the resolution.

use alloc::collections::{BTreeMap, BTreeSet};

use prism_ecs::prelude::Resource;
use prism_render_architecture::geometry::{GeometryPrimitiveKind, GeometryRecord};
use prism_render_architecture::gpu_scene::{GeometryHandle, SceneMaterialHandle};
use prism_render_architecture::render_fabric::{
    FeatureId, FeatureSelection, FrozenShaderSelection,
};
use prism_render_driver::{
    BufferId, IndexFormat, PrimitiveTopology, RenderDevice, TextureFormat, VertexBufferLayout,
};
use prism_render_material::MaterialRecord;
use prism_render_visibility::{DrawBinCandidate, DrawBinKey, GpuRenderWorkItem};

use crate::draw::DrawFunctionId;
use crate::feature_mapping::{
    FeatureMappingCache, FeatureMappingCacheStats, FeatureMappingError, FeaturePassBinding,
    FeatureSelectionMapper,
};
use crate::frame::RENDER_TARGET_FORMAT;
use crate::mesh::RenderMesh;
use crate::mesh_pipeline::MeshPipelineKey;
use crate::mesh_pipelines::ResponseModuleCache;
use crate::pipeline_pass::{
    PassDescriptor, PassDescriptorClass, PassDescriptorTable, PassRole, PassSetError,
};
use crate::queue::{phase_for_material, DrawRequest};
use crate::render_asset::RenderAssets;
use crate::sets::RenderPhase;
use prism_render_architecture::shader_package::{ExecutionFamily, ModuleId, PermutationIndex};

/// The frame's visible draw work, published by the visibility stage.
///
/// A plain holder the visibility stage fills (from culling / binning) and the
/// queue stage drains into [`crate::RenderQueues`]. Keeping it a data resource
/// keeps the two stages decoupled.
#[derive(Resource, Default)]
pub struct VisibilityWorkList {
    items: Vec<GpuRenderWorkItem>,
}

impl VisibilityWorkList {
    /// An empty work list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the list's contents for this frame.
    pub fn set(&mut self, items: Vec<GpuRenderWorkItem>) {
        self.items = items;
    }

    /// Appends one work item.
    pub fn push(&mut self, item: GpuRenderWorkItem) {
        self.items.push(item);
    }

    /// The frame's work items.
    #[must_use]
    pub fn items(&self) -> &[GpuRenderWorkItem] {
        &self.items
    }

    /// Drops the frame's work items.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// The number of visible work items.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether no draws are visible.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// The pipeline inputs a vertex-buffer class implies: its vertex layouts and
/// primitive topology.
///
/// A work item names a `vertex_buffer_class`; this is where that class maps to
/// the concrete mesh pipeline inputs. Two geometries sharing a class share a
/// vertex stage (and, if their variants match, a pipeline) — which is the point
/// of a class: *every* mesh authored with position + uv is one vertex stage.
///
/// The class deliberately carries **no buffers**. Buffers belong to the mesh the
/// geometry draws (they are that mesh's vertex and index data), so two meshes
/// that share a class share a vertex stage while each binds its own geometry.
/// The buffers are resolved from the prepared mesh when a work item is resolved —
/// see [`resolve`](SceneRegistry::resolve).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshClass {
    /// The vertex buffer layouts the class's meshes use.
    pub layout: Vec<VertexBufferLayout>,
    /// The primitive topology the class draws with.
    pub topology: PrimitiveTopology,
}

impl MeshClass {
    /// A class whose meshes are laid out as `layout` and drawn as `topology`.
    #[must_use]
    pub fn new(layout: Vec<VertexBufferLayout>, topology: PrimitiveTopology) -> Self {
        Self { layout, topology }
    }
}

/// The GPU buffers a mesh draw binds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MeshBuffers {
    /// The vertex buffers bound at slots `0..vertex_streams.len()`.
    pub vertices: Vec<BufferId>,
    /// Exact uploaded bytes per stream, excluding reusable allocation slack.
    pub vertex_sizes: Vec<u64>,
    /// The index buffer and its format, or `None` for a non-indexed class.
    pub indices: Option<(BufferId, IndexFormat)>,
    /// Exact uploaded bytes for the index stream.
    pub index_size: Option<u64>,
}

/// The render side's geometry / material / mesh-class tables.
#[derive(Resource, Default)]
pub struct SceneRegistry {
    // `pub(crate)` on the tables the sibling `mesh_source` module drives (the
    // asset-facing half of the registry); the accessors stay the public API.
    pub(crate) geometries: BTreeMap<GeometryHandle, GeometryRecord>,
    geometry_epoch: u64,
    geometry_capacity: u32,
    geometry_dirty: BTreeSet<u32>,
    materials: BTreeMap<SceneMaterialHandle, MaterialRecord>,
    material_passes: BTreeMap<SceneMaterialHandle, u32>,
    frozen_materials: BTreeSet<SceneMaterialHandle>,
    pass_descriptors: PassDescriptorTable,
    feature_mapping_cache: FeatureMappingCache,
    last_feature_mapping_error: Option<FeatureMappingError>,
    pub(crate) mesh_classes: BTreeMap<u32, MeshClass>,
    /// The mesh asset each geometry draws, when the scene named one (see
    /// [`mesh_source`](crate::mesh_source)).
    pub(crate) mesh_bindings: BTreeMap<GeometryHandle, prism_asset::AssetId<prism_mesh::Mesh>>,
}

impl SceneRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a geometry record.
    pub fn insert_geometry(&mut self, record: GeometryRecord) {
        assert!(
            record.handle.is_valid(),
            "geometry registry cannot publish an invalid handle"
        );
        let handle = record.handle;
        let changed = self.geometries.get(&handle) != Some(&record)
            || self
                .geometries
                .range(
                    GeometryHandle::new(handle.index, 0)
                        ..=GeometryHandle::new(handle.index, u32::MAX),
                )
                .any(|(existing, _)| *existing != handle);
        if changed {
            let stale: Vec<_> = self
                .geometries
                .range(
                    GeometryHandle::new(handle.index, 0)
                        ..=GeometryHandle::new(handle.index, u32::MAX),
                )
                .map(|(existing, _)| *existing)
                .filter(|existing| *existing != handle)
                .collect();
            for stale_handle in stale {
                self.geometries.remove(&stale_handle);
                self.mesh_bindings.remove(&stale_handle);
            }
        }
        self.geometries.insert(handle, record);
        if changed {
            self.geometry_capacity = self.geometry_capacity.max(
                handle
                    .index
                    .checked_add(1)
                    .expect("geometry index exhausted"),
            );
            self.geometry_dirty.insert(handle.index);
            self.bump_geometry_epoch();
        }
    }

    /// Removes a geometry while retaining its stable GPU slot as a tombstone.
    pub fn remove_geometry(&mut self, handle: GeometryHandle) -> Option<GeometryRecord> {
        let removed = self.geometries.remove(&handle);
        if removed.is_some() {
            self.geometry_dirty.insert(handle.index);
            self.bump_geometry_epoch();
        }
        removed
    }

    /// Monotonically changing geometry registry epoch; zero is reserved for the
    /// initial empty registry.
    #[must_use]
    pub fn geometry_epoch(&self) -> u64 {
        self.geometry_epoch
    }

    /// Stable high-water mark for the geometry header table.
    #[must_use]
    pub fn geometry_capacity(&self) -> u32 {
        self.geometry_capacity
    }

    /// Iterates the complete geometry records owned by this registry.
    pub fn geometry_records(&self) -> impl Iterator<Item = &GeometryRecord> {
        self.geometries.values()
    }

    /// Returns the stable indices changed since the last extraction.
    pub(crate) fn geometry_dirty_indices(&self) -> &BTreeSet<u32> {
        &self.geometry_dirty
    }

    /// Returns the live record for a stable slot, regardless of generation.
    pub(crate) fn geometry_at_index(&self, index: u32) -> Option<&GeometryRecord> {
        self.geometries
            .range(GeometryHandle::new(index, 0)..=GeometryHandle::new(index, u32::MAX))
            .next_back()
            .map(|(_, record)| record)
    }

    /// Retires the current dirty set after a successful GPU prepare. Device
    /// recovery still requests a complete snapshot.
    pub(crate) fn clear_geometry_dirty(&mut self) {
        self.geometry_dirty.clear();
    }

    /// Retires dirty geometry only when the extracted epoch is still current.
    ///
    /// Extraction and prepare are separate render stages. A producer may
    /// publish another geometry change between them; clearing unconditionally
    /// in that case would drop the newer change and make the GPU permanently
    /// stale.
    pub(crate) fn clear_geometry_dirty_if_epoch(&mut self, extracted_epoch: u64) -> bool {
        if self.geometry_epoch != extracted_epoch {
            return false;
        }
        self.geometry_dirty.clear();
        true
    }

    /// Inserts or replaces a material record.
    pub fn insert_material(&mut self, record: MaterialRecord) {
        // This registry's default provider is explicitly the white spine, not
        // a claim to implement the material's response plan. Real renderers
        // replace this binding via set_material_passes after module resolution.
        let pass = PassDescriptor {
            role: PassRole::Surface,
            execution_family: ExecutionFamily::FusedBuiltin,
            response_module_id: ModuleId::SPINE,
            permutation_index: PermutationIndex::ZERO,
            fallback_permutation: None,
            render_phase: phase_for_material(&record),
            draw: None,
            sort_class: PassDescriptorClass::SURFACE,
            shader_package: None,
        };
        let index = self
            .pass_descriptors
            .intern(vec![pass])
            .expect("valid spine pass");
        let handle = record.handle;
        self.material_passes.insert(handle, index);
        self.materials.insert(handle, record);
        self.frozen_materials.remove(&handle);
    }

    /// Removes a material and its default pass descriptor association.
    pub fn remove_material(&mut self, handle: SceneMaterialHandle) -> Option<MaterialRecord> {
        self.material_passes.remove(&handle);
        self.frozen_materials.remove(&handle);
        self.materials.remove(&handle)
    }

    /// Publishes a material and its pass set as one registry mutation.
    ///
    /// The pass table is validated and interned before either material map is
    /// changed. This prevents a failed pass-table insertion from leaving a
    /// newly submitted material on the white-spine fallback.
    pub(crate) fn install_material_pass_set(
        &mut self,
        material: MaterialRecord,
        passes: Vec<PassDescriptor>,
    ) -> Result<u32, PassSetError> {
        let index = self.pass_descriptors.intern(passes)?;
        self.material_passes.insert(material.handle, index);
        self.frozen_materials.remove(&material.handle);
        self.materials.insert(material.handle, material);
        Ok(index)
    }

    /// Resolves a material's frozen feature selection into resident shader
    /// modules and the immutable pass table consumed by both queue paths.
    ///
    /// This is the production scene-ingestion seam. The caller owns the
    /// device-local selection and host bindings; this registry owns the
    /// material-to-pass-set association. A failed mapping is retained for
    /// diagnostics and does not publish a partially mapped material.
    pub fn insert_material_with_feature_selection<D: RenderDevice + ?Sized>(
        &mut self,
        device: &D,
        modules: &mut ResponseModuleCache,
        material: MaterialRecord,
        selection: &FeatureSelection,
        feature_id: FeatureId,
        bindings: &[FeaturePassBinding],
    ) -> Result<u32, FeatureMappingError> {
        let mut mapper =
            FeatureSelectionMapper::with_cache(device, modules, &mut self.feature_mapping_cache);
        let pass_set = match mapper.map_feature(selection, feature_id, bindings) {
            Ok(pass_set) => pass_set,
            Err(error) => {
                self.last_feature_mapping_error = Some(error.clone());
                return Err(error);
            }
        };
        let result = pass_set.install(self, &material);
        if let Err(error) = &result {
            self.last_feature_mapping_error = Some(error.clone());
        } else {
            self.frozen_materials.remove(&material.handle);
            self.last_feature_mapping_error = None;
        }
        result
    }

    /// Resolves a material pass set from one frozen feature/package selection.
    /// The resulting descriptors carry checked package provenance used later
    /// by both direct and bin PSO requests. Mapping and pass-set validation
    /// failures do not publish a partially mapped material.
    pub fn insert_material_with_frozen_selection<D: RenderDevice + ?Sized>(
        &mut self,
        device: &D,
        modules: &mut ResponseModuleCache,
        material: MaterialRecord,
        frozen: &FrozenShaderSelection,
        feature_id: FeatureId,
        bindings: &[FeaturePassBinding],
    ) -> Result<u32, FeatureMappingError> {
        let mut mapper =
            FeatureSelectionMapper::with_cache(device, modules, &mut self.feature_mapping_cache);
        let pass_set = match mapper.map_frozen_feature(frozen, feature_id, bindings) {
            Ok(pass_set) => pass_set,
            Err(error) => {
                self.last_feature_mapping_error = Some(error.clone());
                return Err(error);
            }
        };
        let result = pass_set.install(self, &material);
        if let Err(error) = &result {
            self.last_feature_mapping_error = Some(error.clone());
        } else {
            self.frozen_materials.insert(material.handle);
            self.last_feature_mapping_error = None;
        }
        result
    }

    /// The last feature-to-pass mapping failure observed during scene
    /// ingestion, if any.
    #[must_use]
    pub fn last_feature_mapping_error(&self) -> Option<&FeatureMappingError> {
        self.last_feature_mapping_error.as_ref()
    }

    /// Mapping cache counters for frame and asset diagnostics.
    #[must_use]
    pub fn feature_mapping_cache_stats(&self) -> FeatureMappingCacheStats {
        self.feature_mapping_cache.stats()
    }

    /// Number of mappings awaiting reuse for the current module-cache
    /// generation.
    #[must_use]
    pub fn feature_mapping_cache_len(&self) -> usize {
        self.feature_mapping_cache.len()
    }

    /// Invalidates mappings whose pass descriptors were produced against a
    /// previous device/module-cache generation. The material records remain
    /// published; only future feature-selection ingestion is forced through
    /// module validation again.
    pub fn invalidate_feature_mapping_cache(&mut self) {
        self.feature_mapping_cache.invalidate();
    }

    /// Binds an already resolved DriverLocal pass set. Both direct and bin
    /// paths subsequently use this same immutable, deduplicated table entry.
    pub fn set_material_passes(
        &mut self,
        handle: SceneMaterialHandle,
        passes: Vec<PassDescriptor>,
    ) -> Result<u32, PassSetError> {
        if !self.materials.contains_key(&handle) {
            return Err(PassSetError::MissingMaterial);
        }
        let index = self.pass_descriptors.intern(passes)?;
        self.material_passes.insert(handle, index);
        self.frozen_materials.remove(&handle);
        Ok(index)
    }

    /// Resolves a material pass set from one immutable shader selection. The
    /// installed descriptors retain frozen package provenance and are shared
    /// by direct and indirect/bin queue resolution.
    pub fn install_frozen_feature_pass_set<D: RenderDevice + ?Sized>(
        &mut self,
        mapper: &mut FeatureSelectionMapper<'_, D>,
        frozen: &FrozenShaderSelection,
        feature_id: FeatureId,
        bindings: &[FeaturePassBinding],
        material: &prism_render_material::MaterialRecord,
    ) -> Result<u32, FeatureMappingError> {
        let pass_set = mapper.map_frozen_feature(frozen, feature_id, bindings)?;
        let index = pass_set.install(self, material)?;
        self.frozen_materials.insert(material.handle);
        Ok(index)
    }

    pub fn material_pass_index(&self, handle: SceneMaterialHandle) -> Option<u32> {
        self.material_passes.get(&handle).copied()
    }

    pub(crate) fn material_is_frozen(&self, handle: SceneMaterialHandle) -> bool {
        self.frozen_materials.contains(&handle)
    }

    pub(crate) fn set_material_frozen(&mut self, handle: SceneMaterialHandle, frozen: bool) {
        if frozen {
            self.frozen_materials.insert(handle);
        } else {
            self.frozen_materials.remove(&handle);
        }
    }

    pub fn pass_descriptors(&self, index: u32) -> Option<&[PassDescriptor]> {
        self.pass_descriptors.get(index)
    }

    /// Finds the immutable pass descriptor that produced a resolved direct
    /// draw. Exact shader variant and phase are used so multi-pass materials
    /// cannot accidentally bind another pass's package provenance.
    pub(crate) fn pass_for_draw(
        &self,
        material: SceneMaterialHandle,
        variant: MeshPipelineKey,
        phase: RenderPhase,
    ) -> Result<Option<PassDescriptor>, ()> {
        let Some(index) = self.material_pass_index(material) else {
            return if self.frozen_materials.contains(&material) {
                Err(())
            } else {
                Ok(None)
            };
        };
        let Some(passes) = self.pass_descriptors(index) else {
            return Err(());
        };
        let mut matching = passes.iter().copied().filter(|pass| {
            pass.execution_family == variant.execution_family
                && pass.response_module_id == variant.response_module_id
                && pass.permutation_index == variant.permutation_index
                && pass.render_phase == phase
        });
        let Some(pass) = matching.next() else {
            return if self.frozen_materials.contains(&material) {
                Err(())
            } else {
                Ok(None)
            };
        };
        if matching.next().is_some() {
            return Err(());
        }
        if self.frozen_materials.contains(&material) && pass.shader_package.is_none() {
            return Err(());
        }
        Ok(Some(pass))
    }

    /// Whether at least one split material has registered the resident
    /// composition pass shape.
    #[must_use]
    pub fn composition_pass_is_resident(&self) -> bool {
        self.pass_descriptors.has_composition()
    }

    /// The loud, drawable fallback used when a packed bin references an
    /// unknown descriptor-table index. It is deliberately a complete query,
    /// not a fabricated class decode, so an invalid bin still produces a draw
    /// and diagnostics can count the loss of specialization fidelity.
    #[must_use]
    pub fn fallback_pass(&self) -> PassDescriptor {
        PassDescriptor {
            role: PassRole::Surface,
            execution_family: ExecutionFamily::FusedBuiltin,
            response_module_id: ModuleId::SPINE,
            permutation_index: PermutationIndex::ZERO,
            fallback_permutation: None,
            render_phase: RenderPhase::Opaque,
            draw: None,
            sort_class: PassDescriptorClass::SURFACE,
            shader_package: None,
        }
    }

    /// Inserts or replaces the pipeline inputs for a vertex-buffer class.
    pub fn insert_mesh_class(&mut self, class: u32, mesh_class: MeshClass) {
        self.mesh_classes.insert(class, mesh_class);
    }

    /// The geometry record for `handle`.
    #[must_use]
    pub fn geometry(&self, handle: GeometryHandle) -> Option<&GeometryRecord> {
        self.geometries.get(&handle)
    }

    /// The material record for `handle`.
    #[must_use]
    pub fn material(&self, handle: SceneMaterialHandle) -> Option<&MaterialRecord> {
        self.materials.get(&handle)
    }

    /// Iterates the complete material records owned by this registry.
    pub fn material_records(&self) -> impl Iterator<Item = &MaterialRecord> {
        self.materials.values()
    }

    /// The pipeline inputs registered for a vertex-buffer class.
    #[must_use]
    pub fn mesh_class(&self, class: u32) -> Option<&MeshClass> {
        self.mesh_classes.get(&class)
    }

    /// The number of resident geometries.
    #[must_use]
    pub fn geometry_count(&self) -> usize {
        self.geometries.len()
    }

    /// The number of resident materials.
    #[must_use]
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    fn bump_geometry_epoch(&mut self) {
        self.geometry_epoch = self.geometry_epoch.wrapping_add(1);
        if self.geometry_epoch == 0 {
            self.geometry_epoch = 1;
        }
    }

    /// Resolves a visibility work item into a queueable draw.
    ///
    /// Returns `None` when the geometry or material is not resident, the
    /// requested LOD has no resident level, or the geometry's vertex-buffer
    /// class has no registered mesh class — each a case the caller skips rather
    /// than a hard error.
    #[must_use]
    pub fn resolve(
        &self,
        item: &GpuRenderWorkItem,
        meshes: &RenderAssets<RenderMesh>,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        draw: DrawFunctionId,
    ) -> Option<DrawRequest> {
        let mut requests = self.resolve_passes(item, meshes, depth_format, sample_count, draw)?;
        assert_eq!(
            requests.len(),
            1,
            "multi-pass material must use resolve_passes, never truncate to one surface draw"
        );
        requests.pop()
    }

    /// Resolves every pass, in declaration order. No pass is recovered from
    /// compact class bits; a missing table entry is an invariant violation.
    pub fn resolve_passes(
        &self,
        item: &GpuRenderWorkItem,
        meshes: &RenderAssets<RenderMesh>,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        draw: DrawFunctionId,
    ) -> Option<Vec<DrawRequest>> {
        let geometry = self.geometries.get(&item.geometry)?;
        let lod = geometry.resolve_lod(item.lod_or_cluster)?;
        self.materials.get(&item.material)?;
        let mesh_class = self.mesh_classes.get(&geometry.vertex_buffer_class)?;
        // The geometry's own mesh owns the buffers: a class is a vertex stage,
        // not a buffer set, so several meshes share it.
        let mesh = self.geometry_mesh(item.geometry)?;
        let prepared = meshes.get(mesh)?;

        let index = self
            .material_pass_index(item.material)
            .expect("resident material has no pass binding");
        let passes = self
            .pass_descriptors(index)
            .expect("material pass table index out of range");
        Some(
            passes
                .iter()
                .map(|pass| DrawRequest {
                    phase: pass.render_phase,
                    variant: pass.mesh_variant(
                        mesh_class.topology,
                        Some(RENDER_TARGET_FORMAT),
                        depth_format,
                        sample_count,
                    ),
                    layout: mesh_class.layout.clone(),
                    lod_level: lod.level,
                    geometry: item.geometry,
                    material: item.material,
                    scene: item.scene,
                    order: coarse_sort_key(item.sort_key, pass.sort_class).0,
                    draw: pass.draw.unwrap_or(draw),
                    vertices: prepared.buffers.vertices.clone(),
                    vertex_sizes: prepared.buffers.vertex_sizes.clone(),
                    indices: prepared.buffers.indices,
                    index_size: prepared.buffers.index_size,
                    first: lod.first_element,
                    count: lod.element_count,
                    base_vertex: lod.base_vertex,
                })
                .collect(),
        )
    }

    /// The mesh pipeline variant a packed draw bin specializes to.
    ///
    /// A bin key carries only the pass-set table index, so this resolves a full query —
    /// which is what makes a material specialize to the **same** pipeline
    /// whether it is queued directly or through a bin — and folds in the
    /// vertex-buffer class's topology and layout class, exactly as
    /// [`resolve`](Self::resolve) does for a work item.
    ///
    /// Returns `None` when the class does not decode to a legal permutation, or
    /// when the bin's vertex-buffer class is not resident.
    ///
    #[must_use]
    pub fn bin_variants(
        &self,
        key: &DrawBinKey,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
    ) -> Option<Vec<MeshPipelineKey>> {
        let passes = self.pass_descriptors(key.pipeline_class)?;
        let mesh_class = self.mesh_classes.get(&key.vertex_buffer_class)?;
        Some(
            passes
                .iter()
                .map(|pass| {
                    pass.mesh_variant(
                        mesh_class.topology,
                        Some(RENDER_TARGET_FORMAT),
                        depth_format,
                        sample_count,
                    )
                })
                .collect(),
        )
    }

    /// Derives the frame's draw-bin candidates from the visible work list.
    ///
    /// One candidate per drawable work item: the key names the geometry, LOD,
    /// and the material's permutation class, and the item's visibility stages
    /// route it to the early or late raster pass. An item whose geometry, LOD,
    /// material, or vertex-buffer class is not resident is dropped, which is the
    /// same set the direct path ([`resolve`](Self::resolve)) draws — so both
    /// paths agree on what is drawable and a bin never outlives its content.
    ///
    /// `indexed`/`primitive_kind` follow the geometry's own prepared mesh, since
    /// the draw binds that mesh's index buffer (or none) and the bin's GPU header
    /// must describe the draw that will happen.
    #[must_use]
    pub fn bin_candidates(
        &self,
        meshes: &RenderAssets<RenderMesh>,
        work: &[GpuRenderWorkItem],
    ) -> Vec<DrawBinCandidate> {
        let mut candidates = Vec::new();
        for item in work {
            let Some(geometry) = self.geometries.get(&item.geometry) else {
                continue;
            };
            if geometry.resolve_lod(item.lod_or_cluster).is_none() {
                continue;
            }
            let Some(_) = self.materials.get(&item.material) else {
                continue;
            };
            // Both must exist for the item to be drawable: the class is the
            // vertex stage, and the geometry's own mesh holds the buffers — a
            // class says nothing about a particular mesh's buffers.
            if !self
                .mesh_classes
                .contains_key(&geometry.vertex_buffer_class)
            {
                continue;
            }
            let Some(prepared) = self
                .geometry_mesh(item.geometry)
                .and_then(|mesh| meshes.get(mesh))
            else {
                continue;
            };
            let indexed = prepared.is_indexed();
            candidates.push(DrawBinCandidate {
                scene: item.scene,
                key: DrawBinKey {
                    geometry: item.geometry,
                    lod_or_cluster: item.lod_or_cluster,
                    pipeline_class: self
                        .material_pass_index(item.material)
                        .expect("resident material has no pass binding"),
                    vertex_buffer_class: geometry.vertex_buffer_class,
                    index_buffer_class: geometry.index_buffer_class,
                    indexed,
                    primitive_kind: if indexed {
                        GeometryPrimitiveKind::Indexed
                    } else {
                        GeometryPrimitiveKind::NonIndexed
                    },
                    pass_mask: item.pass_mask.0,
                },
                visibility_stages: item.visibility_stages,
            });
        }
        candidates
    }
}

/// Replace only the coarse sorting category. The u32 descriptor table index
/// never enters this u8 field, even after the table grows beyond 255 entries.
pub fn coarse_sort_key(
    key: prism_render_visibility::WorkSortKey,
    class: PassDescriptorClass,
) -> prism_render_visibility::WorkSortKey {
    prism_render_visibility::WorkSortKey(
        (key.0 & !(0xffu64 << 48)) | (u64::from(class.get()) << 48),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use prism_render_architecture::abi::GenerationalHandle;
    use prism_render_material::fallback_material_record;

    #[test]
    fn failed_pass_set_install_does_not_publish_partial_material_state() {
        let handle = GenerationalHandle::new(0x42, 1);
        let material = fallback_material_record(handle, 1);
        let mut registry = SceneRegistry::new();

        assert_eq!(
            registry.install_material_pass_set(material.clone(), Vec::new()),
            Err(PassSetError::Empty)
        );
        assert_eq!(registry.material_count(), 0);
        assert!(registry.material(handle).is_none());
        assert!(registry.material_pass_index(handle).is_none());

        registry.insert_material(material);
        let old_index = registry.material_pass_index(handle);
        assert_eq!(
            registry.install_material_pass_set(fallback_material_record(handle, 2), Vec::new()),
            Err(PassSetError::Empty)
        );
        assert_eq!(registry.material_count(), 1);
        assert_eq!(registry.material_pass_index(handle), old_index);
        assert_eq!(registry.material(handle).unwrap().handle, handle);
    }

    #[test]
    fn frozen_material_rejects_missing_pass_table_and_package_provenance() {
        let handle = GenerationalHandle::new(0x43, 1);
        let mut registry = SceneRegistry::new();
        registry.insert_material(fallback_material_record(handle, 1));
        registry.frozen_materials.insert(handle);
        let pass = registry.fallback_pass();
        let variant = pass.mesh_variant(
            PrimitiveTopology::TriangleList,
            Some(crate::RENDER_TARGET_FORMAT),
            None,
            1,
        );
        let table = registry.material_pass_index(handle).unwrap();
        registry.material_passes.remove(&handle);
        assert_eq!(
            registry.pass_for_draw(handle, variant, pass.render_phase),
            Err(())
        );
        registry.material_passes.insert(handle, table);
        registry.pass_descriptors.intern(vec![pass]).unwrap();
        registry.material_passes.insert(handle, table);
        assert!(registry
            .pass_for_draw(GenerationalHandle::new(0x44, 1), variant, pass.render_phase)
            .is_ok_and(|resolved| resolved.is_none()));
        assert!(registry
            .pass_for_draw(handle, variant, pass.render_phase)
            .is_err());
    }
}
