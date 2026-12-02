use std::collections::BTreeMap;

use prism_ecs::{entity::Entity, resource::Resource};
use prism_render_architecture::gpu_scene::{
    CpuRenderScene, GeometryHandle, SceneApplyReport, SceneHandle, SceneMaterialHandle,
    SceneTransaction,
};
use prism_render_material::{
    execution::MaterialExecutionError, DynamicChannels, MaterialExecutionTables, MaterialRecord,
    OpticalCodegenError, OpticalProgramIndex,
};
use prism_render_material_authoring::MaterialRuntimeResponse;
use prism_render_visibility::{
    GeometryLodChain, GpuRenderWorkItem, GpuViewRecord, ViewHandle, VisibilityDiagnostics,
};
use prism_transform::ecs::TransformEcsError;

use crate::material::TextureRequest;

/// Most recent cull result for one camera. Work stays associated with its view.
pub struct PrismViewResult {
    /// Current parameters and previous clip matrix supplied to `cull_view`.
    pub view: GpuViewRecord,
    /// History epoch used for this cull, or None for a newly created camera.
    pub previous_history_epoch: Option<u64>,
    /// Emitted work, also used to write the per-entity union boolean.
    pub work: Vec<GpuRenderWorkItem>,
    /// Rejections, missing resources and capacity overflow from the core culler.
    pub diagnostics: VisibilityDiagnostics,
}

/// A material publication with invalid optical parameters or without a verified
/// Native execution binding is rejected before the main-world scene is mutated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaterialPublicationError {
    /// Requests must name every texture row, in its authored order.
    TextureRequestCountMismatch { expected: usize, actual: usize },
    /// A request's semantic must match the corresponding authored row.
    TextureRequestSemanticMismatch {
        row: usize,
        expected: u32,
        actual: u32,
    },
    /// The duplicated response identity in the authoring/runtime envelope was
    /// changed independently of the canonical record.
    RecordOpticalProgramMismatch,
    /// The response plan and its optical program have no exact verified table
    /// binding in this publication.
    MissingExecutionBinding,
    /// Runtime optical parameters require an owning optical program.
    OpticalParametersWithoutProgram,
    /// The parameter layout belongs to another program or authored node set.
    OpticalParameterLayoutMismatch,
    /// The parameter block's texture partition does not admit the record's rows.
    InvalidOpticalParameters(OpticalCodegenError),
    /// The optical response could not be admitted into the execution table.
    Execution(MaterialExecutionError),
}

impl core::fmt::Display for MaterialPublicationError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TextureRequestCountMismatch { expected, actual } => {
                write!(
                    formatter,
                    "material expects {expected} texture requests, received {actual}"
                )
            }
            Self::TextureRequestSemanticMismatch {
                row,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "material texture request {row} has semantic {actual}, expected {expected}"
                )
            }
            Self::RecordOpticalProgramMismatch => {
                formatter.write_str("material record and runtime response optical programs differ")
            }
            Self::MissingExecutionBinding => formatter.write_str(
                "material response plan and optical program have no verified execution binding",
            ),
            Self::OpticalParametersWithoutProgram => {
                formatter.write_str("material optical parameters have no owning optical program")
            }
            Self::OpticalParameterLayoutMismatch => {
                formatter.write_str("material optical parameter layout does not match its program")
            }
            Self::InvalidOpticalParameters(error) => {
                write!(formatter, "invalid material optical parameters: {error}")
            }
            Self::Execution(error) => write!(formatter, "{error:?}"),
        }
    }
}

impl std::error::Error for MaterialPublicationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidOpticalParameters(error) => Some(error),
            _ => None,
        }
    }
}

/// Native entity mirror and culling registries. No GPU resources are required.
/// Scene mutation is private so entity mappings and generational slots agree.
pub struct PrismRenderScene {
    pub(super) scene: CpuRenderScene,
    pub(super) geometry: BTreeMap<GeometryHandle, GeometryLodChain>,
    pub(super) materials: BTreeMap<SceneMaterialHandle, MaterialRecord>,
    pub(super) material_dynamic: BTreeMap<SceneMaterialHandle, DynamicChannels>,
    material_textures: BTreeMap<SceneMaterialHandle, Vec<(u32, TextureRequest)>>,
    pub(super) entities: BTreeMap<Entity, SceneHandle>,
    pub(super) owners: BTreeMap<SceneHandle, Entity>,
    pub(super) views: BTreeMap<Entity, PrismViewResult>,
    pub(super) previous_lods: BTreeMap<(ViewHandle, SceneHandle), u16>,
    pub(super) free: Vec<SceneHandle>,
    pub(super) next_index: u32,
    pub(super) next_view: u32,
    pub(super) frame: u64,
    geometry_epoch: u64,
    material_epoch: u64,
    execution_tables: Option<MaterialExecutionTables>,
    execution_epoch: u64,
    pub(super) capacity: u32,
    pub(super) transaction: SceneTransaction,
    pub(super) report: SceneApplyReport,
    pub(super) transform_error: Option<TransformEcsError>,
}

fn validate_material_bundle(
    record: &MaterialRecord,
    tables: &MaterialExecutionTables,
) -> Result<(), MaterialPublicationError> {
    // Match MaterialRegistry's optical admission before publishing any scene
    // state. Static optical programs may legitimately have no runtime block.
    if let Some(parameters) = &record.optical_parameters {
        let program = record
            .optical_program
            .as_ref()
            .ok_or(MaterialPublicationError::OpticalParametersWithoutProgram)?;
        // The executable hash excludes authored node IDs; matches also checks
        // the exact node identities that own the runtime parameter slots.
        if !parameters.layout().matches(program) {
            return Err(MaterialPublicationError::OpticalParameterLayoutMismatch);
        }
        parameters
            .validate_textures(&record.textures)
            .map_err(MaterialPublicationError::InvalidOpticalParameters)?;
    }
    if tables
        .binding_for_plan_and_optical_program(
            &record.response_plan,
            record.optical_program.as_ref(),
        )
        .is_none()
    {
        return Err(MaterialPublicationError::MissingExecutionBinding);
    }
    Ok(())
}

impl Resource for PrismRenderScene {}
impl Default for PrismRenderScene {
    fn default() -> Self {
        Self {
            scene: CpuRenderScene::default(),
            geometry: BTreeMap::new(),
            materials: BTreeMap::new(),
            material_dynamic: BTreeMap::new(),
            material_textures: BTreeMap::new(),
            entities: BTreeMap::new(),
            owners: BTreeMap::new(),
            views: BTreeMap::new(),
            previous_lods: BTreeMap::new(),
            free: Vec::new(),
            next_index: 1,
            next_view: 0,
            frame: 0,
            geometry_epoch: 0,
            material_epoch: 0,
            execution_tables: None,
            execution_epoch: 0,
            capacity: 1 << 20,
            transaction: SceneTransaction::default(),
            report: SceneApplyReport::default(),
            transform_error: None,
        }
    }
}
impl PrismRenderScene {
    /// Register or replace a LOD chain. Replacements invalidate its LOD history.
    pub fn insert_geometry(&mut self, chain: GeometryLodChain) {
        let geometry = chain.geometry;
        let changed = self
            .geometry
            .get(&geometry)
            .is_none_or(|current| current != &chain);
        self.invalidate_geometry(geometry);
        if changed {
            self.geometry.insert(geometry, chain);
            self.bump_geometry_epoch();
        }
    }
    /// Unregister geometry; subsequent culls report missing geometry.
    pub fn remove_geometry(&mut self, handle: GeometryHandle) -> Option<GeometryLodChain> {
        self.invalidate_geometry(handle);
        let removed = self.geometry.remove(&handle);
        if removed.is_some() {
            self.bump_geometry_epoch();
        }
        removed
    }
    /// Register or replace a material, consumed afresh by every cull.
    pub fn insert_material(&mut self, record: MaterialRecord) {
        self.remove_other_material_generations(record.handle);
        let cleared_refs = self.material_textures.remove(&record.handle).is_some();
        if self.materials.get(&record.handle) != Some(&record) || cleared_refs {
            let handle = record.handle;
            self.materials.insert(record.handle, record);
            self.material_dynamic
                .entry(handle)
                .or_insert(DynamicChannels::NONE);
            self.material_epoch = self.material_epoch.wrapping_add(1).max(1);
        }
    }

    /// Publishes one material record and its execution catalog as a single
    /// logical generation. Authoring/runtime publishers should use this seam
    /// when a material references a custom optical or registered plan so the
    /// extraction boundary cannot observe a record without its matching table.
    /// Parameter updates sharing the current table publication advance only
    /// the material epoch; a new table publication advances the execution epoch.
    pub fn publish_material_bundle(
        &mut self,
        record: MaterialRecord,
        dynamic: DynamicChannels,
        tables: MaterialExecutionTables,
    ) -> Result<(), MaterialPublicationError> {
        validate_material_bundle(&record, &tables)?;
        let handle = record.handle;
        self.remove_other_material_generations(handle);
        self.material_textures.remove(&handle);
        self.materials.insert(handle, record);
        self.material_dynamic
            .insert(handle, DynamicChannels::from_words(dynamic.to_words()));
        let epoch = self.material_epoch.wrapping_add(1).max(1);
        if self
            .execution_tables
            .as_ref()
            .is_none_or(|current| !current.same_publication(&tables))
        {
            self.execution_tables = Some(tables);
            self.execution_epoch = self.execution_epoch.wrapping_add(1).max(epoch);
        }
        self.material_epoch = epoch;
        Ok(())
    }

    /// Publishes an authoring/runtime response into the authoritative main-world
    /// scene and carries the same verified execution table across Native
    /// extraction. Optical source generation, table admission, plan binding,
    /// and scene mutation are one fail-closed transaction.
    pub fn publish_material_runtime_response(
        &mut self,
        response: MaterialRuntimeResponse,
        dynamic: DynamicChannels,
        mut tables: MaterialExecutionTables,
    ) -> Result<Option<OpticalProgramIndex>, MaterialPublicationError> {
        if response.record.optical_program != response.optical_program {
            return Err(MaterialPublicationError::RecordOpticalProgramMismatch);
        }
        let optical_index = response
            .publish_optical_program(&mut tables)
            .map_err(MaterialPublicationError::Execution)?;
        self.publish_material_bundle(response.record, dynamic, tables)?;
        Ok(optical_index)
    }

    fn remove_other_material_generations(&mut self, handle: SceneMaterialHandle) {
        self.materials
            .retain(|other, _| other.index != handle.index || *other == handle);
        self.material_dynamic
            .retain(|other, _| other.index != handle.index || *other == handle);
        self.material_textures
            .retain(|other, _| other.index != handle.index || *other == handle);
    }

    /// Atomically publishes a runtime response, execution tables and ordered
    /// image ownership. Texture metadata and per-layer partitions remain those
    /// validated by the response's optical parameter block.
    pub fn publish_material_runtime_response_with_textures(
        &mut self,
        response: MaterialRuntimeResponse,
        dynamic: DynamicChannels,
        tables: MaterialExecutionTables,
        requests: Vec<(u32, TextureRequest)>,
    ) -> Result<Option<OpticalProgramIndex>, MaterialPublicationError> {
        if requests.len() != response.record.textures.len() {
            return Err(MaterialPublicationError::TextureRequestCountMismatch {
                expected: response.record.textures.len(),
                actual: requests.len(),
            });
        }
        for (row, (texture, (semantic, _))) in
            response.record.textures.iter().zip(&requests).enumerate()
        {
            if texture.semantic != *semantic {
                return Err(MaterialPublicationError::TextureRequestSemanticMismatch {
                    row,
                    expected: texture.semantic,
                    actual: *semantic,
                });
            }
        }
        let handle = response.record.handle;
        let optical_index = self.publish_material_runtime_response(response, dynamic, tables)?;
        self.material_textures.insert(handle, requests);
        Ok(optical_index)
    }

    /// Authored requests in the exact order of this material's texture rows.
    /// `None` denotes a publication through the metadata-only API.
    pub fn material_texture_requests(
        &self,
        handle: SceneMaterialHandle,
    ) -> Option<&[(u32, TextureRequest)]> {
        self.material_textures.get(&handle).map(Vec::as_slice)
    }
    /// Unregister material; subsequent culls report missing material.
    pub fn remove_material(&mut self, handle: SceneMaterialHandle) -> Option<MaterialRecord> {
        let removed = self.materials.remove(&handle);
        if removed.is_some() {
            self.material_dynamic.remove(&handle);
            self.material_textures.remove(&handle);
            self.material_epoch = self.material_epoch.wrapping_add(1).max(1);
        }
        removed
    }
    /// Maximum emitted work items per view, including zero for diagnostic use.
    pub fn set_view_capacity(&mut self, capacity: u32) {
        self.capacity = capacity;
    }
    /// Read-only CPU scene for upload, capture or inspection.
    pub fn scene(&self) -> &CpuRenderScene {
        &self.scene
    }
    /// Monotonically changing geometry-table epoch; zero is reserved for the initial state.
    pub fn geometry_epoch(&self) -> u64 {
        self.geometry_epoch
    }

    /// Monotonically changing material-table epoch used by render extraction.
    pub fn material_epoch(&self) -> u64 {
        self.material_epoch
    }
    /// Iterate the currently registered geometry records without exposing mutation.
    pub fn geometry_records(&self) -> impl Iterator<Item = &GeometryLodChain> {
        self.geometry.values()
    }

    /// Iterate the authoritative material records for render extraction.
    pub fn material_records(&self) -> impl Iterator<Item = &MaterialRecord> {
        self.materials.values()
    }

    /// Publishes runtime dynamic channels with the same material-table epoch as
    /// the authored record. Dynamic channels do not alter the material
    /// revision; they only dirty the header words at the render boundary.
    pub fn set_material_dynamic_channels(
        &mut self,
        handle: SceneMaterialHandle,
        channels: DynamicChannels,
    ) -> bool {
        if !self.materials.contains_key(&handle) {
            return false;
        }
        let channels = DynamicChannels::from_words(channels.to_words());
        let changed = self.material_dynamic.get(&handle).copied() != Some(channels);
        if changed {
            self.material_dynamic.insert(handle, channels);
            self.material_epoch = self.material_epoch.wrapping_add(1).max(1);
        }
        changed
    }

    /// Returns the sanitized runtime dynamic channels for one live material.
    pub fn material_dynamic_channels(&self, handle: SceneMaterialHandle) -> DynamicChannels {
        self.material_dynamic
            .get(&handle)
            .copied()
            .unwrap_or(DynamicChannels::NONE)
    }

    /// Publishes the verified execution table used by the native material
    /// extraction path. The table is copied across the world boundary together
    /// with the material records; it is never reconstructed from a plan hash.
    /// Reinstalling the same table publication leaves the execution epoch intact.
    pub fn set_execution_tables(&mut self, tables: MaterialExecutionTables) {
        if self
            .execution_tables
            .as_ref()
            .is_some_and(|current| current.same_publication(&tables))
        {
            return;
        }
        self.execution_tables = Some(tables);
        self.execution_epoch = self.execution_epoch.wrapping_add(1).max(1);
    }

    /// Removes the scene-owned execution table and restores the production
    /// builtin catalog at the render boundary.
    pub fn clear_execution_tables(&mut self) {
        if self.execution_tables.take().is_some() {
            self.execution_epoch = self.execution_epoch.wrapping_add(1).max(1);
        }
    }

    /// The verified scene-owned execution table, if one was published.
    pub fn execution_tables(&self) -> Option<&MaterialExecutionTables> {
        self.execution_tables.as_ref()
    }

    /// Monotonic publication epoch for the scene-owned execution table.
    pub fn execution_epoch(&self) -> u64 {
        self.execution_epoch
    }
    /// Number of complete renderable entities mirrored this frame.
    pub fn instance_count(&self) -> usize {
        self.entities.len()
    }
    /// Number of complete camera entities culled this frame.
    pub fn view_count(&self) -> usize {
        self.views.len()
    }
    /// Stable scene identity until an entity loses a prerequisite or despawns.
    pub fn handle_for(&self, entity: Entity) -> Option<SceneHandle> {
        self.entities.get(&entity).copied()
    }
    /// Resolve a live scene identity, including its generation.
    pub fn entity_for(&self, handle: SceneHandle) -> Option<Entity> {
        self.owners.get(&handle).copied()
    }
    /// Current camera result; absent cameras retain neither work nor history.
    pub fn view_result(&self, entity: Entity) -> Option<&PrismViewResult> {
        self.views.get(&entity)
    }
    /// Iterate live camera results in generational entity order.
    pub fn view_results(&self) -> impl Iterator<Item = (Entity, &PrismViewResult)> {
        self.views.iter().map(|(&entity, result)| (entity, result))
    }
    /// LOD history written from the most recent emitted work.
    pub fn previous_lod(&self, view: ViewHandle, scene: SceneHandle) -> Option<u16> {
        self.previous_lods.get(&(view, scene)).copied()
    }
    /// Number of retained view/instance LOD pairs.
    pub fn history_count(&self) -> usize {
        self.previous_lods.len()
    }
    /// Last synchronization transaction, empty on an unchanged static frame.
    pub fn last_transaction(&self) -> &SceneTransaction {
        &self.transaction
    }
    /// Scene apply report. Internal invariant failures are never discarded.
    pub fn last_apply_report(&self) -> &SceneApplyReport {
        &self.report
    }
    /// A malformed transform hierarchy clears visibility until propagation recovers.
    pub fn last_transform_error(&self) -> Option<&TransformEcsError> {
        self.transform_error.as_ref()
    }

    fn invalidate_geometry(&mut self, geometry: GeometryHandle) {
        let scene = &self.scene;
        self.previous_lods.retain(|&(_, handle), _| {
            scene
                .get(handle)
                .is_some_and(|record| record.geometry != geometry)
        });
    }
    fn bump_geometry_epoch(&mut self) {
        self.geometry_epoch = self.geometry_epoch.wrapping_add(1);
        if self.geometry_epoch == 0 {
            self.geometry_epoch = 1;
        }
    }
    pub(super) fn forget_instance(&mut self, handle: SceneHandle) {
        self.previous_lods
            .retain(|&(_, instance), _| instance != handle);
    }
    pub(super) fn allocate(&mut self) -> SceneHandle {
        if let Some(handle) = self.free.pop() {
            return handle;
        }
        let index = self.next_index;
        self.next_index = index
            .checked_add(1)
            .expect("visibility scene index exhausted");
        SceneHandle::new(index, 1)
    }
    pub(super) fn retire(&mut self, handle: SceneHandle) {
        if let Some(generation) = handle.generation.checked_add(1) {
            self.free.push(SceneHandle::new(handle.index, generation));
        }
    }
    pub(super) fn allocate_view(&mut self) -> ViewHandle {
        let index = self.next_view;
        self.next_view = index
            .checked_add(1)
            .expect("visibility view index exhausted");
        ViewHandle::new(index, 1)
    }
}
