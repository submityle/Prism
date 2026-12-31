//! Reusable uploads for one prepared trace snapshot.
//! Only an unpinned slot can be mutated; graph completion releases its seal.
use super::*;
#[derive(Default)]
pub(super) struct TraceSnapshotPin {
    owners: Vec<Arc<dyn core::any::Any + Send + Sync>>,
}
pub(super) struct TraceUploadState {
    pub(super) covered: Option<covered_gpu::CoveredFrameBindings>,
    device: Arc<dyn RenderDevice + Send + Sync>,
    pub(super) seal: Arc<TraceSnapshotPin>,
    pub(super) rays: Option<ResidentBuffer>,
    pub(super) retired_buffers: Vec<rhi::BufferId>,
    pub(super) graph_bind_group: Option<(
        rhi::BindGroupId,
        [rhi::BufferId; 5],
        Option<PackedSceneLayout>,
        [u64; 5],
    )>,
    pub(super) retired_bind_groups: Vec<rhi::BindGroupId>,
    pub(super) candidate_bind_group: Option<(
        rhi::BindGroupId,
        [rhi::BufferId; 8],
        PackedSceneLayout,
        [u64; 8],
    )>,
    pub(super) retired_candidate_bind_groups: Vec<rhi::BindGroupId>,
    pub(super) material_candidate_bind_group: Option<(
        rhi::BindGroupId,
        [rhi::BufferId; 8],
        PackedSceneLayout,
        [u64; 8],
    )>,
    pub(super) retired_material_candidate_bind_groups: Vec<rhi::BindGroupId>,
    pub(super) evaluator_config: Option<ResidentBuffer>,
    pub(super) evaluations: Option<ResidentBuffer>,
    // Slot 3 is the frame's camera block (binding 3) and slot 4 the lobe
    // budget (binding 6): the camera is part of the cache key because a frame
    // that publishes a different camera must not reuse the group.
    pub(super) evaluator_bind_group: Option<(rhi::BindGroupId, [rhi::BufferId; 5], [u64; 5])>,
    pub(super) retired_evaluator_bind_groups: Vec<rhi::BindGroupId>,
    pub(super) evaluator_vt_bind_group: Option<(
        rhi::BindGroupId,
        [rhi::BufferId; 5],
        rhi::TextureViewId,
        rhi::SamplerId,
        // The shadow pair is part of the key: a frame that turns its atlas on
        // or off must not reuse a group bound to the other one.
        rhi::TextureViewId,
        rhi::SamplerId,
        Option<rhi::BufferId>,
        [u64; 5],
    )>,
    pub(super) retired_evaluator_vt_bind_groups: Vec<rhi::BindGroupId>,
    pub(super) evaluator_execution_bind_group:
        Option<(rhi::BindGroupId, [rhi::BufferId; 2], [u64; 2])>,
    pub(super) retired_evaluator_execution_bind_groups: Vec<rhi::BindGroupId>,
    pub(super) light_tree: Option<ResidentBuffer>,
    /// Buffer id and publication epoch the packed tree was last written for.
    ///
    /// The epoch is a function of the light scene's content upstream
    /// (`light_scene_epoch` is the extracted scene's own epoch, the same value
    /// that decides whether the lights are re-extracted at all), so two
    /// publications with the same epoch cannot describe different light sets.
    /// A rewrite is therefore only needed when the buffer id or the epoch
    /// changes, not on every frame.
    pub(super) light_tree_written: Option<(rhi::BufferId, u64)>,
    pub(super) evaluator_texture_owner: Option<Arc<NativeMaterialTextureBindingOwner>>,
    pub(super) retired_evaluator_texture_owners: Vec<Arc<NativeMaterialTextureBindingOwner>>,
    pub(super) evaluator_vt_leases: Option<MaterialVtLeaseSnapshot>,
    pub(super) retired_evaluator_vt_leases: Vec<MaterialVtLeaseSnapshot>,
    pub(super) execution_table: Option<ResidentBuffer>,
}
impl TraceUploadState {
    pub fn new(device: Arc<dyn RenderDevice + Send + Sync>) -> Self {
        Self {
            device,
            seal: Arc::new(TraceSnapshotPin::default()),
            covered: None,
            rays: Default::default(),
            retired_buffers: Default::default(),
            graph_bind_group: Default::default(),
            retired_bind_groups: Default::default(),
            candidate_bind_group: Default::default(),
            retired_candidate_bind_groups: Default::default(),
            material_candidate_bind_group: Default::default(),
            retired_material_candidate_bind_groups: Default::default(),
            evaluator_config: Default::default(),
            evaluations: Default::default(),
            evaluator_bind_group: Default::default(),
            retired_evaluator_bind_groups: Default::default(),
            evaluator_vt_bind_group: Default::default(),
            retired_evaluator_vt_bind_groups: Default::default(),
            evaluator_execution_bind_group: Default::default(),
            retired_evaluator_execution_bind_groups: Default::default(),
            light_tree: Default::default(),
            light_tree_written: Default::default(),
            evaluator_texture_owner: Default::default(),
            retired_evaluator_texture_owners: Default::default(),
            evaluator_vt_leases: Default::default(),
            retired_evaluator_vt_leases: Default::default(),
            execution_table: Default::default(),
        }
    }
    pub fn is_idle(&self) -> bool {
        Arc::strong_count(&self.seal) == 1
    }
    /// Current reusable allocations, excluding retired growth buffers. These
    /// are logical capacities, not measured backend physical residency.
    pub fn resident_bytes(&self) -> u64 {
        [
            self.rays,
            self.evaluator_config,
            self.evaluations,
            self.execution_table,
            self.light_tree,
        ]
        .into_iter()
        .flatten()
        .map(|buffer| buffer.capacity_bytes)
        .sum::<u64>()
            + self
                .covered
                .as_ref()
                .map_or(0, |frame| frame.counts_buffer().size_bytes)
    }
    pub fn clear_idle_scene_pins(&mut self) {
        if let Some(pin) = Arc::get_mut(&mut self.seal) {
            pin.owners.clear();
            for retired in [
                &mut self.retired_bind_groups,
                &mut self.retired_candidate_bind_groups,
                &mut self.retired_material_candidate_bind_groups,
                &mut self.retired_evaluator_bind_groups,
                &mut self.retired_evaluator_vt_bind_groups,
                &mut self.retired_evaluator_execution_bind_groups,
            ] {
                for group in retired.drain(..) {
                    self.device.destroy_bind_group(group);
                }
            }
            for buffer in self.retired_buffers.drain(..) {
                self.device.destroy_buffer(buffer);
            }
            self.retired_evaluator_texture_owners.clear();
            self.retired_evaluator_vt_leases.clear();
            // A reusable bind-group recipe is not an outstanding reader. Its
            // last VT lease must not pin an inactive atlas slice forever when
            // GI is disabled. The next preparation reacquires the exact lease;
            // unchanged physical bindings can still reuse the cached group.
            self.evaluator_vt_leases = None;
        }
    }
    pub fn pin_scene(&mut self, owner: Arc<dyn core::any::Any + Send + Sync>) {
        // Selection holds exclusive mutable access and only chooses an idle
        // slot; no external weak observer can create a reader afterwards.
        Arc::get_mut(&mut self.seal)
            .expect("selected upload slot is exclusive")
            .owners
            .push(owner);
    }
}
impl Drop for TraceUploadState {
    fn drop(&mut self) {
        drop(self.covered.take());
        for group in [
            self.graph_bind_group.take().map(|row| row.0),
            self.candidate_bind_group.take().map(|row| row.0),
            self.material_candidate_bind_group.take().map(|row| row.0),
            self.evaluator_bind_group.take().map(|row| row.0),
            self.evaluator_vt_bind_group.take().map(|row| row.0),
            self.evaluator_execution_bind_group.take().map(|row| row.0),
        ]
        .into_iter()
        .flatten()
        {
            self.device.destroy_bind_group(group);
        }
        for retired in [
            &mut self.retired_bind_groups,
            &mut self.retired_candidate_bind_groups,
            &mut self.retired_material_candidate_bind_groups,
            &mut self.retired_evaluator_bind_groups,
            &mut self.retired_evaluator_vt_bind_groups,
            &mut self.retired_evaluator_execution_bind_groups,
        ] {
            for group in retired.drain(..) {
                self.device.destroy_bind_group(group);
            }
        }
        for buffer in [
            self.rays,
            self.evaluator_config,
            self.evaluations,
            self.execution_table,
            self.light_tree,
        ]
        .into_iter()
        .flatten()
        {
            self.device.destroy_buffer(buffer.id);
        }
        for buffer in self.retired_buffers.drain(..) {
            self.device.destroy_buffer(buffer);
        }
    }
}
