//! Native camera fan-out. Simulation is shared; all mutable view work is private.

use super::*;
use prism_ecs::prelude::Entity;
use prism_render_gpudriven::particle::renderer_matrix::{ParticleCamera, ParticleCameraError};
use prism_transform::GlobalTransform;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Weak,
};

/// Accepted native particle cameras, replaced even when extraction is empty.
#[derive(Resource, Clone, Debug, Default)]
pub struct ExtractedParticleViews {
    cameras: BTreeMap<Entity, ParticleCamera>,
    rejections: Vec<(Entity, ParticleCameraError)>,
    histories: BTreeMap<Entity, Arc<()>>,
}

impl ExtractedParticleViews {
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (Entity, &ParticleCamera)> {
        self.cameras
            .iter()
            .map(|(entity, camera)| (*entity, camera))
    }
    pub fn rejections(&self) -> &[(Entity, ParticleCameraError)] {
        &self.rejections
    }
    pub fn len(&self) -> usize {
        self.cameras.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cameras.is_empty()
    }
}

/// Run after surface-camera extraction. A missing/invalid scene prerequisite
/// never creates a fixture camera. Scale is removed; shear is rejected.
pub fn extract_particle_views(main: &mut World, render: &mut World) {
    let previous = render
        .remove_resource::<ExtractedParticleViews>()
        .unwrap_or_default();
    let mut extracted = ExtractedParticleViews::default();
    if let Some(surface) = render.get_resource::<crate::surface_views::ExtractedSurfaceViews>() {
        for view in surface.iter() {
            let Some(pose) = main.get::<GlobalTransform>(view.camera) else {
                continue;
            };
            let matrix = pose.to_matrix();
            let normalize = |v: [f32; 3]| {
                let length = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                v.map(|x| (f64::from(x) / length) as f32)
            };
            let xyz = |v: [f32; 4]| [v[0], v[1], v[2]];
            let camera = ParticleCamera::new(
                view.clip_from_world,
                pose.translation().to_array(),
                normalize(xyz(matrix.x_axis.to_array())),
                normalize(xyz(matrix.y_axis.to_array())),
                normalize(xyz(matrix.z_axis.to_array())).map(|x| -x),
                [0, 0, view.viewport[2], view.viewport[3]],
            );
            match camera {
                Ok(camera) => {
                    extracted.cameras.insert(view.camera, camera);
                    let history = if view.history_valid {
                        previous.histories.get(&view.camera).cloned()
                    } else {
                        None
                    }
                    .unwrap_or_else(|| Arc::new(()));
                    extracted.histories.insert(view.camera, history);
                }
                Err(error) => extracted.rejections.push((view.camera, error)),
            }
        }
    }
    render.insert_resource(extracted);
}

/// Admission limits count rounded sorting work, not just simulation capacity.
/// Removed renderers still pinned by outstanding frame graphs count as retired.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParticleViewBudget {
    pub max_views: usize,
    pub max_retired_renderers: usize,
    pub max_work_items: u64,
}

impl Default for ParticleViewBudget {
    fn default() -> Self {
        Self {
            max_views: 8,
            max_retired_renderers: 16,
            max_work_items: 16 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleViewError {
    InvalidBudget,
    ViewBudget { requested: usize, limit: usize },
    WorkBudget { requested: u64, limit: u64 },
    RetirementBackpressure,
    HistoryExhausted,
    Gpu(ParticleGpuError),
}

pub(super) struct RendererBlueprint {
    pub registry: Vec<ParticleEmitterRendererConfig>,
    pub work_capacities: Vec<u32>,
    pub authors: Vec<prism_particle_app::ParticleRendererConfig>,
}

impl RendererBlueprint {
    fn work_items(&self) -> Option<u64> {
        self.work_capacities
            .iter()
            .try_fold(0_u64, |total, capacity| {
                total.checked_add(u64::from(capacity.checked_next_power_of_two()?))
            })
    }
}

pub(super) struct ParticleRendererOwner {
    renderer: Option<ParticleEmitterRendererGpu>,
    device: Arc<dyn RenderDevice + Send + Sync>,
    work_items: u64,
    // Keep shared inputs alive until this renderer's bind groups are destroyed.
    core: Arc<ParticleCoreLease>,
}

impl core::ops::Deref for ParticleRendererOwner {
    type Target = ParticleEmitterRendererGpu;
    fn deref(&self) -> &Self::Target {
        self.renderer.as_ref().expect("live renderer owner")
    }
}

impl core::ops::DerefMut for ParticleRendererOwner {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.renderer.as_mut().expect("live renderer owner")
    }
}

impl ParticleRendererOwner {
    #[cfg(test)]
    pub(super) fn renderer_mut(&mut self) -> &mut ParticleEmitterRendererGpu {
        self.renderer.as_mut().expect("live renderer owner")
    }
}

impl Drop for ParticleRendererOwner {
    fn drop(&mut self) {
        if self.core.usable.load(Ordering::Acquire) {
            if let Some(renderer) = self.renderer.take() {
                renderer.destroy(self.device.as_ref());
            }
        }
    }
}

pub(super) struct RetiredParticleCore {
    pub simulation: GpuSimulationStage,
    pub bridge: ParticleSimulationRendererBridge,
    pub input: ParticleRendererGpu,
}

pub(super) struct ParticleCoreLease {
    pub usable: Arc<AtomicBool>,
    device: Arc<dyn RenderDevice + Send + Sync>,
    retired: Mutex<Option<RetiredParticleCore>>,
    pending: Mutex<Vec<Weak<prism_render_graph::GraphSubmissionToken>>>,
}

impl ParticleCoreLease {
    pub fn new(device: Arc<dyn RenderDevice + Send + Sync>) -> Self {
        Self {
            usable: Arc::new(AtomicBool::new(true)),
            device,
            retired: Mutex::new(None),
            pending: Mutex::new(Vec::new()),
        }
    }
    pub fn retire(&self, core: RetiredParticleCore) {
        *self
            .retired
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(core);
    }
    pub fn abandon(&self) {
        self.usable.store(false, Ordering::Release);
    }
    pub fn has_unsubmitted_graph(&self) -> bool {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.retain(|token| token.upgrade().is_some_and(|token| !token.is_submitted()));
        !pending.is_empty()
    }
    pub fn retain_for_graph(self: &Arc<Self>, graph: &mut RenderGraph) {
        let token = graph.submission_token();
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.retain(|token| token.upgrade().is_some_and(|token| !token.is_submitted()));
        if !pending.iter().any(|existing| existing.ptr_eq(&token)) {
            pending.push(token);
        }
        graph.retain_external_owner(self.clone());
    }
}

impl Drop for ParticleCoreLease {
    fn drop(&mut self) {
        if self.usable.load(Ordering::Acquire) {
            if let Some(core) = self
                .retired
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                core.bridge.destroy(self.device.as_ref());
                core.input.destroy(self.device.as_ref());
                core.simulation.destroy(self.device.as_ref());
            }
        }
    }
}

pub(super) struct NativeParticleView {
    pub camera: ParticleCamera,
    pub renderer: Arc<ParticleRendererOwner>,
    pub fabric: Option<ParticleFabricGpuFrame>,
    history_base: u32,
    history: Arc<()>,
}

#[derive(Default)]
pub(super) struct NativeParticleViews {
    pub requested: ExtractedParticleViews,
    pub budget: ParticleViewBudget,
    pub active: BTreeMap<Entity, NativeParticleView>,
    retired: Vec<Weak<ParticleRendererOwner>>,
    next_history: u64,
    pub error: Option<ParticleViewError>,
}

impl NativeParticleViews {
    pub fn revoke(&mut self) {
        self.error = None;
        for view in self.active.values_mut() {
            view.fabric = None;
        }
    }
    pub fn retire_all(&mut self) {
        for (_, view) in core::mem::take(&mut self.active) {
            self.retired.push(Arc::downgrade(&view.renderer));
        }
        self.retired.retain(|owner| owner.strong_count() != 0);
    }
}

impl ParticleGpuState {
    pub(super) fn build_renderers<Q: RenderQueue>(
        &self,
        queue: &Q,
        view: ParticleCullView,
    ) -> Result<Arc<ParticleRendererOwner>, ParticleGpuError> {
        let blueprint = self
            .renderer_blueprint
            .as_ref()
            .ok_or(ParticleGpuError::InvalidSnapshotRange)?;
        let mut renderer = ParticleEmitterRendererGpu::new_with_budgets(
            self.device.as_ref(),
            self.gpu_simulation.capacity(),
            ParticleEmitterGpuSource {
                input: self.gpu_renderer.input_buffer(),
                input_count: self.gpu_renderer.input_count_buffer(),
                route_table: self.gpu_bridge.emitter_route_table_buffer(),
                route_capacity: self.gpu_bridge.emitter_route_capacity(),
                route_index: 0,
                emitter_id: 0,
            },
            &blueprint.registry,
            &blueprint.work_capacities,
        )
        .map_err(ParticleGpuError::RendererMatrix)?;
        let result = (|| {
            renderer.set_view(queue, view)?;
            for (stage, author) in renderer.emitters_mut().iter_mut().zip(&blueprint.authors) {
                if let ParticleSurfaceRenderer::Mesh { vertices, indices } = &author.renderer {
                    let vertices = vertices
                        .iter()
                        .map(|vertex| ParticleMeshVertex {
                            position: vertex.position,
                            uv: vertex.uv,
                        })
                        .collect::<Vec<_>>();
                    stage.set_mesh_geometry(queue, &vertices, indices)?;
                }
            }
            Ok::<_, prism_render_gpudriven::particle::renderer_matrix::ParticleRendererGpuError>(())
        })();
        if let Err(error) = result {
            renderer.destroy(self.device.as_ref());
            return Err(ParticleGpuError::RendererMatrix(error));
        }
        let Some(work_items) = blueprint.work_items() else {
            renderer.destroy(self.device.as_ref());
            return Err(ParticleGpuError::InvalidSnapshotRange);
        };
        Ok(Arc::new(ParticleRendererOwner {
            renderer: Some(renderer),
            device: self.device.clone(),
            core: self.core_lease.clone(),
            work_items,
        }))
    }

    /// View-specific bindings in deterministic full-entity order. Headless
    /// fixture bindings remain available through `fabric_gpu_frame` only.
    pub fn fabric_gpu_views(&self) -> impl Iterator<Item = (Entity, &ParticleFabricGpuFrame)> {
        self.native_views
            .iter()
            .flat_map(|views| views.active.iter())
            .filter_map(|(entity, view)| view.fabric.as_ref().map(|fabric| (*entity, fabric)))
    }

    pub fn fabric_draw_count(&self) -> usize {
        self.fabric.as_ref().map_or(0, |fabric| fabric.draws.len())
            + self
                .fabric_gpu_views()
                .map(|(_, fabric)| fabric.draws.len())
                .sum::<usize>()
    }

    pub fn view_error(&self) -> Option<ParticleViewError> {
        self.native_views.as_ref().and_then(|views| views.error)
    }

    pub(super) fn prepare_native_views<Q: RenderQueue>(
        &mut self,
        queue: &Q,
        prepared: &PreparedParticleFabricFrame,
    ) -> Result<(), ParticleGpuError> {
        let mut views = self.native_views.take().expect("native mode selected");
        let result = self.populate_native_views(queue, prepared, &mut views);
        if result.is_err() {
            for view in views.active.values_mut() {
                view.fabric = None;
            }
        }
        self.native_views = Some(views);
        result
    }

    fn populate_native_views<Q: RenderQueue>(
        &self,
        queue: &Q,
        prepared: &PreparedParticleFabricFrame,
        views: &mut NativeParticleViews,
    ) -> Result<(), ParticleGpuError> {
        let result = (|| {
            let budget = views.budget;
            if budget.max_views == 0
                || budget.max_retired_renderers == 0
                || budget.max_work_items == 0
            {
                return Err(ParticleViewError::InvalidBudget);
            }
            if views.requested.len() > budget.max_views {
                return Err(ParticleViewError::ViewBudget {
                    requested: views.requested.len(),
                    limit: budget.max_views,
                });
            }
            views.retired.retain(|owner| owner.strong_count() != 0);
            let removed = views
                .active
                .keys()
                .filter(|entity| !views.requested.cameras.contains_key(entity))
                .copied()
                .collect::<Vec<_>>();
            let pinned_removed = removed
                .iter()
                .filter(|entity| Arc::strong_count(&views.active[entity].renderer) > 1)
                .count();
            if views.retired.len() + pinned_removed > budget.max_retired_renderers {
                return Err(ParticleViewError::RetirementBackpressure);
            }
            let blueprint = self
                .renderer_blueprint
                .as_ref()
                .expect("initialized blueprint");
            let per_view = blueprint
                .work_items()
                .ok_or(ParticleViewError::InvalidBudget)?;
            let retired_work = views
                .retired
                .iter()
                .filter_map(Weak::upgrade)
                .try_fold(0_u64, |sum, owner| sum.checked_add(owner.work_items))
                .ok_or(ParticleViewError::InvalidBudget)?;
            let removed_work = removed
                .iter()
                .filter(|entity| Arc::strong_count(&views.active[entity].renderer) > 1)
                .try_fold(0_u64, |sum, entity| {
                    sum.checked_add(views.active[entity].renderer.work_items)
                })
                .ok_or(ParticleViewError::InvalidBudget)?;
            let work = per_view
                .checked_mul(views.requested.len() as u64)
                .and_then(|n| n.checked_add(retired_work))
                .and_then(|n| n.checked_add(removed_work))
                .unwrap_or(u64::MAX);
            if work > budget.max_work_items {
                return Err(ParticleViewError::WorkBudget {
                    requested: work,
                    limit: budget.max_work_items,
                });
            }
            let stride = prepared
                .geometry()
                .draws()
                .iter()
                .map(|draw| u64::from(draw.renderer_index) + 1)
                .max()
                .unwrap_or(1);
            let new_count = views
                .requested
                .cameras
                .keys()
                .filter(|entity| {
                    views.active.get(entity).is_none_or(|view| {
                        views
                            .requested
                            .histories
                            .get(entity)
                            .is_none_or(|history| !Arc::ptr_eq(&view.history, history))
                    })
                })
                .count() as u64;
            let next = stride
                .checked_mul(new_count)
                .and_then(|n| views.next_history.checked_add(n))
                .filter(|end| *end <= u64::from(u32::MAX) + 1)
                .ok_or(ParticleViewError::HistoryExhausted)?;
            for entity in removed {
                let view = views.active.remove(&entity).expect("known removed camera");
                views.retired.push(Arc::downgrade(&view.renderer));
            }
            views.retired.retain(|owner| owner.strong_count() != 0);
            let mut history = views.next_history;
            for (&entity, &camera) in &views.requested.cameras {
                let cull = ParticleCullView::from_camera(camera, 0.0, 1.0, true)
                    .expect("validated native camera");
                let incarnation = views
                    .requested
                    .histories
                    .get(&entity)
                    .cloned()
                    .unwrap_or_else(|| Arc::new(()));
                if let Some(view) = views.active.get_mut(&entity) {
                    if !Arc::ptr_eq(&view.history, &incarnation) {
                        view.history_base = history as u32;
                        view.history = incarnation;
                        history += stride;
                        views.next_history = history;
                    }
                    // Pose-only changes retain all pipelines and work allocations.
                    if view.camera != camera {
                        view.renderer.set_view(queue, cull).map_err(|error| {
                            ParticleViewError::Gpu(ParticleGpuError::RendererMatrix(error))
                        })?;
                        view.camera = camera;
                    }
                } else {
                    let renderer = self
                        .build_renderers(queue, cull)
                        .map_err(ParticleViewError::Gpu)?;
                    views.active.insert(
                        entity,
                        NativeParticleView {
                            camera,
                            renderer,
                            fabric: None,
                            history_base: history as u32,
                            history: incarnation,
                        },
                    );
                    history += stride;
                    // Preserve monotonic identity even if a later allocation fails.
                    views.next_history = history;
                }
            }
            debug_assert_eq!(history, next);
            Ok(())
        })();
        if let Err(error) = result {
            views.error = Some(error);
            return Err(match error {
                ParticleViewError::Gpu(error) => error,
                _ => ParticleGpuError::InvalidSnapshotRange,
            });
        }
        for view in views.active.values_mut() {
            let mut fabric = ParticleFabricGpuFrame::from_emitters(
                prepared,
                &self.gpu_simulation,
                &self.gpu_renderer,
                &view.renderer,
            )
            .map_err(|_| ParticleGpuError::InvalidSnapshotRange)?;
            if let Some(fabric) = fabric.as_mut() {
                for draw in &mut fabric.draws {
                    draw.history_key = view
                        .history_base
                        .checked_add(draw.renderer_index)
                        .ok_or(ParticleGpuError::InvalidSnapshotRange)?;
                }
            }
            view.fabric = fabric;
        }
        // On zero cameras this is explicitly empty, never a fixture publication.
        // Caller owns the semantic frame so it can also revoke on error.
        Ok(())
    }
}

#[cfg(test)]
mod tests;
