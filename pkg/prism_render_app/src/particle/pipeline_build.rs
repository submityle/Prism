//! Loss-aware, transactional construction of the fixed particle GPU pipeline.
//!
//! Every id returned during construction is recorded, including allocations
//! made by lower-level constructors which can unwind before returning a stage.
//! Successful construction transfers ownership to ParticleGpuState. Failed or
//! cancelled construction rolls back in reverse order on a healthy device;
//! device loss transfers native cleanup to backend teardown instead.

use super::*;
use prism_render_driver as rhi;
use std::sync::atomic::{AtomicBool, Ordering};

static WORKER_BUSY: AtomicBool = AtomicBool::new(false);

pub(super) struct WorkerPermit;

impl WorkerPermit {
    pub fn acquire() -> Option<Self> {
        WORKER_BUSY
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self)
    }
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        WORKER_BUSY.store(false, Ordering::Release);
    }
}

pub(super) struct ParticleBuildResult(Option<ParticleGpuState>);

impl ParticleBuildResult {
    pub fn into_state(mut self) -> ParticleGpuState {
        self.0.take().expect("unconsumed particle build")
    }
}

impl Drop for ParticleBuildResult {
    fn drop(&mut self) {
        if let Some(state) = self.0.take() {
            state.destroy();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Allocation {
    Buffer(rhi::BufferId),
    Texture(rhi::TextureId),
    View(rhi::TextureViewId),
    Sampler(rhi::SamplerId),
    Shader(rhi::ShaderModuleId),
    GroupLayout(rhi::BindGroupLayoutId),
    Group(rhi::BindGroupId),
    PipelineLayout(rhi::PipelineLayoutId),
    RenderPipeline(rhi::RenderPipelineId),
    ComputePipeline(rhi::ComputePipelineId),
}

struct ConstructionDevice<'a, D: RenderDevice> {
    device: &'a D,
    allocations: Mutex<Vec<Allocation>>,
}

impl<D: RenderDevice> ConstructionDevice<'_, D> {
    fn disarm(&self) {
        self.allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn remove(&self, allocation: Allocation) {
        let mut allocations = self
            .allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(index) = allocations.iter().rposition(|old| *old == allocation) {
            allocations.remove(index);
        }
    }
}

macro_rules! construction_methods {
    ($($variant:ident: $create:ident($($arg:ident: $kind:ty),*) -> $result:ty, $destroy:ident;)* ) => {
        $(fn $create(&self, $($arg: $kind),*) -> $result {
            let id = self.device.$create($($arg),*);
            self.allocations.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(Allocation::$variant(id));
            id
        }
        fn $destroy(&self, id: $result) {
            self.remove(Allocation::$variant(id));
            self.device.$destroy(id);
        })*
    };
}

impl<D: RenderDevice> RenderDevice for ConstructionDevice<'_, D> {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.device.capabilities()
    }

    construction_methods! {
        Buffer: create_buffer(descriptor: &rhi::BufferDescriptor) -> rhi::BufferId, destroy_buffer;
        Texture: create_texture(descriptor: &rhi::TextureDescriptor) -> rhi::TextureId, destroy_texture;
        View: create_texture_view(texture: rhi::TextureId, descriptor: &rhi::TextureViewDescriptor) -> rhi::TextureViewId, destroy_texture_view;
        Sampler: create_sampler(descriptor: &rhi::SamplerDescriptor) -> rhi::SamplerId, destroy_sampler;
        Shader: create_shader_module(descriptor: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId, destroy_shader_module;
        GroupLayout: create_bind_group_layout(descriptor: &rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId, destroy_bind_group_layout;
        Group: create_bind_group(descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId, destroy_bind_group;
        PipelineLayout: create_pipeline_layout(descriptor: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId, destroy_pipeline_layout;
        RenderPipeline: create_render_pipeline(descriptor: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId, destroy_render_pipeline;
        ComputePipeline: create_compute_pipeline(descriptor: &rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId, destroy_compute_pipeline;
    }
}

impl<D> Drop for ConstructionDevice<'_, D>
where
    D: RenderDevice,
{
    fn drop(&mut self) {
        for allocation in self
            .allocations
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
            .rev()
        {
            match allocation {
                Allocation::Buffer(id) => self.device.destroy_buffer(id),
                Allocation::Texture(id) => self.device.destroy_texture(id),
                Allocation::View(id) => self.device.destroy_texture_view(id),
                Allocation::Sampler(id) => self.device.destroy_sampler(id),
                Allocation::Shader(id) => self.device.destroy_shader_module(id),
                Allocation::GroupLayout(id) => self.device.destroy_bind_group_layout(id),
                Allocation::Group(id) => self.device.destroy_bind_group(id),
                Allocation::PipelineLayout(id) => self.device.destroy_pipeline_layout(id),
                Allocation::RenderPipeline(id) => self.device.destroy_render_pipeline(id),
                Allocation::ComputePipeline(id) => self.device.destroy_compute_pipeline(id),
            }
        }
    }
}

pub(super) fn build<D: RenderDevice + Send + Sync + 'static>(
    device: Arc<D>,
    generation: u64,
    capacity: u32,
    allowed: Arc<AtomicBool>,
) -> Result<ParticleBuildResult, ParticleGpuError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let device = Arc::new(ember_build::LossAwareBuildDevice::new(device, allowed));
        let construction = ConstructionDevice {
            device: device.as_ref(),
            allocations: Mutex::new(Vec::new()),
        };
        let state = ParticleGpuState::new(&construction, device.clone(), generation, capacity)?;
        construction.disarm();
        Ok(ParticleBuildResult(Some(state)))
    }))
    .unwrap_or(Err(ParticleGpuError::PipelineWorkerUnavailable))
}

#[cfg(test)]
mod tests;
