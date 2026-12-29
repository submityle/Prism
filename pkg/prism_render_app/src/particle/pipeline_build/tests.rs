//! Transactional pipeline construction on the Null RHI, without a GPU/queue.

use super::*;
use prism_render_driver_null::NullDevice;
use std::sync::atomic::AtomicUsize;

// NullDevice accepts stale destroys, so counts alone cannot catch a double
// destroy. Track full typed, generational ids at the actual backend boundary.
struct ProbeDevice {
    inner: NullDevice,
    allowed: Arc<AtomicBool>,
    create_calls: AtomicUsize,
    invalid_destroys: AtomicUsize,
    panic_at: usize,
    lose_after: usize,
    live: Mutex<Vec<Allocation>>,
    destroyed: Mutex<Vec<Allocation>>,
}

impl ProbeDevice {
    fn new(panic_at: usize, lose_after: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
                backend: rhi::Backend::Noop,
                features: rhi::Features::INDIRECT_DRAW,
                limits: rhi::Limits::desktop(),
            }),
            allowed: Arc::new(AtomicBool::new(true)),
            create_calls: AtomicUsize::new(0),
            invalid_destroys: AtomicUsize::new(0),
            panic_at,
            lose_after,
            live: Mutex::new(Vec::new()),
            destroyed: Mutex::new(Vec::new()),
        })
    }

    fn before_create(&self) -> usize {
        let call = self.create_calls.fetch_add(1, Ordering::AcqRel) + 1;
        assert_ne!(call, self.panic_at, "injected pre-allocation backend panic");
        call
    }

    fn created(&self, call: usize, allocation: Allocation) {
        self.live.lock().unwrap().push(allocation);
        if call == self.lose_after {
            self.allowed.store(false, Ordering::Release);
        }
    }

    fn destroying(&self, allocation: Allocation) {
        let mut live = self.live.lock().unwrap();
        if let Some(index) = live.iter().position(|old| *old == allocation) {
            live.remove(index);
        } else {
            // Fault injection is already unwinding. Do not turn a rollback
            // regression into a double-panic abort inside a destructor.
            self.invalid_destroys.fetch_add(1, Ordering::AcqRel);
        }
        self.destroyed.lock().unwrap().push(allocation);
    }

    fn assert_clean(&self) {
        assert_eq!(
            self.invalid_destroys.load(Ordering::Acquire),
            0,
            "double destroy or foreign allocation"
        );
        assert_eq!(self.inner.live_resource_count(), 0);
        assert!(self.live.lock().unwrap().is_empty());
    }
}

macro_rules! probe_methods {
    ($($variant:ident: $create:ident($($arg:ident: $kind:ty),*) -> $result:ty, $destroy:ident;)* ) => {
        $(fn $create(&self, $($arg: $kind),*) -> $result {
            let call = self.before_create();
            let id = self.inner.$create($($arg),*);
            self.created(call, Allocation::$variant(id));
            id
        }
        fn $destroy(&self, id: $result) {
            self.destroying(Allocation::$variant(id));
            self.inner.$destroy(id);
        })*
    };
}

impl RenderDevice for ProbeDevice {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.inner.capabilities()
    }

    probe_methods! {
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

fn construct(device: &Arc<ProbeDevice>) -> Result<ParticleBuildResult, ParticleGpuError> {
    build(device.clone(), 7, 4, device.allowed.clone())
}

fn buffer() -> rhi::BufferDescriptor {
    rhi::BufferDescriptor {
        label: Some("pipeline tracker test buffer".to_owned()),
        size: 64,
        usage: rhi::BufferUsages::STORAGE,
        mapped_at_creation: false,
    }
}

#[test]
fn already_abandoned_gate_never_calls_backend_create_or_destroy() {
    let device = ProbeDevice::new(0, 0);
    device.allowed.store(false, Ordering::Release);
    assert!(matches!(
        construct(&device),
        Err(ParticleGpuError::PipelineWorkerUnavailable)
    ));
    assert_eq!(device.create_calls.load(Ordering::Acquire), 0);
    assert!(device.destroyed.lock().unwrap().is_empty());
    device.assert_clean();
}

#[test]
fn successful_result_drop_releases_every_owned_resource_once() {
    let device = ProbeDevice::new(0, 0);
    let result = construct(&device).expect("Null device supports fixed pipeline");
    assert!(device.inner.live_resource_count() > 0);
    let creates = device.create_calls.load(Ordering::Acquire);
    drop(result);
    device.assert_clean();
    assert_eq!(device.destroyed.lock().unwrap().len(), creates);
}

#[test]
fn into_state_transfers_ownership_and_disarms_construction_rollback() {
    let device = ProbeDevice::new(0, 0);
    let result = construct(&device).unwrap();
    let live = device.inner.live_resource_count();
    let destroyed = device.destroyed.lock().unwrap().len();
    let state = result.into_state();
    assert_eq!(state.device_generation, 7);
    assert_eq!(state.gpu_simulation.capacity(), 4);
    assert_eq!(device.inner.live_resource_count(), live);
    assert_eq!(device.destroyed.lock().unwrap().len(), destroyed);
    state.destroy();
    device.assert_clean();
}

#[test]
fn receiver_dropped_before_send_releases_the_unsent_worker_result() {
    let device = ProbeDevice::new(0, 0);
    let worker_device = device.clone();
    let (sender, receiver) = std::sync::mpsc::channel();
    drop(receiver);
    std::thread::spawn(move || {
        let result = construct(&worker_device);
        assert!(
            result.is_ok(),
            "exercise success-product cleanup, not an error"
        );
        // This is the production worker's send-error path. SendError retains
        // the result until dropped; it must not require a live render world.
        let unsent = sender.send(result).expect_err("receiver already dropped");
        assert!(worker_device.inner.live_resource_count() > 0);
        drop(unsent);
        worker_device.assert_clean();
    })
    .join()
    .expect("worker cleanup must not panic");
    device.assert_clean();
}

#[test]
fn receiver_dropped_after_send_releases_queued_completed_result() {
    let device = ProbeDevice::new(0, 0);
    let (sender, receiver) = std::sync::mpsc::channel();
    assert!(sender.send(construct(&device).unwrap()).is_ok());
    assert!(device.inner.live_resource_count() > 0);
    drop(sender);
    drop(receiver);
    device.assert_clean();
}

#[test]
fn panic_at_each_constructor_allocation_rolls_back_without_double_destroy() {
    let reference = ProbeDevice::new(0, 0);
    drop(construct(&reference).unwrap());
    reference.assert_clean();
    let allocations = reference.create_calls.load(Ordering::Acquire);
    assert!(
        allocations > 10,
        "exercise complete multi-stage construction"
    );
    // Inject before returning an id. A backend panicking after allocating but
    // before returning remains responsible for that unobservable allocation.
    for panic_at in 1..=allocations {
        let device = ProbeDevice::new(panic_at, 0);
        assert!(
            matches!(
                construct(&device),
                Err(ParticleGpuError::PipelineWorkerUnavailable)
            ),
            "allocation {panic_at} must be caught at the worker boundary"
        );
        device.assert_clean();
        assert_eq!(device.create_calls.load(Ordering::Acquire), panic_at);
        assert_eq!(device.destroyed.lock().unwrap().len(), panic_at - 1);
    }
}

#[test]
fn gate_closed_mid_construction_skips_further_creates_and_native_rollback() {
    let device = ProbeDevice::new(0, 1);
    assert!(matches!(
        construct(&device),
        Err(ParticleGpuError::PipelineWorkerUnavailable)
    ));
    assert!(!device.allowed.load(Ordering::Acquire));
    assert_eq!(device.create_calls.load(Ordering::Acquire), 1);
    assert_eq!(device.inner.live_resource_count(), 1);
    assert!(device.destroyed.lock().unwrap().is_empty());
    // The old Null backend's final Drop reclaims these placeholders. Native
    // backend teardown owns this cleanup after a real device loss.
}

#[test]
fn completed_result_dropped_after_loss_never_destroys_stale_handles() {
    let device = ProbeDevice::new(0, 0);
    let result = construct(&device).unwrap();
    let live = device.inner.live_resource_count();
    let destroyed = device.destroyed.lock().unwrap().len();
    assert!(live > 0);
    device.allowed.store(false, Ordering::Release);
    drop(result);
    assert_eq!(device.inner.live_resource_count(), live);
    assert_eq!(device.destroyed.lock().unwrap().len(), destroyed);
}

#[test]
fn manual_destroy_removes_tracker_entry_and_rollback_reverses_remaining_ids() {
    let device = ProbeDevice::new(0, 0);
    let construction = ConstructionDevice {
        device: device.as_ref(),
        allocations: Mutex::new(Vec::new()),
    };
    let first = construction.create_buffer(&buffer());
    let middle = construction.create_sampler(&rhi::SamplerDescriptor::default());
    let last = construction.create_buffer(&buffer());
    construction.destroy_sampler(middle);
    assert_eq!(device.inner.live_resource_count(), 2);
    assert!(
        construction.allocations.lock().unwrap().as_slice()
            == [Allocation::Buffer(first), Allocation::Buffer(last)]
    );
    drop(construction);
    assert!(
        device.destroyed.lock().unwrap().as_slice()
            == [
                Allocation::Sampler(middle),
                Allocation::Buffer(last),
                Allocation::Buffer(first)
            ]
    );
    device.assert_clean();
}

#[test]
fn disarmed_tracker_does_not_destroy_transferred_allocations() {
    let device = ProbeDevice::new(0, 0);
    let construction = ConstructionDevice {
        device: device.as_ref(),
        allocations: Mutex::new(Vec::new()),
    };
    let id = construction.create_buffer(&buffer());
    construction.disarm();
    assert!(construction.allocations.lock().unwrap().is_empty());
    drop(construction);
    assert_eq!(device.inner.live_resource_count(), 1);
    assert!(device.destroyed.lock().unwrap().is_empty());
    device.destroy_buffer(id);
    device.assert_clean();
}
