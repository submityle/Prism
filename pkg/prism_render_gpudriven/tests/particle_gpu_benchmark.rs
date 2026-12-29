//! Opt-in, resident GPU simulation -> bridge -> emitter renderer acceptance benchmark.
//!
//! Select imported Sprite or sustained GPU-born/recycled Ribbon/Beam workloads.
//! All shards remain resident and every logical frame dispatches the exact selected
//! pool capacity. Initialization, graph recording and evidence readbacks are untimed.
//! Submission includes small input uploads and backend encoding; completed-frame
//! time additionally includes a blocking queue completion wait (CPU wall clock).
//! Neither number is GPU timestamp time. RHI queue-internal staging/native driver
//! allocations are opaque; tracked bytes are requested buffer payloads, not VRAM
//! residency. The explicit memory budget is user-declared, not available-VRAM telemetry.
//! Readback oracles target the 64-byte simulation pool, 48-byte renderer input
//! and 12-word simulation control ABI. Strip evidence is taken after the entire
//! bootstrap population has died; all observed births then come from GPU spawn.
//! Additionally, first-strip topology is read every frame, including the first
//! spawn batch crossing u32::MAX; live/dead tombstones retain their birth until reuse.
//!
//! Configuration: PRISM_REQUIRE_GPU=1; PRISM_PARTICLE_BENCH_CAPACITY selects
//! 100000/1000000/10000000 (default 100000). PRISM_PARTICLE_BENCH_VRAM_MIB
//! defaults to 512; a large workload needs an explicitly larger declared budget.
//! PRISM_PARTICLE_BENCH_WORKLOAD accepts imported_sprite (default), recycled_ribbon
//! or recycled_beam. Strips use four explicitly assigned slots per strip, a
//! binary-exact fixed timestep and staggered lifetimes: 75--100% live occupancy,
//! full-capacity simulation dispatch, topology sorting, overlapping opaque strips.
//! No random seed, CPU pool reupload or renderer-input upload occurs per frame.
//! WARMUP and SAMPLES under the same PRISM_PARTICLE_BENCH_ prefix default to
//! 5 (Sprite) / 10 (strips) and 31. Strip warmup must be >=10. Small lifecycle
//! readbacks run after EVERY frame, outside both timers, with queue depth one.
//! MAX_SUBMIT_P99_MS and MAX_COMPLETED_P99_MS default to broad smoke
//! ceilings of 1000 and 5000 ms; configure hardware-specific performance targets.

use std::{cell::RefCell, env, time::Instant};

use prism_render_architecture::particle::{
    forces::{Force, ForceEntry},
    indirect_draw::RendererGeometry,
    renderers::RendererKind,
    IntegratorKind, SortStrategy, Vec3,
};
use prism_render_driver::{self as rhi, RenderDevice, RenderQueue};
use prism_render_driver_wgpu::{WgpuDevice, WgpuInstance, WgpuQueue};
use prism_render_gpudriven::{
    gpu_simulation::{CONTROL_WORDS, EVENT_CHANNEL_COUNT, GPU_EVENT_STRIDE, GPU_PARTICLE_STRIDE},
    particle::renderer_matrix::{ParticleEmitterGpuSource, ParticleSurfaceMaterial},
    GpuParticle, GpuSimulationParams, GpuSimulationStage, ParticleCullView,
    ParticleEmitterRenderRoute, ParticleRendererGpu, ParticleRendererRoute,
    ParticleSimulationRendererBridge, PARTICLE_RENDER_INPUT_STRIDE,
};
use prism_render_graph::{ImportedTexture, PassFlags, RenderGraph, SizeClass, TextureDesc};

const MIB: u64 = 1024 * 1024;
const SIZE: u32 = 128;
const DT: f32 = 1.0 / 120.0;
const MAX_SHARDS: usize = 64;
const MATERIAL_SCALE: f32 = 0.125;
const PROBE_RADIUS: f32 = 0.25;
const TINT: [f32; 4] = [1.0, 0.2, 0.1, 1.0];
const STRIP_DT: f32 = 0.125;
const STRIP_LIFE_TICKS: u32 = 5;
const STRIP_WIDTH: f32 = 0.04;
const STRIP_ORIGIN: [f32; 3] = [-0.6, 0.0, 0.5];
const FIRST_STRIP: u32 = 17;
// Deliberately cross the low-word boundary with actual GPU births, not pool IDs.
const FIRST_GPU_BIRTH: u64 = u32::MAX as u64;

fn read_buffer(queue: &WgpuQueue, buffer: rhi::BufferId, size: u64) -> Vec<u8> {
    queue
        .read_buffer(buffer, size)
        .expect("GPU buffer readback")
}

fn read_texture_rgba16f(
    queue: &WgpuQueue,
    texture: rhi::TextureId,
    width: u32,
    height: u32,
) -> Vec<[f32; 4]> {
    queue
        .read_texture_rgba16f(texture, width, height)
        .expect("GPU texture readback")
}

fn read_texture_rgba8(
    queue: &WgpuQueue,
    texture: rhi::TextureId,
    width: u32,
    height: u32,
) -> Vec<u8> {
    queue
        .read_texture_rgba8(texture, width, height)
        .expect("GPU texture readback")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Workload {
    ImportedSprite,
    RecycledRibbon,
    RecycledBeam,
}

impl Workload {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "imported_sprite" => Some(Self::ImportedSprite),
            "recycled_ribbon" => Some(Self::RecycledRibbon),
            "recycled_beam" => Some(Self::RecycledBeam),
            _ => None,
        }
    }

    fn is_strip(self) -> bool {
        self != Self::ImportedSprite
    }

    fn event_capacity(self, count: u32) -> u32 {
        if self.is_strip() {
            assert_eq!(count % 4, 0, "strip shards require whole four-slot strips");
            assert!(count >= 4);
            // Simultaneous OnSpawn + OnDeath, each at most count/4 per frame.
            count / 2
        } else {
            1
        }
    }

    fn route(self) -> ParticleRendererRoute {
        let (kind, geometry) = match self {
            Self::ImportedSprite => (
                RendererKind::Sprite,
                RendererGeometry::Sprite {
                    alive_count: 0,
                    first_instance: 0,
                },
            ),
            Self::RecycledRibbon => (
                RendererKind::Ribbon,
                RendererGeometry::Ribbon {
                    chain_count: 0,
                    segments_per_chain: 1,
                    first_instance: 0,
                },
            ),
            Self::RecycledBeam => (
                RendererKind::Beam,
                RendererGeometry::Beam {
                    chain_count: 0,
                    segments_per_chain: 1,
                    first_instance: 0,
                },
            ),
        };
        // Strips still perform topology sorting even with no depth sorting.
        ParticleRendererRoute::new(kind, SortStrategy::None, geometry).expect("benchmark route")
    }

    fn params(self, count: u32) -> GpuSimulationParams {
        if self.is_strip() {
            GpuSimulationParams {
                dt: STRIP_DT,
                spawn_count: count / 4,
                spawn_position: STRIP_ORIGIN,
                spawn_velocity: [1.0, 0.0, 0.0],
                spawn_lifetime: STRIP_LIFE_TICKS as f32 * STRIP_DT,
                integrator: IntegratorKind::SemiImplicitEuler,
                ..Default::default()
            }
        } else {
            GpuSimulationParams {
                dt: DT,
                integrator: IntegratorKind::SemiImplicitEuler,
                ..Default::default()
            }
        }
    }
}

/// Independent four-slot lifecycle oracle, never uploaded to a GPU buffer.
/// Atomic claims can permute strips within each birth batch. Validate intervals,
/// not exact inter-strip claim order; within a strip there is one birth per batch.
#[derive(Clone, Debug)]
struct StripOracle {
    ages: [Option<u32>; 4],
    births: [Option<(u64, u64)>; 4],
    next_birth: u64,
    frame_birth_base: u64,
    spawned: u32,
    died: u32,
    total_spawned: u64,
    total_died: u64,
    frames: u32,
    observed_births: [Option<u64>; 4],
}

impl StripOracle {
    fn new() -> Self {
        Self {
            ages: [Some(3), Some(2), Some(1), None],
            births: [None; 4],
            next_birth: FIRST_GPU_BIRTH,
            frame_birth_base: FIRST_GPU_BIRTH,
            spawned: 0,
            died: 0,
            total_spawned: 0,
            total_died: 0,
            frames: 0,
            observed_births: [None; 4],
        }
    }

    fn advance(&mut self, count: u32) {
        assert_eq!(count % 4, 0);
        let groups = count / 4;
        let free = self.ages.iter().filter(|age| age.is_none()).count();
        assert!(free <= 1, "one free slot per authored strip");
        self.frame_birth_base = self.next_birth;
        self.spawned = free as u32 * groups;
        self.next_birth += u64::from(self.spawned);
        self.died = 0;
        for (age, birth) in self.ages.iter_mut().zip(self.births.iter_mut()) {
            if age.is_none() {
                *age = Some(0);
                *birth = Some((self.frame_birth_base, self.next_birth));
            }
            let ticks = age.expect("spawn fills all free slots") + 1;
            if ticks == STRIP_LIFE_TICKS {
                *age = None;
                self.died += groups;
            } else {
                *age = Some(ticks);
            }
        }
        self.total_spawned += u64::from(self.spawned);
        self.total_died += u64::from(self.died);
        self.frames += 1;
    }

    fn live_per_strip(&self) -> u32 {
        self.ages.iter().filter(|age| age.is_some()).count() as u32
    }

    /// Read-only first-strip metadata oracle. This evidence is never uploaded.
    /// Validate actual early spawn carry, not merely the reservation counter or
    /// a later generation whose high word was already nonzero at spawn time.
    fn observe_topology(&mut self, records: &[u8], count: u32) -> Result<(), String> {
        if self.frames == 0 || records.len() != 64 || count < 4 || count % 4 != 0 {
            return Err("expected four topology records after a complete strip frame".into());
        }
        let groups = u64::from(count / 4);
        let mut actual = [0_u64; 4];
        for (slot, record) in records.chunks_exact(16).enumerate() {
            if word(record, 0) != FIRST_STRIP || word(record, 3) != 1 {
                return Err(format!(
                    "frame {} slot {slot}: RibbonId/topology changed",
                    self.frames
                ));
            }
            let birth = u64::from(word(record, 1)) | (u64::from(word(record, 2)) << 32);
            if let Some((start, end)) = self.births[slot] {
                if !(start..end).contains(&birth) {
                    return Err(format!(
                        "frame {} slot {slot}: actual birth {birth} outside GPU spawn interval {start}..{end}",
                        self.frames
                    ));
                }
            } else {
                // Only the original three bootstrap nodes have no GPU birth
                // reservation. Their explicit history belongs to strip zero.
                let imported = FIRST_GPU_BIRTH - 3 * groups + slot as u64 * groups;
                if slot == 3 || birth != imported {
                    return Err(format!(
                        "frame {} slot {slot}: imported birth identity changed",
                        self.frames
                    ));
                }
            }
            if let Some(previous) = self.observed_births[slot] {
                if self.ages[slot] == Some(1) {
                    if birth <= previous {
                        return Err(format!(
                            "frame {} slot {slot}: recycled slot did not receive a newer birth",
                            self.frames
                        ));
                    }
                } else if birth != previous {
                    return Err(format!(
                        "frame {} slot {slot}: birth changed without a spawn (including dead tombstones)",
                        self.frames
                    ));
                }
            }
            if actual[..slot].contains(&birth) {
                return Err(format!(
                    "frame {}: duplicate actual birth {birth} in first strip",
                    self.frames
                ));
            }
            actual[slot] = birth;
        }
        // Commit only a completely validated observation, so an oracle error
        // cannot overwrite the previous evidence used to check immutability.
        self.observed_births = actual.map(Some);
        Ok(())
    }
}

fn initial_position(index: u32) -> [f32; 3] {
    if index == 0 {
        return [0.0, 0.0, 0.5];
    }
    let x = (index % 512) as f32 / 511.0 * 1.6 - 0.8;
    let row = ((index / 512) % 512) as f32 / 511.0 * 2.0 - 1.0;
    // Keep a clear corridor around the single moving probe. Bulk particles
    // remain on screen and fully simulated/rendered, not culled for this proof.
    let y = if row < 0.0 {
        -0.25 + row * 0.55
    } else {
        0.25 + row * 0.55
    };
    [x, y, 0.5]
}

fn integer(name: &str, default: u64, min: u64, max: u64) -> u64 {
    let value = match env::var(name) {
        Ok(value) => value
            .parse::<u64>()
            .unwrap_or_else(|_| panic!("invalid {name}")),
        Err(env::VarError::NotPresent) => default,
        Err(error) => panic!("invalid {name}: {error}"),
    };
    assert!((min..=max).contains(&value), "{name} outside {min}..={max}");
    value
}

fn threshold(name: &str, default: f64) -> f64 {
    let value = match env::var(name) {
        Ok(value) => value
            .parse::<f64>()
            .unwrap_or_else(|_| panic!("invalid {name}")),
        Err(env::VarError::NotPresent) => default,
        Err(error) => panic!("invalid {name}: {error}"),
    };
    assert!(value.is_finite() && value > 0.0, "invalid {name}");
    value
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocationSnapshot {
    buffers: usize,
    buffer_bytes: u64,
    textures: usize,
    texture_payload_estimate: u64,
    peak_known_payload: u64,
    total_buffer_creations: u64,
    cumulative_buffer_requested_bytes: u64,
}

#[derive(Default)]
struct Allocations {
    buffers: Vec<(rhi::BufferId, u64)>,
    textures: Vec<(rhi::TextureId, u64)>,
    peak: u64,
    buffer_creations: u64,
    buffer_requested: u64,
}

impl Allocations {
    fn snapshot(&self) -> AllocationSnapshot {
        AllocationSnapshot {
            buffers: self.buffers.len(),
            buffer_bytes: self.buffers.iter().map(|entry| entry.1).sum(),
            textures: self.textures.len(),
            texture_payload_estimate: self.textures.iter().map(|entry| entry.1).sum(),
            peak_known_payload: self.peak,
            total_buffer_creations: self.buffer_creations,
            cumulative_buffer_requested_bytes: self.buffer_requested,
        }
    }

    fn live_bytes(&self) -> u64 {
        let snapshot = self.snapshot();
        snapshot.buffer_bytes + snapshot.texture_payload_estimate
    }
}

/// Observes every RHI allocation made by the three stages and graph recording.
/// This deliberately does not claim to observe backend-internal upload/readback
/// staging, pipeline memory, alignment overhead or physical memory residency.
struct BudgetDevice<'a> {
    inner: &'a WgpuDevice,
    allocations: RefCell<Allocations>,
    budget: u64,
    reserve: u64,
}

macro_rules! forward {
    ($(fn $name:ident($arg:ident: $ty:ty) -> $result:ty;)*) => {
        $(fn $name(&self, $arg: $ty) -> $result { self.inner.$name($arg) })*
    };
}

impl BudgetDevice<'_> {
    fn admit(&self, bytes: u64) {
        let required = self
            .allocations
            .borrow()
            .live_bytes()
            .checked_add(bytes)
            .and_then(|value| value.checked_add(self.reserve))
            .expect("allocation accounting overflow");
        assert!(required <= self.budget,
            "declared GPU memory budget exhausted: requested payload + reserve {required} > {}; no workload reduction", self.budget);
    }

    fn snapshot(&self) -> AllocationSnapshot {
        self.allocations.borrow().snapshot()
    }
}

impl RenderDevice for BudgetDevice<'_> {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.inner.capabilities()
    }

    fn create_buffer(&self, desc: &rhi::BufferDescriptor) -> rhi::BufferId {
        let limits = self.capabilities().limits;
        assert!(
            desc.size <= limits.max_buffer_size,
            "buffer exceeds device allocation limit: {desc:?}"
        );
        if desc.usage.contains(rhi::BufferUsages::STORAGE) {
            assert!(
                desc.size <= limits.max_storage_buffer_binding_size,
                "storage binding exceeds device limit: {desc:?}"
            );
        }
        if desc.usage.contains(rhi::BufferUsages::UNIFORM) {
            assert!(
                desc.size <= limits.max_uniform_buffer_binding_size,
                "uniform binding exceeds device limit: {desc:?}"
            );
        }
        self.admit(desc.size);
        let id = self.inner.create_buffer(desc);
        let mut allocations = self.allocations.borrow_mut();
        allocations.buffers.push((id, desc.size));
        allocations.buffer_creations += 1;
        allocations.buffer_requested += desc.size;
        allocations.peak = allocations.peak.max(allocations.live_bytes());
        id
    }

    fn create_texture(&self, desc: &rhi::TextureDescriptor) -> rhi::TextureId {
        assert_eq!(
            desc.mip_level_count, 1,
            "texture estimate only supports one mip"
        );
        assert_eq!(
            desc.sample_count, 1,
            "texture estimate only supports one sample"
        );
        assert_eq!(desc.dimension, rhi::TextureDimension::D2);
        let bytes_per_pixel = match desc.format {
            rhi::TextureFormat::Rgba8Unorm | rhi::TextureFormat::Depth32Float => 4,
            rhi::TextureFormat::Rgba16Float => 8,
            other => panic!("unaccounted texture format {other:?}"),
        };
        let bytes = u64::from(desc.size.width)
            * u64::from(desc.size.height)
            * u64::from(desc.size.depth_or_array_layers)
            * bytes_per_pixel;
        self.admit(bytes);
        let id = self.inner.create_texture(desc);
        let mut allocations = self.allocations.borrow_mut();
        allocations.textures.push((id, bytes));
        allocations.peak = allocations.peak.max(allocations.live_bytes());
        id
    }

    fn create_texture_view(
        &self,
        id: rhi::TextureId,
        desc: &rhi::TextureViewDescriptor,
    ) -> rhi::TextureViewId {
        self.inner.create_texture_view(id, desc)
    }
    fn take_device_lost(&self) -> Option<rhi::DeviceLostReason> {
        self.inner.take_device_lost()
    }
    fn destroy_buffer(&self, id: rhi::BufferId) {
        let mut allocations = self.allocations.borrow_mut();
        let index = allocations
            .buffers
            .iter()
            .position(|entry| entry.0 == id)
            .expect("destroying untracked buffer");
        allocations.buffers.swap_remove(index);
        self.inner.destroy_buffer(id);
    }
    fn destroy_texture(&self, id: rhi::TextureId) {
        let mut allocations = self.allocations.borrow_mut();
        let index = allocations
            .textures
            .iter()
            .position(|entry| entry.0 == id)
            .expect("destroying untracked texture");
        allocations.textures.swap_remove(index);
        self.inner.destroy_texture(id);
    }
    forward! {
        fn create_sampler(desc: &rhi::SamplerDescriptor) -> rhi::SamplerId;
        fn create_shader_module(desc: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
        fn create_bind_group_layout(desc: &rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId;
        fn create_bind_group(desc: &rhi::BindGroupDescriptor) -> rhi::BindGroupId;
        fn create_pipeline_layout(desc: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
        fn create_render_pipeline(desc: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
        fn create_compute_pipeline(desc: &rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId;
        fn destroy_texture_view(id: rhi::TextureViewId) -> ();
        fn destroy_sampler(id: rhi::SamplerId) -> ();
        fn destroy_shader_module(id: rhi::ShaderModuleId) -> ();
        fn destroy_bind_group_layout(id: rhi::BindGroupLayoutId) -> ();
        fn destroy_bind_group(id: rhi::BindGroupId) -> ();
        fn destroy_pipeline_layout(id: rhi::PipelineLayoutId) -> ();
        fn destroy_render_pipeline(id: rhi::RenderPipelineId) -> ();
        fn destroy_compute_pipeline(id: rhi::ComputePipelineId) -> ();
    }
}

struct Shard {
    count: u32,
    simulation: GpuSimulationStage,
    owner: ParticleRendererGpu,
    bridge: ParticleSimulationRendererBridge,
    renderer: ParticleRendererGpu,
    color: rhi::TextureId,
    color_view: rhi::TextureViewId,
    depth: rhi::TextureId,
    depth_view: rhi::TextureViewId,
    // Four GPU-selected compact records, gathered only for untimed evidence.
    strip_evidence: Option<rhi::BufferId>,
}

fn shard_layout(capacity: u32, limits: rhi::Limits, workload: Workload) -> Vec<u32> {
    assert!(
        limits.max_bind_groups >= 1 && limits.max_bindings_per_bind_group >= 11,
        "device cannot bind simulation/bridge/renderer ABI"
    );
    assert!(limits.max_compute_invocations_per_workgroup >= 64);
    assert!(
        limits.max_storage_buffers_per_shader_stage >= 11,
        "device cannot bind all eleven bridge storage buffers per shader stage"
    );
    assert!(limits.max_texture_dimension_2d >= SIZE);
    let storage = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    assert!(
        storage >= 16 * 1024 && limits.max_uniform_buffer_binding_size >= 96,
        "device cannot fit fixed simulation/renderer resources"
    );
    let mut maximum = 1_u32 << 20;
    while u64::from(maximum) * GPU_PARTICLE_STRIDE.max(PARTICLE_RENDER_INPUT_STRIDE) > storage
        || maximum.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        || (workload.event_capacity(maximum) * EVENT_CHANNEL_COUNT).div_ceil(64)
            > limits.max_compute_workgroups_per_dimension
    {
        maximum /= 2;
        assert!(maximum > 0, "device cannot dispatch even one particle");
    }
    let mut remaining = capacity;
    let mut shards = Vec::new();
    while remaining > 0 {
        assert!(
            shards.len() < MAX_SHARDS,
            "device requires more than {MAX_SHARDS} resident shards; unsupported, not reduced"
        );
        let count = remaining.min(maximum);
        GpuSimulationStage::validate_config(&limits, count, workload.event_capacity(count))
            .expect("simulation ABI/capacity preflight before any stage allocation");
        shards.push(count);
        remaining -= count;
    }
    assert_eq!(shards.iter().copied().sum::<u32>(), capacity);
    shards
}

fn create_shard(
    device: &BudgetDevice<'_>,
    queue: &WgpuQueue,
    count: u32,
    workload: Workload,
) -> Shard {
    // Mainline constructor returns Result; invalid capacity must fail closed.
    let simulation = GpuSimulationStage::new(device, count, workload.event_capacity(count))
        .expect("benchmark simulation capacity must be supported");
    let route = workload.route();
    // This instance only owns shared bridge destinations; it is never drawn.
    let owner = ParticleRendererGpu::new(device, count, Workload::ImportedSprite.route())
        .expect("bridge destination buffers");
    let mut bridge = ParticleSimulationRendererBridge::new(
        device,
        &simulation,
        &owner,
        &[ParticleEmitterRenderRoute {
            emitter_id: 0,
            active_start: 0,
            particle_count: 0,
            renderer: route,
        }],
    )
    .expect("simulation -> bridge contract");
    bridge
        .upload_routes(queue)
        .expect("upload emitter registry, never CPU live counts");
    let mut renderer = ParticleRendererGpu::new_emitter(
        device,
        count,
        route,
        ParticleEmitterGpuSource {
            input: owner.input_buffer(),
            input_count: owner.input_count_buffer(),
            route_table: bridge.emitter_route_table_buffer(),
            route_capacity: bridge.emitter_route_capacity(),
            route_index: 0,
            emitter_id: 0,
        },
    )
    .expect("GPU-authoritative emitter consumer");
    let mut material = ParticleSurfaceMaterial::for_route(route);
    material.scale = [MATERIAL_SCALE; 2];
    material.softness = 0.0;
    material.tint = TINT;
    if workload.is_strip() {
        material.ribbon_width = STRIP_WIDTH;
    }
    renderer.set_material(material).expect("benchmark material");
    renderer
        .set_view(queue, ParticleCullView::unrestricted())
        .expect("all-particle view");
    let particles: Vec<_> = (0..count)
        .map(|index| {
            if workload.is_strip() {
                let lane = index % 4;
                let ribbon = FIRST_STRIP + index / 4;
                if lane == 3 {
                    let mut free = GpuParticle::dead_for_emitter(index, 0, ribbon);
                    free.radius = STRIP_WIDTH;
                    return free;
                }
                // Deterministic bootstrap cohorts, oldest to newest, seeded
                // just before a u32 carry. NOT a pool-index birth assignment.
                // Every imported node retires before strip acceptance begins.
                let ticks = 3 - lane;
                let history = FIRST_GPU_BIRTH - u64::from(3 * (count / 4))
                    + u64::from(lane * (count / 4) + index / 4);
                let mut particle = GpuParticle::live(
                    [
                        STRIP_ORIGIN[0] + ticks as f32 * STRIP_DT,
                        0.0,
                        STRIP_ORIGIN[2],
                    ],
                    [1.0, 0.0, 0.0],
                    STRIP_LIFE_TICKS as f32 * STRIP_DT,
                    STRIP_WIDTH,
                    index,
                    0,
                )
                .with_ribbon_topology(ribbon, history);
                particle.age = ticks as f32 * STRIP_DT;
                return particle;
            }
            GpuParticle::live(
                initial_position(index),
                [0.01, 0.0, 0.0],
                600.0,
                if index == 0 { PROBE_RADIUS } else { 0.001 },
                index,
                0,
            )
        })
        .collect();
    simulation.initialize_particles(queue, &particles);
    // Drain initialization staging per shard; all final GPU pools stay resident.
    assert!(queue.wait_idle(), "GPU failed during initialization");
    let extent = rhi::Extent3d::new_2d(SIZE, SIZE);
    let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Rgba16Float,
        rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
    ));
    let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
        extent,
        rhi::TextureFormat::Depth32Float,
        rhi::TextureUsages::RENDER_ATTACHMENT,
    ));
    let color_view = device.create_texture_view(color, &Default::default());
    let depth_view = device.create_texture_view(depth, &Default::default());
    let strip_evidence = workload.is_strip().then(|| {
        device.create_buffer(&rhi::BufferDescriptor::new(
            4 * PARTICLE_RENDER_INPUT_STRIDE,
            rhi::BufferUsages::COPY_SRC | rhi::BufferUsages::COPY_DST,
        ))
    });
    Shard {
        count,
        simulation,
        owner,
        bridge,
        renderer,
        color,
        color_view,
        depth,
        depth_view,
        strip_evidence,
    }
}

fn wire_shard(graph: &mut RenderGraph, shard: &Shard) {
    let simulation = shard
        .simulation
        .append_to_graph(graph)
        .expect("simulation graph");
    let bridge = shard
        .bridge
        .append_to_graph(graph, &simulation)
        .expect("bridge graph");
    let renderer = shard
        .renderer
        .append_compute_to_graph_with_emitter_routes(
            graph,
            bridge.renderer_input,
            bridge.renderer_input_count,
            bridge.emitter_route_table,
        )
        .expect("renderer consumes final producer SSA versions");
    let color = graph.import_texture(
        "benchmark HDR",
        TextureDesc::color(rhi::TextureFormat::Rgba16Float)
            .with_size(SizeClass::absolute_2d(SIZE, SIZE))
            .with_usage(rhi::TextureUsages::COPY_SRC),
        ImportedTexture {
            texture: shard.color,
            default_view: shard.color_view,
            entry_state: rhi::TextureState::initial(),
            exit_state: rhi::TextureState::copy_src(),
            mip_levels: 1,
            array_layers: 1,
        },
    );
    let depth = graph.import_texture(
        "benchmark depth",
        TextureDesc::depth(rhi::TextureFormat::Depth32Float)
            .with_size(SizeClass::absolute_2d(SIZE, SIZE)),
        ImportedTexture {
            texture: shard.depth,
            default_view: shard.depth_view,
            entry_state: rhi::TextureState::initial(),
            exit_state: rhi::TextureState::depth_read(),
            mip_levels: 1,
            array_layers: 1,
        },
    );
    let (mut cleared_color, mut cleared_depth) = (color, depth);
    graph.add_raster_pass("benchmark clear", PassFlags::SIDE_EFFECT, |builder| {
        cleared_color = builder.clear_color_attachment(
            color,
            rhi::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            },
        );
        cleared_depth = builder.depth_attachment(depth);
        |_| {}
    });
    shard
        .renderer
        .append_raster_to_graph(graph, &renderer, cleared_color, cleared_depth)
        .expect("indirect particle raster graph");
}

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(
        bytes[index * 4..index * 4 + 4]
            .try_into()
            .expect("readback word"),
    )
}

fn float(bytes: &[u8], index: usize) -> f32 {
    f32::from_bits(word(bytes, index))
}

fn sprite_evidence(queue: &WgpuQueue, shard: &Shard, frames: u32) {
    let particle = read_buffer(queue, shard.simulation.particles(), GPU_PARTICLE_STRIDE);
    assert_eq!(particle.len() as u64, GPU_PARTICLE_STRIDE);
    assert_eq!(word(&particle, 9), 1, "probe must remain live");
    assert_eq!(word(&particle, 10), 0, "stable pool particle identity");
    assert_eq!(word(&particle, 11), 0, "stable emitter identity");
    // Simulation topology occupies bytes 48/52/56/60, unlike the bridge's
    // render-input tail at bytes 32/36/40/44. Never share their offsets.
    assert_eq!(word(&particle, 12), 0, "unexpected simulation ribbon id");
    assert_eq!(
        word(&particle, 13),
        0,
        "unexpected simulation birth low word"
    );
    assert_eq!(
        word(&particle, 14),
        0,
        "unexpected simulation birth high word"
    );
    assert_eq!(
        word(&particle, 15),
        0,
        "Sprite probe has no authored topology"
    );
    let time = frames as f32 * DT;
    assert!(
        (float(&particle, 3) - time).abs() < 2.0e-4,
        "simulation age must advance exactly once per logical frame"
    );
    let expected_x = 0.01 * time + 0.001 * DT * DT * (frames * (frames + 1)) as f32 / 2.0;
    assert!(
        (float(&particle, 0) - expected_x).abs() < 2.0e-4,
        "GPU force integration did not advance particle state"
    );
    assert!(
        (float(&particle, 4) - (0.01 + 0.001 * time)).abs() < 2.0e-5,
        "nonempty force input must affect GPU velocity"
    );
    let simulation = read_buffer(
        queue,
        shard.simulation.control(),
        u64::from(CONTROL_WORDS) * 4,
    );
    assert_eq!(simulation.len() as u64, u64::from(CONTROL_WORDS) * 4);
    assert_eq!(word(&simulation, 0), 0, "unexpected source events");
    assert_eq!(
        word(&simulation, 2),
        shard.count,
        "every simulated particle must be compacted"
    );
    assert_eq!(word(&simulation, 7), 0, "event overflow");
    assert_eq!(word(&simulation, 8), 0, "unexpected compact events");
    let count = read_buffer(queue, shard.owner.input_count_buffer(), 4);
    assert_eq!(
        word(&count, 0),
        shard.count,
        "bridge must publish full GPU count"
    );
    // GPU compaction/scatter order is unspecified. Validate sampled compact
    // records using their stable pool identity, never their compact offset.
    let inputs = read_buffer(
        queue,
        shard.owner.input_buffer(),
        4 * PARTICLE_RENDER_INPUT_STRIDE,
    );
    assert_eq!(inputs.len() as u64, 4 * PARTICLE_RENDER_INPUT_STRIDE);
    for record in inputs.chunks_exact(PARTICLE_RENDER_INPUT_STRIDE as usize) {
        let index = word(record, 5);
        assert!(
            index < shard.count,
            "bridge published invalid pool identity"
        );
        let initial = initial_position(index);
        for (axis, expected) in [initial[0] + expected_x, initial[1], initial[2]]
            .into_iter()
            .enumerate()
        {
            assert!(
                (float(record, axis) - expected).abs() < 2.0e-4,
                "bridge record does not match simulated pool position"
            );
        }
        assert_eq!(word(record, 7), 0, "bridge emitter identity");
        assert_eq!(word(record, 6), 0, "unexpected bridge event/invalid flags");
        assert!((float(record, 4) - 0.5).abs() < 1.0e-6, "bridge depth");
        let radius = if index == 0 { PROBE_RADIUS } else { 0.001 };
        assert!((float(record, 3) - radius).abs() < 1.0e-6, "bridge radius");
        // Bytes 32..48 extend the original prefix with ribbon/birth metadata.
        // This imported Sprite workload did not author topology; the bridge
        // must publish zeros, not fabricate a chain from pool/scatter order.
        assert_eq!(word(record, 8), 0, "unexpected bridge ribbon id");
        assert_eq!(word(record, 9), 0, "unexpected birth sequence low word");
        assert_eq!(word(record, 10), 0, "unexpected birth sequence high word");
        assert_eq!(word(record, 11), 0, "missing topology must remain invalid");
    }
    // Independent route-table ABI: 16-byte header plus one 16-byte record.
    let table = read_buffer(queue, shard.bridge.emitter_route_table_buffer(), 32);
    assert_eq!(word(&table, 0), 1, "emitter registry");
    assert_eq!(
        (
            word(&table, 4),
            word(&table, 5),
            word(&table, 6),
            word(&table, 7)
        ),
        (0, shard.count, 0, 0),
        "GPU route range"
    );
    let control = read_buffer(queue, shard.renderer.control(), 16);
    assert_eq!(
        word(&control, 0),
        shard.count,
        "no hidden culling/workload reduction"
    );
    let args = read_buffer(queue, shard.renderer.sprite_args(), 16);
    assert_eq!(
        (
            word(&args, 0),
            word(&args, 1),
            word(&args, 2),
            word(&args, 3)
        ),
        (6, shard.count, 0, 0),
        "actual indirect Sprite draw population"
    );
    let visible = read_buffer(queue, shard.renderer.visible_indices(), 16);
    assert!(
        visible
            .chunks_exact(4)
            .all(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()) < shard.count),
        "invalid source indices"
    );
    let pixels = read_texture_rgba16f(queue, shard.color, SIZE, SIZE);
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    assert!(
        pixels.iter().flatten().all(|value| value.is_finite()),
        "nonfinite HDR output"
    );
    let lit = pixels
        .iter()
        .filter(|pixel| pixel[0] > 0.1 && pixel[1] > 0.01)
        .count();
    assert!(
        lit > 0,
        "indirect raster must produce colored pixels, not only a clear"
    );
    // Independent analytic image oracle: only the probe can cover this central
    // corridor. Alpha=1 and softness=0 make its HDR tint order-independent.
    // Exclude pixel centers close to raster edges (fill-rule/float ambiguity).
    let half_extent = PROBE_RADIUS * MATERIAL_SCALE;
    let mut covered = 0;
    let mut clear = 0;
    for (index, pixel) in pixels.iter().enumerate() {
        let x = ((index as u32 % SIZE) as f32 + 0.5) * 2.0 / SIZE as f32 - 1.0;
        let y = ((index as u32 / SIZE) as f32 + 0.5) * 2.0 / SIZE as f32 - 1.0;
        // Y is symmetric, so framebuffer origin convention cannot change this mask.
        if y.abs() >= 0.15 {
            continue;
        }
        let dx = (x - expected_x).abs();
        let dy = y.abs();
        if (dx - half_extent).abs() < 5.0e-4 || (dy - half_extent).abs() < 5.0e-4 {
            continue;
        }
        let expected = if dx < half_extent && dy < half_extent {
            covered += 1;
            TINT
        } else {
            clear += 1;
            [0.0; 4]
        };
        for channel in 0..4 {
            assert!(
                (pixel[channel] - expected[channel]).abs() < 1.0e-3,
                "deterministic HDR mask mismatch at ({x}, {y}), frame={frames}: actual={pixel:?} expected={expected:?}"
            );
        }
    }
    assert!(covered >= 8 && clear > 1000, "insufficient image landmarks");
    eprintln!(
        "evidence: particles={} frames={frames} age={} x={} lit_pixels={lit} analytic_probe_pixels={covered} verified_clear_pixels={clear}",
        shard.count,
        float(&particle, 3),
        float(&particle, 0)
    );
}

/// GPU-to-GPU diagnostic gather: reads producer buffers, never manufactures inputs.
/// The one tracked scratch buffer is reused for counters and sorted records.
fn gather_strip_evidence(
    queue: &WgpuQueue,
    shard: &Shard,
    sources: &[(rhi::BufferId, u64, u64)],
) -> Vec<u8> {
    let dst = shard
        .strip_evidence
        .expect("tracked strip diagnostic buffer");
    let mut size = 0;
    let copies = sources
        .iter()
        .map(|&(src, src_offset, bytes)| {
            let command = rhi::CopyCommand::CopyBufferToBuffer {
                src,
                src_offset,
                dst,
                dst_offset: size,
                size: bytes,
            };
            size += bytes;
            command
        })
        .collect();
    assert!(size > 0 && size <= 4 * PARTICLE_RENDER_INPUT_STRIDE);
    let mut encoder = rhi::CommandEncoder::labeled("untimed strip evidence");
    encoder.push_transfer_pass(Some("read-only producer gather".into()), copies);
    queue.submit(std::slice::from_ref(&encoder.finish()));
    assert!(queue.wait_idle(), "strip evidence gather failed");
    let bytes = read_buffer(queue, dst, size);
    assert_eq!(bytes.len() as u64, size);
    bytes
}

/// Called outside BOTH timing windows on every strip frame. Lifecycle occupancy
/// is specified, not a hidden reduction of the configured persistent capacity.
fn strip_frame_evidence(queue: &WgpuQueue, shard: &Shard, oracle: &mut StripOracle) {
    let bytes = gather_strip_evidence(
        queue,
        shard,
        &[
            (shard.simulation.control(), 0, 48),
            (shard.owner.input_count_buffer(), 0, 4),
            (shard.bridge.emitter_route_table_buffer(), 0, 32),
            (shard.renderer.control(), 0, 16),
            (shard.renderer.indexed_args(), 0, 20),
            (shard.simulation.particles(), 48, 16),
            (shard.simulation.particles(), 64 + 48, 16),
            (shard.simulation.particles(), 128 + 48, 16),
            (shard.simulation.particles(), 192 + 48, 16),
        ],
    );
    let live = oracle.live_per_strip() * (shard.count / 4);
    let events = oracle.spawned + oracle.died;
    assert_eq!(
        (0..9).map(|i| word(&bytes, i)).collect::<Vec<_>>(),
        [
            events,
            oracle.spawned,
            live,
            oracle.spawned,
            oracle.died,
            0,
            0,
            0,
            events
        ],
        "frame {}: real spawn/death/compact/event-overflow counts",
        oracle.frames
    );
    assert_eq!(
        u64::from(word(&bytes, 9)) | (u64::from(word(&bytes, 10)) << 32),
        oracle.frame_birth_base,
        "GPU birth reservation must advance across frames and low-word carry"
    );
    assert_eq!(word(&bytes, 11), 0, "u64 birth space not exhausted");
    assert_eq!(word(&bytes, 12), live, "bridge live count");
    assert_eq!(
        (13..21).map(|i| word(&bytes, i)).collect::<Vec<_>>(),
        [1, 0, 0, 0, 0, live, 0, 0],
        "GPU-authored route header + emitter range"
    );
    assert_eq!(
        (21..25).map(|i| word(&bytes, i)).collect::<Vec<_>>(),
        [live, 0, live, 0],
        "emitter-local cull range"
    );
    assert_eq!(
        (25..30).map(|i| word(&bytes, i)).collect::<Vec<_>>(),
        [6, live, 0, 0, 0],
        "real indexed indirect population"
    );
    assert_eq!(bytes.len(), 184, "counter + four-slot topology evidence");
    oracle
        .observe_topology(&bytes[120..184], shard.count)
        .unwrap_or_else(|error| panic!("actual per-frame strip topology: {error}"));
}

fn strip_evidence(
    queue: &WgpuQueue,
    shard: &Shard,
    workload: Workload,
    oracle: &StripOracle,
) -> [u64; 4] {
    assert!(
        oracle.frames >= 10,
        "all bootstrap nodes must retire before acceptance"
    );
    let pool = read_buffer(queue, shard.simulation.particles(), 4 * GPU_PARTICLE_STRIDE);
    assert_eq!(pool.len() as u64, 4 * GPU_PARTICLE_STRIDE);
    let births = std::array::from_fn(|slot| {
        let particle = &pool[slot * 64..(slot + 1) * 64];
        let live = oracle.ages[slot].is_some();
        assert_eq!(
            word(particle, 9),
            u32::from(live),
            "true simulated liveness"
        );
        assert_eq!(word(particle, 10), slot as u32, "persistent pool identity");
        assert_eq!(word(particle, 11), 0, "spawn retains emitter");
        assert_eq!(
            word(particle, 12),
            FIRST_STRIP,
            "spawn retains explicit nonzero RibbonId"
        );
        assert_eq!(word(particle, 15), 1, "actual GPU birth topology");
        let birth = u64::from(word(particle, 13)) | (u64::from(word(particle, 14)) << 32);
        let (first, end) = oracle.births[slot].expect("every slot must have been born on GPU");
        assert!(
            (first..end).contains(&birth),
            "GPU birth outside actual frame reservation"
        );
        assert!(
            birth > u64::from(u32::MAX),
            "real u64 carry, not truncated birth"
        );
        let age = oracle.ages[slot].unwrap_or(STRIP_LIFE_TICKS) as f32 * STRIP_DT;
        assert_eq!(float(particle, 3), age);
        assert!((float(particle, 0) - (STRIP_ORIGIN[0] + age)).abs() < 1.0e-6);
        assert_eq!(float(particle, 1), 0.0);
        assert_eq!(float(particle, 2), STRIP_ORIGIN[2]);
        assert_eq!(float(particle, 4), 1.0);
        assert_eq!(float(particle, 5), 0.0);
        assert_eq!(float(particle, 6), 0.0);
        assert_eq!(float(particle, 7), STRIP_LIFE_TICKS as f32 * STRIP_DT);
        assert_eq!(float(particle, 8), STRIP_WIDTH);
        birth
    });
    let nodes = oracle.live_per_strip() as usize;
    let visible = read_buffer(queue, shard.renderer.visible_indices(), nodes as u64 * 4);
    assert_eq!(visible.len(), nodes * 4);
    let live = oracle.live_per_strip() * (shard.count / 4);
    let sources: Vec<_> = (0..nodes)
        .map(|i| {
            let index = word(&visible, i);
            assert!(
                index < live,
                "sorted index must address compacted live range"
            );
            (
                shard.owner.input_buffer(),
                u64::from(index) * PARTICLE_RENDER_INPUT_STRIDE,
                PARTICLE_RENDER_INPUT_STRIDE,
            )
        })
        .collect();
    let records = gather_strip_evidence(queue, shard, &sources);
    let mut expected_slots: Vec<_> = (0..4).filter(|&slot| oracle.ages[slot].is_some()).collect();
    expected_slots.sort_by_key(|&slot| births[slot]);
    let mut last_birth = None;
    let mut points = Vec::new();
    for (record, expected_slot) in records.chunks_exact(48).zip(expected_slots) {
        let slot = word(record, 5) as usize;
        assert_eq!(
            slot, expected_slot,
            "topology sort must NOT follow recycled pool/scatter order"
        );
        let particle = &pool[slot * 64..(slot + 1) * 64];
        assert_eq!(
            &record[0..12],
            &particle[0..12],
            "bridge copies actual simulated position"
        );
        assert_eq!(float(record, 3), STRIP_WIDTH);
        assert_eq!(float(record, 4), STRIP_ORIGIN[2]);
        assert_eq!(
            word(record, 6),
            if oracle.ages[slot] == Some(1) { 2 } else { 0 },
            "real spawn event flag, no invalid-lifetime flag"
        );
        assert_eq!(word(record, 7), 0);
        assert_eq!(
            &record[32..48],
            &particle[48..64],
            "simulation -> bridge topology byte identity"
        );
        let birth = u64::from(word(record, 9)) | (u64::from(word(record, 10)) << 32);
        if let Some(previous) = last_birth {
            assert!(previous < birth, "strict actual birth order within a strip");
        }
        last_birth = Some(birth);
        points.push(float(record, 0));
    }
    assert!(
        points.windows(2).all(|p| p[0] > p[1]),
        "nondegenerate moving strip segments"
    );

    // All authored strips have identical motion, so opaque overlapping draws
    // have an independent analytic union mask (including Beam's 0.65 taper).
    // Never obtain expected color/geometry from renderer inputs or image data.
    let mut analytic_x: Vec<_> = oracle
        .ages
        .iter()
        .filter_map(|&age| age.map(|ticks| STRIP_ORIGIN[0] + ticks as f32 * STRIP_DT))
        .collect();
    analytic_x.sort_by(|a, b| b.total_cmp(a));
    let pixels = read_texture_rgba16f(queue, shard.color, SIZE, SIZE);
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    assert!(
        pixels.iter().flatten().all(|value| value.is_finite()),
        "nonfinite strip HDR"
    );
    let mut covered = 0;
    let mut clear = 0;
    for (index, pixel) in pixels.iter().enumerate() {
        let x = ((index as u32 % SIZE) as f32 + 0.5) * 2.0 / SIZE as f32 - 1.0;
        let y = ((index as u32 / SIZE) as f32 + 0.5) * 2.0 / SIZE as f32 - 1.0;
        if analytic_x.iter().any(|point| (x - point).abs() < 5.0e-4) {
            continue;
        }
        let half_width = analytic_x
            .windows(2)
            .find_map(|p| {
                (x < p[0] && x > p[1]).then(|| {
                    let t = (p[0] - x) / (p[0] - p[1]);
                    STRIP_WIDTH
                        * if workload == Workload::RecycledBeam {
                            1.0 - 0.35 * t
                        } else {
                            1.0
                        }
                })
            })
            .unwrap_or(0.0);
        if (y.abs() - half_width).abs() < 5.0e-4 {
            continue;
        }
        let expected = if y.abs() < half_width {
            covered += 1;
            TINT
        } else {
            clear += 1;
            [0.0; 4]
        };
        for channel in 0..4 {
            assert!(
                (pixel[channel] - expected[channel]).abs() < 1.0e-3,
                "{workload:?} frame {} HDR mismatch at ({x}, {y}): {pixel:?} != {expected:?}",
                oracle.frames
            );
        }
    }
    assert!(
        covered >= 8 && clear > 1000,
        "nontrivial strip HDR and untouched background"
    );
    eprintln!("strip evidence: workload={workload:?} capacity={} frame={} live={live} spawned_total={} died_total={} first_strip_births={births:?} HDR_covered={covered} HDR_clear={clear}", shard.count, oracle.frames, oracle.total_spawned, oracle.total_died);
    births
}

/// Nearest-rank percentiles; preserve high-tail samples rather than interpolate.
fn percentiles(samples: &[f64]) -> [f64; 3] {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    [50_usize, 95, 99].map(|percent| sorted[(percent * sorted.len()).div_ceil(100) - 1])
}

fn estimated_shard_payload(count: u32, workload: Workload) -> u64 {
    // Pool, shared renderer input, conservative per-slot headroom for active
    // indices/bridge routes/scan/flags and both renderers' visible indices.
    // Both renderers own TWO padded 8-byte sort buffers even for Sprite.
    let stages = u64::from(count) * (GPU_PARTICLE_STRIDE + PARTICLE_RENDER_INPUT_STRIDE + 112)
        + u64::from(count.next_power_of_two()) * 32;
    // Explicitly account for source events AND all four compact-event channels.
    // Strip event payload is 80 bytes/pool slot; never reuse the old 1-event budget.
    let events = u64::from(workload.event_capacity(count))
        * GPU_EVENT_STRIDE
        * (1 + u64::from(EVENT_CHANNEL_COUNT));
    let diagnostic = if workload.is_strip() {
        4 * PARTICLE_RENDER_INPUT_STRIDE
    } else {
        0
    };
    // Fixed uniforms, geometry, HDR/depth textures and graph resources/headroom.
    stages + events + diagnostic + 16 * MIB
}

#[test]
fn benchmark_workload_selection_is_explicit() {
    assert_eq!(
        Workload::parse("imported_sprite"),
        Some(Workload::ImportedSprite)
    );
    assert_eq!(
        Workload::parse("recycled_ribbon"),
        Some(Workload::RecycledRibbon)
    );
    assert_eq!(
        Workload::parse("recycled_beam"),
        Some(Workload::RecycledBeam)
    );
    for invalid in ["", "ribbon", "sprite", "recycled_ribon", "RecycledBeam"] {
        assert_eq!(
            Workload::parse(invalid),
            None,
            "never silently choose Sprite"
        );
    }
}

#[test]
fn benchmark_strip_oracle_covers_lifecycle_carry_and_reuse() {
    let mut oracle = StripOracle::new();
    let mut previous = [None; 4];
    let mut reused = [false; 4];
    let mut phases = Vec::new();
    for frame in 0..35 {
        let old_ages = oracle.ages;
        oracle.advance(100_000);
        phases.push((oracle.live_per_strip(), oracle.spawned, oracle.died));
        assert!(oracle.spawned + oracle.died <= Workload::RecycledRibbon.event_capacity(100_000));
        for slot in 0..4 {
            if old_ages[slot].is_none() {
                let (start, end) = oracle.births[slot].expect("spawn range");
                assert_eq!(end - start, 25_000);
                if let Some(old_end) = previous[slot] {
                    assert!(start >= old_end, "slot reuse cannot reuse a birth interval");
                    reused[slot] = true;
                }
                previous[slot] = Some(end);
            }
        }
        if frame >= 9 {
            assert!(oracle
                .births
                .iter()
                .all(|birth| birth.is_some_and(|(start, _)| start > u64::from(u32::MAX))));
        }
    }
    assert_eq!(
        &phases[..5],
        &[
            (4, 25_000, 0),
            (3, 0, 25_000),
            (3, 25_000, 25_000),
            (3, 25_000, 25_000),
            (3, 25_000, 25_000)
        ]
    );
    assert_eq!(&phases[..5], &phases[5..10]);
    assert!(reused.into_iter().all(|value| value));
    assert_eq!(
        75_000_u64 + oracle.total_spawned - oracle.total_died,
        75_000
    );
}

#[test]
fn benchmark_strip_budget_includes_all_event_channels_and_diagnostics() {
    for count in [100_000, 1_000_000] {
        let delta = estimated_shard_payload(count, Workload::RecycledRibbon)
            - estimated_shard_payload(count, Workload::ImportedSprite);
        assert_eq!(delta, u64::from(count) * 80 - 160 + 192);
        assert_eq!(
            estimated_shard_payload(count, Workload::RecycledBeam),
            estimated_shard_payload(count, Workload::RecycledRibbon)
        );
    }
}

#[test]
fn benchmark_strip_sharding_preserves_capacity_with_compact_event_dispatch_limit() {
    let limits = rhi::Limits {
        max_compute_workgroups_per_dimension: 1024,
        ..rhi::Limits::desktop()
    };
    let capacity = 100_000;
    let sprite = shard_layout(capacity, limits, Workload::ImportedSprite);
    assert_eq!(sprite, [65_536, 34_464]);
    for workload in [Workload::RecycledRibbon, Workload::RecycledBeam] {
        let strips = shard_layout(capacity, limits, workload);
        assert_eq!(strips, [32_768, 32_768, 32_768, 1_696]);
        assert_eq!(strips.iter().copied().sum::<u32>(), capacity);
        assert!(
            strips.len() > sprite.len(),
            "event dispatch must constrain shards"
        );
        for count in strips {
            assert_eq!(count % 4, 0, "never split a four-slot strip");
            assert!(count.div_ceil(64) <= limits.max_compute_workgroups_per_dimension);
            assert!(
                (workload.event_capacity(count) * EVENT_CHANNEL_COUNT).div_ceil(64)
                    <= limits.max_compute_workgroups_per_dimension
            );
        }
    }
}

#[test]
#[ignore = "long physical-GPU benchmark; explicit PRISM_REQUIRE_GPU=1 and memory budget required"]
fn physical_gpu_simulation_bridge_renderer_benchmark() {
    // Byte/word offsets below are independent ABI oracles, not generic decoders.
    // Fail before allocating if future ABI changes have not updated the evidence.
    assert_eq!(GPU_PARTICLE_STRIDE, 64, "update simulation readback oracle");
    assert_eq!(
        PARTICLE_RENDER_INPUT_STRIDE, 48,
        "update render readback oracle"
    );
    assert_eq!(
        CONTROL_WORDS, 12,
        "update simulation control readback oracle"
    );
    assert_eq!(GPU_EVENT_STRIDE, 32, "update event budget oracle");
    assert_eq!(EVENT_CHANNEL_COUNT, 4, "update compact-event budget oracle");
    assert_eq!(
        env::var("PRISM_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "benchmark requires PRISM_REQUIRE_GPU=1; never skip or substitute a software adapter"
    );
    let capacity = integer(
        "PRISM_PARTICLE_BENCH_CAPACITY",
        100_000,
        100_000,
        10_000_000,
    ) as u32;
    assert!(
        [100_000, 1_000_000, 10_000_000].contains(&capacity),
        "select exactly 100000, 1000000 or 10000000"
    );
    let workload = match env::var("PRISM_PARTICLE_BENCH_WORKLOAD") {
        Ok(value) => Workload::parse(&value).expect("PRISM_PARTICLE_BENCH_WORKLOAD must be imported_sprite, recycled_ribbon or recycled_beam"),
        Err(env::VarError::NotPresent) => Workload::ImportedSprite,
        Err(error) => panic!("invalid PRISM_PARTICLE_BENCH_WORKLOAD: {error}"),
    };
    let (default_warmup, min_warmup) = if workload.is_strip() {
        (10, 10)
    } else {
        (5, 3)
    };
    let warmup = integer(
        "PRISM_PARTICLE_BENCH_WARMUP",
        default_warmup,
        min_warmup,
        64,
    ) as u32;
    let samples = integer("PRISM_PARTICLE_BENCH_SAMPLES", 31, 20, 512) as u32;
    let budget = integer("PRISM_PARTICLE_BENCH_VRAM_MIB", 512, 64, 1_048_576) * MIB;
    // Broad, configurable smoke-performance ceilings, NOT high-end product targets.
    let max_submit = threshold("PRISM_PARTICLE_BENCH_MAX_SUBMIT_P99_MS", 1000.0);
    let max_completed = threshold("PRISM_PARTICLE_BENCH_MAX_COMPLETED_P99_MS", 5000.0);
    let (gpu, queue) = WgpuInstance::new()
        .request_default_hardware_device()
        .expect(
        "physical GPU required: no available discrete/integrated adapter or device creation failed",
    );
    assert!(gpu
        .capabilities()
        .features
        .contains(rhi::Features::INDIRECT_DRAW));
    let layout = shard_layout(capacity, gpu.capabilities().limits, workload);
    // Conservative stage payload estimate; admission also checks every actual
    // request. Reserve covers one shard upload's extra staging plus 64 MiB of
    // opaque native/readback overhead, not a measured upper bound on driver VRAM.
    let reserve = 64 * MIB + u64::from(*layout.iter().max().unwrap()) * GPU_PARTICLE_STRIDE;
    let estimate = reserve
        + layout
            .iter()
            .map(|&count| estimated_shard_payload(count, workload))
            .sum::<u64>();
    let event_capacities: Vec<_> = layout
        .iter()
        .map(|&count| workload.event_capacity(count))
        .collect();
    eprintln!("GPU benchmark config: workload={workload:?} capacity={capacity} resident_shards={layout:?} warmup={warmup} samples={samples} target={SIZE}x{SIZE} event_capacities={event_capacities:?}");
    if workload.is_strip() {
        eprintln!("deterministic strip schedule: dt={STRIP_DT} life_ticks={STRIP_LIFE_TICKS} velocity=[1,0,0] origin={STRIP_ORIGIN:?} width={STRIP_WIDTH} four slots/strip spawn_budget=C/4 nonzero_RibbonId_base={FIRST_STRIP} first_GPU_birth={FIRST_GPU_BIRTH}; 75--100% live, full C dispatch; no forces/colliders; topology sort enabled; all strips overlap; atomic inter-strip claim order unspecified");
    } else {
        eprintln!("Sprite: dt={DT}; unsorted imported live particles; nonempty constant gravity; no colliders/spawns/deaths");
    }
    eprintln!("debug_assertions={}; one initialization only, no per-frame full-pool or renderer-input uploads; population never downscaled", cfg!(debug_assertions));
    eprintln!("device={:?}; declared_budget_bytes={budget}; conservative_estimate_bytes={estimate}; opaque_reserve_bytes={reserve}; actual_available_VRAM=unknown", gpu.capabilities());
    assert!(estimate <= budget,
        "insufficient declared GPU memory budget: estimate {estimate} > {budget}; increase PRISM_PARTICLE_BENCH_VRAM_MIB or fail; population is never reduced");
    let device = BudgetDevice {
        inner: &gpu,
        allocations: RefCell::new(Allocations::default()),
        budget,
        reserve,
    };
    let shards: Vec<_> = layout
        .iter()
        .map(|&count| create_shard(&device, &queue, count, workload))
        .collect();
    let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(SIZE, SIZE));
    for shard in &shards {
        wire_shard(&mut graph, shard);
    }
    let recorded = graph
        .record(&device)
        .expect("complete simulation/bridge/raster graph recording");
    let mut actual_draws = Vec::new();
    for pass in &recorded.commands().passes {
        if let rhi::Pass::Render { commands, .. } = pass {
            for command in commands {
                match command {
                    rhi::RenderCommand::DrawIndirect { buffer, .. } => {
                        actual_draws.push((false, *buffer))
                    }
                    rhi::RenderCommand::DrawIndexedIndirect { buffer, .. } => {
                        actual_draws.push((true, *buffer))
                    }
                    _ => {}
                }
            }
        }
    }
    let expected_draws: Vec<_> = shards
        .iter()
        .map(|shard| {
            (
                workload.is_strip(),
                if workload.is_strip() {
                    shard.renderer.indexed_args()
                } else {
                    shard.renderer.sprite_args()
                },
            )
        })
        .collect();
    assert_eq!(
        actual_draws.len(),
        expected_draws.len(),
        "one draw per emitter"
    );
    for expected in expected_draws {
        assert_eq!(
            actual_draws
                .iter()
                .filter(|&&draw| draw == expected)
                .count(),
            1,
            "raster must consume each emitter's actual indirect buffer exactly once"
        );
    }
    let forces = [ForceEntry::new(Force::Gravity {
        acceleration: Vec3::new(0.001, 0.0, 0.0),
    })];
    let frame = |oracles: &mut [StripOracle]| {
        let start = Instant::now();
        for shard in &shards {
            shard.simulation.upload_inputs(
                &queue,
                if workload.is_strip() { &[] } else { &forces },
                &[],
                workload.params(shard.count),
            );
        }
        queue.submit(std::slice::from_ref(recorded.commands()));
        let submission = start.elapsed().as_secs_f64() * 1000.0;
        assert!(
            queue.wait_idle(),
            "GPU completion failed; no benchmark pass"
        );
        let completed = start.elapsed().as_secs_f64() * 1000.0;
        // Strictly untimed diagnostics. This fixes the benchmark cadence to
        // queue depth one, not a pipelined throughput/GPU timestamp measurement.
        if workload.is_strip() {
            for (shard, oracle) in shards.iter().zip(oracles) {
                oracle.advance(shard.count);
                strip_frame_evidence(&queue, shard, oracle);
            }
        }
        assert!(
            device.take_device_lost().is_none(),
            "GPU device lost; no benchmark pass"
        );
        (submission, completed)
    };
    let mut oracles: Vec<_> = shards.iter().map(|_| StripOracle::new()).collect();
    for _ in 0..warmup {
        frame(&mut oracles);
    }
    let mut warmup_births = Vec::new();
    for (shard, oracle) in shards.iter().zip(&oracles) {
        if workload.is_strip() {
            warmup_births.push(strip_evidence(&queue, shard, workload, oracle));
        } else {
            sprite_evidence(&queue, shard, warmup);
        }
    }
    let before = device.snapshot();
    let mut submission = Vec::with_capacity(samples as usize);
    let mut completed = Vec::with_capacity(samples as usize);
    for _ in 0..samples {
        let (submit_ms, completed_ms) = frame(&mut oracles);
        submission.push(submit_ms);
        completed.push(completed_ms);
    }
    assert_eq!(
        before,
        device.snapshot(),
        "persistent RHI allocations grew during steady-state frames"
    );
    for (index, (shard, oracle)) in shards.iter().zip(&oracles).enumerate() {
        if workload.is_strip() {
            let births = strip_evidence(&queue, shard, workload, oracle);
            for (slot, birth) in births.into_iter().enumerate() {
                assert!(
                    birth > warmup_births[index][slot],
                    "every sampled slot must recycle to a newer actual GPU birth during sampling"
                );
            }
            assert!(oracle.total_spawned > u64::from(shard.count));
            assert!(oracle.total_died > u64::from(shard.count));
        } else {
            sprite_evidence(&queue, shard, warmup + samples);
        }
    }
    let submit_percentiles = percentiles(&submission);
    let completed_percentiles = percentiles(&completed);
    eprintln!("CPU_submission_samples_ms={submission:?}; CPU_observed_completed_frame_samples_ms={completed:?}");
    eprintln!("CPU_submission_ms P50/P95/P99={submit_percentiles:?}; CPU_observed_completed_frame_ms P50/P95/P99={completed_percentiles:?}; GPU_timestamp_ms=unavailable (RHI submission does not record query timestamps)");
    eprintln!("known_requested_allocations={before:?}; texture bytes are texel estimates; backend staging/native residency unmeasured; readbacks outside timing; queue depth=1; graph recording excluded");
    eprintln!("gates: submission_P99<={max_submit}ms completed_frame_P99<={max_completed}ms (configurable smoke ceilings)");
    assert!(queue.wait_idle());
    recorded.release(&device);
    for shard in shards {
        if let Some(buffer) = shard.strip_evidence {
            device.destroy_buffer(buffer);
        }
        shard.renderer.destroy(&device);
        shard.bridge.destroy(&device);
        shard.owner.destroy(&device);
        shard.simulation.destroy(&device);
        device.destroy_texture_view(shard.color_view);
        device.destroy_texture_view(shard.depth_view);
        device.destroy_texture(shard.color);
        device.destroy_texture(shard.depth);
    }
    let after = device.snapshot();
    assert_eq!(
        (
            after.buffers,
            after.textures,
            after.buffer_bytes,
            after.texture_payload_estimate
        ),
        (0, 0, 0, 0),
        "benchmark must release tracked GPU payloads"
    );
    assert!(
        submit_percentiles[2] <= max_submit,
        "CPU submission P99 gate failed"
    );
    assert!(
        completed_percentiles[2] <= max_completed,
        "CPU-observed completed-frame P99 gate failed"
    );
}
