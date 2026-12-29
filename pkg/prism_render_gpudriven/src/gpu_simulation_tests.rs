use super::*;
use prism_render_architecture::particle::{
    collision::{
        resolve_particle_collision, sd_aabb, sd_capsule, sd_sphere, Collider, ParticleState,
        ResponseParams,
    },
    forces::{Falloff, Force, ForceEntry, ForceField},
    simulation::{integrate, Kinematics},
    sort_cull::Plane,
    IntegratorKind, IterationDomain, Vec3,
};
use prism_render_driver::Instance as _;
use prism_render_driver_wgpu::{require_hardware_gpu, HardwareDeviceError, WgpuInstance};

fn null_device_with_limits(limits: rhi::Limits) -> prism_render_driver_null::NullDevice {
    prism_render_driver_null::NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
        backend: rhi::Backend::Noop,
        features: rhi::Features::NONE,
        limits,
    })
}

#[test]
fn simulation_preflight_rejects_invalid_abi_before_allocating() {
    for (capacity, event_capacity, expected) in [
        (0, 1, GpuSimulationError::ZeroCapacity),
        (1, 0, GpuSimulationError::ZeroCapacity),
        (u32::MAX / 3 + 1, 1, GpuSimulationError::CapacityOverflow),
        (
            1,
            u32::MAX / EVENT_CHANNEL_COUNT + 1,
            GpuSimulationError::CapacityOverflow,
        ),
    ] {
        let device = null_device_with_limits(rhi::Limits::desktop());
        let baseline = device.live_resource_count();
        assert_eq!(
            GpuSimulationStage::new(&device, capacity, event_capacity).err(),
            Some(expected)
        );
        assert_eq!(device.live_resource_count(), baseline);
    }
}

#[test]
fn simulation_preflight_covers_binding_buffer_and_dispatch_limits() {
    let limits = rhi::Limits::desktop();
    let mut cases = Vec::new();
    macro_rules! case {
        ($field:ident, $value:expr, $capacity:expr, $events:expr, $resource:literal) => {{
            let mut limited = limits;
            limited.$field = $value;
            cases.push((limited, $capacity, $events, $resource));
        }};
    }
    case!(max_bind_groups, 0, 1, 1, "bind_groups");
    case!(max_bindings_per_bind_group, 10, 1, 1, "bindings_per_group");
    case!(
        max_storage_buffers_per_shader_stage,
        9,
        1,
        1,
        "storage_buffers_per_stage"
    );
    case!(max_uniform_buffer_binding_size, 79, 1, 1, "uniform_binding");
    case!(max_buffer_size, 79, 1, 1, "params");
    case!(
        max_compute_invocations_per_workgroup,
        63,
        1,
        1,
        "workgroup_invocations"
    );
    case!(
        max_compute_workgroups_per_dimension,
        1,
        65,
        1,
        "particle_dispatch"
    );
    case!(
        max_compute_workgroups_per_dimension,
        1,
        1,
        65,
        "event_dispatch"
    );
    case!(
        max_storage_buffer_binding_size,
        256 * GPU_PARTICLE_STRIDE - 1,
        256,
        1,
        "particles"
    );
    case!(
        max_buffer_size,
        256 * GPU_PARTICLE_STRIDE - 1,
        256,
        1,
        "particles"
    );
    case!(max_storage_buffer_binding_size, 7_167, 1, 1, "forces");
    case!(
        max_storage_buffer_binding_size,
        7_168,
        1,
        256,
        "source_events"
    );
    case!(
        max_storage_buffer_binding_size,
        7_168,
        1,
        64,
        "compact_events"
    );
    for (limited, capacity, events, resource) in cases {
        let device = null_device_with_limits(limited);
        let baseline = device.live_resource_count();
        assert!(
            matches!(
                GpuSimulationStage::new(&device, capacity, events).err(),
                Some(GpuSimulationError::LimitExceeded { resource: actual, requested, limit })
                    if actual == resource && requested > limit
            ),
            "missing limit check for {resource}"
        );
        assert_eq!(
            device.live_resource_count(),
            baseline,
            "allocation before rejecting {resource}"
        );
    }
}

#[test]
fn simulation_accepts_exact_device_limits_and_releases_all_resources() {
    let mut limits = rhi::Limits::desktop();
    limits.max_bind_groups = 1;
    limits.max_bindings_per_bind_group = 11;
    limits.max_storage_buffers_per_shader_stage = 10;
    limits.max_uniform_buffer_binding_size = PARAMS_BYTES;
    limits.max_storage_buffer_binding_size = u64::from(MAX_FORCE_ENTRIES) * GPU_FORCE_STRIDE;
    limits.max_buffer_size = limits.max_storage_buffer_binding_size;
    limits.max_compute_invocations_per_workgroup = SIMULATION_WORKGROUP_SIZE;
    limits.max_compute_workgroups_per_dimension = 1;
    let device = null_device_with_limits(limits);
    let baseline = device.live_resource_count();
    let stage = GpuSimulationStage::new(&device, 64, 56).expect("exact limits supported");
    assert!(device.live_resource_count() > baseline);
    stage.destroy(&device);
    assert_eq!(device.live_resource_count(), baseline);
}

#[test]
fn null_rhi_records_gpu_simulation_in_authoritative_stage_order() {
    let device = null_device_with_limits(rhi::Limits::desktop());
    let stage = GpuSimulationStage::new(&device, 128, 64).expect("simulation resources");
    let mut graph =
        prism_render_graph::RenderGraph::new(prism_render_driver::Extent3d::new_2d(1, 1));
    let outputs = stage
        .append_to_graph(&mut graph)
        .expect("simulation graph admission");
    assert!(outputs.particles.version() > 0);
    let plan = graph.compile().expect("simulation graph compiles");
    let dispatches = stage.dispatch_plan();
    assert_eq!(plan.order, (0..dispatches.len()).collect::<Vec<_>>());
    assert_eq!(plan.declared_pass_count, dispatches.len());
    assert!(plan.barrier_count() >= dispatches.len() - 1);
    assert_eq!(outputs.particles.version(), 2);
    assert_eq!(outputs.active_indices.version(), 2);
    assert_eq!(outputs.compact_events.version(), 2);
    assert_eq!(outputs.control.version(), 4);
    stage.destroy(&device);
}

#[test]
fn force_abi_preserves_order_and_exact_record_stride() {
    let mut field = ForceField::new();
    field
        .push(ForceEntry::new(Force::Gravity {
            acceleration: Vec3::new(0.0, -9.8, 0.0),
        }))
        .push(ForceEntry::new(Force::SpringDamper {
            anchor: Vec3::new(1.0, 2.0, 3.0),
            stiffness: 4.0,
            damping: 0.5,
        }));
    let encoded = encode_force_buffer(field.entries());
    assert_eq!(
        encoded.len(),
        MAX_FORCE_ENTRIES as usize * GPU_FORCE_STRIDE as usize
    );
    assert_eq!(u32_at(&encoded[0..4]), FORCE_GRAVITY);
    assert_eq!(f32_at(&encoded, 32 + 4), -9.8);
    let second = GPU_FORCE_STRIDE as usize;
    assert_eq!(u32_at(&encoded[second..second + 4]), FORCE_SPRING);
    assert_eq!(f32_at(&encoded, second + 32), 1.0);
    assert_eq!(f32_at(&encoded, second + 32 + 16), 4.0);
}

#[test]
fn turbulence_abi_preserves_seed_and_octave_integer_bits() {
    // Values above f32's exact integer range must not be rounded by the ABI.
    let bytes = encode_force_buffer(&[ForceEntry::new(Force::Turbulence {
        seed: 0xffff_fffd,
        frequency: 0.25,
        amplitude: 0.5,
        octaves: 0x0100_0001,
        frequency_multiplier: 2.0,
        amplitude_multiplier: 0.5,
        epsilon: 0.125,
    })]);
    assert_eq!(u32_at(&bytes[48..52]), 0xffff_fffd);
    assert_eq!(u32_at(&bytes[52..56]), 0x0100_0001);
    assert_eq!(f32_at(&bytes, 56), 0.125);
}

#[test]
fn collider_abi_keeps_gpu_record_stride_and_payload_offsets() {
    let bytes = encode_collider_buffer(&[Collider::Sphere(Sphere {
        center: Vec3::new(2.0, 3.0, 4.0),
        radius: 5.0,
    })]);
    assert_eq!(
        bytes.len(),
        MAX_COLLIDERS as usize * GPU_COLLIDER_STRIDE as usize
    );
    assert_eq!(u32_at(&bytes[0..4]), COLLIDER_SPHERE);
    assert_eq!(f32_at(&bytes, 16), 2.0);
    assert_eq!(f32_at(&bytes, 28), 5.0);
}

#[test]
fn particle_abi_preserves_prefix_and_round_trips_explicit_topology() {
    let particle = GpuParticle::live([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 7.0, 0.25, 91, 17)
        .with_ribbon_topology(29, 0x1234_5678_ffff_ffff);
    let mut bytes = [0; GPU_PARTICLE_STRIDE as usize];
    encode_particle(&mut bytes, particle);
    assert_eq!(GPU_PARTICLE_STRIDE, 64);
    assert_eq!(f32_at(&bytes, 0), 1.0);
    assert_eq!(f32_at(&bytes, 16), 4.0);
    assert_eq!(u32_at(&bytes[36..]), 1);
    assert_eq!(u32_at(&bytes[40..]), 91);
    assert_eq!(u32_at(&bytes[44..]), 17);
    assert_eq!(u32_at(&bytes[48..]), 29);
    assert_eq!(u32_at(&bytes[52..]), u32::MAX);
    assert_eq!(u32_at(&bytes[56..]), 0x1234_5678);
    assert_eq!(u32_at(&bytes[60..]), 1);
    assert_eq!(decode_particles(&bytes), [particle]);
    let unavailable = GpuParticle::live([0.0; 3], [0.0; 3], 0.0, 0.0, 999, 17);
    encode_particle(&mut bytes, unavailable);
    assert_eq!(
        &bytes[48..],
        &[0; 16],
        "imported topology must not be invented"
    );

    let source = include_str!("shaders/particle_sim_stages.wgsl");
    let module = naga::front::wgsl::parse_str(source).expect("simulation shader parses");
    let ty = module
        .types
        .iter()
        .find_map(|(_, ty)| (ty.name.as_deref() == Some("Particle")).then_some(ty))
        .expect("Particle ABI");
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("Particle must be a struct");
    };
    assert_eq!(u64::from(*span), GPU_PARTICLE_STRIDE);
    assert_eq!(
        members
            .iter()
            .map(|member| member.offset)
            .collect::<Vec<_>>(),
        [0, 16, 32, 36, 40, 44, 48, 52, 56, 60]
    );
}

#[test]
fn physical_gpu_birth_order_survives_low_word_carry_and_pool_slot_reuse() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            return
        }
        Err(error) => panic!("physical GPU required for birth allocator test: {error}"),
    };
    let stage = GpuSimulationStage::new(&device, 3, 16).expect("simulation resources");
    let mut free = GpuParticle::dead_for_emitter(91, 7, 11);
    free.radius = 0.06;
    let oldest = GpuParticle::live([-0.6, 0.45, 0.5], [0.0; 3], 0.25, 0.06, 3, 7)
        .with_ribbon_topology(11, u64::from(u32::MAX) - 1);
    let other_ribbon = GpuParticle::live([0.0, -0.45, 0.5], [0.0; 3], 0.0, 0.06, 8, 7)
        .with_ribbon_topology(29, 10);
    stage.initialize_particles(&queue, &[free, oldest, other_ribbon]);
    for (frame, dt, spawn_count) in [
        (0, 0.0, 1),
        (1, 0.125, 0),
        (2, 0.0, 1),
        (3, 0.125, 0),
        (4, 0.0, 1),
    ] {
        stage.upload_inputs(
            &queue,
            &[],
            &[],
            GpuSimulationParams {
                dt,
                spawn_count,
                spawn_position: [0.6, 0.45, 0.5],
                spawn_lifetime: if frame == 0 { 0.125 } else { 2.0 },
                ..GpuSimulationParams::default()
            },
        );
        let output = stage.run(&queue).expect("GPU simulation readback");
        let mut expected_other = other_ribbon;
        expected_other.age = if frame < 1 {
            0.0
        } else if frame < 3 {
            0.125
        } else {
            0.25
        };
        assert_eq!(
            output.particles[2], expected_other,
            "other strip metadata survives simulation/reset"
        );
        assert_eq!(output.particles[0].particle_id, 91);
        assert_eq!(output.particles[0].emitter_id, 7);
        assert_eq!(output.particles[0].ribbon_id, 11);
        assert_eq!(output.particles[0].topology_flags, 1);
        assert_eq!(
            output.particles[0].birth_sequence,
            if frame < 2 {
                u64::from(u32::MAX)
            } else {
                1u64 << 32
            }
        );
        assert_eq!(output.particles[0].alive, frame != 1);
        assert_eq!(
            output.particles[1].birth_sequence,
            if frame < 4 {
                oldest.birth_sequence
            } else {
                (1u64 << 32) + 1
            }
        );
        assert_eq!(output.particles[1].alive, frame != 3);
        assert_eq!(output.particles[1].ribbon_id, 11);
        assert_eq!(output.particles[1].topology_flags, 1);
        assert_eq!(
            output.control[11], 0,
            "low-word carry is not u64 exhaustion"
        );
    }
    stage.destroy(&device);
}

#[test]
fn physical_gpu_birth_allocator_exhaustion_never_wraps_or_reuses_births() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            return
        }
        Err(error) => panic!("physical GPU required for birth exhaustion test: {error}"),
    };
    // One final legal birth is accepted; a second claim must not wrap to zero.
    // Multiple free slots exercise rank-based clipping at u64 exhaustion.
    for imported_birth in [u64::MAX - 1, u64::MAX] {
        let stage = GpuSimulationStage::new(&device, 4, 16).expect("simulation resources");
        stage.initialize_particles(
            &queue,
            &[
                GpuParticle::dead_for_emitter(91, 7, 11),
                GpuParticle::dead_for_emitter(3, 7, 11),
                GpuParticle::dead_for_emitter(77, 7, 29),
                GpuParticle::live([0.0; 3], [0.0; 3], 0.0, 0.06, 8, 7)
                    .with_ribbon_topology(11, imported_birth),
            ],
        );
        for frame in 0..3 {
            stage.upload_inputs(
                &queue,
                &[],
                &[],
                GpuSimulationParams {
                    dt: 0.0,
                    spawn_count: 3,
                    ..GpuSimulationParams::default()
                },
            );
            let output = stage.run(&queue).expect("GPU simulation readback");
            let spawned: Vec<_> = output.particles[..3]
                .iter()
                .filter(|particle| particle.alive)
                .collect();
            assert_eq!(spawned.len(), usize::from(imported_birth != u64::MAX));
            for particle in spawned {
                assert_eq!(particle.birth_sequence, u64::MAX);
                assert_eq!(particle.topology_flags, 1);
            }
            assert_eq!(output.particles[3].birth_sequence, imported_birth);
            if frame > 0 || imported_birth == u64::MAX {
                assert_eq!(
                    output.control[11], 1,
                    "exhaustion must persist across resets"
                );
            }
            if frame > 0 {
                assert_eq!(
                    output.control[3], 0,
                    "exhausted allocator cannot emit another spawn"
                );
            }
        }
        stage.destroy(&device);
    }
}

#[test]
fn stage_dispatch_maps_cpu_domains_without_fabricating_other_kernels() {
    let counts = StageCounts {
        live_particles: 129,
        events: 65,
        neighbor_cells: 8,
        ..StageCounts::default()
    };
    let plan = gpu_stage_dispatch_plan(counts, 129);
    let spawn = plan
        .iter()
        .find(|d| d.kind == GpuSimulationStageKind::Spawn)
        .unwrap();
    let scatter = plan
        .iter()
        .find(|d| d.kind == GpuSimulationStageKind::EventScatter)
        .unwrap();
    assert_eq!(spawn.domain, IterationDomain::PerParticle);
    assert_eq!(spawn.workgroups, 3);
    assert_eq!(scatter.domain, IterationDomain::PerParticle);
    assert_eq!(scatter.invocations, 129);
    assert_eq!(scatter.workgroups, 3);
    assert_eq!(plan.last().unwrap().kind, GpuSimulationStageKind::Compact);
    assert_eq!(workgroup_count(0, SIMULATION_WORKGROUP_SIZE), 0);
}

#[test]
fn deterministic_scan_plan_is_hierarchical_and_linear_work() {
    use GpuSimulationStageKind as K;
    for (capacity, expected_levels) in [
        (1, vec![]),
        (63, vec![]),
        (64, vec![]),
        (65, vec![2]),
        (4096, vec![64]),
        (4097, vec![65, 2]),
        (262145, vec![4097, 65, 2]),
    ] {
        assert_eq!(scan_level_counts(capacity), expected_levels);
        let plan = gpu_stage_dispatch_plan(
            StageCounts {
                events: 1,
                ..StageCounts::default()
            },
            capacity,
        );
        assert_eq!(plan.iter().filter(|d| d.kind == K::Prefix).count(), 3);
        assert_eq!(
            plan.iter()
                .filter(|d| matches!(d.kind, K::ScanSums(_)))
                .count(),
            3 * expected_levels.len()
        );
        assert_eq!(
            plan.iter()
                .filter(|d| matches!(d.kind, K::AddOffsets(_)))
                .count(),
            3 * expected_levels.len().saturating_sub(1)
        );
        let work = plan
            .iter()
            .map(|d| u64::from(d.workgroups) * 64)
            .sum::<u64>();
        assert!(
            work <= 16 * u64::from(capacity) + 2048,
            "nonlinear work at {capacity}: {work}"
        );
        let entries = 2 * u64::from(capacity)
            + 1
            + expected_levels.iter().copied().map(u64::from).sum::<u64>();
        assert_eq!(scratch_bytes(capacity), entries * 16);
        assert!(scratch_bytes(capacity) <= 64 * u64::from(capacity));
    }
    // Reset clears E event slots even when E exceeds the particle pool.
    let plan = gpu_stage_dispatch_plan(
        StageCounts {
            events: 129,
            ..StageCounts::default()
        },
        1,
    );
    assert_eq!(plan[0].workgroups, 3);
}

#[test]
fn deterministic_scan_generated_shaders_validate_at_hierarchy_boundaries() {
    for capacity in [1, 64, 65, 4096, 4097, 262145] {
        let source = simulation_shader_source(capacity);
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
            panic!("capacity {capacity}: {}", error.emit_to_string(&source))
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("capacity {capacity}: {error:?}"));
        for dispatch in gpu_stage_dispatch_plan(StageCounts::default(), capacity) {
            assert!(module
                .entry_points
                .iter()
                .any(|entry| entry.name == dispatch.kind.entry_point()));
        }
    }
    let source = include_str!("shaders/particle_sim_stages.wgsl");
    assert!(
        !source.contains("atomicAdd(&control[1]"),
        "birth rank cannot use scheduling order"
    );
    assert!(
        !source.contains("atomicAdd(&control[2]"),
        "active rank cannot use scheduling order"
    );
    assert!(
        !source.contains("atomicAdd(&control[0]"),
        "event selection cannot use scheduling order"
    );
}

#[test]
fn deterministic_multilevel_stage_releases_all_scan_resources() {
    let device = null_device_with_limits(rhi::Limits::desktop());
    let baseline = device.live_resource_count();
    let stage = GpuSimulationStage::new(&device, 4097, 17).unwrap();
    assert_eq!(stage.scan_pipelines.len(), 2);
    assert_eq!(stage.add_offset_pipelines.len(), 1);
    let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
    stage.append_to_graph(&mut graph).unwrap();
    let plan = graph.compile().unwrap();
    assert_eq!(
        plan.order,
        (0..stage.dispatch_plan().len()).collect::<Vec<_>>()
    );
    stage.destroy(&device);
    assert_eq!(device.live_resource_count(), baseline);
}

#[test]
fn deterministic_graph_and_direct_encoder_record_identical_scan_commands() {
    let device = null_device_with_limits(rhi::Limits::desktop());
    let baseline = device.live_resource_count();
    for capacity in [1, 64, 65, 4097, 262145] {
        let stage = GpuSimulationStage::new(&device, capacity, 129).unwrap();
        let direct = stage.encode();
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
        stage.append_to_graph(&mut graph).unwrap();
        let recorded = graph.record(&device).unwrap();
        let compute_commands = |buffer: &CommandBuffer| {
            buffer
                .passes
                .iter()
                .filter_map(|pass| match pass {
                    rhi::Pass::Compute { commands, .. } => Some(commands.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            compute_commands(recorded.commands()),
            compute_commands(&direct)
        );
        recorded.release(&device); // Commands were never submitted.
        stage.destroy(&device);
        assert_eq!(device.live_resource_count(), baseline);
    }
}

// Identities deliberately disagree with pool order. The maximum imported birth
// puts the first spawned birth at u32::MAX, so allocation must carry to high.
fn deterministic_scan_pool(capacity: u32) -> Vec<GpuParticle> {
    let imported_max = (1u64 << 32) - 2;
    (0..capacity)
        .map(|slot| {
            let id = 100_000 - slot;
            let emitter = 7 + slot % 3;
            let ribbon = 11 + slot % 5;
            if slot % 3 == 0 {
                let mut particle = GpuParticle::dead_for_emitter(id, emitter, ribbon);
                particle.radius = 0.1;
                particle
            } else {
                GpuParticle::live(
                    [1.0, 0.05, 0.0],
                    [0.0; 3],
                    if slot % 5 == 0 { 0.125 } else { 2.0 },
                    0.1,
                    id,
                    emitter,
                )
                .with_ribbon_topology(ribbon, imported_max - u64::from(capacity - 1 - slot))
            }
        })
        .collect()
}

// These are the checkpoint's six persistent buffers. In particular scratch,
// params, channel offsets and per-frame force/collider uploads are NOT restored.
fn deterministic_persistent_buffers(stage: &GpuSimulationStage) -> [(BufferId, u64); 6] {
    [
        (
            stage.particles,
            u64::from(stage.capacity) * GPU_PARTICLE_STRIDE,
        ),
        (stage.control, u64::from(CONTROL_WORDS) * 4),
        (stage.active_indices, u64::from(stage.capacity) * 4),
        (
            stage.compact_events,
            u64::from(stage.event_capacity) * u64::from(EVENT_CHANNEL_COUNT) * GPU_EVENT_STRIDE,
        ),
        (
            stage.source_events,
            u64::from(stage.event_capacity) * GPU_EVENT_STRIDE,
        ),
        (stage.event_cursors, u64::from(EVENT_CHANNEL_COUNT) * 4),
    ]
}

fn deterministic_read_full_state(
    stage: &GpuSimulationStage,
    queue: &impl ReadBuffer,
) -> Vec<Vec<u8>> {
    deterministic_persistent_buffers(stage)
        .into_iter()
        .map(|(buffer, size)| {
            queue
                .read_buffer(buffer, size)
                .expect("deterministic simulation state readback")
        })
        .collect()
}

#[test]
fn physical_gpu_deterministic_spawn_active_and_event_overflow_across_workgroups() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            return
        }
        Err(error) => panic!("physical GPU required for deterministic scan: {error}"),
    };
    let capacity = 4097; // Two block-sum levels, with a partial last workgroup.
    let pool = deterministic_scan_pool(capacity);
    let colliders = [Collider::HalfSpace(Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        d: 0.0,
    })];
    let params = GpuSimulationParams {
        dt: 0.25,
        spawn_count: 130,
        spawn_position: [2.0, 0.05, 0.0],
        spawn_lifetime: 0.5,
        condition_enabled: true,
        ..GpuSimulationParams::default()
    };
    // A cutoff inside the first slot, a cross-workgroup cutoff, and no overflow.
    for event_capacity in [1, 257, 8192] {
        let stage = GpuSimulationStage::new(&device, capacity, event_capacity).unwrap();
        stage.initialize_particles(&queue, &pool);
        stage.upload_inputs(&queue, &[], &colliders, params);
        let output = stage.run(&queue).expect("GPU simulation readback");
        let mut expected_active = Vec::new();
        let mut expected_events = Vec::new();
        let mut accepted = 0u64;
        for (slot, original) in pool.iter().enumerate() {
            let particle = output.particles[slot];
            let spawned = !original.alive && slot / 3 < params.spawn_count as usize;
            let lived = original.alive || spawned;
            let died = lived && !spawned && original.lifetime <= params.dt;
            assert_eq!(particle.alive, lived && !died, "slot {slot}");
            assert_eq!(particle.particle_id, original.particle_id);
            assert_eq!(particle.emitter_id, original.emitter_id);
            assert_eq!(particle.ribbon_id, original.ribbon_id);
            if spawned {
                assert_eq!(particle.birth_sequence, (1u64 << 32) - 1 + accepted);
                assert_eq!(particle.topology_flags, 1);
                accepted += 1;
            } else {
                assert_eq!(particle.birth_sequence, original.birth_sequence);
            }
            if particle.alive {
                expected_active.push(slot as u32);
                assert!((particle.position[1] - 0.1).abs() < 1e-6);
            }
            for (kind, emitted) in [spawned, died, lived && !died, lived && !died]
                .into_iter()
                .enumerate()
            {
                if emitted {
                    expected_events.push(GpuEventRecord {
                        payload: if kind == 0 {
                            [
                                params.spawn_position[0],
                                params.spawn_position[1],
                                params.spawn_position[2],
                                0.0,
                            ]
                        } else {
                            [
                                particle.position[0],
                                particle.position[1],
                                particle.position[2],
                                particle.age,
                            ]
                        },
                        kind: kind as u32,
                        particle_index: slot as u32,
                    });
                }
            }
        }
        assert_eq!(accepted, u64::from(params.spawn_count));
        assert_eq!(output.control[1], params.spawn_count);
        assert_eq!(output.control[2] as usize, expected_active.len());
        assert_eq!(output.active_indices, expected_active);
        let retained = expected_events.len().min(event_capacity as usize);
        let selected = &expected_events[..retained];
        assert_eq!(output.source_events.as_slice(), selected);
        let expected_compact = (0..4)
            .flat_map(|kind| {
                selected
                    .iter()
                    .copied()
                    .filter(move |event| event.kind == kind)
            })
            .collect::<Vec<_>>();
        assert_eq!(output.compact_events, expected_compact);
        assert_eq!(output.control[0] as usize, expected_events.len());
        assert_eq!(output.control[7] as usize, expected_events.len() - retained);
        assert_eq!(output.control[8] as usize, retained);
        let bytes = deterministic_read_full_state(&stage, &queue);
        assert!(bytes[2][expected_active.len() * 4..]
            .iter()
            .all(|&byte| byte == 0));
        assert!(bytes[4][retained * GPU_EVENT_STRIDE as usize..]
            .iter()
            .all(|&byte| byte == 0));
        let cursors = read_u32s(&bytes[5]);
        for kind in 0..4usize {
            assert_eq!(
                output.control[3 + kind] as usize,
                expected_events
                    .iter()
                    .filter(|event| event.kind == kind as u32)
                    .count()
            );
            let selected_count = selected
                .iter()
                .filter(|event| event.kind == kind as u32)
                .count();
            assert_eq!(cursors[kind] as usize, selected_count);
            let start =
                (kind * event_capacity as usize + selected_count) * GPU_EVENT_STRIDE as usize;
            let end = (kind + 1) * event_capacity as usize * GPU_EVENT_STRIDE as usize;
            assert!(bytes[3][start..end].iter().all(|&byte| byte == 0));
        }
        stage.destroy(&device);
    }
}

#[test]
fn physical_gpu_deterministic_full_state_replay_rebuilds_scratch_after_repeated_restore() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_))
            if !require_hardware_gpu() =>
        {
            return
        }
        Err(error) => panic!("physical GPU required for deterministic replay: {error}"),
    };
    let capacity = 4097;
    let events = 257;
    let baseline = GpuSimulationStage::new(&device, capacity, events).unwrap();
    baseline.initialize_particles(&queue, &deterministic_scan_pool(capacity));
    let mut restored: Option<GpuSimulationStage> = None;
    let forces = [ForceEntry::new(Force::Gravity {
        acceleration: Vec3::new(0.0, -1.0, 0.0),
    })];
    let colliders = [Collider::HalfSpace(Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        d: 0.0,
    })];
    for (frame, spawn_count) in [130, 3, 211, 19, 0, 257, 11, 0].into_iter().enumerate() {
        let params = GpuSimulationParams {
            dt: if frame == 7 { 0.0 } else { 0.125 },
            spawn_count,
            spawn_position: [frame as f32 + 2.0, 0.05, 0.0],
            spawn_lifetime: if frame % 2 == 0 { 0.25 } else { 0.5 },
            condition_enabled: frame % 3 != 1 && frame != 7,
            ..GpuSimulationParams::default()
        };
        let frame_forces = if frame == 7 { &[][..] } else { &forces[..] };
        let frame_colliders = if frame % 2 == 0 {
            &colliders[..]
        } else {
            &[][..]
        };
        baseline.upload_inputs(&queue, frame_forces, frame_colliders, params);
        queue.submit(&[baseline.encode()]);
        let expected = deterministic_read_full_state(&baseline, &queue);
        if let Some(stage) = &restored {
            stage.upload_inputs(&queue, frame_forces, frame_colliders, params);
            // Alternate real graph execution and the standalone encoder. Both
            // must preserve all bytes, including unused output tails and birth
            // allocator words, not just sorted event/particle prefixes.
            let recorded = if frame % 2 == 0 {
                let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(1, 1));
                stage.append_to_graph(&mut graph).unwrap();
                let packet = graph.record(&device).unwrap();
                queue.submit(core::slice::from_ref(packet.commands()));
                Some(packet)
            } else {
                queue.submit(&[stage.encode()]);
                None
            };
            let actual = deterministic_read_full_state(stage, &queue);
            for (buffer_index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual, expected,
                    "frame {frame}, persistent buffer {buffer_index}"
                );
            }
            if let Some(packet) = recorded {
                packet.release(&device); // Blocking readback established completion.
            }
        }
        if frame == 2 || frame == 5 {
            if let Some(previous) = restored.take() {
                previous.destroy(&device);
            }
            let stage = GpuSimulationStage::new(&device, capacity, events).unwrap();
            // Deliberately produce unrelated scratch before restoring. The
            // replay may rely on neither zero-init nor old hierarchy contents.
            let unrelated =
                vec![GpuParticle::live([0.0; 3], [0.0; 3], 0.0, 0.0, 0, 0); capacity as usize];
            stage.initialize_particles(&queue, &unrelated);
            stage.upload_inputs(
                &queue,
                &[],
                &[],
                GpuSimulationParams {
                    dt: 0.0,
                    ..GpuSimulationParams::default()
                },
            );
            queue.submit(&[stage.encode()]);
            let _ = deterministic_read_full_state(&stage, &queue);
            for ((buffer, size), saved) in deterministic_persistent_buffers(&stage)
                .into_iter()
                .zip(&expected)
            {
                assert_eq!(saved.len() as u64, size);
                queue.write_buffer(buffer, 0, saved);
            }
            assert_eq!(deterministic_read_full_state(&stage, &queue), expected);
            restored = Some(stage);
        }
        if frame == 7 {
            assert!(expected[3]
                .iter()
                .chain(&expected[4])
                .chain(&expected[5])
                .all(|&byte| byte == 0));
        }
    }
    if let Some(stage) = restored {
        stage.destroy(&device);
    }
    baseline.destroy(&device);
}

#[test]
fn shader_has_all_recorded_entry_points_and_no_placeholder_tokens() {
    let shader = include_str!("shaders/particle_sim_stages.wgsl");
    for entry in ["reset", "spawn", "simulate", "compact", "event_scatter"] {
        assert!(shader.contains(&format!("fn {entry}(")), "missing {entry}");
    }
    assert!(!shader.contains("TODO"));
    assert!(!shader.contains("placeholder"));
}

#[test]
fn particle_wgsl_shaders_parse_and_validate_without_a_gpu() {
    let shaders = [
        (
            "particle_renderer_args.wgsl",
            include_str!("shaders/particle_renderer_args.wgsl"),
        ),
        (
            "particle_renderer_auxiliary.wgsl",
            include_str!("shaders/particle_renderer_auxiliary.wgsl"),
        ),
        (
            "particle_renderer_compact.wgsl",
            include_str!("shaders/particle_renderer_compact.wgsl"),
        ),
        (
            "particle_renderer_cull.wgsl",
            include_str!("shaders/particle_renderer_cull.wgsl"),
        ),
        (
            "particle_renderer_sort.wgsl",
            include_str!("shaders/particle_renderer_sort.wgsl"),
        ),
        (
            "particle_renderer_surface.wgsl",
            include_str!("shaders/particle_renderer_surface.wgsl"),
        ),
        (
            "particle_sim_stages.wgsl",
            include_str!("shaders/particle_sim_stages.wgsl"),
        ),
    ];

    for (name, source) in shaders {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| {
            panic!(
                "{name} WGSL parse failed:\n{}",
                error.emit_to_string(source)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name} WGSL validation failed: {error:?}"));
    }
}

#[test]
fn physical_gpu_executes_force_lifetime_collision_spawn_and_event_compaction() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED particle simulation GPU test: no adapter");
            return;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 requires a physical GPU: {evidence}"
            );
            eprintln!("SKIPPED particle simulation GPU test: software/virtual adapter");
            return;
        }
        Err(HardwareDeviceError::Device(error)) => panic!("GPU device creation failed: {error}"),
    };

    let stage = GpuSimulationStage::new(&device, 4, 16).expect("simulation resources");
    let pool = [
        GpuParticle::live([0.0, 0.05, 0.0], [0.0, -1.0, 0.0], 2.0, 0.1, 10, 0),
        GpuParticle::live([0.0, 2.0, 0.0], [0.0; 3], 0.05, 0.0, 11, 0),
        GpuParticle::dead(12),
        GpuParticle::dead(13),
    ];
    let forces = [ForceEntry::new(Force::Gravity {
        acceleration: Vec3::new(0.0, -1.0, 0.0),
    })];
    let colliders = [Collider::HalfSpace(Plane {
        normal: Vec3::new(0.0, 1.0, 0.0),
        d: 0.0,
    })];
    stage.initialize_particles(&queue, &pool);
    stage.upload_inputs(
        &queue,
        &forces,
        &colliders,
        GpuSimulationParams {
            dt: 0.1,
            restitution: 1.0,
            spawn_count: 1,
            spawn_position: [3.0, 1.0, 0.0],
            spawn_velocity: [0.0; 3],
            spawn_lifetime: 1.0,
            condition_x: 2.0,
            condition_enabled: true,
            ..GpuSimulationParams::default()
        },
    );
    let output = stage.run(&queue).expect("GPU simulation readback");
    assert_eq!(output.particles.len(), 4);
    assert!(
        output.particles[0].position[1] >= output.particles[0].radius - 1.0e-5,
        "half-space contact did not push the particle out: {:?}",
        output.particles[0]
    );
    assert!(output.particles[0].velocity[1] > 0.0);
    assert!(!output.particles[1].alive);
    assert_eq!(output.active_indices.len(), 2);
    assert!(output.particles[2].alive || output.particles[3].alive);
    assert!(output.control[4] >= 1, "death event should be counted");
    assert!(output.control[5] >= 1, "collision event should be counted");
    assert!(output.control[3] >= 1, "spawn event should be counted");
    assert!(output.control[6] >= 1, "condition event should be counted");
    assert_eq!(output.compact_events.len(), output.control[8] as usize);
    for kind in 0..4 {
        assert!(output.compact_events.iter().any(|event| event.kind == kind));
    }
    stage.destroy(&device);
}

#[test]
fn physical_gpu_integrators_match_cpu_reference() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED particle CPU/GPU parity test: no adapter");
            return;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 requires a physical GPU: {evidence}"
            );
            eprintln!("SKIPPED particle CPU/GPU parity test: software/virtual adapter");
            return;
        }
        Err(HardwareDeviceError::Device(error)) => panic!("GPU device creation failed: {error}"),
    };

    let initial = [
        GpuParticle::live([1.25, -0.5, 2.0], [3.0, -1.5, 0.25], 10.0, 0.0, 101, 7),
        GpuParticle::live([-4.0, 8.0, 0.125], [-0.75, 2.5, -1.0], 10.0, 0.0, 102, 9),
    ];
    let mut forces = ForceField::new();
    forces
        .add(Force::Gravity {
            acceleration: Vec3::new(0.375, -9.25, 1.125),
        })
        .add(Force::SpringDamper {
            anchor: Vec3::new(0.5, 1.0, -0.75),
            stiffness: 0.625,
            damping: 0.125,
        });
    let dt = 1.0 / 37.0;

    for integrator in [
        IntegratorKind::SemiImplicitEuler,
        IntegratorKind::Verlet,
        IntegratorKind::Rk2,
    ] {
        let stage = GpuSimulationStage::new(&device, initial.len() as u32, 8)
            .expect("simulation resources");
        stage.initialize_particles(&queue, &initial);
        stage.upload_inputs(
            &queue,
            forces.entries(),
            &[],
            GpuSimulationParams {
                dt,
                integrator,
                ..GpuSimulationParams::default()
            },
        );

        let mut reference = initial.map(|particle| {
            Kinematics::new(
                Vec3::new(
                    particle.position[0],
                    particle.position[1],
                    particle.position[2],
                ),
                Vec3::new(
                    particle.velocity[0],
                    particle.velocity[1],
                    particle.velocity[2],
                ),
            )
        });
        // Advance the resident pool repeatedly without a CPU snapshot upload.
        // A position/velocity-dependent force also checks RK2's midpoint sample.
        for state in &mut reference {
            *state = integrate(integrator, *state, dt, |p, v| forces.accumulate(p, v));
        }
        let mut output = stage.run(&queue).expect("GPU simulation readback");
        for _ in 1..8 {
            for state in &mut reference {
                *state = integrate(integrator, *state, dt, |p, v| forces.accumulate(p, v));
            }
            output = stage.run(&queue).expect("GPU simulation readback");
        }
        assert_eq!(output.particles.len(), initial.len());
        assert_eq!(output.active_indices.len(), initial.len());

        for (index, (input, actual)) in initial.iter().zip(&output.particles).enumerate() {
            let expected = reference[index];
            assert!(actual.alive, "{integrator:?} killed particle {index}");
            assert_eq!(actual.particle_id, input.particle_id);
            assert_eq!(actual.emitter_id, input.emitter_id);
            assert_vec3_close(
                actual.position,
                [
                    expected.position.x,
                    expected.position.y,
                    expected.position.z,
                ],
                integrator,
                index,
                "position",
            );
            assert_vec3_close(
                actual.velocity,
                [
                    expected.velocity.x,
                    expected.velocity.y,
                    expected.velocity.z,
                ],
                integrator,
                index,
                "velocity",
            );
            assert!(actual.age.is_finite());
            assert!((actual.age - 8.0 * dt).abs() <= 1.0e-6);
        }
        stage.destroy(&device);
    }
}

#[test]
fn physical_gpu_force_library_matches_cpu_reference() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED force-library parity: no hardware adapter");
            return;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(!require_hardware_gpu(), "physical GPU required: {evidence}");
            eprintln!("SKIPPED force-library parity: non-hardware adapter");
            return;
        }
        Err(HardwareDeviceError::Device(error)) => panic!("GPU device creation failed: {error}"),
    };
    let center = Vec3::new(0.25, -0.5, 0.125);
    let axis = Vec3::new(0.25, 2.0, -0.125);
    let gravity = Force::Gravity {
        acceleration: Vec3::new(0.125, -0.25, 0.5),
    };
    let dt = 1.0 / 256.0;
    let mut cases: Vec<(String, Vec<ForceEntry>, f32)> = Vec::new();
    let mut add = |label: &str, force: Force| {
        cases.push((label.into(), vec![ForceEntry::new(force)], dt));
    };
    add("gravity", gravity);
    add(
        "linear-drag",
        Force::LinearDrag {
            coefficient: 0.75,
            dt,
        },
    );
    add(
        "quadratic-drag",
        Force::QuadraticDrag { coefficient: 0.125 },
    );
    add(
        "wind",
        Force::Wind {
            velocity: center,
            coefficient: 0.75,
        },
    );
    add(
        "vortex",
        Force::Vortex {
            center,
            axis,
            strength: 0.25,
        },
    );
    add(
        "orbital",
        Force::Orbital {
            center,
            axis,
            target_radius: 1.5,
            tangential_strength: -0.25,
            radial_stiffness: 0.125,
        },
    );
    add(
        "gravity-well",
        Force::GravityWell {
            center,
            strength: 0.125,
            softening: 0.5,
        },
    );
    add(
        "near-center-well",
        Force::GravityWell {
            center: Vec3::ZERO,
            strength: 1.0e-9,
            softening: -1.0,
        },
    );
    add(
        "turbulence",
        Force::Turbulence {
            seed: 0xffff_fffd,
            frequency: 0.25,
            amplitude: 0.5,
            octaves: 4,
            frequency_multiplier: 2.0,
            amplitude_multiplier: 0.5,
            epsilon: 0.125,
        },
    );
    add(
        "zero-octaves",
        Force::Turbulence {
            seed: 7,
            frequency: 0.25,
            amplitude: 0.5,
            octaves: 0,
            frequency_multiplier: 2.0,
            amplitude_multiplier: 0.5,
            epsilon: 0.125,
        },
    );
    add(
        "spring",
        Force::SpringDamper {
            anchor: center,
            stiffness: 0.625,
            damping: 0.125,
        },
    );
    add(
        "clamped-spring",
        Force::SpringDamper {
            anchor: center,
            stiffness: -1.0,
            damping: -1.0,
        },
    );
    add(
        "negative-quadratic-drag",
        Force::QuadraticDrag { coefficient: -1.0 },
    );
    add(
        "zero-drag-dt",
        Force::LinearDrag {
            coefficient: 2.0,
            dt: 0.0,
        },
    );
    add(
        "negative-wind",
        Force::Wind {
            velocity: center,
            coefficient: -1.0,
        },
    );
    add(
        "degenerate-vortex",
        Force::Vortex {
            center,
            axis: Vec3::ZERO,
            strength: 0.25,
        },
    );
    add(
        "degenerate-orbit",
        Force::Orbital {
            center,
            axis: Vec3::ZERO,
            target_radius: 1.5,
            tangential_strength: 0.25,
            radial_stiffness: 0.125,
        },
    );
    add(
        "clamped-orbit",
        Force::Orbital {
            center,
            axis,
            target_radius: -1.0,
            tangential_strength: 0.25,
            radial_stiffness: -1.0,
        },
    );
    add(
        "sanitized-gravity",
        Force::Gravity {
            acceleration: Vec3::new(f32::NAN, -0.25, f32::INFINITY),
        },
    );
    add(
        "sanitized-wind",
        Force::Wind {
            velocity: Vec3::new(f32::NAN, 0.25, f32::INFINITY),
            coefficient: 0.5,
        },
    );
    for falloff in [
        Falloff::Constant,
        Falloff::Linear,
        Falloff::Smoothstep,
        Falloff::InverseSquare,
    ] {
        add(
            &format!("point-{falloff:?}"),
            Force::PointAttractor {
                point: center,
                strength: -0.5,
                radius: 4.0,
                softening: 0.125,
                falloff,
            },
        );
        add(
            &format!("line-{falloff:?}"),
            Force::LineAttractor {
                point: center,
                direction: axis,
                strength: 0.5,
                radius: 4.0,
                softening: 0.125,
                falloff,
            },
        );
        add(
            &format!("radial-{falloff:?}"),
            Force::Radial {
                center,
                strength: 0.5,
                radius: 4.0,
                softening: 0.125,
                falloff,
            },
        );
    }
    add(
        "degenerate-line",
        Force::LineAttractor {
            point: center,
            direction: Vec3::ZERO,
            strength: 0.5,
            radius: 0.0,
            softening: -1.0,
            falloff: Falloff::Constant,
        },
    );
    add(
        "unbounded-point",
        Force::PointAttractor {
            point: center,
            strength: 0.5,
            radius: -1.0,
            softening: f32::NAN,
            falloff: Falloff::Linear,
        },
    );
    cases.push((
        "tiny-drag-dt".into(),
        vec![ForceEntry::new(Force::LinearDrag {
            coefficient: 2.0e6,
            dt: 1.0e-8,
        })],
        1.0e-8,
    ));
    cases.push((
        "weighted-gates".into(),
        vec![
            ForceEntry::new(gravity)
                .with_weight(0.375)
                .with_gate(Vec3::ZERO, 4.0),
            ForceEntry::new(gravity).with_gate(Vec3::ZERO, 0.25),
            ForceEntry::new(gravity).with_enabled(false),
            ForceEntry::new(gravity).with_weight(-1.0),
            ForceEntry::new(gravity).with_weight(f32::NAN),
            ForceEntry::new(gravity).with_gate(Vec3::new(f32::NAN, 0.0, 0.0), 0.0),
            ForceEntry::new(gravity).with_gate(Vec3::ZERO, f32::INFINITY),
            ForceEntry::new(gravity).with_gate(Vec3::ZERO, f32::NAN),
        ],
        dt,
    ));
    cases.push((
        "invalid-entry-preserves-valid-sum".into(),
        vec![
            ForceEntry::new(gravity),
            ForceEntry::new(Force::SpringDamper {
                anchor: Vec3::new(f32::MAX, 0.0, 0.0),
                stiffness: f32::MAX,
                damping: 0.0,
            }),
            ForceEntry::new(Force::Vortex {
                center,
                axis,
                strength: f32::INFINITY,
            }),
            ForceEntry::new(gravity).with_weight(0.5),
        ],
        dt,
    ));

    let initial = [
        GpuParticle::live([1.25, -0.5, 2.0], [0.75, -0.25, 0.125], 10.0, 0.0, 101, 7),
        GpuParticle::live([-4.0, 8.0, 0.125], [-0.5, 0.125, -0.75], 10.0, 0.0, 102, 9),
        GpuParticle::live([1.0e-4, 0.0, 0.0], [0.0; 3], 10.0, 0.0, 103, 7),
        GpuParticle::live([0.25, -0.5, 0.125], [0.0; 3], 10.0, 0.0, 104, 9),
    ];
    let stage =
        GpuSimulationStage::new(&device, initial.len() as u32, 16).expect("simulation resources");
    for (label, entries, step_dt) in cases {
        let mut field = ForceField::new();
        for entry in entries {
            field.push(entry);
        }
        for integrator in [
            IntegratorKind::SemiImplicitEuler,
            IntegratorKind::Verlet,
            IntegratorKind::Rk2,
        ] {
            stage.initialize_particles(&queue, &initial);
            stage.upload_inputs(
                &queue,
                field.entries(),
                &[],
                GpuSimulationParams {
                    dt: step_dt,
                    integrator,
                    ..Default::default()
                },
            );
            let mut reference = initial.map(|p| {
                Kinematics::new(
                    Vec3::new(p.position[0], p.position[1], p.position[2]),
                    Vec3::new(p.velocity[0], p.velocity[1], p.velocity[2]),
                )
            });
            for _ in 0..3 {
                for state in &mut reference {
                    *state = integrate(integrator, *state, step_dt, |p, v| field.accumulate(p, v));
                }
                let actual = stage.run(&queue).expect("GPU simulation readback");
                assert_eq!(
                    actual.active_indices.len(),
                    initial.len(),
                    "{label} {integrator:?}"
                );
                for (index, (expected, actual)) in
                    reference.iter().zip(&actual.particles).enumerate()
                {
                    assert_eq!(actual.particle_id, initial[index].particle_id);
                    assert_eq!(actual.emitter_id, initial[index].emitter_id);
                    assert_vec3_close(
                        actual.position,
                        [
                            expected.position.x,
                            expected.position.y,
                            expected.position.z,
                        ],
                        integrator,
                        index,
                        &format!("{label} position"),
                    );
                    assert_vec3_close(
                        actual.velocity,
                        [
                            expected.velocity.x,
                            expected.velocity.y,
                            expected.velocity.z,
                        ],
                        integrator,
                        index,
                        &format!("{label} velocity"),
                    );
                }
            }
        }
    }
    stage.destroy(&device);
}

#[test]
fn physical_gpu_collision_library_matches_cpu_reference() {
    let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
        Ok(pair) => pair,
        Err(HardwareDeviceError::NoAdapter | HardwareDeviceError::NonHardware(_)) => {
            assert!(
                !require_hardware_gpu(),
                "physical GPU required for collision parity"
            );
            eprintln!("SKIPPED collision parity: no hardware adapter");
            return;
        }
        Err(HardwareDeviceError::Device(error)) => panic!("GPU device creation failed: {error}"),
    };
    let plane = |normal, d| Collider::HalfSpace(Plane::new(normal, d));
    let sphere = |center, radius| Collider::Sphere(Sphere { center, radius });
    let capsule = |a, b, radius| Collider::Capsule(Capsule { a, b, radius });
    let sdf = |gradient, distance| Collider::Sdf(SdfSample { gradient, distance });
    let aabb = |min, max| Collider::Box(Aabb { min, max });
    let x = Vec3::new(1.0, 0.0, 0.0);
    let y = Vec3::new(0.0, 1.0, 0.0);
    let invalid = Vec3::new(f32::NAN, 0.0, f32::INFINITY);
    let mut cases = vec![
        ("unit-plane", vec![plane(y, 0.0)]),
        ("non-unit-offset-plane", vec![plane(y.scale(4.0), -2.0)]),
        (
            "oblique-plane",
            vec![plane(Vec3::new(2.0, 3.0, -1.0), 0.25)],
        ),
        ("degenerate-plane", vec![plane(Vec3::ZERO, -2.0)]),
        (
            "invalid-plane",
            vec![plane(invalid, 0.0), plane(y, f32::NAN)],
        ),
        ("overflow-plane", vec![plane(Vec3::splat(f32::MAX), 0.0)]),
        ("sphere", vec![sphere(Vec3::ZERO, 1.0)]),
        ("negative-sphere-radius", vec![sphere(Vec3::ZERO, -1.0)]),
        (
            "invalid-sphere",
            vec![sphere(invalid, 1.0), sphere(Vec3::ZERO, f32::INFINITY)],
        ),
        ("box", vec![aabb(Vec3::splat(-1.0), Vec3::splat(1.0))]),
        ("degenerate-box", vec![aabb(Vec3::ZERO, Vec3::ZERO)]),
        (
            "invalid-box",
            vec![
                aabb(Vec3::splat(1.0), Vec3::splat(-1.0)),
                aabb(invalid, Vec3::splat(1.0)),
            ],
        ),
        ("capsule", vec![capsule(x.scale(-1.0), x, 0.5)]),
        (
            "degenerate-capsule",
            vec![capsule(Vec3::ZERO, Vec3::ZERO, 0.5)],
        ),
        (
            "tiny-capsule",
            vec![capsule(Vec3::ZERO, x.scale(0.5e-6), 0.5)],
        ),
        (
            "negative-capsule-radius",
            vec![capsule(x.scale(-1.0), x, -0.5)],
        ),
        (
            "invalid-capsule",
            vec![capsule(invalid, x, 1.0), capsule(x, y, f32::NAN)],
        ),
        ("sdf", vec![sdf(Vec3::new(2.0, 3.0, -1.0), -0.25)]),
        ("zero-gradient-sdf", vec![sdf(Vec3::ZERO, -0.25)]),
        (
            "invalid-sdf",
            vec![sdf(invalid, -0.25), sdf(y, f32::INFINITY)],
        ),
        ("empty", vec![]),
    ];
    let mut equal = vec![plane(x, 0.0), plane(y, 0.0)];
    cases.push(("equal-depth-xy", equal.clone()));
    equal.reverse();
    cases.push(("equal-depth-yx", equal));
    cases.push(("shallow-positive-contact", vec![sdf(y, -0.25e-6)]));
    cases.push((
        "mixed-deepest",
        vec![plane(y, 0.0), sphere(Vec3::ZERO, 0.25), sdf(x, -0.5)],
    ));

    let positions = [
        [0.0; 3],
        [0.125, -0.25, 0.5],
        [1.125, 0.25, -0.125],
        [0.25, 1.125, -0.5],
        [1.125, 1.125, 0.0],
        [3.0, 4.0, -2.0],
        [-0.75, -0.5, -0.25],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [f32::NAN, -0.25, f32::INFINITY],
        [0.0, -0.25, 0.0],
    ];
    let mut initial: Vec<_> = positions
        .into_iter()
        .enumerate()
        .map(|(i, pos)| {
            let velocity = if i % 2 == 0 {
                [0.5, -2.0, 0.125]
            } else {
                [-0.25, 1.0, -0.5]
            };
            GpuParticle::live(pos, velocity, 10.0, 0.25, i as u32 + 1, 7)
        })
        .collect();
    initial[8].radius = -1.0;
    initial[9].radius = f32::NAN;
    initial[10].radius = f32::INFINITY;
    initial[11].radius = 0.0;
    initial[13].velocity = [f32::NAN, -2.0, f32::INFINITY];
    let stage =
        GpuSimulationStage::new(&device, initial.len() as u32, 64).expect("simulation resources");
    for (label, colliders) in cases {
        for (restitution, friction) in [(0.625, 0.25), (2.0, -1.0), (f32::NAN, f32::INFINITY)] {
            stage.initialize_particles(&queue, &initial);
            stage.upload_inputs(
                &queue,
                &[],
                &colliders,
                GpuSimulationParams {
                    dt: 0.0,
                    restitution,
                    friction,
                    ..Default::default()
                },
            );
            let mut reference: Vec<_> = initial
                .iter()
                .map(|p| {
                    ParticleState::new(
                        Vec3::new(p.position[0], p.position[1], p.position[2]),
                        Vec3::new(p.velocity[0], p.velocity[1], p.velocity[2]),
                        p.radius,
                    )
                })
                .collect();
            for frame in 0..3 {
                let entering_states = reference.clone();
                let mut hits = Vec::new();
                for (i, state) in reference.iter_mut().enumerate() {
                    let response = resolve_particle_collision(
                        *state,
                        &colliders,
                        ResponseParams {
                            restitution,
                            friction,
                        },
                    );
                    state.pos = response.new_pos;
                    state.vel = response.new_vel;
                    if response.hit {
                        hits.push(i as u32);
                    }
                }
                let actual = stage.run(&queue).expect("GPU simulation readback");
                assert_eq!(actual.active_indices.len(), initial.len(), "{label}");
                let mut event_indices: Vec<_> = actual
                    .compact_events
                    .iter()
                    .filter(|e| e.kind == 2)
                    .map(|e| e.particle_index)
                    .collect();
                event_indices.sort_unstable();
                assert!(event_indices.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(event_indices
                    .iter()
                    .all(|&index| index < initial.len() as u32));
                for (i, state) in entering_states.iter().enumerate() {
                    let gpu_hit = event_indices.binary_search(&(i as u32)).is_ok();
                    let cpu_hit = hits.binary_search(&(i as u32)).is_ok();
                    assert!(
                        gpu_hit == cpu_hit
                            || (frame > 0 && collision_event_on_roundoff_boundary(*state, &colliders)),
                        "{label} frame {frame} particle {i} collision event GPU={gpu_hit} CPU={cpu_hit}"
                    );
                }
                for (i, (expected, actual)) in reference.iter().zip(&actual.particles).enumerate() {
                    assert_eq!(actual.particle_id, initial[i].particle_id);
                    assert_eq!(actual.emitter_id, initial[i].emitter_id);
                    assert_vec3_close(
                        actual.position,
                        [expected.pos.x, expected.pos.y, expected.pos.z],
                        IntegratorKind::SemiImplicitEuler,
                        i,
                        &format!("{label} frame {frame} position"),
                    );
                    assert_vec3_close(
                        actual.velocity,
                        [expected.vel.x, expected.vel.y, expected.vel.z],
                        IntegratorKind::SemiImplicitEuler,
                        i,
                        &format!("{label} frame {frame} velocity"),
                    );
                }
            }
        }
    }
    stage.destroy(&device);
}

// Repeated push-outs can leave a particle a few ulps either side of a surface.
// This only classifies the event bit, never relaxes position/velocity checks or
// first-frame event checks. A deeper contact anywhere in the batch prevents the
// exception. The budget covers the short f32 distance/normal/push-out chain,
// scaled by both geometry and particle coordinates rather than a scene-unit
// epsilon. Invalid geometry is excluded using the same contract as detection.
fn collision_event_on_roundoff_boundary(state: ParticleState, colliders: &[Collider]) -> bool {
    fn finite(v: Vec3) -> bool {
        v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
    }
    fn magnitude(v: Vec3) -> f32 {
        v.x.abs().max(v.y.abs()).max(v.z.abs())
    }
    if !finite(state.pos) {
        return false;
    }
    let radius = if state.radius.is_finite() {
        state.radius.max(0.0)
    } else {
        0.0
    };
    let mut nearest = f32::INFINITY;
    for &collider in colliders {
        let (distance, geometry_scale) = match collider {
            Collider::HalfSpace(plane) => {
                let length = plane.normal.length();
                if !finite(plane.normal)
                    || !plane.d.is_finite()
                    || !length.is_finite()
                    || length <= 1e-6
                {
                    continue;
                }
                let d = plane.d / length;
                (plane.normal.scale(1.0 / length).dot(state.pos) + d, d.abs())
            }
            Collider::Sphere(sphere) => (
                sd_sphere(sphere, state.pos),
                magnitude(sphere.center).max(sphere.radius.abs()),
            ),
            Collider::Capsule(capsule) => (
                sd_capsule(capsule, state.pos),
                magnitude(capsule.a)
                    .max(magnitude(capsule.b))
                    .max(capsule.radius.abs()),
            ),
            Collider::Box(bounds) => (
                sd_aabb(bounds, state.pos),
                magnitude(bounds.min).max(magnitude(bounds.max)),
            ),
            Collider::Sdf(sample) => {
                if !sample.distance.is_finite() || !finite(sample.gradient) {
                    continue;
                }
                (sample.distance, sample.distance.abs())
            }
        };
        if !distance.is_finite() {
            continue;
        }
        let scale = magnitude(state.pos)
            .max(radius)
            .max(geometry_scale)
            .max(1.0);
        let roundoff = 32.0 * f32::EPSILON * scale;
        nearest = nearest.min((distance - radius) / roundoff);
    }
    nearest.abs() <= 1.0
}

#[test]
fn collision_event_roundoff_band_rejects_deep_and_separated_contacts() {
    let floor = Collider::HalfSpace(Plane::new(Vec3::new(0.0, 1.0, 0.0), 0.0));
    let state = ParticleState::new(Vec3::ZERO, Vec3::ZERO, 0.0);
    assert!(collision_event_on_roundoff_boundary(state, &[floor]));
    for y in [-0.01, 0.01] {
        assert!(!collision_event_on_roundoff_boundary(
            ParticleState {
                pos: Vec3::new(0.0, y, 0.0),
                ..state
            },
            &[floor]
        ));
    }
    let deep = Collider::Sdf(SdfSample {
        distance: -0.25,
        gradient: Vec3::new(0.0, 1.0, 0.0),
    });
    assert!(!collision_event_on_roundoff_boundary(state, &[floor, deep]));
    assert!(!collision_event_on_roundoff_boundary(state, &[]));
    assert!(!collision_event_on_roundoff_boundary(
        state,
        &[Collider::HalfSpace(Plane::new(Vec3::ZERO, 0.0))]
    ));
    assert!(!collision_event_on_roundoff_boundary(
        ParticleState {
            pos: Vec3::splat(f32::NAN),
            ..state
        },
        &[floor]
    ));
}

fn assert_vec3_close(
    actual: [f32; 3],
    expected: [f32; 3],
    integrator: IntegratorKind,
    particle: usize,
    field: &str,
) {
    for axis in 0..3 {
        assert!(actual[axis].is_finite(), "{field}[{axis}] is not finite");
        let scale = expected[axis].abs().max(1.0);
        let tolerance = 2.0e-5 * scale;
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "{integrator:?} particle {particle} {field}[{axis}] mismatch: GPU={} CPU={} tolerance={tolerance}",
            actual[axis],
            expected[axis],
        );
    }
}
