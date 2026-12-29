//! Cross-output ownership/queue-order regressions. Null verifies commands and
//! physical identities, not execution of particle shader arithmetic.

use super::*;
use crate::surface_views::{extract_surface_views, ExtractedSurfaceViews, SurfaceView};
use crate::visibility::{PrismCamera, PrismFrustum};
use prism_ecs::prelude::Entity;
use prism_math::{Frustum, Mat4, Plane, Vec3};
use prism_render_driver::{Extent3d, Limits, Pass, RenderCommand, TextureFormat};
use prism_render_driver_null::{NullDevice, NullQueue};
use prism_render_graph::{CompileError, PassFlags, SizeClass, TextureDesc};
use prism_transform::GlobalTransform;

// Presentation uses the same real extraction fixture rather than inventing a
// headless particle fallback or accessing production camera internals.
pub(crate) fn native_fixture(
    device: Arc<NullDevice>,
    queue: &NullQueue,
    generation: u64,
) -> (
    ParticleGpuState,
    ParticleGpuSimulationInputs,
    Vec<SurfaceView>,
) {
    let (mut app, mut render) = super::simulation_input_tests::routed_simulation_app();
    for rect in [[3, 2, 8, 6], [7, 4, 6, 4]] {
        app.world_mut().spawn((
            PrismCamera::new(Mat4::IDENTITY, rect),
            PrismFrustum(Frustum::from_planes([
                Plane::new(Vec3::X, 10.0),
                Plane::new(-Vec3::X, 10.0),
                Plane::new(Vec3::Y, 10.0),
                Plane::new(-Vec3::Y, 10.0),
                Plane::new(Vec3::Z, 10.0),
                Plane::new(Vec3::ZERO, 1.0),
            ])),
            GlobalTransform::default(),
        ));
    }
    extract_surface_views(app.world_mut(), &mut render);
    extract_particle_views(app.world_mut(), &mut render);
    let mut surfaces: Vec<_> = render
        .resource::<ExtractedSurfaceViews>()
        .iter()
        .cloned()
        .collect();
    surfaces.sort_by_key(|surface| (surface.camera.index(), surface.camera.generation()));
    let mut inputs = render
        .remove_resource::<ParticleGpuSimulationInputs>()
        .unwrap();
    let mut state = ParticleGpuState::new(device.as_ref(), device.clone(), generation, 4).unwrap();
    let mut native = NativeParticleViews::default();
    native.requested = render.remove_resource::<ExtractedParticleViews>().unwrap();
    state.native_views = Some(native);
    state
        .prepare_gpu_snapshot(queue, &RenderAppConfig::default(), &mut inputs, 1)
        .unwrap();
    assert!(
        state.fabric_gpu_frame().is_none(),
        "native mode has no fallback"
    );
    assert_eq!(state.fabric_gpu_views().count(), 2);
    (state, inputs, surfaces)
}

fn fixture() -> (
    ParticleGpuState,
    ParticleGpuSimulationInputs,
    NullDevice,
    NullQueue,
    [Entity; 2],
) {
    let (device, queue) = super::simulation_input_tests::particle_device(Limits::desktop());
    let (state, inputs, surfaces) = native_fixture(Arc::new(device.clone()), &queue, 1);
    (
        state,
        inputs,
        device,
        queue,
        [surfaces[0].camera, surfaces[1].camera],
    )
}

fn view_graph() -> (RenderGraph, TextureHandle, TextureHandle) {
    let mut graph = RenderGraph::new(Extent3d::new_2d(8, 6));
    let mut targets = None;
    graph.add_raster_pass("multiview clear", PassFlags::SIDE_EFFECT, |b| {
        let color = b.create_texture(
            "color",
            TextureDesc::color(TextureFormat::Rgba16Float).with_size(SizeClass::absolute_2d(8, 6)),
        );
        let depth = b.create_texture(
            "depth",
            TextureDesc::depth(TextureFormat::Depth32Float).with_size(SizeClass::absolute_2d(8, 6)),
        );
        targets = Some((b.color_attachment(color), b.depth_attachment(depth)));
        |_| {}
    });
    let (color, depth) = targets.unwrap();
    (graph, color, depth)
}

fn append_views(state: &ParticleGpuState, cameras: [Entity; 2]) -> RenderGraph {
    let (mut graph, color, depth) = view_graph();
    let (color, depth) = state
        .append_view_gpu_to_graph(cameras[0], &mut graph, color, depth)
        .unwrap();
    let key = Arc::as_ptr(&state.core_lease) as usize;
    let shared = graph.blackboard().get::<ParticleGraphBridges>().unwrap().0[&key].clone();
    state
        .append_view_gpu_to_graph(cameras[1], &mut graph, color, depth)
        .unwrap();
    let bridges = &graph.blackboard().get::<ParticleGraphBridges>().unwrap().0;
    assert_eq!(bridges.len(), 1);
    assert_eq!(bridges[&key].renderer_input, shared.renderer_input);
    assert_eq!(
        bridges[&key].renderer_input_count,
        shared.renderer_input_count
    );
    assert_eq!(
        bridges[&key].emitter_route_table,
        shared.emitter_route_table
    );
    graph
}

fn assert_bridge_count(recorded: &prism_render_graph::RecordedGraph, count: usize) {
    for expected in [
        "particle-simulation-renderer-bridge-clear",
        "particle-simulation-renderer-bridge-scatter",
    ] {
        assert_eq!(recorded.commands().passes.iter().filter(|pass| {
            matches!(pass, Pass::Compute { label, .. } if label.as_deref() == Some(expected))
        }).count(), count, "{expected}");
    }
    if count == 0 {
        assert!(
            !recorded.commands().passes.iter().any(|pass| {
                matches!(pass, Pass::Compute { label: Some(label), .. }
                if label.starts_with("particle-simulation-renderer-bridge-"))
            }),
            "consumer graphs must not rerun any bridge phase"
        );
    }
    assert!(
        !recorded.commands().passes.iter().any(|pass| {
            matches!(pass, Pass::Compute { label: Some(label), .. }
            if label.strip_prefix("particle-simulation-").is_some_and(|suffix|
                suffix.starts_with(|ch: char| ch.is_ascii_digit())))
        }),
        "presentation must not resubmit simulation"
    );
}

#[test]
fn cross_output_reuses_exact_resident_buffers_only_after_actual_submit() {
    let (state, _, device, queue, cameras) = fixture();
    let graph = append_views(&state, cameras);
    let lease = state.graph_output_lease(&graph).unwrap();
    assert!(!lease.confirm_submitted());
    let producer = graph.record(&device).unwrap();
    assert_bridge_count(&producer, 1);
    assert!(!lease.confirm_submitted(), "record is not submit");
    let (mut rejected, color, depth) = view_graph();
    let passes = rejected.pass_count();
    assert!(matches!(
        state.append_view_gpu_to_graph(cameras[0], &mut rejected, color, depth),
        Err(ParticleGpuGraphError::PendingBridgeSubmission)
    ));
    assert_eq!(
        rejected.pass_count(),
        passes,
        "rejection must precede graph mutation"
    );
    drop(rejected);

    queue.submit(core::slice::from_ref(producer.commands()));
    producer.allocations().mark_submitted();
    assert!(lease.confirm_submitted());
    let mut consumer_graph = append_views(&state, cameras);
    assert!(state.graph_output_lease(&consumer_graph).is_none());
    let key = Arc::as_ptr(&state.core_lease) as usize;
    let bridges = &consumer_graph
        .blackboard()
        .get::<ParticleGraphBridges>()
        .unwrap()
        .0;
    assert_eq!(bridges.len(), 1, "both cameras share one SSA chain");
    let bridge = bridges[&key].clone();
    let seen = Arc::new(Mutex::new(None));
    let probe = seen.clone();
    consumer_graph.add_compute_pass("resident identity probe", PassFlags::SIDE_EFFECT, |b| {
        for buffer in [
            bridge.renderer_input,
            bridge.renderer_input_count,
            bridge.emitter_route_table,
        ] {
            b.read_storage_buffer(buffer);
        }
        move |context| {
            *probe.lock().unwrap() = Some([
                context.buffer(bridge.renderer_input),
                context.buffer(bridge.renderer_input_count),
                context.buffer(bridge.emitter_route_table),
            ]);
        }
    });
    let consumer = consumer_graph.record(&device).unwrap();
    assert_bridge_count(&consumer, 0);
    assert_eq!(
        seen.lock().unwrap().unwrap(),
        [
            state.gpu_renderer.input_buffer(),
            state.gpu_renderer.input_count_buffer(),
            state.gpu_bridge.emitter_route_table_buffer()
        ]
    );
    // No new aggregate renderer: camera-local material/work owners stay distinct.
    let views = &state.native_views.as_ref().unwrap().active;
    assert!(!Arc::ptr_eq(
        &views[&cameras[0]].renderer,
        &views[&cameras[1]].renderer
    ));
    let stages: Vec<_> = cameras
        .iter()
        .flat_map(|camera| views[camera].renderer.emitters())
        .collect();
    let expected_args: Vec<_> = stages.iter().map(|stage| stage.sprite_args()).collect();
    for (index, stage) in stages.iter().enumerate() {
        assert_eq!(stage.input_buffer(), state.gpu_renderer.input_buffer());
        assert_eq!(
            stage.input_count_buffer(),
            state.gpu_renderer.input_count_buffer()
        );
        let work = [
            stage.visible_indices(),
            stage.control(),
            stage.sprite_args(),
            stage.indexed_args(),
            stage.sorted_output(),
        ];
        for previous in &stages[..index] {
            let previous_work = [
                previous.visible_indices(),
                previous.control(),
                previous.sprite_args(),
                previous.indexed_args(),
                previous.sorted_output(),
            ];
            assert!(
                work.iter().all(|buffer| !previous_work.contains(buffer)),
                "camera/emitter work must not alias another consumer"
            );
        }
    }
    let mut producer_materials = Vec::new();
    for packet in [&producer, &consumer] {
        let mut draws = Vec::new();
        let mut materials = Vec::new();
        for pass in &packet.commands().passes {
            if let Pass::Render { commands, .. } = pass {
                for command in commands {
                    match command {
                        RenderCommand::DrawIndirect { buffer, .. } => draws.push(*buffer),
                        RenderCommand::SetBindGroup {
                            index: 0,
                            bind_group,
                            ..
                        } => {
                            materials.push(*bind_group);
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(
            draws, expected_args,
            "every output draws each local emitter, not the aggregate"
        );
        assert_eq!(materials.len(), expected_args.len());
        for (index, material) in materials.iter().enumerate() {
            assert!(
                !materials[..index].contains(material),
                "each camera/emitter has its own material binding"
            );
        }
        if producer_materials.is_empty() {
            producer_materials = materials;
        } else {
            assert_eq!(
                materials, producer_materials,
                "outputs retain the same local material owners"
            );
        }
    }
    let render_passes = |packet: &prism_render_graph::RecordedGraph| {
        packet
            .commands()
            .passes
            .iter()
            .filter(|pass| matches!(pass, Pass::Render { .. }))
            .count()
    };
    assert_eq!(render_passes(&producer), render_passes(&consumer));
    assert!(
        render_passes(&consumer) > 1,
        "both output graphs draw cameras"
    );
    queue.submit(core::slice::from_ref(consumer.commands()));
    consumer.allocations().mark_submitted();
    consumer.release(&device);
    producer.release(&device);
    state.destroy();
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn retired_producer_remembers_submit_without_caller_confirmation() {
    let (state, _, device, queue, cameras) = fixture();
    let graph = append_views(&state, cameras);
    let token = graph.submission_token();
    let lease = state.graph_output_lease(&graph).unwrap();
    let producer = graph.record(&device).unwrap();
    queue.submit(core::slice::from_ref(producer.commands()));
    producer.allocations().mark_submitted();
    producer.release(&device); // Fast synchronous retirement, before confirm.
    assert!(token.upgrade().is_none());
    assert!(lease.confirm_submitted());
    let consumer = append_views(&state, cameras).record(&device).unwrap();
    assert_bridge_count(&consumer, 0);
    consumer.release(&device);
    state.destroy();
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn cancelled_and_compile_failed_producers_expire_even_while_lease_is_held() {
    for compile_failure in [false, true] {
        let (mut state, mut inputs, device, queue, cameras) = fixture();
        let baseline = device.live_resource_count();
        let mut graph = append_views(&state, cameras);
        let token = graph.submission_token();
        let lease = state.graph_output_lease(&graph).unwrap();
        if compile_failure {
            graph.add_compute_pass("overflow", PassFlags::SIDE_EFFECT, |b| {
                let overflow =
                    b.create_buffer("overflow", BufferDesc::new(u64::MAX, BufferUsages::STORAGE));
                b.write_storage_buffer(overflow);
                |_| panic!("compile failure must not execute recorder")
            });
            assert!(matches!(
                graph.record(&device),
                Err(CompileError::MemoryOverflow)
            ));
        } else {
            drop(graph);
        }
        assert!(token.upgrade().is_none());
        assert!(!lease.confirm_submitted());
        assert_eq!(device.live_resource_count(), baseline);
        // Cancellation also permits a replacement producer in the SAME Prepare.
        let retry = append_views(&state, cameras).record(&device).unwrap();
        assert_bridge_count(&retry, 1);
        retry.release(&device);
        state
            .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 2)
            .unwrap();
        state.destroy();
        assert_eq!(device.live_resource_count(), 0);
    }
}

#[test]
fn unsubmitted_consumer_blocks_prepare_but_submit_does_not_wait_for_retirement() {
    let (mut state, mut inputs, device, queue, cameras) = fixture();
    let producer = append_views(&state, cameras).record(&device).unwrap();
    queue.submit(core::slice::from_ref(producer.commands()));
    producer.allocations().mark_submitted();
    let graph = append_views(&state, cameras);
    let token = graph.submission_token();
    let consumer = graph.record(&device).unwrap();
    assert_bridge_count(&consumer, 0);
    assert_eq!(
        state.prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 2),
        Err(ParticleGpuError::PendingGraphSubmission)
    );
    queue.submit(core::slice::from_ref(consumer.commands()));
    consumer.allocations().mark_submitted();
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 2)
        .unwrap();
    assert!(token.upgrade().is_some(), "no GPU-retirement dependency");
    let next = append_views(&state, cameras).record(&device).unwrap();
    assert_bridge_count(&next, 1);
    next.release(&device);
    consumer.release(&device);
    producer.release(&device);
    state.destroy();
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn disabled_prepare_revokes_publication_and_lost_device_rejects_reuse() {
    let (mut state, mut inputs, device, queue, cameras) = fixture();
    let producer = append_views(&state, cameras).record(&device).unwrap();
    queue.submit(core::slice::from_ref(producer.commands()));
    producer.allocations().mark_submitted();
    inputs.enabled = false;
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 2)
        .unwrap();
    assert!(state.bridge_publication.lock().unwrap().is_none());
    let (mut empty, color, depth) = view_graph();
    assert_eq!(
        state
            .append_view_gpu_to_graph(cameras[0], &mut empty, color, depth)
            .unwrap(),
        (color, depth)
    );
    drop(empty);
    inputs.enabled = true;
    state
        .prepare_gpu_snapshot(&queue, &RenderAppConfig::default(), &mut inputs, 3)
        .unwrap();
    let graph = append_views(&state, cameras);
    let core = Arc::downgrade(&state.core_lease);
    let renderer =
        Arc::downgrade(&state.native_views.as_ref().unwrap().active[&cameras[0]].renderer);
    state.abandon();
    let (mut rejected, color, depth) = view_graph();
    assert!(matches!(
        state.append_view_gpu_to_graph(cameras[0], &mut rejected, color, depth),
        Err(ParticleGpuGraphError::DeviceUnavailable)
    ));
    drop(rejected);
    producer.release(&device);
    state.destroy();
    assert!(core.upgrade().is_some());
    assert!(renderer.upgrade().is_some());
    let live_after_loss = device.live_resource_count();
    drop(graph);
    assert!(core.upgrade().is_none());
    assert!(renderer.upgrade().is_none());
    assert_eq!(
        device.live_resource_count(),
        live_after_loss,
        "lost native handles are not destroyed"
    );
}
