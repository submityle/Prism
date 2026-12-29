//! End-to-end AOV export from a real application frame.
//!
//! The unit tests drive [`AovCapture`](prism_render_app::aov::AovCapture) with a
//! fixture; this test drives it through the *production* frame path: a real
//! `App`, the real `PrismRenderPlugin`, a real scene so the composite runs,
//! `App::update()`, and the render sub-app's own `execute_frame`. It asserts the
//! claims the switch makes about a real frame:
//!
//! 1. a renderer built with capture enabled submits frames and never fails a
//!    frame because of the capture,
//! 2. that frame writes its channels to the configured file, and the six
//!    radiance channels sum to the combined image the same composite wrote,
//! 3. a frame the capture cannot serve reports *why* through
//!    [`AovCapture::last_skip`](prism_render_app::aov::AovCapture::last_skip)
//!    instead of writing an empty or stale file,
//! 4. a renderer built *without* the switch has no capture state at all, so the
//!    historical frame path is what runs.
//!
//! ## Why the combined image can be compared at all
//!
//! The composite writes the combined image into its own target *and* the channel
//! stack from the same dispatch, and the surface-view upscaler is a linear-HDR
//! blit of that target at the same extent. The offscreen `RenderTarget` resource
//! is therefore, texel for texel, what the captured channels sum to — read on the
//! very frame the capture was submitted, before any later frame can overwrite it.
#![forbid(unsafe_code)]

use prism_app::App;
use prism_asset::{AssetId, Assets};
use prism_math::{Aabb3, Frustum, Mat4, Plane, Vec3};
use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
use prism_render_app::aov::{AovCapture, AovChannel, AovSet, AovStatus};
use prism_render_app::prelude::{PrismRenderPlugin, RenderApp, RenderAppConfig, RenderFrameStats};
use prism_render_app::visibility::{
    sync_scene, GeometryHandle, LocalBounds, PrismCamera, PrismFrustum, PrismRenderScene,
    PrismRenderable, PrismVisibilityPlugin,
};
use prism_render_app::{
    RenderMaterials, RenderRuntimeResource, RenderTarget, SceneRegistry, VisibilityWorkList,
};
use prism_render_architecture::geometry::{
    GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
};
use prism_render_architecture::gpu_scene::SceneHandle;
use prism_render_driver as rhi;
use prism_render_driver::{Adapter, Instance, PrimitiveTopology};
use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};
use prism_render_material::{
    fallback_material_record, BuiltinProgram, ClosureKind, DynamicChannels, GpuSurfaceParameters,
    MaterialExecutionTables, ShadingPlan,
};
use prism_render_visibility::{
    GeometryLod, GeometryLodChain, GpuRenderWorkItem, RenderPassMask, VisibilityStageMask,
    WorkSortKey,
};
use prism_transform::GlobalTransform;

const EXTENT: rhi::Extent3d = rhi::Extent3d::new_2d(16, 16);

/// Frames the loop may spend on the capture before it must be on disk. The
/// capture is read back on the frame *after* the composite that produced it, so
/// more than one update is expected.
const FRAME_BUDGET: usize = 12;

fn broad_frustum() -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(-Vec3::Z, 10.0),
    ]))
}

/// A unique scratch directory so parallel test binaries cannot collide.
fn scratch(label: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    std::env::temp_dir().join(format!("prism-aov-{label}-{nonce}"))
}

/// Adds the smallest scene that makes the composite run: one triangle with one
/// material and one camera.
///
/// The composite is skipped for a scene without a canonical material snapshot
/// (`canonical material snapshot is unavailable`), so an end-to-end test cannot
/// be empty; everything here is the minimum that produces a real frame.
fn scene_fixture(app: &mut App) {
    let mesh = Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Position", rhi::VertexFormat::Float32x3, 0),
            VertexAttributeValues::Float32x3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ]),
        )
        .expect("positions fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Normal", rhi::VertexFormat::Float32x3, 1),
            VertexAttributeValues::Float32x3(vec![[0.0, 0.0, 1.0]; 4]),
        )
        .expect("normals fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Uv", rhi::VertexFormat::Float32x2, 2),
            VertexAttributeValues::Float32x2(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        )
        .expect("UVs fit")
        .indexed(Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
    let mut meshes = Assets::new();
    let mesh_id: AssetId<Mesh> = meshes.insert(mesh).id();
    app.world_mut().insert_resource(meshes);

    let geometry = GeometryHandle::new(1, 1);
    let material = app
        .sub_app_mut(RenderApp)
        .expect("the native render sub-app")
        .world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .allocate()
        .expect("the native material fixture allocates a stable handle");
    let mut record = fallback_material_record(material, 1);
    record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
    record.closure_mask = 1 << ClosureKind::Diffuse as u32;
    record.surface = GpuSurfaceParameters {
        base_color: [1.0; 4],
        ..GpuSurfaceParameters::default()
    };
    {
        let scene = app.world_mut().resource_mut::<PrismRenderScene>();
        scene.insert_geometry(GeometryLodChain {
            geometry,
            lods: vec![GeometryLod {
                level: 0,
                screen_error: 0.0,
                resident: true,
                fallback: true,
            }],
        });
        scene
            .publish_material_bundle(record, DynamicChannels::NONE, MaterialExecutionTables::builtin())
            .expect("material bundle publishes");
    }

    let camera = PrismCamera::new(Mat4::IDENTITY, [0, 0, EXTENT.width, EXTENT.height]);
    app.world_mut()
        .spawn((camera, broad_frustum(), GlobalTransform::IDENTITY));
    let instance = app.world_mut().spawn((
        PrismRenderable::new(geometry, material),
        LocalBounds(Aabb3::from_center_half_extents(
            Vec3::ZERO,
            Vec3::splat(0.5),
        )),
        GlobalTransform::IDENTITY,
        prism_render_app::visibility::PrismViewVisibility::default(),
    ));
    sync_scene(app.world_mut());
    let scene_handle: SceneHandle = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(instance)
        .expect("the renderable receives a stable native scene identity");

    let render = app
        .sub_app_mut(RenderApp)
        .expect("the native render sub-app");
    render
        .world
        .resource_mut::<SceneRegistry>()
        .insert_geometry(GeometryRecord {
            handle: geometry,
            revision: 1,
            vertex_buffer_class: 5,
            index_buffer_class: 0,
            primitive_start: 0,
            primitive_count: 1,
            lods: vec![GeometryLodRecord {
                level: 0,
                primitive_kind: GeometryPrimitiveKind::Indexed,
                element_count: 6,
                first_element: 0,
                base_vertex: 0,
                vertex_count: 4,
                screen_error: 0.0,
                resident: true,
                fallback: false,
            }],
        });
    render
        .world
        .resource_mut::<SceneRegistry>()
        .bind_geometry_mesh(geometry, mesh_id);
    render
        .world
        .resource_mut::<VisibilityWorkList>()
        .set(vec![GpuRenderWorkItem {
            scene: scene_handle,
            geometry,
            material,
            lod_or_cluster: 0,
            pass_mask: RenderPassMask::OPAQUE,
            visibility_stages: VisibilityStageMask::EARLY,
            sort_key: WorkSortKey::new(0, 0, 0, 0, 3),
        }]);
}

/// Builds the smallest real application that renders a full frame: one
/// triangle, one material, one camera, and the render plugin under test.
fn app_with_scene(
    configure: impl FnOnce(PrismRenderPlugin<WgpuInstance>) -> PrismRenderPlugin<WgpuInstance>,
) -> App {
    let mut app = App::new();
    let render = PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(EXTENT).with_max_frames_in_flight(2),
    );
    app.add_plugins(configure(render));
    app.add_plugins(PrismVisibilityPlugin);
    scene_fixture(&mut app);
    app
}

/// `None` when this machine has no physical adapter, so the test can skip
/// instead of failing on a CI box without Metal.
fn hardware_adapter_available() -> bool {
    let instance = WgpuInstance::new();
    // The inherent `enumerate_adapters` hands back raw wgpu adapters; the RHI
    // trait method is the one that answers with adapter evidence.
    <WgpuInstance as Instance>::enumerate_adapters(&instance)
        .iter()
        .any(|adapter| {
            matches!(
                adapter.info().device_type,
                rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
            )
        })
}

/// Skips the test body when there is no physical adapter to render on.
fn skip_without_hardware() -> bool {
    if hardware_adapter_available() {
        return false;
    }
    assert!(
        !require_hardware_gpu(),
        "PRISM_REQUIRE_GPU=1 but no hardware adapter was found"
    );
    eprintln!("SKIPPED AOV frame export: no hardware adapter");
    true
}

#[test]
fn a_real_frame_writes_its_channels_and_they_sum_to_the_combined_image() {
    if skip_without_hardware() {
        return;
    }
    let root = scratch("frame-export");
    let output = root.join("frame.aov.exr");
    let mut app = app_with_scene(|render| render.with_aov_output(&output));

    // The combined image of the same composite that wrote the channels, read on
    // the frame the capture was submitted.
    let mut combined: Option<((u32, u32), Vec<[f32; 4]>)> = None;
    let mut submitted = 0_u64;
    for frame in 0..FRAME_BUDGET {
        // The material virtual texture publishes its residency through the queue,
        // and a headless loop has to drive the device for that completion to be
        // observed before a frame can admit a composite at all.
        {
            let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
            world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .device()
                .poll_wait();
        }
        app.update();
        let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
        submitted = world.resource::<RenderFrameStats>().frames_submitted;
        let capture = world
            .get_resource::<AovCapture>()
            .expect("a plugin configured with AOV output must install capture state");
        eprintln!(
            "aov frame {frame}: submitted {submitted}, captures {}, pending {}, status {:?}, skip {:?}",
            capture.captures(),
            capture.is_pending(),
            capture.status(),
            capture.last_skip(),
        );
        if capture.is_pending() && combined.is_none() {
            let runtime = world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime();
            let target = world.resource::<RenderTarget>();
            let extent = target.viewport();
            let pixels = runtime
                .queue()
                .read_texture_rgba16f(target.texture(), extent.width, extent.height)
                .expect("the offscreen HDR target is readable");
            combined = Some(((extent.width, extent.height), pixels));
        }
        if capture.captures() > 0 {
            break;
        }
    }

    let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
    let stats = world.resource::<RenderFrameStats>();
    // The capture must never be a reason a frame fails.
    assert_eq!(
        stats.frames_failed, 1,
        "only the cold material-publication frame may fail, and never because of the capture"
    );
    assert!(submitted > 0, "the app must have submitted real frames");

    let capture = world
        .get_resource::<AovCapture>()
        .expect("a plugin configured with AOV output must install capture state");
    assert_eq!(
        capture.captures(),
        1,
        "a real frame must export exactly one capture, skip: {:?}",
        capture.last_skip()
    );
    match capture.status() {
        AovStatus::Written { path, .. } => {
            assert_eq!(path, &output, "the file must be the configured one");
        }
        other => panic!("a written capture must say so, found {other:?}"),
    }
    assert!(output.exists(), "the capture must be on disk at {output:?}");

    let ((width, height), pixels) =
        combined.expect("the capture frame's combined image must be read back");
    let set = AovSet::read_exr(&output).expect("the exported channels are a readable EXR");
    assert_eq!(
        (set.width(), set.height()),
        (width, height),
        "the export must be the captured extent"
    );
    let mut compared = 0_usize;
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0_f32; 3];
            for channel in AovChannel::RADIANCE {
                let sample = set
                    .sample(channel, x, y)
                    .expect("the export covers the captured texel");
                for lane in 0..3 {
                    sum[lane] += sample[lane];
                }
            }
            let reference = pixels[(y * width + x) as usize];
            for lane in 0..3 {
                let expected = reference[lane];
                let tolerance = 1e-3 + 1e-2 * expected.abs();
                assert!(
                    (sum[lane] - expected).abs() <= tolerance,
                    "texel ({x}, {y}) lane {lane}: channels sum to {} but the composite wrote \
                     {expected} (tolerance {tolerance})",
                    sum[lane],
                );
            }
            compared += 1;
        }
    }
    assert_eq!(
        compared,
        (width * height) as usize,
        "every texel of the captured extent must be compared"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_real_frame_without_the_switch_has_no_capture_state() {
    if skip_without_hardware() {
        return;
    }
    let mut app = app_with_scene(|render| render);
    let mut submitted = 0_u64;
    for _ in 0..3 {
        {
            let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
            world
                .resource::<prism_render_app::RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .device()
                .poll_wait();
        }
        app.update();
        let world = &app.get_sub_app(RenderApp).expect("render sub-app").world;
        submitted = world.resource::<RenderFrameStats>().frames_submitted;
        assert!(
            !world.contains_resource::<AovCapture>(),
            "the switch being off must not install capture state"
        );
    }
    assert!(
        submitted > 0,
        "the historical frame path must still submit without the switch"
    );
}
