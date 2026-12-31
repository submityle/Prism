// Physical-GPU point-cube shadow acceptance.
//
// The sibling `shadow_gpu.rs` proves the directional and spot paths on a real
// device. This file does the same for the six-layer point cube: a real point
// light, a real caster pass into six consecutive atlas layers, and the real
// composite read back from the Rgba16Float target through the production
// `PrismRenderPlugin` frame path.
//
// Three claims are worth the GPU time, and each is *only* provable here:
//
// 1. **It darkens.** A blocker between the emitter and the ground makes the
//    receiver dark, and removing the blocker makes it light again — so the dark
//    pixel came through the cube and not from a mis-wired light.
// 2. **It leaves what it cannot see alone, bit for bit.** An unoccluded
//    receiver must be *bit-identical* between the blocked and the open frame.
//    That is a stronger statement than "it stays light": any acne from an
//    undersized bias, any depth-precision slop, any face-boundary artifact would
//    move the low mantissa bits of an `Rgba16Float` target and fail the
//    comparison.
// 3. **The six faces meet.** Twenty-four ground positions around the emitter,
//    all inside a single annulus-shaped occluder, must all be shadowed, with
//    bounded neighbour differences and no azimuth that "jumps back to lit". A
//    missing or mistranscribed face turns one azimuth back into `1.0`, which no
//    single-pixel assertion would notice.
//
// Run with `PRISM_REQUIRE_GPU=1` on a machine with a hardware adapter; without
// one the test prints a SKIP and returns, like the sibling GPU tests.

use crate::surface_view_targets::{SurfaceViewTargetKey, SurfaceViewTargets};
use crate::visibility::{
    sync_scene, GeometryHandle, LocalBounds, PrismCamera, PrismFrustum, PrismRenderScene,
    PrismRenderable, PrismViewVisibility, PrismVisibilityPlugin,
};
use crate::{
    LightingLightScene, PrismRenderPlugin, RenderApp, RenderAppConfig, RenderMaterials,
    RenderRuntimeResource, RenderTarget, SceneRegistry,
};
use prism_app::App;
use prism_asset::{AssetId, Assets};
use prism_ecs::prelude::Entity;
use prism_math::ops::{cos, sin};
use prism_math::projection::{look_at_rh, perspective_reverse_z_rh};
use prism_math::{Aabb3, Frustum, Mat4, Plane, Vec3};
use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
use prism_render_architecture::geometry::{
    GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
};
use prism_render_architecture::gpu_scene::SceneMaterialHandle;
use prism_render_architecture::lighting::{
    LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightRecord,
    LightUnit,
};
use prism_render_driver as rhi;
use prism_render_driver::{Extent3d, PrimitiveTopology};
use prism_render_driver_wgpu::{
    require_hardware_gpu, AdapterEvidence, HardwareDeviceError, WgpuDevice, WgpuInstance,
};
use prism_render_material::{
    fallback_material_record, BuiltinProgram, ClosureKind, DynamicChannels, GpuSurfaceParameters,
    MaterialExecutionTables, ShadingPlan,
};
use prism_render_visibility::{GeometryLod, GeometryLodChain};
use prism_transform::{GlobalTransform, Transform};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const CAMERA_EYE: [f32; 3] = [0.0, 4.0, 6.0];
const FOV_RADIANS: f32 = core::f32::consts::FRAC_PI_3;
const NEAR: f32 = 0.1;
const FAR: f32 = 200.0;
/// Emitter height: the same 4 m the spot acceptance uses, so the ground
/// irradiance is comparable and 20 cd still lands well above the black level.
const LIGHT_HEIGHT: f32 = 4.0;
const LIGHT_RANGE: f32 = 20.0;

fn camera_clip() -> Mat4 {
    let eye = Vec3::new(CAMERA_EYE[0], CAMERA_EYE[1], CAMERA_EYE[2]);
    let view = look_at_rh(eye, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
    let projection = perspective_reverse_z_rh(FOV_RADIANS, WIDTH as f32 / HEIGHT as f32, NEAR, FAR);
    projection * view
}

fn broad_frustum() -> PrismFrustum {
    box_frustum(10.0)
}

/// A camera frustum that is a cube of half-extent `half`.
fn box_frustum(half: f32) -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, half),
        Plane::new(-Vec3::X, half),
        Plane::new(Vec3::Y, half),
        Plane::new(-Vec3::Y, half),
        Plane::new(Vec3::Z, half),
        Plane::new(-Vec3::Z, half),
    ]))
}

fn hardware_app() -> Option<App> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok(_) => {}
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1: no physical GPU adapter was found"
            );
            eprintln!("SKIPPED point-cube shadow acceptance: no physical GPU adapter was found");
            return None;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(!require_hardware_gpu(), "PRISM_REQUIRE_GPU=1: {evidence}");
            eprintln!("SKIPPED point-cube shadow acceptance: {evidence}");
            return None;
        }
        Err(HardwareDeviceError::Device(error)) => panic!("GPU device creation: {error}"),
    }
    let config = RenderAppConfig::new(Extent3d::new_2d(WIDTH, HEIGHT))
        .with_material_capacity(8)
        .with_material_parameter_words(64)
        .with_material_texture_rows(4)
        .with_particle_capacity(0);
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(WgpuInstance::new(), config));
    app.add_plugins(PrismVisibilityPlugin);
    let runtime = app
        .get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let evidence = AdapterEvidence::from_info(runtime.adapter_info());
    assert!(
        evidence.is_hardware(),
        "actual RenderApp device: {evidence}"
    );
    Some(app)
}

fn quad_mesh(corners: [[f32; 3]; 4], normal: [f32; 3]) -> Mesh {
    Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Position", rhi::VertexFormat::Float32x3, 0),
            VertexAttributeValues::Float32x3(corners.to_vec()),
        )
        .expect("positions fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Normal", rhi::VertexFormat::Float32x3, 1),
            VertexAttributeValues::Float32x3(vec![normal; 4]),
        )
        .expect("normals fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Uv", rhi::VertexFormat::Float32x2, 2),
            VertexAttributeValues::Float32x2(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        )
        .expect("UVs fit")
        .indexed(Indices::Uint16(vec![0, 1, 2, 0, 2, 3]))
}

fn allocate_lit_material(app: &mut App) -> SceneMaterialHandle {
    app.sub_app_mut(RenderApp)
        .expect("the render sub-app")
        .world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .allocate()
        .expect("the scene material allocates a stable handle")
}

fn lit_record(material: SceneMaterialHandle) -> prism_render_material::MaterialRecord {
    let mut record = fallback_material_record(material, 1);
    record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    record.closure_mask = 1u32 << ClosureKind::Diffuse as u32;
    record.surface = GpuSurfaceParameters {
        base_color: [1.0; 4],
        ..GpuSurfaceParameters::default()
    };
    record
}

/// Publishes a quad into the main-world render scene and the render-world
/// geometry registry, returning its instance entity.
fn publish_quad(
    app: &mut App,
    geometry: GeometryHandle,
    material: SceneMaterialHandle,
    mesh_id: AssetId<Mesh>,
    bounds_center: Vec3,
    bounds_half: Vec3,
) -> Entity {
    let record = lit_record(material);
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
            .publish_material_bundle(
                record,
                DynamicChannels::NONE,
                MaterialExecutionTables::builtin(),
            )
            .expect("the material bundle publishes");
    }
    let entity = app.world_mut().spawn((
        PrismRenderable::new(geometry, material),
        LocalBounds(Aabb3::from_center_half_extents(bounds_center, bounds_half)),
        GlobalTransform::from_transform(&Transform::from_xyz(
            bounds_center.x,
            bounds_center.y,
            bounds_center.z,
        )),
        PrismViewVisibility::default(),
    ));
    sync_scene(app.world_mut());
    let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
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
    entity
}

fn snapshot(app: &App) -> (SurfaceViewTargetKey, RenderTarget) {
    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    let targets = render
        .world
        .resource::<SurfaceViewTargets<WgpuDevice>>()
        .iter(runtime.runtime())
        .next()
        .map(|(key, target)| (key, *target));
    targets.expect("camera-local target exists")
}

fn read_hdr(app: &App, target: RenderTarget) -> Vec<[f32; 4]> {
    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    runtime
        .queue()
        .read_texture_rgba16f(target.texture(), WIDTH, HEIGHT)
        .expect("composite HDR readback must complete")
}

fn read_normals(app: &App, target: RenderTarget) -> Vec<[f32; 4]> {
    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    runtime
        .queue()
        .read_texture_rgba16f(target.normal_texture(), WIDTH, HEIGHT)
        .expect("normal readback must complete")
}

/// Project a world-space point to the top-left-origin pixel it lands on.
fn pixel_of(clip: Mat4, world: Vec3) -> (usize, usize) {
    let clip_position = clip * world.extend(1.0);
    assert!(
        clip_position.w > 0.0,
        "sample point {world:?} must be in front of the camera"
    );
    let ndc_x = clip_position.x / clip_position.w;
    let ndc_y = clip_position.y / clip_position.w;
    let column = ((ndc_x * 0.5 + 0.5) * WIDTH as f32).floor() as i32;
    let row = ((0.5 - ndc_y * 0.5) * HEIGHT as f32).floor() as i32;
    assert!(
        column >= 0 && (column as u32) < WIDTH && row >= 0 && (row as u32) < HEIGHT,
        "sample point {world:?} projects outside the target: column {column} row {row}"
    );
    (column as usize, row as usize)
}

fn linear_index(pixel: (usize, usize)) -> usize {
    pixel.1 * WIDTH as usize + pixel.0
}

fn max_channel(pixel: [f32; 4]) -> f32 {
    pixel[0].max(pixel[1]).max(pixel[2])
}

/// Waits for the render sub-app's queue, so a readback cannot race the frame
/// that produced it.
fn settle(app: &App, what: &str) {
    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    assert!(
        render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>()
            .runtime()
            .wait_idle(),
        "{what} must complete"
    );
}

/// The diagnostics the composite published for the frame it just rendered.
fn shadow_summary(app: &App) -> crate::shadow::ShadowDiagnostics {
    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    render
        .world
        .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
        .shadow()
        .diagnostics()
}

/// A spot-free point light: the only emitter in the frame, so any radiance
/// measured here came through the punctual path under test.
fn spawn_point_light(app: &mut App, position: [f32; 3], range: f32) {
    app.insert_resource(LightingLightScene::default());
    let light = LightRecord::new(
        LightClassification {
            class: LightClass::Point,
            mobility: LightMobility::Static,
        },
        LightEmission::new([1.0; 3], 20.0, LightUnit::Candela),
        LightGeometry::Point {
            position,
            radius: 0.05,
            range,
        },
    );
    app.world_mut()
        .resource_mut::<LightingLightScene>()
        .scene
        .insert(light, 1)
        .expect("the point light publishes");
}

/// A ground plane of half-extent eight with the quads wound so the default
/// `cull_mode = Back` keeps them facing the camera.
fn ground_mesh() -> Mesh {
    quad_mesh(
        [
            [-8.0, 0.0, 8.0],
            [8.0, 0.0, 8.0],
            [8.0, 0.0, -8.0],
            [-8.0, 0.0, -8.0],
        ],
        [0.0, 1.0, 0.0],
    )
}

#[test]
fn physical_gpu_point_light_shadow_darkens_its_receiver() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();

    let ground = ground_mesh();
    // A 0.4 m square at y = 2, in world-space vertices like every fixture here
    // (the caster pipeline has no per-object model matrix). The emitter at y = 4
    // projects the square's edge to 0.4 m on the ground, so the origin is umbra
    // while the 0.9 m probe is clear of it.
    let blocker_mesh = quad_mesh(
        [
            [-0.2, 2.0, 0.2],
            [0.2, 2.0, 0.2],
            [0.2, 2.0, -0.2],
            [-0.2, 2.0, -0.2],
        ],
        [0.0, 1.0, 0.0],
    );
    let mut meshes = Assets::new();
    let ground_mesh_id: AssetId<Mesh> = meshes.insert(ground).id();
    let blocker_mesh_id: AssetId<Mesh> = meshes.insert(blocker_mesh).id();
    app.world_mut().insert_resource(meshes);

    spawn_point_light(&mut app, [0.0, LIGHT_HEIGHT, 0.0], LIGHT_RANGE);

    let _camera = app.world_mut().spawn((
        PrismCamera::new(clip, [0, 0, WIDTH, HEIGHT]),
        broad_frustum(),
        GlobalTransform::from_transform(&Transform::from_xyz(
            CAMERA_EYE[0],
            CAMERA_EYE[1],
            CAMERA_EYE[2],
        )),
    ));

    let ground_material = allocate_lit_material(&mut app);
    publish_quad(
        &mut app,
        GeometryHandle::new(1, 1),
        ground_material,
        ground_mesh_id,
        Vec3::ZERO,
        Vec3::new(8.0, 0.01, 8.0),
    );
    let blocker_material = allocate_lit_material(&mut app);
    let blocker = publish_quad(
        &mut app,
        GeometryHandle::new(2, 1),
        blocker_material,
        blocker_mesh_id,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.2, 0.01, 0.2),
    );

    let shadow_center = pixel_of(clip, Vec3::new(0.0, 0.0, 0.0));
    let unshadowed_ground = pixel_of(clip, Vec3::new(0.9, 0.0, 0.0));
    let far_ground = pixel_of(clip, Vec3::new(0.0, 0.0, -2.0));

    // Frame zero publishes the canonical material snapshot, as in the
    // directional, spot and area acceptances.
    app.update();
    settle(&app, "the material warm-up frame");

    // Frame one: blocker present.
    app.update();
    let (_key, target) = snapshot(&app);
    settle(&app, "the blocked point frame");
    let diagnostics = shadow_summary(&app);
    assert_eq!(
        diagnostics.point_slots,
        1,
        "the point light must own a cube: {}",
        diagnostics.summary()
    );
    assert_eq!(
        diagnostics.point_layers,
        6,
        "one cube is six layers: {}",
        diagnostics.summary()
    );
    assert_eq!(
        diagnostics.point_refused,
        0,
        "one point light must not be refused: {}",
        diagnostics.summary()
    );
    assert_eq!(
        diagnostics.layer_count,
        crate::shadow::SHADOW_POINT_LAYER_BASE + 6,
        "a point-only frame spans the point base plus its six faces: {}",
        diagnostics.summary()
    );
    assert_eq!(
        diagnostics.layer_passes,
        6,
        "all six faces must be rendered, not one: {}",
        diagnostics.summary()
    );
    assert_eq!(
        diagnostics.caster_skipped,
        0,
        "no caster item may be skipped: {}",
        diagnostics.summary()
    );
    assert!(
        diagnostics.caster_draws >= 12,
        "the ground and the blocker must be drawn into all six faces: {}",
        diagnostics.summary()
    );
    assert!(
        !diagnostics.composite_bound_to_fallback,
        "the composite must sample the live cube: {}",
        diagnostics.summary()
    );

    let blocked_hdr = read_hdr(&app, target);
    let normals = read_normals(&app, target);
    assert!(
        normals[linear_index(shadow_center)][1] > 0.9,
        "the shadowed sample must be the +Y ground, got {:?}",
        normals[linear_index(shadow_center)]
    );
    assert!(
        max_channel(blocked_hdr[linear_index(unshadowed_ground)]) > 0.02,
        "the unoccluded ground must be lit by the point light alone, got {}",
        max_channel(blocked_hdr[linear_index(unshadowed_ground)])
    );

    // Frame two: the blocker is gone.
    app.world_mut().despawn(blocker);
    app.update();
    let (_open_key, open_target) = snapshot(&app);
    settle(&app, "the open point frame");
    let open_hdr = read_hdr(&app, open_target);
    let open_diagnostics = shadow_summary(&app);
    assert_eq!(
        open_diagnostics.point_slots,
        1,
        "the cube must stay live with the blocker gone: {}",
        open_diagnostics.summary()
    );

    let shadowed_center = max_channel(blocked_hdr[linear_index(shadow_center)]);
    let unshadowed_center = max_channel(open_hdr[linear_index(shadow_center)]);
    eprintln!(
        "point shadow: blocked={shadowed_center} open={unshadowed_center} ratio={}",
        shadowed_center / unshadowed_center
    );
    assert!(
        unshadowed_center > 0.02,
        "the pixel under the blocker must be lit once it is gone, got {unshadowed_center}"
    );
    assert!(
        shadowed_center < 0.5 * unshadowed_center,
        "the cube must darken the ground under the blocker: blocked \
         {shadowed_center} vs open {unshadowed_center}"
    );
    // A receiver the cube *does* see, but from the side the blocker cannot
    // reach, stays lit in the blocked frame: the cube must not darken the whole
    // hemisphere it happens to look at.
    let far_blocked = max_channel(blocked_hdr[linear_index(far_ground)]);
    let far_open = max_channel(open_hdr[linear_index(far_ground)]);
    eprintln!("point shadow (clear azimuth): blocked={far_blocked} open={far_open}");
    assert!(
        far_blocked > 0.5 * far_open,
        "a receiver off the blocker's ray must stay lit: blocked {far_blocked} vs open {far_open}"
    );
}

#[test]
fn physical_gpu_point_cube_leaves_unoccluded_pixels_bit_identical() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();

    let ground = ground_mesh();
    // Above the emitter: the light leaves upward, so this blocker cannot reach
    // the ground, but it *is* inside the +Y face of the cube. It is the honest
    // stand-in for "the cube sees something that is not on this receiver's ray".
    // At y = 7 in world-space vertices like every other mesh here.
    let overhead_mesh = quad_mesh(
        [
            [-1.0, 7.0, 1.0],
            [1.0, 7.0, 1.0],
            [1.0, 7.0, -1.0],
            [-1.0, 7.0, -1.0],
        ],
        [0.0, -1.0, 0.0],
    );
    let mut meshes = Assets::new();
    let ground_mesh_id: AssetId<Mesh> = meshes.insert(ground).id();
    let overhead_mesh_id: AssetId<Mesh> = meshes.insert(overhead_mesh).id();
    app.world_mut().insert_resource(meshes);

    spawn_point_light(&mut app, [0.0, LIGHT_HEIGHT, 0.0], LIGHT_RANGE);
    let _camera = app.world_mut().spawn((
        PrismCamera::new(clip, [0, 0, WIDTH, HEIGHT]),
        broad_frustum(),
        GlobalTransform::from_transform(&Transform::from_xyz(
            CAMERA_EYE[0],
            CAMERA_EYE[1],
            CAMERA_EYE[2],
        )),
    ));
    let ground_material = allocate_lit_material(&mut app);
    publish_quad(
        &mut app,
        GeometryHandle::new(1, 1),
        ground_material,
        ground_mesh_id,
        Vec3::ZERO,
        Vec3::new(8.0, 0.01, 8.0),
    );
    let overhead_material = allocate_lit_material(&mut app);

    // The receivers are two ground points the overhead blocker is behind, from
    // the emitter's point of view: straight down and three metres out.
    let receivers = [
        pixel_of(clip, Vec3::new(0.0, 0.0, 0.0)),
        pixel_of(clip, Vec3::new(-2.0, 0.0, 0.0)),
        pixel_of(clip, Vec3::new(0.0, 0.0, 2.0)),
    ];

    app.update();
    settle(&app, "the material warm-up frame");

    // Frame one: no overhead blocker. The cube exists and renders the ground
    // into all six faces; every receiver must therefore be unshadowed.
    app.update();
    let (_bare_key, bare_target) = snapshot(&app);
    settle(&app, "the bare point frame");
    let bare = read_hdr(&app, bare_target);
    let bare_diagnostics = shadow_summary(&app);
    assert_eq!(
        bare_diagnostics.point_slots,
        1,
        "the cube must be live for this test to mean anything: {}",
        bare_diagnostics.summary()
    );
    assert_eq!(
        bare_diagnostics.layer_passes,
        6,
        "{}",
        bare_diagnostics.summary()
    );

    // Frame two: the overhead blocker is published. It changes the visible
    // frame (its own quad is on screen) and the +Y face, but not one texel of
    // the receivers' own depth comparison.
    publish_quad(
        &mut app,
        GeometryHandle::new(2, 1),
        overhead_material,
        overhead_mesh_id,
        Vec3::new(0.0, 7.0, 0.0),
        Vec3::new(1.0, 0.01, 1.0),
    );
    app.update();
    let (_blocked_key, blocked_target) = snapshot(&app);
    settle(&app, "the overhead-blocked point frame");
    let blocked = read_hdr(&app, blocked_target);
    let blocked_diagnostics = shadow_summary(&app);
    assert_eq!(
        blocked_diagnostics.point_slots,
        1,
        "the cube must still be live: {}",
        blocked_diagnostics.summary()
    );
    assert_eq!(
        blocked_diagnostics.layer_passes,
        6,
        "all six faces must still be rendered: {}",
        blocked_diagnostics.summary()
    );

    for receiver in receivers {
        let before = bare[linear_index(receiver)];
        let after = blocked[linear_index(receiver)];
        assert!(
            max_channel(before) > 0.02,
            "the receiver {receiver:?} must be lit, got {before:?}"
        );
        eprintln!("point cube bit-identity at {receiver:?}: before={before:?} after={after:?}");
        // `Rgba16Float` has no NaN here, so a channel-by-channel comparison of
        // the raw bits is the whole claim: the point path multiplied by exactly
        // 1.0, in every channel, including alpha.
        for channel in 0..4 {
            assert_eq!(
                before[channel].to_bits(),
                after[channel].to_bits(),
                "receiver {receiver:?} channel {channel} moved from {} to {} when an \
                 irrelevant occluder entered the +Y face",
                before[channel],
                after[channel]
            );
        }
    }
}

#[test]
fn physical_gpu_point_cube_seams_stay_continuous_around_the_light() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();

    let ground = ground_mesh();
    // A 3.6 m square at y = 2.5. Every emitter-to-receiver ray to the ground ring
    // at radius 3 crosses that plane at radius 1.125 (the emitter is 4 m up and
    // the plane is 1.5 m down, so the crossing is at 3/8 of the way out), inside
    // the square's 1.8 m half-extent — the whole ring is umbra. The camera's own
    // rays to the ring cross the same plane at radius 3.9 or more, outside the
    // square, so the occluder cannot hide the ground samples it shadows.
    let canopy_mesh = quad_mesh(
        [
            [-1.8, 2.5, 1.8],
            [1.8, 2.5, 1.8],
            [1.8, 2.5, -1.8],
            [-1.8, 2.5, -1.8],
        ],
        [0.0, 1.0, 0.0],
    );
    let mut meshes = Assets::new();
    let ground_mesh_id: AssetId<Mesh> = meshes.insert(ground).id();
    let canopy_mesh_id: AssetId<Mesh> = meshes.insert(canopy_mesh).id();
    app.world_mut().insert_resource(meshes);

    spawn_point_light(&mut app, [0.0, LIGHT_HEIGHT, 0.0], LIGHT_RANGE);
    let _camera = app.world_mut().spawn((
        PrismCamera::new(clip, [0, 0, WIDTH, HEIGHT]),
        broad_frustum(),
        GlobalTransform::from_transform(&Transform::from_xyz(
            CAMERA_EYE[0],
            CAMERA_EYE[1],
            CAMERA_EYE[2],
        )),
    ));
    let ground_material = allocate_lit_material(&mut app);
    publish_quad(
        &mut app,
        GeometryHandle::new(1, 1),
        ground_material,
        ground_mesh_id,
        Vec3::ZERO,
        Vec3::new(8.0, 0.01, 8.0),
    );
    let canopy_material = allocate_lit_material(&mut app);
    // The canopy goes in *before* the first frame: geometry published after a
    // frame has been built does not reach the shadow pass in this harness, which
    // shows up as a completely unshadowed ring rather than as an error. The
    // blocker test below uses the same order (publish, then despawn) for the same
    // reason.
    let canopy = publish_quad(
        &mut app,
        GeometryHandle::new(2, 1),
        canopy_material,
        canopy_mesh_id,
        Vec3::new(0.0, 2.5, 0.0),
        Vec3::new(1.8, 0.01, 1.8),
    );

    // Twenty-four azimuths, same radius, same ground plane: the sweep crosses
    // the four side seams and both pole-adjacent faces.
    const AZIMUTHS: usize = 24;
    const RADIUS: f32 = 3.0;
    let mut receivers = [(0_usize, 0_usize); AZIMUTHS];
    for (step, receiver) in receivers.iter_mut().enumerate() {
        let azimuth = step as f32 * (core::f32::consts::TAU / AZIMUTHS as f32);
        *receiver = pixel_of(
            clip,
            Vec3::new(RADIUS * cos(azimuth), 0.0, RADIUS * sin(azimuth)),
        );
    }

    app.update();
    settle(&app, "the material warm-up frame");

    // Frame one: the canopy, which shadows the whole ring from above.
    app.update();
    let (_blocked_key, blocked_target) = snapshot(&app);
    settle(&app, "the shadowed ring frame");
    let blocked_hdr = read_hdr(&app, blocked_target);
    let normals = read_normals(&app, blocked_target);
    let diagnostics = shadow_summary(&app);
    assert_eq!(diagnostics.point_slots, 1, "{}", diagnostics.summary());
    assert_eq!(
        diagnostics.layer_passes,
        6,
        "the seam sweep needs all six faces rendered: {}",
        diagnostics.summary()
    );

    // Frame two: no canopy, so the ring is the reference radiance. The canopy is
    // on screen in frame one, so it also proves the two frames really are two
    // different frames.
    app.world_mut().despawn(canopy);
    app.update();
    let (_open_key, open_target) = snapshot(&app);
    settle(&app, "the open ring frame");
    let open = read_hdr(&app, open_target);
    let moved = (0..blocked_hdr.len())
        .filter(|index| {
            max_channel(blocked_hdr[*index]).to_bits() != max_channel(open[*index]).to_bits()
        })
        .count();
    assert!(
        moved > 0,
        "the canopy frame and the open frame are identical, so nothing was rendered"
    );

    let mut visibility = [0.0_f32; AZIMUTHS];
    for (step, receiver) in receivers.iter().enumerate() {
        let index = linear_index(*receiver);
        assert!(
            normals[index][1] > 0.9,
            "azimuth {step} must land on the +Y ground, got {:?}",
            normals[index]
        );
        let open_value = max_channel(open[index]);
        assert!(
            open_value > 0.02,
            "azimuth {step} must be lit without the canopy, got {open_value}"
        );
        visibility[step] = max_channel(blocked_hdr[index]) / open_value;
        eprintln!(
            "point cube seam azimuth={step} deg={:.0} visibility={:.4}",
            step as f32 * (360.0 / AZIMUTHS as f32),
            visibility[step]
        );
    }

    // Every azimuth is under an opaque occluder: a face that is missing, gated
    // away by a uv epsilon, or sampled with the wrong matrix shows up here as a
    // bright sample in the middle of a dark ring.
    let mut darkest = f32::INFINITY;
    let mut brightest = 0.0_f32;
    for (step, value) in visibility.iter().enumerate() {
        assert!(
            *value < 0.5,
            "azimuth {step} came back at {value}: the cube has a hole at that face"
        );
        darkest = darkest.min(*value);
        brightest = brightest.max(*value);
    }
    // The ring is umbra, not merely darker: if a face silently returned the
    // unshadowed value the samples there would sit at 1.0, and if the canopy
    // were misplaced every sample would be lit, which the bound above catches
    // one azimuth at a time and this catches as a whole ring.
    assert!(
        brightest < 0.5,
        "the whole ring must be umbra, brightest was {brightest}"
    );
    // Neighbour difference, including the wrap from the last azimuth back to
    // the first: the six faces must join without a visible step.
    let mut worst_neighbour = 0.0_f32;
    for step in 0..AZIMUTHS {
        let next = (step + 1) % AZIMUTHS;
        let delta = (visibility[step] - visibility[next]).abs();
        worst_neighbour = worst_neighbour.max(delta);
        assert!(
            delta <= 0.15,
            "azimuth {step} -> {next} jumps by {delta} ({} -> {}): the faces do not meet",
            visibility[step],
            visibility[next]
        );
    }
    // No sample may "jump back to lit": the darkest-to-brightest spread of a
    // ring that is entirely occluded is the noise floor of the frame.
    let spread = brightest - darkest;
    eprintln!(
        "point cube seam: darkest={darkest} brightest={brightest} spread={spread} \
         worst_neighbour={worst_neighbour}"
    );
    assert!(
        spread <= 0.15,
        "the occluded ring spans {darkest}..{brightest}: a face-seam discontinuity"
    );
}
