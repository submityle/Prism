// Physical-GPU full-frame shadow acceptance.
//
// This is the end-to-end shadow gate the M2 milestone asks for: a real
// directional light, a real caster pass into the shadow map, and the real
// composite read back from the Rgba16Float target through the production
// `PrismRenderPlugin` frame path.
//
// The fixture renders a unit-white `Lit` ground plane (y = 0, normal +Y)
// under a downward directional light with a blocker quad at y = 2. The scene
// is rendered twice in one app: once with the blocker present, once after the
// blocker entity is despawned. The camera sits at (0, 4, 6) looking at the
// origin, so the blocker's shadow lands on the ground at z ∈ [-1.2, 1.2] and
// the default first cascade split (radius ≈ 7.77 around the camera) crosses
// the ground at z ≈ -0.66 — inside the shadow footprint. That makes the same
// shadowed span cover both cascade 0 and cascade 1, so the cascade boundary
// must not be visible as a bright band or a 0/1 block.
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
use prism_render_driver::{Adapter, Extent3d, Instance, PrimitiveTopology};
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

fn camera_clip() -> Mat4 {
    let eye = Vec3::new(CAMERA_EYE[0], CAMERA_EYE[1], CAMERA_EYE[2]);
    let view = look_at_rh(eye, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
    let projection = perspective_reverse_z_rh(FOV_RADIANS, WIDTH as f32 / HEIGHT as f32, NEAR, FAR);
    projection * view
}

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

fn hardware_app() -> Option<App> {
    match WgpuInstance::new().request_default_hardware_device() {
        Ok(_) => {}
        Err(HardwareDeviceError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1: no physical GPU adapter was found"
            );
            eprintln!("SKIPPED full-frame shadow acceptance: no physical GPU adapter was found");
            return None;
        }
        Err(HardwareDeviceError::NonHardware(evidence)) => {
            assert!(!require_hardware_gpu(), "PRISM_REQUIRE_GPU=1: {evidence}");
            eprintln!("SKIPPED full-frame shadow acceptance: {evidence}");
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
    assert!(evidence.is_hardware(), "actual RenderApp device: {evidence}");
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
    let entity = app
        .world_mut()
        .spawn((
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

#[test]
fn physical_gpu_full_frame_shadow_casters_darken_and_cross_cascade_boundaries() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();

    // Corners wind counter-clockwise as seen from +Y so the default
    // `cull_mode = Back` keeps the ground and the blocker facing the camera.
    let ground_mesh = quad_mesh(
        [
            [-8.0, 0.0, 8.0],
            [8.0, 0.0, 8.0],
            [8.0, 0.0, -8.0],
            [-8.0, 0.0, -8.0],
        ],
        [0.0, 1.0, 0.0],
    );
    let blocker_mesh = quad_mesh(
        [
            [-1.2, 2.0, 1.2],
            [1.2, 2.0, 1.2],
            [1.2, 2.0, -1.2],
            [-1.2, 2.0, -1.2],
        ],
        [0.0, 1.0, 0.0],
    );
    let mut meshes = Assets::new();
    let ground_mesh_id: AssetId<Mesh> = meshes.insert(ground_mesh).id();
    let blocker_mesh_id: AssetId<Mesh> = meshes.insert(blocker_mesh).id();
    app.world_mut().insert_resource(meshes);

    app.insert_resource(LightingLightScene::default());
    app.world_mut()
        .resource_mut::<LightingLightScene>()
        .scene
        .insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Directional,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Lux),
                LightGeometry::Directional {
                    direction: [0.0, -1.0, 0.0],
                },
            ),
            1,
        )
        .expect("the directional light publishes");

    app.world_mut().spawn((
        PrismCamera::new(clip, [0, 0, WIDTH, HEIGHT]),
        broad_frustum(),
        GlobalTransform::from_transform(&Transform::from_xyz(
            CAMERA_EYE[0],
            CAMERA_EYE[1],
            CAMERA_EYE[2],
        )),
    ));

    let ground_material = allocate_lit_material(&mut app);
    let ground_geometry = GeometryHandle::new(1, 1);
    publish_quad(
        &mut app,
        ground_geometry,
        ground_material,
        ground_mesh_id,
        Vec3::ZERO,
        Vec3::new(8.0, 0.01, 8.0),
    );

    let blocker_material = allocate_lit_material(&mut app);
    let blocker_geometry = GeometryHandle::new(2, 1);
    let blocker = publish_quad(
        &mut app,
        blocker_geometry,
        blocker_material,
        blocker_mesh_id,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(1.2, 0.01, 1.2),
    );

    let shadow_center = pixel_of(clip, Vec3::new(0.0, 0.0, 0.0));
    let unshadowed_ground = pixel_of(clip, Vec3::new(0.0, 0.0, 3.0));

    // The canonical material snapshot (the execution-table upload) is published
    // by the first frame; render the measurable frames after that warm-up, the
    // same contract the native lifecycle acceptance relies on.
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the material warm-up frame must complete"
        );
    }

    // First measurable frame: blocker present, so the ground under it is
    // shadowed.
    app.update();
    let (key, target) = snapshot(&app);
    assert_eq!((key.width, key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        assert!(runtime.runtime().wait_idle(), "the blocked frame must complete");
    }
    // The caster stage must actually draw both opaque items into every
    // cascade layer. Wrong winding or an unresolvable layout would silently
    // leave the map empty and only surface as a pixel difference.
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        assert!(
            diagnostics.layer_count > 0,
            "the shadow plan must render at least one cascade layer: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.caster_draws,
            2 * diagnostics.layer_count,
            "the caster stage must draw the ground and the blocker into every cascade layer: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.caster_skipped, 0,
            "no caster item may be skipped: {}",
            diagnostics.summary()
        );
    }

    let blocked_hdr = read_hdr(&app, target);
    let normals = read_normals(&app, target);

    // Normals confirm the sampled pixels are the +Y ground, not a blocker face.
    for (label, pixel) in [
        ("shadowed center", shadow_center),
        ("unshadowed ground", unshadowed_ground),
    ] {
        let normal = normals[linear_index(pixel)];
        assert!(
            normal[1] > 0.9,
            "{label}: pixel {pixel:?} must be the +Y ground, got normal {normal:?}"
        );
    }

    // (b) The visibility path is live: unoccluded ground is bright in both
    // frames, never a black frame from a reversed-Z depth clear or an unbound
    // shadow map.
    let blocked_lit = max_channel(blocked_hdr[linear_index(unshadowed_ground)]);
    assert!(
        blocked_lit > 0.05,
        "unoccluded ground must be lit in the blocked frame, got {blocked_lit}"
    );

    // Second frame: remove the blocker; the same ground pixel is now lit.
    app.world_mut().despawn(blocker);
    app.update();
    let (open_key, open_target) = snapshot(&app);
    assert_eq!((open_key.width, open_key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        assert!(runtime.runtime().wait_idle(), "the open frame must complete");
    }
    let open_hdr = read_hdr(&app, open_target);

    let shadowed_center = max_channel(blocked_hdr[linear_index(shadow_center)]);
    let unshadowed_center = max_channel(open_hdr[linear_index(shadow_center)]);
    let open_lit = max_channel(open_hdr[linear_index(unshadowed_ground)]);
    assert!(
        open_lit > 0.05,
        "unoccluded ground must be lit in the open frame, got {open_lit}"
    );
    // (a) The occluded pixel is strictly darker than the same pixel without
    // the blocker.
    assert!(
        shadowed_center * 4.0 < unshadowed_center,
        "blocker must darken the ground: shadowed {shadowed_center} vs open {unshadowed_center}"
    );

    // (c) The default first cascade split (a distance shell around the camera)
    // crosses the ground inside the blocker's shadow footprint. Sample across
    // it: every pixel stays shadowed, so no bright seam or 0/1 block appears at
    // the cascade boundary.
    let config = super::CascadeConfig::default();
    let splits = super::CascadeSplits::from_near_far(0.05, config.max_distance, config)
        .expect("the default cascade splits must compute");
    let first_split = splits.far(0);
    let boundary_z =
        CAMERA_EYE[2] - (first_split * first_split - CAMERA_EYE[1] * CAMERA_EYE[1]).sqrt();
    assert!(
        (-0.9..=0.9).contains(&boundary_z),
        "the first cascade boundary must cross the shadow footprint, got z = {boundary_z}"
    );
    for step in 0..=8 {
        let z = boundary_z - 0.2 + step as f32 * 0.05;
        let pixel = pixel_of(clip, Vec3::new(0.0, 0.0, z));
        let normal = normals[linear_index(pixel)];
        assert!(
            normal[1] > 0.9,
            "cascade boundary sample z={z} must be the +Y ground, got normal {normal:?}"
        );
        let shadowed = max_channel(blocked_hdr[linear_index(pixel)]);
        let lit = max_channel(open_hdr[linear_index(pixel)]);
        assert!(
            lit > 0.05,
            "cascade boundary sample z={z} must be lit without the blocker, got {lit}"
        );
        assert!(
            shadowed < 0.02,
            "cascade boundary sample z={z} must stay shadowed: a bright band at the \
             cascade boundary means one cascade lost the caster, got {shadowed}"
        );
    }
}
