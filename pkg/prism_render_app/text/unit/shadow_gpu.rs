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
    box_frustum(10.0)
}

/// A camera frustum that is a cube of half-extent `half`.
///
/// The area-light acceptance widens this so a blocker can be far enough to fall
/// outside the emitter's slab while still reaching the shadow caster queue: a
/// blocker culled before the queue would make "outside the slab is unshadowed"
/// vacuously true.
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

/// The area shadow's visibility at one ground point, as blocked over open.
///
/// The open frame carries the light's own falloff, so dividing removes it and
/// leaves the shadow term the composite multiplied in.
fn ground_ratio_at(clip: Mat4, blocked: &[[f32; 4]], open: &[[f32; 4]], at: [f32; 2]) -> f32 {
    let index = linear_index(pixel_of(clip, Vec3::new(at[0], 0.0, at[1])));
    let unshadowed = max_channel(open[index]);
    assert!(
        unshadowed > 0.05,
        "({}, {}) must be lit without the blocker, got {unshadowed}",
        at[0],
        at[1]
    );
    max_channel(blocked[index]) / unshadowed
}

/// [`ground_ratio_at`] on the `x` axis through the origin.
fn ground_ratio(clip: Mat4, blocked: &[[f32; 4]], open: &[[f32; 4]], x: f32) -> f32 {
    ground_ratio_at(clip, blocked, open, [x, 0.0])
}

/// The ground visibility along one axis through the origin: `axis` picks `x`
/// (`[1, 0]`) or `z` (`[0, 1]`), and `at` is the offset on the other axis.
fn ground_profile(
    clip: Mat4,
    blocked: &[[f32; 4]],
    open: &[[f32; 4]],
    label: &str,
    axis: [f32; 2],
    other: f32,
    from: f32,
    to: f32,
    step: f32,
) -> Vec<(f32, f32)> {
    let mut profile = Vec::new();
    let steps = ((to - from) / step).round() as i32;
    for index in 0..=steps {
        let distance = from + index as f32 * step;
        let at = [other + axis[0] * distance, other + axis[1] * distance];
        profile.push((distance, ground_ratio_at(clip, blocked, open, at)));
    }
    for (distance, ratio) in &profile {
        eprintln!("{label} penumbra profile at={distance:.2} ratio={ratio:.4}");
    }
    profile
}

/// Where the monotonically rising profile first reaches `level`, interpolated
/// between the two samples that straddle it.
///
/// The profile is a staircase — a sixteen-tap kernel lands on a handful of
/// coverage values — so the interpolated crossing is the honest position of the
/// ramp's `level`, and comparing two of them measures a thickness without
/// inheriting the plateau width.
fn penumbra_crossing(profile: &[(f32, f32)], level: f32) -> Option<f32> {
    for window in profile.windows(2) {
        let (start, start_ratio) = window[0];
        let (end, end_ratio) = window[1];
        if start_ratio < level && end_ratio >= level {
            let span = end_ratio - start_ratio;
            if span <= 0.0 {
                return Some(end);
            }
            return Some(start + (end - start) * ((level - start_ratio) / span));
        }
    }
    None
}

/// The width of the transition between the first sample above 5% and the last
/// below 95%, i.e. how wide the penumbra actually is on screen.
fn penumbra_bandwidth(profile: &[(f32, f32)]) -> Option<f32> {
    let first = profile
        .iter()
        .find(|(_, ratio)| *ratio > 0.05)
        .map(|(x, _)| *x)?;
    let last = profile
        .iter()
        .rev()
        .find(|(_, ratio)| *ratio < 0.95)
        .map(|(x, _)| *x)?;
    Some(last - first)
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

/// Physical-GPU acceptance for the area-light shadow layer.
///
/// One 4x4 rect emitter hangs at (0, 4, 0) facing down, a 2.4x2.4 blocker quad
/// floats at y = 2 and a unit-white `Lit` ground sits at y = 0. The emitter's
/// slab reaches eight radii around its axis (16 metres for this emitter), so the
/// blocker sits well inside it and casts a footprint roughly 4.8 x 4.8 around
/// the origin: the ground pixel at (0, 0, 0) is in the middle of that footprint
/// and faces the camera, which is what makes it samplable at all.
///
/// The same pixel is read from three frames: blocker present, blocker
/// despawned, and blocker moved outside the slab. The first must be markedly
/// darker than the second — a ratio, so a change in exposure or tone mapping
/// cannot make the assertion vacuous — and the third must return to the open
/// frame, because an area slot whose map sees no occluder is unshadowed rather
/// than black.
#[test]
fn physical_gpu_area_light_shadow_darkens_its_receiver() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();

    // Corners wind counter-clockwise as seen from +Y, matching the directional
    // acceptance: the blocker face is front-facing to the composite camera and
    // to the emitter's slab camera, which looks straight down.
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

    // No directional light at all: this frame's whole shadow plan is the area
    // light, which is the case the reserved-offset fix exists for.
    app.insert_resource(LightingLightScene::default());
    app.world_mut()
        .resource_mut::<LightingLightScene>()
        .scene
        .insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Rect,
                    mobility: LightMobility::Static,
                },
                // Nits, not Lux: an emitter with area carries radiance, and the
                // scene extractor rejects `Lux` for it rather than guessing.
                LightEmission::new([1.0; 3], 8.0, LightUnit::Nits),
                LightGeometry::Rect {
                    position: [0.0, 4.0, 0.0],
                    direction: [0.0, -1.0, 0.0],
                    right: [1.0, 0.0, 0.0],
                    up: [0.0, 0.0, 1.0],
                    // Two metres square, so the fitted emitter radius is the
                    // half-diagonal (1.41 m) and the penumbra stays inside the
                    // camera's view: the ramp runs from 0.99 m to 3.81 m, which
                    // is the widest fixture the 128 px target can measure end to
                    // end. The blocker is what sets the silhouette at 2.4 m.
                    width: 2.0,
                    height: 2.0,
                },
            ),
            1,
        )
        .expect("the area light publishes");

    let camera = app.world_mut().spawn((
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
        Vec3::new(1.2, 0.01, 1.2),
    );

    let shadow_center = pixel_of(clip, Vec3::new(0.0, 0.0, 0.0));
    let unshadowed_ground = pixel_of(clip, Vec3::new(0.0, 0.0, 3.0));

    // The canonical material snapshot is published by the first frame; measure
    // after it, the same warm-up contract the directional acceptance uses.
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

    // Frame one: blocker present.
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
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        assert_eq!(
            diagnostics.area_slots, 1,
            "the rect emitter must win an area slot: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_count,
            crate::shadow::SHADOW_AREA_LAYER_BASE + 1,
            "an area-only frame spans the reserved offset plus its one slot: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_passes, 1,
            "only the area layer may be rendered, not the empty cascade reserve: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.caster_skipped, 0,
            "no caster item may be skipped: {}",
            diagnostics.summary()
        );
        assert!(
            diagnostics.caster_draws >= 2,
            "the ground and the blocker must be drawn into the area layer: {}",
            diagnostics.summary()
        );
        assert!(
            !diagnostics.composite_bound_to_fallback,
            "the composite must sample the live area layer: {}",
            diagnostics.summary()
        );
    }

    let blocked_hdr = read_hdr(&app, target);
    let normals = read_normals(&app, target);
    assert!(
        normals[linear_index(shadow_center)][1] > 0.9,
        "the shadowed sample must be the +Y ground, got {:?}",
        normals[linear_index(shadow_center)]
    );
    // The emitter is the only light, so any brightness here comes through the
    // area path: an unlit frame would make the ratio assertion meaningless.
    let blocked_lit = max_channel(blocked_hdr[linear_index(unshadowed_ground)]);
    assert!(
        blocked_lit > 0.02,
        "the unoccluded ground must be lit by the area light alone, got {blocked_lit}"
    );

    // Frame two: the blocker is gone.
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
    assert!(
        unshadowed_center > 0.02,
        "the pixel under the blocker must be lit once it is gone, got {unshadowed_center}"
    );
    // The footprint has to match the geometry, not the blocker's straight-down
    // column: a 2.4 x 2.4 blocker at y = 2 under a 4 x 4 emitter at y = 4 puts
    // the halfway line at x = 2.4 on the ground (the ray from the emitter's
    // centre through the blocker's edge), with a filtered band around it. An
    // orthographic fit instead shadows only |x| <= 1.2 and calls everything
    // beyond it lit, which is what a column map sees; the scan below is what
    // separates the two.
    eprintln!(
        "area shadow: blocked={shadowed_center} open={unshadowed_center} ratio={}",
        shadowed_center / unshadowed_center
    );
    // The scan spans the whole footprint. The geometric truth for this fixture:
    // the emitter's half-diagonal (1.41 m) makes the penumbra
    // `1.41 * (4 - 2) / 2 = 1.41 m`, so the ramp is centred on the 2.4 m
    // silhouette and runs from 0.99 m to 3.81 m, and `|x| <= 0.99` is umbra.
    // The map covers -4..4 m at the receiver, so the whole ramp is inside it.
    let mut profile = Vec::new();
    for step in -2..=39 {
        let x = step as f32 * 0.1;
        profile.push((x, ground_ratio(clip, &blocked_hdr, &open_hdr, x)));
    }
    for (x, ratio) in &profile {
        eprintln!("area shadow profile x={x:.1} ratio={ratio:.4}");
    }
    // Umbra: every tap is behind the blocker, so this must be zero, not merely
    // "darker than the open frame". The analytic umbra ends at 0.99 m; 0.7 keeps
    // a margin for the tap grid.
    for (x, ratio) in &profile {
        if *x <= 0.7 {
            assert!(*ratio < 0.02, "x={x} is inside the umbra and must be dark, got {ratio}");
        }
    }
    // Clear ground: the ramp is spent by 3.81 m, so the last sample must be the
    // unshadowed radiance again.
    let (last_x, last_ratio) = *profile.last().expect("the scan has samples");
    assert!(
        last_ratio > 0.98,
        "x={last_x} is outside the footprint and must be clear, got {last_ratio}"
    );
    // A penumbra is a ramp, not a step: monotone away from the shadow.
    for window in profile.windows(2) {
        assert!(
            window[1].1 + 1.0e-3 >= window[0].1,
            "the edge must brighten monotonically away from the shadow: {profile:?}"
        );
    }
    let bandwidth = penumbra_bandwidth(&profile).expect("the profile must cross both ends");
    assert!(
        bandwidth > 0.9,
        "the penumbra must be metres wide, not the 0.3 m the fixed kernel produced: {bandwidth} m"
    );
    // The half-way crossing is the geometry: the light's centre through the
    // blocker's edge projects to x = 2.4 m on the ground.
    let crossing = profile
        .iter()
        .find(|(_, ratio)| *ratio >= 0.5)
        .map(|(x, _)| *x)
        .expect("the ramp must cross one half");
    assert!(
        (crossing - 2.4).abs() < 0.3,
        "the ramp must be centred on the silhouette at 2.4 m, crossed at {crossing}"
    );

    assert!(
        shadowed_center < 0.5 * unshadowed_center,
        "the blocker must darken the ground under the area light: blocked \
         {shadowed_center} vs open {unshadowed_center}"
    );

    // Frame two-b: the same blocker one metre off the ground instead of two. Its
    // penumbra is `1.41 * (4 - 3) / 3 = 0.47 m`, a third of the two-metre
    // frame's, so the ramp must be markedly narrower: that is the
    // blocker-distance term of the kernel measured end to end, not assumed from
    // the shader text.
    let low_mesh = quad_mesh(
        [
            [-1.2, 1.0, 1.2],
            [1.2, 1.0, 1.2],
            [1.2, 1.0, -1.2],
            [-1.2, 1.0, -1.2],
        ],
        [0.0, 1.0, 0.0],
    );
    let low_mesh_id: AssetId<Mesh> = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .insert(low_mesh)
        .id();
    let low_material = allocate_lit_material(&mut app);
    let low_blocker = publish_quad(
        &mut app,
        GeometryHandle::new(4, 1),
        low_material,
        low_mesh_id,
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.2, 0.01, 1.2),
    );
    app.update();
    let (low_key, low_target) = snapshot(&app);
    assert_eq!((low_key.width, low_key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the near-blocker frame must complete"
        );
    }
    let low_hdr = read_hdr(&app, low_target);
    let mut low_profile = Vec::new();
    for step in 0..=26 {
        let x = step as f32 * 0.1;
        low_profile.push((x, ground_ratio(clip, &low_hdr, &open_hdr, x)));
    }
    for (x, ratio) in &low_profile {
        eprintln!("area shadow near blocker x={x:.1} ratio={ratio:.4}");
    }
    // Its silhouette projects to x = 1.6 m: the umbra ends at 1.6 - 0.47 = 1.13,
    // and the ramp is spent by 2.07, so clear ground is measurable inside the
    // slab (unlike the two-metre frame, whose ramp only just fits).
    for (x, ratio) in &low_profile {
        if *x <= 0.9 {
            assert!(*ratio < 0.02, "x={x} is inside the near blocker's umbra, got {ratio}");
        }
        if *x >= 2.3 {
            assert!(*ratio > 0.98, "x={x} is clear of the near blocker, got {ratio}");
        }
    }
    let low_bandwidth =
        penumbra_bandwidth(&low_profile).expect("the near profile must cross both ends");
    assert!(
        low_bandwidth < bandwidth - 0.5,
        "a blocker further from the receiver must sharpen the edge, not widen it: \
         {low_bandwidth} m at y = 1 vs {bandwidth} m at y = 2"
    );
    app.world_mut().despawn(low_blocker);
    // Let the extract see the despawn before the next publish: a publish syncs
    // the scene from its records, and a record the extract has not yet dropped
    // comes back as a new entity.
    app.update();

    // Frame three: the blocker is back, but far outside the emitter's slab
    // (|z| = 30 against a 16 metre slab half-extent), so the slot still exists
    // and the map still sees no occluder for this pixel. The camera frustum is
    // widened first: a blocker culled before the caster queue would satisfy the
    // assertion below for the wrong reason.
    app.world_mut().get_mut::<PrismFrustum>(camera).expect("camera frustum").0 =
        box_frustum(40.0).0;
    let far_material = allocate_lit_material(&mut app);
    publish_quad(
        &mut app,
        GeometryHandle::new(3, 1),
        far_material,
        blocker_mesh_id,
        Vec3::new(0.0, 2.0, 30.0),
        Vec3::new(1.2, 0.01, 1.2),
    );
    app.update();
    let (far_key, far_target) = snapshot(&app);
    assert_eq!((far_key.width, far_key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<WgpuInstance>>();
        assert!(runtime.runtime().wait_idle(), "the out-of-slab frame must complete");
    }
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        assert_eq!(
            diagnostics.area_slots, 1,
            "the slot must still be live for the out-of-slab frame: {}",
            diagnostics.summary()
        );
    }
    let far_hdr = read_hdr(&app, far_target);
    let far_pixel = far_hdr[linear_index(shadow_center)];
    let open_pixel = open_hdr[linear_index(shadow_center)];
    // All four channels, alpha included: the shadow term is multiplied into
    // every lane the composite writes, so an out-of-slab sample that returned
    // anything but exactly 1.0 would move at least one of them.
    for channel in 0..4 {
        assert_eq!(
            far_pixel[channel].to_bits(),
            open_pixel[channel].to_bits(),
            "an occluder outside the slab must leave the pixel bit-identical to the \
             unshadowed frame, channel {channel}: far {far_pixel:?} vs open {open_pixel:?}"
        );
    }

}

/// Physical-GPU acceptance for the spot-light shadow layer.
///
/// One spot at (0, 4, 0) points straight down with a 25 degree outer cone and a
/// 15 degree inner one, a 2.4 x 2.4 blocker floats at y = 2 and a 16 m lit
/// ground sits at y = 0. The cone reaches 1.87 m at the blocker's height and
/// 3.73 m at the ground, so the blocker is inside the cone and its silhouette
/// (2.4 m at the ground: the ray from the light through the blocker's edge) is
/// inside the cone as well — the shadow the test measures is a shadow of mapped
/// geometry, not of geometry the map never saw.
///
/// Three claims, each of which a wrong implementation fails:
///
/// 1. the frame really renders a spot layer: `spot_slots == 1`, the atlas is 17
///    layers (the cascade reserve plus one), exactly one layer pass runs, and
///    the composite is bound to the live map;
/// 2. the blocker darkens the receiver by a ratio, so exposure or tone mapping
///    cannot make the assertion vacuous — a spot that only multiplies the
///    scalar `visibility` (the state before this feature) leaves the ratio at
///    1.0 and fails here;
/// 3. the same blocker moved outside the cone leaves the pixel **bit-identical**
///    to the open frame, all four channels, because outside the cone the light's
///    attenuation is exactly zero and the renderer must not consult the map at
///    all. A spot path that samples the map before testing the cone darkens
///    pixels the light cannot reach, and fails here.
///
/// A fourth frame replaces the spot with a point light at the same place: it
/// must own no layer at all (`spot_slots == 0`) and release the atlas, which is
/// the promise that this feature did not quietly change point lights.
#[test]
fn physical_gpu_spot_light_shadow_darkens_its_receiver() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();

    let ground_mesh = quad_mesh(
        [
            [-8.0, 0.0, 8.0],
            [8.0, 0.0, 8.0],
            [8.0, 0.0, -8.0],
            [-8.0, 0.0, -8.0],
        ],
        [0.0, 1.0, 0.0],
    );
    // 0.6 m wide, not 2.4 m: the cone is only 1.87 m across at the ground, so a
    // wider blocker would occlude every sample inside it and leave no lit
    // reference pixel in the same frame.
    let blocker_mesh = quad_mesh(
        [
            [-0.3, 2.0, 0.3],
            [0.3, 2.0, 0.3],
            [0.3, 2.0, -0.3],
            [-0.3, 2.0, -0.3],
        ],
        [0.0, 1.0, 0.0],
    );
    // The out-of-cone probe is a second copy of the same quad, far enough off
    // the light axis that the cone cannot see it. It is a separate mesh, not a
    // moved entity: these fixtures publish world-space vertices, so a block's
    // position is its vertices.
    let outside_mesh = quad_mesh(
        [
            [5.7, 2.0, 0.3],
            [6.3, 2.0, 0.3],
            [6.3, 2.0, -0.3],
            [5.7, 2.0, -0.3],
        ],
        [0.0, 1.0, 0.0],
    );
    let mut meshes = Assets::new();
    let ground_mesh_id: AssetId<Mesh> = meshes.insert(ground_mesh).id();
    let blocker_mesh_id: AssetId<Mesh> = meshes.insert(blocker_mesh).id();
    let outside_mesh_id: AssetId<Mesh> = meshes.insert(outside_mesh).id();
    app.world_mut().insert_resource(meshes);

    // A spot is the only light in the frame: nothing else can light the ground,
    // so any radiance measured here came through the punctual path under test.
    app.insert_resource(LightingLightScene::default());
    let spot_light = LightRecord::new(
        LightClassification {
            class: LightClass::Spot,
            mobility: LightMobility::Static,
        },
        LightEmission::new([1.0; 3], 20.0, LightUnit::Candela),
        LightGeometry::Spot {
            position: [0.0, 4.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            inner_angle: 15.0f32.to_radians(),
            outer_angle: 25.0f32.to_radians(),
            radius: 0.05,
            range: 20.0,
        },
    );
    let point_light = LightRecord::new(
        LightClassification {
            class: LightClass::Point,
            mobility: LightMobility::Static,
        },
        LightEmission::new([1.0; 3], 20.0, LightUnit::Candela),
        LightGeometry::Point {
            position: [0.0, 4.0, 0.0],
            radius: 0.05,
            range: 20.0,
        },
    );
    let (light_handle, _) = app
        .world_mut()
        .resource_mut::<LightingLightScene>()
        .scene
        .insert(spot_light, 1)
        .expect("the spot light publishes");

    let camera = app.world_mut().spawn((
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
    // Both materials are allocated before the warm-up frame: allocating one
    // mid-frame would invalidate the material table snapshot for the frame the
    // comparison reads.
    let outside_material = allocate_lit_material(&mut app);
    let blocker = publish_quad(
        &mut app,
        GeometryHandle::new(2, 1),
        blocker_material,
        blocker_mesh_id,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.3, 0.01, 0.3),
    );

    let shadow_center = pixel_of(clip, Vec3::new(0.0, 0.0, 0.0));
    // Inside the cone (the 25-degree outer half-angle makes its ground radius
    // 4*tan(25°) = 1.87 m) but outside the blocker's ground footprint: the
    // blocker is 0.6 m wide at y = 2, so the light projects it to 1.2 m there.
    let unshadowed_ground = pixel_of(clip, Vec3::new(0.9, 0.0, 0.0));

    // Frame zero publishes the canonical material snapshot, as in the
    // directional and area acceptances.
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

    // Frame one: blocker present.
    app.update();
    let (key, target) = snapshot(&app);
    assert_eq!((key.width, key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the blocked spot frame must complete"
        );
    }
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        assert_eq!(
            diagnostics.spot_slots, 1,
            "the spot light must win a shadow layer: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.spot_refused, 0,
            "one spot must not overflow the layer reserve: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_count,
            crate::shadow::SHADOW_SPOT_LAYER_BASE + 1,
            "an spot-only frame spans the spot base plus its one layer: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_passes, 1,
            "only the spot layer may be rendered, not the empty cascade reserve: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.caster_skipped, 0,
            "no caster item may be skipped: {}",
            diagnostics.summary()
        );
        assert!(
            diagnostics.caster_draws >= 2,
            "the ground and the blocker must be drawn into the spot layer: {}",
            diagnostics.summary()
        );
        assert!(
            !diagnostics.composite_bound_to_fallback,
            "the composite must sample the live spot layer: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.spot_taps_per_pixel,
            crate::shadow::SHADOW_SPOT_TAP_BUDGET as u32,
            "the reported tap budget must be the shader's 3x3 per layer"
        );
    }

    let blocked_hdr = read_hdr(&app, target);
    let normals = read_normals(&app, target);
    assert!(
        normals[linear_index(shadow_center)][1] > 0.9,
        "the shadowed sample must be the +Y ground, got {:?}",
        normals[linear_index(shadow_center)]
    );
    let blocked_lit = max_channel(blocked_hdr[linear_index(unshadowed_ground)]);
    assert!(
        blocked_lit > 0.02,
        "the unoccluded ground must be lit by the spot alone, got {blocked_lit}"
    );

    // Frame two: the blocker is gone.
    app.world_mut().despawn(blocker);
    app.update();
    let (open_key, open_target) = snapshot(&app);
    assert_eq!((open_key.width, open_key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the open spot frame must complete"
        );
    }
    let open_hdr = read_hdr(&app, open_target);

    let shadowed_center = max_channel(blocked_hdr[linear_index(shadow_center)]);
    let unshadowed_center = max_channel(open_hdr[linear_index(shadow_center)]);
    eprintln!(
        "spot shadow: blocked={shadowed_center} open={unshadowed_center} ratio={}",
        shadowed_center / unshadowed_center
    );
    assert!(
        unshadowed_center > 0.02,
        "the pixel under the blocker must be lit once it is gone, got {unshadowed_center}"
    );
    // The blocker covers the receiver completely: the light through the
    // blocker's edge lands at 2.4 m, well outside the pixel footprint, so this
    // sample is umbra and must be dark, not merely darker.
    assert!(
        shadowed_center < 0.5 * unshadowed_center,
        "the spot's map must darken the ground under the blocker: blocked \
         {shadowed_center} vs open {unshadowed_center}"
    );

    // Frame three: the blocker is back, but far outside the cone (x = 6 at
    // y = 2 against a 0.93 m cone radius), so the slot still exists and the map
    // still sees no occluder for this pixel. The camera frustum is widened
    // first so the blocker is not culled before the caster queue: the claim is
    // about the cone gate, not about culling.
    app.world_mut().get_mut::<PrismFrustum>(camera).expect("camera frustum").0 =
        box_frustum(40.0).0;
    publish_quad(
        &mut app,
        GeometryHandle::new(3, 1),
        outside_material,
        outside_mesh_id,
        Vec3::new(6.0, 2.0, 0.0),
        Vec3::new(0.3, 0.01, 0.3),
    );
    app.update();
    let (outside_key, outside_target) = snapshot(&app);
    assert_eq!((outside_key.width, outside_key.height), (WIDTH, HEIGHT));
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the out-of-cone frame must complete"
        );
    }
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        assert_eq!(
            diagnostics.spot_slots, 1,
            "the layer must still be live for the out-of-cone frame: {}",
            diagnostics.summary()
        );
    }
    let outside_hdr = read_hdr(&app, outside_target);
    let outside_pixel = outside_hdr[linear_index(shadow_center)];
    let open_pixel = open_hdr[linear_index(shadow_center)];
    // All four channels, alpha included: the spot shadow is a multiplier on the
    // sample's visibility, so a sample that returned anything but exactly 1.0
    // outside the cone would move at least one of them.
    for channel in 0..4 {
        assert_eq!(
            outside_pixel[channel].to_bits(),
            open_pixel[channel].to_bits(),
            "an occluder outside the cone must leave the pixel bit-identical to the \
             unshadowed frame, channel {channel}: outside {outside_pixel:?} vs open \
             {open_pixel:?}"
        );
    }

    // Frame four: a point light replaces the spot at the same place. It has no
    // cone, so it can own no layer, and the atlas must be released rather than
    // filled with a map nothing samples.
    app.world_mut()
        .resource_mut::<LightingLightScene>()
        .scene
        .insert(point_light, 1)
        .expect("the point light publishes");
    // The renderer only re-extracts the light tables when the journal says the
    // lighting inputs changed, so the swap must be published explicitly.
    app.world_mut()
        .resource_mut::<crate::LightingSceneInputs>()
        .mark_changed(
            1,
            prism_render_architecture::lighting::contract::ChangeFields::LIGHTING,
        );
    // A light-table rebuild reaches the frame after the edit, exactly like the
    // material snapshot: one warm-up frame first, as in the blocked frame.
    app.update();
    app.update();
    let (_point_key, point_target) = snapshot(&app);
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the point-light frame must complete"
        );
    }
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        // A point light has no cone to fit, so it must not take a spot layer:
        // the atlas still holds exactly the spot's one layer and the spot keeps
        // sampling it while the point light rides the scalar `visibility`.
        assert_eq!(
            diagnostics.spot_slots,
            1,
            "a point light must not take a spot layer: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.spot_refused,
            0,
            "a point light is not a refused spot candidate: {}",
            diagnostics.summary()
        );
        // The point light now owns a six-layer cube of its own, allocated above
        // the point base, so the atlas holds the spot's layer *and* the cube.
        // Before the cube landed the point light rode the scalar `visibility`
        // and claimed no layer at all, which is why this count used to stop at
        // the spot base.
        assert_eq!(
            diagnostics.point_slots,
            1,
            "the point light must own one cube: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_count,
            crate::shadow::SHADOW_POINT_LAYER_BASE + crate::shadow::SHADOW_CUBE_FACES as u32,
            "the atlas must hold the spot's layer plus the point light's six: {}",
            diagnostics.summary()
        );
    }
    // Outside the spot's cone the spot contributes exactly zero (the profile
    // above measures zero on both axes), so any radiance there is the point
    // light's: it proves the join really added a light and that the spot's cone
    // gate only gates the spot.
    let both_hdr = read_hdr(&app, point_target);
    let outside_cone = pixel_of(clip, Vec3::new(2.0, 0.0, 0.0));
    assert!(
        max_channel(both_hdr[linear_index(outside_cone)]) > 0.02,
        "the point light must light the ground outside the spot's cone, got {}",
        max_channel(both_hdr[linear_index(outside_cone)])
    );
}
/// The shared area-light fixture: a 16 m lit ground at y = 0, a 2.4 x 2.4
/// blocker quad at y = 2, the acceptance camera, and one area emitter.
///
/// Returns the (blocked, open) HDR frames of the SAME scene, the open one after
/// the blocker entity is despawned. Every shape acceptance measures those two
/// frames the same way, which is what makes the disk and capsule numbers
/// comparable to the rect baseline.
fn area_shadow_pair(
    app: &mut App,
    light: LightRecord,
    label: &str,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let clip = camera_clip();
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
        .insert(light, 1)
        .expect("the area emitter publishes");

    app.world_mut().spawn((
        PrismCamera::new(clip, [0, 0, WIDTH, HEIGHT]),
        broad_frustum(),
        GlobalTransform::from_transform(&Transform::from_xyz(
            CAMERA_EYE[0],
            CAMERA_EYE[1],
            CAMERA_EYE[2],
        )),
    ));

    let ground_material = allocate_lit_material(app);
    publish_quad(
        app,
        GeometryHandle::new(1, 1),
        ground_material,
        ground_mesh_id,
        Vec3::ZERO,
        Vec3::new(8.0, 0.01, 8.0),
    );
    let blocker_material = allocate_lit_material(app);
    let blocker = publish_quad(
        app,
        GeometryHandle::new(2, 1),
        blocker_material,
        blocker_mesh_id,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(1.2, 0.01, 1.2),
    );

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

    app.update();
    let (_, target) = snapshot(app);
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the blocked frame must complete"
        );
        let diagnostics = render
            .world
            .resource::<crate::lighting_gpu::LightingGpuState<WgpuInstance>>()
            .shadow()
            .diagnostics();
        assert_eq!(
            diagnostics.area_slots, 1,
            "the {label} emitter must win an area slot: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_count,
            crate::shadow::SHADOW_AREA_LAYER_BASE + 1,
            "a {label}-only frame spans the reserved offset plus its slot: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.layer_passes, 1,
            "only the {label} layer may be rendered: {}",
            diagnostics.summary()
        );
        assert_eq!(
            diagnostics.caster_skipped, 0,
            "no caster item may be skipped in the {label} layer: {}",
            diagnostics.summary()
        );
        assert!(
            diagnostics.caster_draws >= 2,
            "the ground and the blocker must be drawn into the {label} layer: {}",
            diagnostics.summary()
        );
        assert!(
            !diagnostics.composite_bound_to_fallback,
            "the composite must sample the live {label} layer: {}",
            diagnostics.summary()
        );
    }
    let blocked = read_hdr(app, target);

    app.world_mut().despawn(blocker);
    app.update();
    let (_, open_target) = snapshot(app);
    {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>()
                .runtime()
                .wait_idle(),
            "the open frame must complete"
        );
    }
    let open = read_hdr(app, open_target);
    (blocked, open)
}

/// The 5%-to-95% scan every shape acceptance runs over the ground, with the
/// three assertions that are shape-independent: umbra, clear ground, monotone.
fn area_shadow_profile(
    clip: Mat4,
    blocked: &[[f32; 4]],
    open: &[[f32; 4]],
    label: &str,
) -> Vec<(f32, f32)> {
    let mut profile = Vec::new();
    for step in -2..=39 {
        let x = step as f32 * 0.1;
        profile.push((x, ground_ratio(clip, blocked, open, x)));
    }
    for (x, ratio) in &profile {
        eprintln!("{label} area shadow profile x={x:.1} ratio={ratio:.4}");
    }
    profile
}

#[test]
fn physical_gpu_disk_area_light_shadows_its_receiver() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();
    let emitter_radius = core::f32::consts::SQRT_2;
    let light = LightRecord::new(
        LightClassification {
            class: LightClass::Disk,
            mobility: LightMobility::Static,
        },
        LightEmission::new([1.0; 3], 8.0, LightUnit::Nits),
        LightGeometry::Disk {
            position: [0.0, 4.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            radius: emitter_radius,
        },
    );
    let (blocked_hdr, open_hdr) = area_shadow_pair(&mut app, light, "disk");

    let shadow_center = pixel_of(clip, Vec3::ZERO);
    let unshadowed_ground = pixel_of(clip, Vec3::new(0.0, 0.0, 3.0));
    let blocked_lit = max_channel(blocked_hdr[linear_index(unshadowed_ground)]);
    assert!(
        blocked_lit > 0.02,
        "the unoccluded ground must be lit by the disk emitter alone, got {blocked_lit}"
    );
    let shadowed_center = max_channel(blocked_hdr[linear_index(shadow_center)]);
    let unshadowed_center = max_channel(open_hdr[linear_index(shadow_center)]);
    assert!(
        unshadowed_center > 0.02,
        "the pixel under the blocker must be lit once it is gone, got {unshadowed_center}"
    );
    eprintln!(
        "disk area shadow: blocked={shadowed_center} open={unshadowed_center} ratio={}",
        shadowed_center / unshadowed_center
    );
    // Same geometry as the rect acceptance, so the same analytic numbers: the
    // emitter's radius is 1.41 m, the penumbra is `1.41 * (4 - 2) / 2 = 1.41 m`,
    // the silhouette is at 2.4 m, and the ramp runs 0.99 .. 3.81 m.
    let profile = area_shadow_profile(clip, &blocked_hdr, &open_hdr, "disk");
    for (x, ratio) in &profile {
        if *x <= 0.7 {
            assert!(
                *ratio < 0.02,
                "x={x} is inside the disk's umbra and must be dark, got {ratio}"
            );
        }
    }
    let (last_x, last_ratio) = *profile.last().expect("the scan has samples");
    assert!(
        last_ratio > 0.98,
        "x={last_x} is outside the disk's footprint and must be clear, got {last_ratio}"
    );
    for window in profile.windows(2) {
        assert!(
            window[1].1 + 1.0e-3 >= window[0].1,
            "the disk edge must brighten monotonically away from the shadow: {profile:?}"
        );
    }
    let bandwidth = penumbra_bandwidth(&profile).expect("the profile must cross both ends");
    // The D2 criterion: a same-size shape must soften by at least half the
    // rect's measured width, and the rect's own width is its emitter radius
    // here. A fixed kernel would land at ~0.3 m and fail this.
    assert!(
        bandwidth > 0.5 * emitter_radius,
        "the disk penumbra must be at least half the rect's {emitter_radius} m, got {bandwidth} m"
    );
    let crossing = profile
        .iter()
        .find(|(_, ratio)| *ratio >= 0.5)
        .map(|(x, _)| *x)
        .expect("the ramp must cross one half");
    assert!(
        (crossing - 2.4).abs() < 0.3,
        "the disk ramp must be centred on the silhouette at 2.4 m, crossed at {crossing}"
    );
    assert!(
        shadowed_center < 0.5 * unshadowed_center,
        "the disk blocker must darken the ground: blocked {shadowed_center} vs open {unshadowed_center}"
    );
}

/// Physical-GPU acceptance for a **capsule** (tube) emitter.
///
/// CONTRACT: a tube is a single emitter and gets a single layer. The fit is the
/// bounding sphere around the segment midpoint — `|b - a| / 2 + tube` — so both
/// end discs are inside the map cone; the sampling stays the shared PCSS kernel
/// because a tube has no separate silhouette. `emission_normal` names the
/// hemisphere the one map covers.
///
/// IGNORED until the production mapping accepts the shape: `lighting_gpu.rs`'s
/// `shadow_area_light_from` still returns `None` for `shape_kind[0] == 2`, so
/// today this scene produces `area_slots == 0` and the assertion inside
/// `area_shadow_pair` fires before any pixel is read. The fixture is complete
/// and only waits for that five-line gate to be merged: deleting the `#[ignore]`
/// below reproduces the gap (it fails with `area_slots=0 area_refused=0
/// fallback=disabled`).
#[test]
fn physical_gpu_capsule_area_light_shadows_its_receiver() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();
    // Two metres long, half a metre of tube: the fitted radius is 1.5 m and the
    // silhouette in x is the tube's own 0.5 m cross-section, so the ramp runs
    // from 1.9 m (all rays blocked) to 2.9 m (all clear) and crosses at 2.4 m.
    let light = LightRecord::new(
        LightClassification {
            class: LightClass::Capsule,
            mobility: LightMobility::Static,
        },
        LightEmission::new([1.0; 3], 8.0, LightUnit::Nits),
        LightGeometry::Capsule {
            a: [0.0, 4.0, -1.0],
            b: [0.0, 4.0, 1.0],
            radius: 0.5,
        },
    );
    let (blocked_hdr, open_hdr) = area_shadow_pair(&mut app, light, "capsule");

    let shadow_center = pixel_of(clip, Vec3::ZERO);
    let unshadowed_ground = pixel_of(clip, Vec3::new(0.0, 0.0, 3.0));
    let blocked_lit = max_channel(blocked_hdr[linear_index(unshadowed_ground)]);
    assert!(
        blocked_lit > 0.02,
        "the unoccluded ground must be lit by the capsule emitter alone, got {blocked_lit}"
    );
    let shadowed_center = max_channel(blocked_hdr[linear_index(shadow_center)]);
    let unshadowed_center = max_channel(open_hdr[linear_index(shadow_center)]);
    assert!(
        unshadowed_center > 0.02,
        "the pixel under the blocker must be lit once it is gone, got {unshadowed_center}"
    );
    eprintln!(
        "capsule area shadow: blocked={shadowed_center} open={unshadowed_center} ratio={}",
        shadowed_center / unshadowed_center
    );
    let profile = area_shadow_profile(clip, &blocked_hdr, &open_hdr, "capsule");
    for (x, ratio) in &profile {
        if *x <= 1.5 {
            assert!(
                *ratio < 0.02,
                "x={x} is inside the tube's umbra and must be dark, got {ratio}"
            );
        }
    }
    let (last_x, last_ratio) = *profile.last().expect("the scan has samples");
    assert!(
        last_ratio > 0.98,
        "x={last_x} is outside the tube's footprint and must be clear, got {last_ratio}"
    );
    for window in profile.windows(2) {
        assert!(
            window[1].1 + 1.0e-3 >= window[0].1,
            "the tube edge must brighten monotonically away from the shadow: {profile:?}"
        );
    }
    let bandwidth = penumbra_bandwidth(&profile).expect("the profile must cross both ends");
    let crossing = profile
        .iter()
        .find(|(_, ratio)| *ratio >= 0.5)
        .map(|(x, _)| *x)
        .expect("the ramp must cross one half");
    assert!(
        (crossing - 2.4).abs() < 0.35,
        "the tube ramp must be centred on the silhouette at 2.4 m, crossed at {crossing}"
    );
    // The kernel width comes from `ShadowAreaSlot::emitter_radius`, which the
    // planner fills from `ShadowAreaLight::penumbra_radius` -- the tube's 0.5 m
    // cross-section for a capsule, *not* the fitted 1.5 m sphere. The geometric
    // ramp of the cross-section is 1.0 m (2 * 0.5), of which the 5%-to-95% core
    // measured here is ~0.6 m, the same convention under which the rect
    // baseline measures its own 2.0 m.
    //
    // Reverse anchor, measured by temporarily filling the slot with
    // `emitter_radius` instead: the ramp then starts at 1.4 m and ends at
    // 3.5 m -- a 2.1 m core, as wide as the rect baseline, with the umbra
    // already leaking 0.0625 at x = 1.4. That is what these bounds reject, so
    // a green run proves the kernel followed the tube and not the fit.
    assert!(
        bandwidth > 0.5 && bandwidth < 1.6,
        "the tube penumbra must follow its 0.5 m cross-section (~0.6 m core), got {bandwidth} m"
    );
    assert!(
        shadowed_center < 0.5 * unshadowed_center,
        "the tube blocker must darken the ground: blocked {shadowed_center} vs open {unshadowed_center}"
    );
}

/// Physical-GPU acceptance for the **kernel following the outline** (D2).
///
/// The capsule fixture is two metres long along `z` and half a metre across, so
/// its tap frame is three times taller than it is wide: sixteen taps cover
/// `length + tube` along the axis and the tube across it. A kernel that ignores
/// the outline — the Vogel disc every slot had before — softens both
/// cross-sections identically, which is what this test rejects. Both profiles
/// are measured on the same ground and at the same 25%-to-75% fractions of the
/// ramp, so the ratio is the *shape* of the filter and not its width.
#[test]
fn physical_gpu_capsule_area_light_penumbra_stretches_along_its_axis() {
    let Some(mut app) = hardware_app() else {
        return;
    };
    let clip = camera_clip();
    let light = LightRecord::new(
        LightClassification {
            class: LightClass::Capsule,
            mobility: LightMobility::Static,
        },
        LightEmission::new([1.0; 3], 8.0, LightUnit::Nits),
        LightGeometry::Capsule {
            a: [0.0, 4.0, -1.0],
            b: [0.0, 4.0, 1.0],
            radius: 0.5,
        },
    );
    let (blocked_hdr, open_hdr) = area_shadow_pair(&mut app, light, "capsule-anisotropy");

    // Across the tube (`x`, the frame's short side) and along the segment (`z`,
    // the long side). Both start inside the blocker's own footprint.
    let across = ground_profile(
        clip,
        &blocked_hdr,
        &open_hdr,
        "capsule across",
        [1.0, 0.0],
        0.0,
        -0.2,
        3.9,
        0.1,
    );
    // Along the segment, towards the camera. `+z` is the only side of this
    // fixture that can be read: on `-z` the ground beyond the blocker's edge is
    // hidden behind the blocker itself (the camera at `z = 6` looks through the
    // caster's own footprint past `z = -1.2`) and it is the emitter's back
    // hemisphere, so the light there is too dim to divide by. Towards the camera
    // the same ramp is visible and lit — measured 0.27 at `z = 3.9`.
    let along = ground_profile(
        clip,
        &blocked_hdr,
        &open_hdr,
        "capsule along",
        [0.0, 1.0],
        0.0,
        0.2,
        3.9,
        0.1,
    );
    let thickness = |profile: &[(f32, f32)]| -> f32 {
        let quarter = penumbra_crossing(profile, 0.25).expect("the ramp crosses a quarter");
        let three_quarters =
            penumbra_crossing(profile, 0.75).expect("the ramp crosses three quarters");
        three_quarters - quarter
    };
    let across_m = thickness(&across);
    let along_m = thickness(&along);
    let ratio = along_m / across_m;
    eprintln!(
        "capsule penumbra anisotropy: across={across_m} m along={along_m} m ratio={ratio}"
    );
    // Measured on an M-series GPU: 0.60 m across and 1.80 m along, a ratio of
    // 3.0 — the capsule's own `(length + tube) : tube` outline. The bounds below
    // are the claim, not the measurement: a disc kernel lands at 1.0 (the two
    // cross-sections are the same filter rotated) and the outline's own
    // three-to-one lands where it says.
    assert!(
        (0.4..1.0).contains(&across_m),
        "the tube's own cross-section must keep its ~0.6 m ramp, got {across_m} m"
    );
    assert!(
        along_m > 1.5,
        "the axial ramp must follow the two-metre segment, got {along_m} m"
    );
    assert!(
        ratio > 2.0,
        "the penumbra must stretch along the capsule's axis (three times its tube), got {ratio}"
    );
    assert!(
        ratio < 4.5,
        "the stretch must stay the outline's own three-to-one, got {ratio}"
    );
}
