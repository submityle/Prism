//! Resident device textures for the eight volumetric-cloud compute passes.
//!
//! The subsystem keeps its heavy state resident across frames rather than
//! re-uploading it every frame, mirroring the sizing/lifecycle contract the
//! architecture crate's
//! [`prism_render_architecture::volumetric::gpu::buffers`] scheduler defines.
//! Two homes split the resources by what they depend on:
//!
//! * [`VolumetricCloudDomain`] — the *view-independent* world cloud domain: the
//!   double-buffered weather map the semi-Lagrangian advection evolves, the 3D
//!   Perlin-Worley noise volume, the composed 3D density cache the ray-march and
//!   shadow march sample, the 3D multiple-scatter `LUT`, and the light-space
//!   `AVSM` cloud-shadow map. All are sized from
//!   [`PrismVolumetricCloudsSettings`] and rebuilt only when a domain resolution
//!   changes (or the device is replaced), so a steady-state scene never churns
//!   GPU allocations. Real CPU weather content seeds both weather copies on
//!   allocation and content changes, never on an unchanged frame.
//! * [`ViewVolumetricClouds`] — the *per-view* screen-space targets: the low-res
//!   ray-march scattering/transmittance target, the low-res resolved scatter
//!   target, and the double-buffered full-res reprojection history / output.
//!   Cached per [`RetainedViewEntity`] and reallocated only when the framebuffer
//!   extent changes, mirroring [`super::super::volumetrics`]'s per-view cache.
//!
//! Every texture is the `rgba16float` [`VC_STORAGE_FORMAT`] and carries
//! `STORAGE_BINDING | TEXTURE_BINDING` — each is written as a storage texture by
//! its producer pass and read as a sampled (`textureLoad`) texture by its
//! consumer pass, exactly the read/write split
//! `shaders/volumetric_clouds.wesl` declares. The weather map and the history
//! buffer are double-buffered and swapped by frame parity so the advection and
//! the temporal upsample read the previous frame while writing the next without
//! a hazard. The weather allocations also carry `COPY_DST` for content upload.

use bevy_core_pipeline::Core3d;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::ScheduleLabel;
use bevy_math::{UVec2, UVec3};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
        TextureDescriptor, TextureDimension, TextureUsages, TextureView, TextureViewDescriptor,
        TextureViewId,
    },
    renderer::{RenderDevice, RenderQueue},
    view::{ExtractedView, Msaa, RetainedViewEntity},
};

use crate::fabric_frame::RenderFabricFrame;

use super::super::resources::ViewVisibilityBuffer;
use super::super::runtime::PrismShadingSettings;
use super::abi::{
    GpuModelingParams, GpuMsLutParams, GpuNoiseBakeParams, GpuRaymarchParams,
    GpuScatterResolveParams, GpuShadowMarchParams, GpuUpsampleParams, GpuWeatherAdvectParams,
};
use super::pipeline::VC_STORAGE_FORMAT;
use super::settings::PrismVolumetricCloudsSettings;
use super::temporal::CloudExecution;
use super::weather::WeatherTextures;

/// Default sun direction (world-space, travelling from sun toward the scene)
/// used to fold a representative sun/view `cos_theta` into the scatter-resolve
/// phase block until a shared directional-light resource is wired. A high sun
/// coming down and slightly across the frame, matching the froxel fog default.
const DEFAULT_SUN_DIRECTION: [f32; 3] = [0.35, -1.0, 0.35];

/// The view-independent resident cloud-domain textures, rebuilt only when a
/// domain resolution or device changes. Present only when clouds are enabled
/// and the owner supplied a valid, correctly sized weather field.
#[derive(Resource)]
pub(crate) struct VolumetricCloudDomain {
    /// Both resident weather allocations and their CPU upload freshness.
    weather: WeatherTextures,
    /// Allocation device identity: a replacement must reseed real content even
    /// when all settings and the CPU snapshot are unchanged.
    device: RenderDevice,
    /// 3D Perlin-Worley noise volume: `noise_bake` writes, `modeling` reads.
    noise_vol: TextureView,
    /// 3D composed density cache: `modeling` writes, `raymarch`/`shadow_march`
    /// read.
    density_vol: TextureView,
    /// 3D multiple-scatter `LUT`: `multiscatter_lut_bake` writes,
    /// `scatter_resolve` reads.
    mslut: TextureView,
    /// Light-space `AVSM` cloud-shadow map: `shadow_march` writes, `raymarch`
    /// reads.
    shadow_map: TextureView,
    shadow_texture: Texture,
    /// Changes when the owner publishes different actual weather content.
    content_epoch: u64,

    /// Cached domain resolutions; a change triggers a rebuild.
    density_dim: UVec3,
    weather_dim: UVec2,
    mslut_dim: UVec3,
    shadow_dim: UVec2,

    /// Advances only after the complete solve was encoded and handed off.
    pub(super) execution: CloudExecution,

    /// `volumetric_weather_advect` immediate block (settings-only).
    pub(crate) weather_advect_params: GpuWeatherAdvectParams,
    /// `volumetric_noise_bake` immediate block (settings-only).
    pub(crate) noise_bake_params: GpuNoiseBakeParams,
    /// `volumetric_modeling` immediate block (settings-only).
    pub(crate) modeling_params: GpuModelingParams,
    /// `volumetric_multiscatter_lut_bake` immediate block (settings-only).
    pub(crate) ms_lut_params: GpuMsLutParams,
    /// `volumetric_shadow_march` immediate block (settings-only).
    pub(crate) shadow_march_params: GpuShadowMarchParams,
}

impl VolumetricCloudDomain {
    /// The weather map the advection reads this frame (previous-frame copy).
    pub(crate) fn weather_src(&self) -> &TextureView {
        self.weather
            .view((self.execution.next_sequence & 1) as usize)
    }

    /// The weather map the advection writes this frame (next-frame copy).
    pub(crate) fn weather_dst(&self) -> &TextureView {
        self.weather
            .view(((self.execution.next_sequence & 1) ^ 1) as usize)
    }

    /// The 3D noise volume.
    pub(crate) fn noise_vol(&self) -> &TextureView {
        &self.noise_vol
    }

    /// The 3D composed density cache.
    pub(crate) fn density_vol(&self) -> &TextureView {
        &self.density_vol
    }

    /// The 3D multiple-scatter `LUT`.
    pub(crate) fn mslut(&self) -> &TextureView {
        &self.mslut
    }

    /// The light-space `AVSM` cloud-shadow map.
    pub(crate) fn shadow_map(&self) -> &TextureView {
        &self.shadow_map
    }

    /// The 3D density-cache / noise-volume dispatch extent (voxels).
    pub(crate) fn density_dim(&self) -> UVec3 {
        self.density_dim
    }

    /// The 2D weather-map dispatch extent (texels).
    pub(crate) fn weather_dim(&self) -> UVec2 {
        self.weather_dim
    }

    /// The 3D multiple-scatter `LUT` dispatch extent (cells).
    pub(crate) fn mslut_dim(&self) -> UVec3 {
        self.mslut_dim
    }

    /// The 2D light-space cloud-shadow dispatch extent (texels).
    pub(crate) fn shadow_dim(&self) -> UVec2 {
        self.shadow_dim
    }
}

/// The per-view resident screen-space cloud targets, cached per
/// [`RetainedViewEntity`]. Attached as a component to every enabled, sized view.
#[derive(Component)]
pub(crate) struct ViewVolumetricClouds {
    /// Low-res ray-march scattering/transmittance target: `raymarch` writes,
    /// `scatter_resolve` reads.
    raymarch_target: TextureView,
    /// Low-res resolved scatter target: `scatter_resolve` writes, `upsample`
    /// reads.
    scatter_output: TextureView,
    /// Full-res reprojection history / output copy A (double-buffered with B).
    history_a: TextureView,
    /// Full-res copy B.
    history_b: TextureView,
    /// Distinct storage output, copied back to the real scene color after fold.
    pub(super) composite_texture: Texture,
    pub(super) composite_view: TextureView,

    /// Full framebuffer extent (the upsample / screen-pixel dispatch domain).
    pub(crate) full_size: UVec2,
    /// Low-res target extent (the ray-march / scatter tile dispatch domain).
    pub(crate) lowres_size: UVec2,
    /// Per-camera output parity, independent of skipped/new cameras.
    pub(super) sequence: u32,
    pub(super) prepared_frame: u64,

    /// `volumetric_raymarch` immediate block (folds the low-res extent).
    pub(crate) raymarch_params: GpuRaymarchParams,
    /// `volumetric_scatter_resolve` immediate block (folds extent + sun cosine).
    pub(crate) scatter_resolve_params: GpuScatterResolveParams,
    /// `volumetric_upsample` immediate block (folds full/low-res extents +
    /// frame index).
    pub(crate) upsample_params: GpuUpsampleParams,
}

impl ViewVolumetricClouds {
    /// The low-res ray-march target.
    pub(crate) fn raymarch_target(&self) -> &TextureView {
        &self.raymarch_target
    }

    /// The low-res resolved scatter target.
    pub(crate) fn scatter_output(&self) -> &TextureView {
        &self.scatter_output
    }

    /// The full-res history the upsample reads this frame (previous output).
    pub(crate) fn history_src(&self) -> &TextureView {
        if self.sequence & 1 == 0 {
            &self.history_a
        } else {
            &self.history_b
        }
    }

    /// The full-res output the upsample writes this frame (next history).
    pub(crate) fn output_dst(&self) -> &TextureView {
        if self.sequence & 1 == 0 {
            &self.history_b
        } else {
            &self.history_a
        }
    }
}

/// Allocates a `rgba16float` 2D storage+sampled texture view sized `size`.
fn create_2d(device: &RenderDevice, size: UVec2, label: &'static str) -> TextureView {
    create_2d_texture(device, size, label, TextureUsages::empty())
        .create_view(&TextureViewDescriptor::default())
}

fn create_2d_texture(
    device: &RenderDevice,
    size: UVec2,
    label: &'static str,
    extra: TextureUsages,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: VC_STORAGE_FORMAT,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | extra,
        view_formats: &[],
    })
}

/// Empty previous cloud shadow is the transfer identity, not black occlusion.
/// RGBA16F = (transmittance 1, optical depth 0, reserved 0, alpha 1).
fn neutral_shadow_bytes(size: UVec2) -> Vec<u8> {
    [0, 0x3c, 0, 0, 0, 0, 0, 0x3c].repeat(size.x as usize * size.y as usize)
}

fn initialize_shadow(queue: &RenderQueue, texture: &Texture, size: UVec2) {
    queue.write_texture(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        &neutral_shadow_bytes(size),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.x * 8),
            rows_per_image: Some(size.y),
        },
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
    );
}

fn domain_extents_valid(
    settings: &PrismVolumetricCloudsSettings,
    max_2d: u32,
    max_3d: u32,
) -> bool {
    let d2 =
        |d: UVec2| d.min_element() > 0 && d.max_element() <= max_2d && d.x.checked_mul(8).is_some();
    let d3 = |d: UVec3| d.min_element() > 0 && d.max_element() <= max_3d;
    d2(settings.weather_dim)
        && d2(settings.shadow_dim)
        && d3(settings.density_dim)
        && d3(settings.mslut_dim)
}

/// Allocates a `rgba16float` 3D storage+sampled texture view sized `dim`.
fn create_3d(device: &RenderDevice, dim: UVec3, label: &'static str) -> TextureView {
    let texture: Texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: dim.x.max(1),
            height: dim.y.max(1),
            depth_or_array_layers: dim.z.max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format: VC_STORAGE_FORMAT,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&TextureViewDescriptor {
        label: Some(label),
        ..Default::default()
    })
}

/// `PrepareResources` system: ensure the view-independent cloud-domain textures
/// are resident and correctly sized, upload changed real weather content,
/// and rebuild the immediate blocks. Prepare never advances parity.
///
/// Disabled, missing or invalid weather removes the domain, so no dispatch can
/// consume uninitialized/stale weather as a substitute for the owner's data.
pub(crate) fn prepare_volumetric_cloud_domain(
    mut commands: Commands,
    settings: Res<PrismVolumetricCloudsSettings>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    domain: Option<ResMut<VolumetricCloudDomain>>,
) {
    let Some(weather) = settings.weather_source() else {
        if domain.is_some() {
            commands.remove_resource::<VolumetricCloudDomain>();
        }
        return;
    };
    if !domain_extents_valid(
        &settings,
        device.limits().max_texture_dimension_2d,
        device.limits().max_texture_dimension_3d,
    ) {
        commands.remove_resource::<VolumetricCloudDomain>();
        return;
    }

    let weather_advect_params = settings.weather_advect_params();
    let noise_bake_params = settings.noise_bake_params();
    let modeling_params = settings.modeling_params();
    let ms_lut_params = settings.ms_lut_params();
    let shadow_march_params = settings.shadow_march_params();

    match domain {
        Some(mut domain)
            if domain.device.wgpu_device() == device.wgpu_device()
                && domain.density_dim == settings.density_dim
                && domain.weather_dim == settings.weather_dim
                && domain.mslut_dim == settings.mslut_dim
                && domain.shadow_dim == settings.shadow_dim =>
        {
            let changed = domain
                .weather
                .sync(&device, &queue, weather, settings.weather_dim);
            match changed {
                Err(_) => {
                    commands.remove_resource::<VolumetricCloudDomain>();
                    return;
                }
                Ok(true) => {
                    domain.content_epoch = domain.content_epoch.wrapping_add(1);
                    initialize_shadow(&queue, &domain.shadow_texture, domain.shadow_dim);
                }
                Ok(false) => {}
            }
            // Steady state: refresh the immediate blocks
            // without reallocating any texture or re-uploading unchanged data.
            domain.weather_advect_params = weather_advect_params;
            domain.noise_bake_params = noise_bake_params;
            domain.modeling_params = modeling_params;
            domain.ms_lut_params = ms_lut_params;
            domain.shadow_march_params = shadow_march_params;
        }
        _ => {
            // First frame, re-enable, resolution or device change: validate
            // and seed BOTH weather copies before exposing the new domain.
            let Ok(weather) = WeatherTextures::new(&device, &queue, weather, settings.weather_dim)
            else {
                commands.remove_resource::<VolumetricCloudDomain>();
                return;
            };
            let shadow_texture = create_2d_texture(
                &device,
                settings.shadow_dim,
                "prism vc shadow map",
                TextureUsages::COPY_DST,
            );
            initialize_shadow(&queue, &shadow_texture, settings.shadow_dim);
            let shadow_map = shadow_texture.create_view(&TextureViewDescriptor::default());
            commands.insert_resource(VolumetricCloudDomain {
                weather,
                device: (*device).clone(),
                noise_vol: create_3d(&device, settings.density_dim, "prism vc noise volume"),
                density_vol: create_3d(&device, settings.density_dim, "prism vc density cache"),
                mslut: create_3d(&device, settings.mslut_dim, "prism vc multiscatter lut"),
                shadow_map,
                shadow_texture,
                content_epoch: 0,
                density_dim: settings.density_dim,
                weather_dim: settings.weather_dim,
                mslut_dim: settings.mslut_dim,
                shadow_dim: settings.shadow_dim,
                execution: CloudExecution::default(),
                weather_advect_params,
                noise_bake_params,
                modeling_params,
                ms_lut_params,
                shadow_march_params,
            });
        }
    }
}

/// Allocation identity includes the real domain allocation and weather epoch,
/// not just a frame number. Rebuilds cannot inherit another allocation's history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CloudViewIdentity {
    full_size: UVec2,
    lowres_size: UVec2,
    domain_shadow: TextureViewId,
    content_epoch: u64,
}

/// One view's cached screen-space textures.
struct CachedViewTextures {
    raymarch_target: TextureView,
    scatter_output: TextureView,
    history_a: TextureView,
    history_b: TextureView,
    composite_texture: Texture,
    composite_view: TextureView,
    identity: CloudViewIdentity,
    execution: CloudExecution,
}

/// The per-view screen-space texture cache, keyed by [`RetainedViewEntity`] so a
/// steady-state camera reuses its allocations frame to frame.
#[derive(Resource, Default)]
pub(crate) struct VolumetricCloudViewCache {
    views: HashMap<RetainedViewEntity, CachedViewTextures>,
}

impl VolumetricCloudViewCache {
    /// Returns the cached textures for `view`, reallocating them when the
    /// framebuffer extent changed since the last frame.
    fn get_or_create(
        &mut self,
        device: &RenderDevice,
        view: RetainedViewEntity,
        full: UVec2,
        lowres: UVec2,
        domain: &VolumetricCloudDomain,
    ) -> &CachedViewTextures {
        let identity = CloudViewIdentity {
            full_size: full,
            lowres_size: lowres,
            domain_shadow: domain.shadow_map.id(),
            content_epoch: domain.content_epoch,
        };
        let stale = self.views.get(&view).is_none_or(|c| c.identity != identity);
        if stale {
            let composite_texture = create_2d_texture(
                device,
                full,
                "prism vc scene-color fold",
                TextureUsages::COPY_SRC,
            );
            let composite_view = composite_texture.create_view(&TextureViewDescriptor::default());
            self.views.insert(
                view,
                CachedViewTextures {
                    raymarch_target: create_2d(device, lowres, "prism vc raymarch target"),
                    scatter_output: create_2d(device, lowres, "prism vc scatter output"),
                    history_a: create_2d(device, full, "prism vc history a"),
                    history_b: create_2d(device, full, "prism vc history b"),
                    composite_texture,
                    composite_view,
                    identity,
                    execution: CloudExecution::default(),
                },
            );
        }
        self.views
            .get(&view)
            .expect("just inserted or already present")
    }

    /// Drops cached textures for views not seen this frame so closed cameras do
    /// not linger resident.
    fn retain_seen(&mut self, seen: &HashSet<RetainedViewEntity>) {
        self.views.retain(|view, _| seen.contains(view));
    }

    /// Empties the cache (clouds disabled).
    fn clear(&mut self) {
        self.views.clear();
    }

    fn matching(
        &self,
        key: &RetainedViewEntity,
        view: &ViewVolumetricClouds,
    ) -> Option<&CloudExecution> {
        let cached = self.views.get(key)?;
        (cached.history_a.id() == view.history_a.id()
            && cached.history_b.id() == view.history_b.id())
        .then_some(&cached.execution)
    }

    pub(super) fn can_encode(
        &self,
        key: &RetainedViewEntity,
        view: &ViewVolumetricClouds,
        frame: u64,
    ) -> bool {
        view.prepared_frame == frame
            && self
                .matching(key, view)
                .is_some_and(|s| s.can_encode(frame, view.sequence))
    }

    pub(super) fn record_encoded(
        &mut self,
        key: &RetainedViewEntity,
        view: &ViewVolumetricClouds,
        frame: u64,
    ) {
        assert!(self.can_encode(key, view, frame));
        self.views
            .get_mut(key)
            .unwrap()
            .execution
            .record_encoded(frame, view.sequence);
    }

    pub(super) fn can_composite(
        &self,
        key: &RetainedViewEntity,
        view: &ViewVolumetricClouds,
        frame: u64,
    ) -> bool {
        view.prepared_frame == frame
            && self
                .matching(key, view)
                .is_some_and(|s| s.can_composite(frame, view.sequence))
    }

    pub(super) fn record_composited(
        &mut self,
        key: &RetainedViewEntity,
        view: &ViewVolumetricClouds,
        frame: u64,
    ) {
        assert!(self.can_composite(key, view, frame));
        self.views
            .get_mut(key)
            .unwrap()
            .execution
            .record_composited(frame, view.sequence);
    }
}

/// `PrepareResources` system: for every sized view, ensure the low-res
/// ray-march/scatter targets and the double-buffered full-res history are
/// resident, build the three view-dependent immediate blocks, and attach a
/// [`ViewVolumetricClouds`] component.
///
/// Runs after [`prepare_volumetric_cloud_domain`], preserving each view's own
/// successful-encoding parity. Gated on
/// the domain resource being present (clouds enabled); a view without a sized
/// camera viewport is skipped.
pub(crate) fn prepare_volumetric_cloud_views(
    mut commands: Commands,
    settings: Res<PrismVolumetricCloudsSettings>,
    shading: Res<PrismShadingSettings>,
    frame: Res<RenderFabricFrame>,
    device: Res<RenderDevice>,
    domain: Option<Res<VolumetricCloudDomain>>,
    mut cache: ResMut<VolumetricCloudViewCache>,
    views: Query<(
        Entity,
        &ExtractedView,
        &ExtractedCamera,
        Option<&Msaa>,
        Option<&ViewVisibilityBuffer>,
    )>,
    old_views: Query<Entity, With<ViewVolumetricClouds>>,
) {
    // Removal is explicit: absent/unsized/unsupported cameras must not keep
    // last frame's resources or bind groups available to a later dispatch.
    for entity in &old_views {
        commands.entity(entity).remove::<(
            ViewVolumetricClouds,
            super::bind_groups::ViewVolumetricCloudBindGroups,
        )>();
    }
    let Some(domain) = domain else {
        cache.clear();
        return;
    };
    if !shading.enable_visibility_buffer {
        cache.clear();
        return;
    }
    let frame = frame.frame();

    let mut seen: HashSet<RetainedViewEntity> = HashSet::default();
    for (entity, view, camera, msaa, visibility) in &views {
        let Some(full) = camera.physical_viewport_size else {
            continue;
        };
        if full.x == 0
            || full.y == 0
            || full.max_element() > device.limits().max_texture_dimension_2d
            || camera.schedule != Core3d.intern()
            || camera.target.is_none()
            || msaa.is_some_and(|m| m.samples() != 1)
            || visibility.is_none_or(|v| v.size != full)
        {
            continue;
        }
        let retained = view.retained_view_entity;
        seen.insert(retained);

        let lowres = settings.lowres_size(full);
        let cos_theta = sun_view_cosine(view);

        let raymarch_params = settings.raymarch_params(lowres);
        let scatter_resolve_params = settings.scatter_resolve_params(lowres, cos_theta);
        let cached = cache.get_or_create(&device, retained, full, lowres, &domain);
        let sequence = cached.execution.next_sequence;
        let mut upsample_params = settings.upsample_params(full, lowres, sequence);
        // First allocation, new content, resize, re-enable, device replacement
        // or a skipped solve: every pixel takes actual current scattering.
        if !cached.execution.history_valid(frame) {
            upsample_params.mode = 0;
        }
        commands.entity(entity).insert(ViewVolumetricClouds {
            raymarch_target: cached.raymarch_target.clone(),
            scatter_output: cached.scatter_output.clone(),
            history_a: cached.history_a.clone(),
            history_b: cached.history_b.clone(),
            composite_texture: cached.composite_texture.clone(),
            composite_view: cached.composite_view.clone(),
            full_size: full,
            lowres_size: lowres,
            sequence,
            prepared_frame: frame,
            raymarch_params,
            scatter_resolve_params,
            upsample_params,
        });
    }
    cache.retain_seen(&seen);
}

/// Representative sun/view phase cosine: the cosine between the camera forward
/// direction and the default sun travel direction. A real per-pixel cosine is
/// recomputed on device; this frame-constant hint biases the dual-lobe blend
/// toward the sun-facing side. Falls back to `0` for a degenerate direction.
fn sun_view_cosine(view: &ExtractedView) -> f32 {
    let forward = view.world_from_view.forward();
    let sun = bevy_math::Vec3::from_array(DEFAULT_SUN_DIRECTION);
    let len = sun.length();
    if len > 1.0e-6 {
        forward.dot(sun / len)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    #[test]
    fn first_shadow_is_transfer_identity_in_every_rgba16f_lane_and_odd_row() {
        let bytes = neutral_shadow_bytes(UVec2::new(3, 2));
        assert_eq!(bytes.len(), 3 * 2 * 8);
        for pixel in bytes.chunks_exact(8) {
            assert_eq!(pixel, [0, 0x3c, 0, 0, 0, 0, 0, 0x3c]);
        }
    }

    #[test]
    fn invalid_domain_extents_fail_before_gpu_allocation() {
        let valid = PrismVolumetricCloudsSettings::default();
        assert!(domain_extents_valid(&valid, 8192, 2048));
        for invalid in [
            PrismVolumetricCloudsSettings {
                weather_dim: UVec2::ZERO,
                ..valid.clone()
            },
            PrismVolumetricCloudsSettings {
                shadow_dim: UVec2::new(8193, 1),
                ..valid.clone()
            },
            PrismVolumetricCloudsSettings {
                density_dim: UVec3::new(1, 0, 1),
                ..valid.clone()
            },
            PrismVolumetricCloudsSettings {
                mslut_dim: UVec3::new(1, 1, 2049),
                ..valid.clone()
            },
        ] {
            assert!(!domain_extents_valid(&invalid, 8192, 2048));
        }
    }

    #[test]
    fn resize_new_domain_and_weather_edits_invalidate_history_allocation_identity() {
        let key = CloudViewIdentity {
            full_size: UVec2::new(17, 9),
            lowres_size: UVec2::new(9, 5),
            domain_shadow: TextureViewId::new(),
            content_epoch: 3,
        };
        assert_eq!(key, key);
        for changed in [
            CloudViewIdentity {
                full_size: UVec2::new(18, 9),
                ..key
            },
            CloudViewIdentity {
                lowres_size: UVec2::new(5, 3),
                ..key
            },
            CloudViewIdentity {
                domain_shadow: TextureViewId::new(),
                ..key
            },
            CloudViewIdentity {
                content_epoch: 4,
                ..key
            },
        ] {
            assert_ne!(key, changed);
        }
    }

    /// The default sun direction is non-degenerate so the phase cosine
    /// normalisation never divides by zero.
    #[test]
    fn default_sun_direction_is_nonzero() {
        assert!(Vec3::from_array(DEFAULT_SUN_DIRECTION).length() > 1.0e-3);
    }
}
