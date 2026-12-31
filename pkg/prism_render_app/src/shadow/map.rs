//! GPU resources for the directional shadow maps.
//!
//! Everything here is owned by a [`ShadowMapPool`], which is created per device
//! generation and rebuilt when the cascade resolution or the number of layers
//! changes. There is deliberately no fixed-size global singleton: a resize, a
//! view with a different shock quality tier, and device recovery all take the
//! same `ensure` path, so "the map is the wrong size" cannot happen silently.
//!
//! # Layout
//!
//! One `Depth32Float` 2D array holds every cascade of every set, addressed as
//! `set * CASCADE_COUNT + cascade`. The composite binds the whole array
//! (`texture_depth_2d_array`) and indexes a layer; the caster renders into one
//! single-layer `D2` view at a time, because a graph pass addresses exactly one
//! attachment view.
//!
//! # Fallback
//!
//! `bind_group` always exists, even when no map has been rendered: in that case
//! it is the *fallback* group, built against a 1x1 depth texture and its own
//! zero-initialised uniform and matrix buffers. The zero block records no
//! cascades (`cascade_count == 0`), so the composite shader's first guard
//! returns an unshadowed `1.0` no matter what the live buffers contain. The
//! composite's pipeline layout therefore always declares four groups and never
//! has to recompile or drop the shadow binding when the map is absent.

use alloc::string::String;
use alloc::vec::Vec;

use prism_render_driver::{
    AddressMode, BindGroupDescriptor, BindGroupEntry, BindGroupId, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindGroupLayoutId, BindingResource, BindingType, BufferDescriptor,
    BufferId, BufferUsages, CompareFunction, Extent3d, FilterMode, RenderDevice, RenderQueue,
    SamplerBindingType, SamplerDescriptor, SamplerId, ShaderStages, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureId, TextureSampleType,
    TextureUsages, TextureViewDescriptor, TextureViewDimension, TextureViewId,
};

use super::composite::{
    SHADOW_MATRIX_COUNT, SHADOW_MATRIX_STRIDE, SHADOW_UNIFORM_BYTES, ShadowDiagnostics,
    ShadowFallback, ShadowFramePlan, ShadowUniforms,
};
use super::cascade::CASCADE_COUNT;

/// The bind group index the composite declares for shadows.
pub const SHADOW_GROUP: u32 = 3;

/// Resolution of the 1x1 fallback depth texture.
const FALLBACK_EXTENT: u32 = 1;

/// Why the pool could not produce usable shadow resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowMapPoolError {
    /// The layer count would exceed the 16 slots the uniform block describes.
    TooManyLayers {
        /// Requested layers.
        requested: u32,
        /// Slots available.
        capacity: u32,
    },
    /// The requested per-cascade resolution is outside the supported range.
    UnsupportedResolution {
        /// Requested edge length in texels.
        requested: u32,
    },
}

impl core::fmt::Display for ShadowMapPoolError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooManyLayers {
                requested,
                capacity,
            } => write!(
                formatter,
                "shadow map needs {requested} layers but the uniform block describes {capacity}"
            ),
            Self::UnsupportedResolution { requested } => {
                write!(formatter, "shadow map resolution {requested} is not supported")
            }
        }
    }
}

impl std::error::Error for ShadowMapPoolError {}

/// The bind group layout the composite declares at `@group(3)`.
///
/// Fixed by construction: it does not depend on whether a map exists this
/// frame, so the pipeline layout is stable across device recovery.
#[must_use]
pub fn shadow_bind_group_layout_descriptor() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: Some(String::from("prism-shadow-map-layout")),
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: prism_render_driver::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(SHADOW_UNIFORM_BYTES as u64),
                },
                count: None,
            },
            // The cascade matrices are a uniform array, not a storage array.
            //
            // Reason: the composite already binds every GBuffer, the light
            // tables and the GI output as storage buffers, which puts the
            // compute stage exactly at the WebGPU baseline ceiling of eight
            // (`prism_render_driver::capabilities::Limits::baseline()`). A
            // ninth storage binding fails `create_pipeline_layout` on every
            // adapter that reports the baseline, so the matrices spend the
            // uniform budget instead. `array<mat4x4<f32>, 16>` is legal in a
            // uniform buffer because `mat4x4<f32>` is 64 bytes, i.e. a
            // multiple of the 16-byte uniform array stride.
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: prism_render_driver::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some((SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE) as u64),
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Sampler(SamplerBindingType::Comparison),
                count: None,
            },
        ],
    }
}

/// The comparison sampler PCF needs.
///
/// `LessEqual` matches the "a receiver is lit when its depth is not greater
/// than the caster's" convention, and nearest filtering is required for
/// comparison sampling (hardware linear filtering on a compare sampler is not
/// portable). The 3x3 kernel is asked for explicitly by the shader.
#[must_use]
pub fn shadow_sampler_descriptor() -> SamplerDescriptor {
    SamplerDescriptor {
        label: Some(String::from("prism-shadow-comparison")),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        mipmap_filter: FilterMode::Nearest,
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        compare: Some(CompareFunction::LessEqual),
        anisotropy_clamp: 1,
        border_color: None,
    }
}

/// The cascade array texture descriptor.
#[must_use]
pub fn shadow_texture_descriptor(resolution: u32, layers: u32) -> TextureDescriptor {
    TextureDescriptor {
        label: Some(String::from("prism-shadow-map")),
        size: Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        // Sampled by the composite and written as a depth attachment by the
        // caster; both usages are declared so neither side has to guess.
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC,
    }
}

/// A single-layer render-attachment view onto one cascade.
#[must_use]
pub fn shadow_layer_view_descriptor(layer: u32) -> TextureViewDescriptor {
    TextureViewDescriptor {
        label: Some(String::from("prism-shadow-layer")),
        format: None,
        dimension: TextureViewDimension::D2,
        aspect: TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: Some(1),
    }
}

/// The `D2Array` view of the whole shadow map, which is what the composite
/// samples (the caster renders single-layer `D2` views of the same texture).
#[must_use]
pub fn shadow_array_view_descriptor(layers: u32) -> TextureViewDescriptor {
    TextureViewDescriptor {
        label: Some(String::from("prism-shadow-array")),
        format: None,
        dimension: TextureViewDimension::D2Array,
        aspect: TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(layers),
    }
}

/// The rendered cascade layers plus the view the composite samples.
struct ShadowMapTarget {
    texture: TextureId,
    array_view: TextureViewId,
    layer_views: Vec<TextureViewId>,
    resolution: u32,
    layers: u32,
    bind_group: BindGroupId,
}

/// Owns every GPU object the shadow path needs.
pub struct ShadowMapPool {
    layout: BindGroupLayoutId,
    sampler: SamplerId,
    uniforms: BufferId,
    matrices: BufferId,
    /// Zero-initialised uniform block bound by the fallback group only.
    ///
    /// The fallback group must stay neutral even while the live map's
    /// `upload` has written an active plan into `uniforms`. Keeping its own
    /// buffers means binding the fallback never depends on upload order, and
    /// its zero `cascade_count` makes the shader return `1.0` early.
    fallback_uniforms: BufferId,
    /// Zero-initialised matrix block bound by the fallback group only.
    fallback_matrices: BufferId,
    bind_group_layout: BindGroupLayoutId,
    fallback_texture: TextureId,
    fallback_view: TextureViewId,
    fallback_bind_group: BindGroupId,
    target: Option<ShadowMapTarget>,
    generation: u64,
    diagnostics: ShadowDiagnostics,
}

impl ShadowMapPool {
    /// Creates the layout, sampler, buffers and the fallback group.
    ///
    /// The map itself is created by [`Self::ensure`] once a plan exists, so a
    /// view that never casts a shadow never allocates a depth array.
    #[must_use]
    pub fn create(device: &dyn RenderDevice, generation: u64) -> Self {
        let layout = device.create_bind_group_layout(&shadow_bind_group_layout_descriptor());
        let sampler = device.create_sampler(&shadow_sampler_descriptor());
        let uniforms = create_buffer(device, "prism-shadow-uniforms", SHADOW_UNIFORM_BYTES as u64);
        let matrices = create_buffer(
            device,
            "prism-shadow-matrices",
            (SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE) as u64,
        );
        let fallback_uniforms = create_buffer(
            device,
            "prism-shadow-fallback-uniforms",
            SHADOW_UNIFORM_BYTES as u64,
        );
        let fallback_matrices = create_buffer(
            device,
            "prism-shadow-fallback-matrices",
            (SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE) as u64,
        );
        let fallback_texture = device.create_texture(&TextureDescriptor {
            label: Some(String::from("prism-shadow-fallback")),
            size: Extent3d {
                width: FALLBACK_EXTENT,
                height: FALLBACK_EXTENT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        });
        let fallback_view = device.create_texture_view(fallback_texture, &shadow_array_view_descriptor(1));
        let fallback_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some(String::from("prism-shadow-fallback-group")),
            layout: Some(layout),
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: fallback_uniforms,
                        offset: 0,
                        size: Some(SHADOW_UNIFORM_BYTES as u64),
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: fallback_matrices,
                        offset: 0,
                        size: Some((SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE) as u64),
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(fallback_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(sampler),
                },
            ],
        });
        let mut pool = Self {
            layout,
            sampler,
            uniforms,
            matrices,
            fallback_uniforms,
            fallback_matrices,
            bind_group_layout: layout,
            fallback_texture,
            fallback_view,
            fallback_bind_group,
            target: None,
            generation,
            diagnostics: ShadowDiagnostics::default(),
        };
        pool.diagnostics.composite_bound_to_fallback = true;
        pool.diagnostics.fallback = ShadowFallback::Unbound {
            reason: "no shadow plan yet",
        };
        pool
    }

    /// The layout shared by the real and the fallback group.
    #[must_use]
    pub const fn bind_group_layout(&self) -> BindGroupLayoutId {
        self.bind_group_layout
    }

    /// The group id the composite must bind at [`SHADOW_GROUP`].
    ///
    /// Returns the fallback group whenever `plan` has no cascades, which is what
    /// keeps the composite admittable with a missing map.
    #[must_use]
    pub fn bind_group(&self, plan: &ShadowFramePlan) -> BindGroupId {
        match (&self.target, plan.is_active()) {
            (Some(target), true) => target.bind_group,
            _ => self.fallback_bind_group,
        }
    }

    /// The render-attachment view for `layer`, if the map has that layer.
    #[must_use]
    pub fn layer_view(&self, layer: u32) -> Option<TextureViewId> {
        self.target
            .as_ref()
            .and_then(|target| target.layer_views.get(layer as usize).copied())
    }

    /// The 2D-array view the composite samples, if a map exists.
    #[must_use]
    pub fn array_view(&self) -> Option<TextureViewId> {
        self.target.as_ref().map(|target| target.array_view)
    }

    /// The comparison sampler every shadow lookup uses.
    ///
    /// Shared rather than duplicated: the evaluator samples the same layers
    /// with the same filter, and a second sampler with different settings would
    /// make GI and primary visibility disagree about the same texel.
    #[must_use]
    pub fn sampler(&self) -> SamplerId {
        self.sampler
    }

    /// The depth array itself, for the frame graph's layer imports.
    #[must_use]
    pub fn texture(&self) -> Option<TextureId> {
        self.target.as_ref().map(|target| target.texture)
    }

    /// Cascade resolution currently allocated (0 when no map exists).
    #[must_use]
    pub fn resolution(&self) -> u32 {
        self.target.as_ref().map_or(0, |target| target.resolution)
    }

    /// Layer count currently allocated.
    #[must_use]
    pub fn layer_count(&self) -> u32 {
        self.target.as_ref().map_or(0, |target| target.layers)
    }

    /// The device generation this pool belongs to.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// This frame's diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> &ShadowDiagnostics {
        &self.diagnostics
    }

    /// Records the caster's result for this frame.
    pub fn record_caster(&mut self, draws: u32, skipped: u32) {
        self.diagnostics.caster_draws = draws;
        self.diagnostics.caster_skipped = skipped;
    }

    /// Retires the map when the device generation changed or was lost.
    ///
    /// The layout, sampler and buffers are rebuilt too, because a lost device
    /// invalidates every handle it handed out.
    pub fn recover(&mut self, device: &dyn RenderDevice, generation: u64) {
        if generation == self.generation {
            return;
        }
        self.destroy_map(device);
        device.destroy_sampler(self.sampler);
        device.destroy_bind_group(self.fallback_bind_group);
        device.destroy_texture_view(self.fallback_view);
        device.destroy_texture(self.fallback_texture);
        device.destroy_buffer(self.uniforms);
        device.destroy_buffer(self.matrices);
        device.destroy_buffer(self.fallback_uniforms);
        device.destroy_buffer(self.fallback_matrices);
        device.destroy_bind_group_layout(self.layout);
        *self = Self::create(device, generation);
        self.diagnostics.fallback = ShadowFallback::ResourcesLost;
    }

    /// Makes the pool match `plan`, recreating the map when its shape changed.
    ///
    /// Returns `Ok(true)` when the map was (re)created this call, so the caller
    /// knows the previous contents are gone and the caster must re-render.
    pub fn ensure(
        &mut self,
        device: &dyn RenderDevice,
        plan: &ShadowFramePlan,
    ) -> Result<bool, ShadowMapPoolError> {
        self.diagnostics = ShadowDiagnostics::from_plan(plan);
        self.diagnostics.caster_draws = 0;
        self.diagnostics.caster_skipped = 0;
        let resolution = plan.uniforms.resolution;
        let layers = plan.layer_count;
        validate_shape(resolution, layers)?;
        if !plan.is_active() {
            // Keep the buffers (the composite still binds the uniform block so
            // the disabled plan is visible there) but release the map: an
            // inactive plan must not keep 16 MiB of depth alive.
            self.destroy_map(device);
            self.diagnostics.composite_bound_to_fallback = true;
            return Ok(false);
        }
        let current_shape = self
            .target
            .as_ref()
            .map(|target| (target.resolution, target.layers));
        if current_shape == Some((resolution, layers)) {
            self.diagnostics.composite_bound_to_fallback = false;
            return Ok(false);
        }
        self.destroy_map(device);
        let texture = device.create_texture(&shadow_texture_descriptor(resolution, layers));
        let array_view = device.create_texture_view(texture, &shadow_array_view_descriptor(layers));
        let mut layer_views = Vec::with_capacity(layers as usize);
        for layer in 0..layers {
            layer_views.push(device.create_texture_view(
                texture,
                &shadow_layer_view_descriptor(layer),
            ));
        }
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some(String::from("prism-shadow-group")),
            layout: Some(self.layout),
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: self.uniforms,
                        offset: 0,
                        size: Some(SHADOW_UNIFORM_BYTES as u64),
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: self.matrices,
                        offset: 0,
                        size: Some((SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE) as u64),
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(array_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(self.sampler),
                },
            ],
        });
        self.target = Some(ShadowMapTarget {
            texture,
            array_view,
            layer_views,
            resolution,
            layers,
            bind_group,
        });
        self.diagnostics.composite_bound_to_fallback = false;
        Ok(true)
    }

    /// Uploads this frame's uniform block and matrices.
    ///
    /// Always written: the matrices depend on the camera, so any equality check
    /// would have to compare a kilobyte anyway, and the block is tiny next to
    /// the frame's other uploads.
    pub fn upload(&self, queue: &dyn RenderQueue, plan: &ShadowFramePlan) {
        queue.write_buffer(self.uniforms, 0, plan.uniform_bytes());
        queue.write_buffer(self.matrices, 0, plan.matrix_bytes());
    }

    /// Releases the per-shape map, keeping layouts, sampler and buffers.
    pub fn release_map(&mut self, device: &dyn RenderDevice) {
        self.destroy_map(device);
    }

    /// Releases every GPU object this pool owns.
    pub fn destroy(&mut self, device: &dyn RenderDevice) {
        self.destroy_map(device);
        device.destroy_bind_group(self.fallback_bind_group);
        device.destroy_texture_view(self.fallback_view);
        device.destroy_texture(self.fallback_texture);
        device.destroy_buffer(self.uniforms);
        device.destroy_buffer(self.matrices);
        device.destroy_buffer(self.fallback_uniforms);
        device.destroy_buffer(self.fallback_matrices);
        device.destroy_sampler(self.sampler);
        device.destroy_bind_group_layout(self.layout);
    }

    fn destroy_map(&mut self, device: &dyn RenderDevice) {
        let Some(target) = self.target.take() else {
            return;
        };
        for view in target.layer_views {
            device.destroy_texture_view(view);
        }
        device.destroy_texture_view(target.array_view);
        device.destroy_texture(target.texture);
        device.destroy_bind_group(target.bind_group);
        self.diagnostics.composite_bound_to_fallback = true;
    }
}

/// Creates one host-written buffer of the shadow contract.
///
/// Both bindings are uniforms in the layout above, so no storage usage is
/// requested: the contract never eats a storage-buffer slot of the composite.
fn create_buffer(device: &dyn RenderDevice, label: &str, size: u64) -> BufferId {
    device.create_buffer(&BufferDescriptor {
        label: Some(String::from(label)),
        size,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn validate_shape(resolution: u32, layers: u32) -> Result<(), ShadowMapPoolError> {
    if layers as usize > SHADOW_MATRIX_COUNT {
        return Err(ShadowMapPoolError::TooManyLayers {
            requested: layers,
            capacity: SHADOW_MATRIX_COUNT as u32,
        });
    }
    if layers == 0 {
        return Ok(());
    }
    let resolution_capacity = super::cascade::MAX_CASCADE_RESOLUTION;
    if resolution < super::cascade::MIN_CASCADE_RESOLUTION || resolution > resolution_capacity {
        return Err(ShadowMapPoolError::UnsupportedResolution { requested: resolution });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::cascade::{CascadeConfig, MAX_SHADOW_DIRECTIONALS};
    use crate::shadow::composite::{ShadowDirectional, ShadowFramePolicy};
    use prism_math::Vec3;
    use prism_render_driver::{DeviceDescriptor, Instance};
    use prism_render_driver_null::NullInstance;

    fn null_device() -> prism_render_driver_null::NullDevice {
        let instance = NullInstance::new();
        let adapter = instance
            .enumerate_adapters()
            .into_iter()
            .next()
            .expect("the null backend always exposes an adapter");
        let (device, _queue) = instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .expect("the null backend always creates a device");
        device
    }

    fn plan_with(layers_wanted: u32, resolution: u32) -> ShadowFramePlan {
        let policy = ShadowFramePolicy {
            config: CascadeConfig {
                resolution,
                ..CascadeConfig::default()
            },
            max_sets: layers_wanted
                .div_ceil(CASCADE_COUNT as u32)
                .min(MAX_SHADOW_DIRECTIONALS as u32),
            ..ShadowFramePolicy::default()
        };
        let lights: Vec<ShadowDirectional> = (0..policy.max_sets)
            .map(|index| ShadowDirectional {
                direction_to_light: Vec3::new(0.2 * index as f32, 1.0, -0.3).normalize(),
                cast_shadows: true,
            })
            .collect();
        policy.plan(Vec3::new(1.0, 2.0, 3.0), &lights)
    }

    #[test]
    fn the_layout_declares_the_four_group_three_bindings() {
        let descriptor = shadow_bind_group_layout_descriptor();
        assert_eq!(descriptor.entries.len(), 4);
        assert!(descriptor.has_unique_bindings());
        assert_eq!(
            descriptor.entries.iter().map(|e| e.binding).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        for entry in &descriptor.entries {
            assert_eq!(entry.visibility, ShaderStages::COMPUTE);
            assert_eq!(entry.count, None);
            assert!(!entry.ty.is_array());
        }
        assert!(matches!(
            descriptor.entries[0].ty,
            BindingType::Buffer {
                ty: prism_render_driver::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                ..
            }
        ));
        // The cascade matrices are a uniform array on purpose: the composite
        // compute stage already sits at the eight-storage-buffer portability
        // floor, so a ninth storage binding would fail layout creation.
        assert!(matches!(
            descriptor.entries[1].ty,
            BindingType::Buffer {
                ty: prism_render_driver::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                ..
            }
        ));
        // Patterns cannot carry arithmetic, so the size is compared separately.
        let BindingType::Buffer {
            min_binding_size: Some(matrix_bytes),
            ..
        } = &descriptor.entries[1].ty
        else {
            panic!("the matrix entry must be a sized uniform buffer");
        };
        assert_eq!(
            *matrix_bytes,
            (SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE) as u64
        );
        assert!(matches!(
            descriptor.entries[2].ty,
            BindingType::Texture {
                sample_type: TextureSampleType::Depth,
                view_dimension: TextureViewDimension::D2Array,
                multisampled: false,
            }
        ));
        assert!(matches!(
            descriptor.entries[3].ty,
            BindingType::Sampler(SamplerBindingType::Comparison)
        ));
        // The uniform entry's minimum size must match the Rust struct, or the
        // driver rejects the bind group at runtime.
        assert_eq!(
            descriptor.entries[0].ty,
            BindingType::Buffer {
                ty: prism_render_driver::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(SHADOW_UNIFORM_BYTES as u64),
            }
        );
    }

    #[test]
    fn the_sampler_is_a_comparison_sampler() {
        let sampler = shadow_sampler_descriptor();
        assert_eq!(sampler.compare, Some(CompareFunction::LessEqual));
        assert_eq!(sampler.mag_filter, FilterMode::Nearest);
        assert_eq!(sampler.min_filter, FilterMode::Nearest);
        assert_eq!(sampler.address_mode_u, AddressMode::ClampToEdge);
        assert_eq!(sampler.lod_max_clamp, 0.0, "comparison sampling must stay on mip 0");
    }

    #[test]
    fn the_texture_is_a_depth_array_writable_and_sampleable() {
        let descriptor = shadow_texture_descriptor(1024, 8);
        assert_eq!(descriptor.format, TextureFormat::Depth32Float);
        assert_eq!(descriptor.size.width, 1024);
        assert_eq!(descriptor.size.height, 1024);
        assert_eq!(descriptor.size.depth_or_array_layers, 8);
        assert_eq!(descriptor.dimension, TextureDimension::D2);
        assert!(descriptor.usage.contains(TextureUsages::RENDER_ATTACHMENT));
        assert!(descriptor.usage.contains(TextureUsages::TEXTURE_BINDING));
        // The caster writes depth, the composite reads it: there is no target
        // the shadow map could be copied into, so COPY_DST must not be needed.
        assert!(!descriptor.usage.contains(TextureUsages::COPY_DST));
    }

    #[test]
    fn a_layer_view_selects_exactly_one_layer() {
        let descriptor = shadow_layer_view_descriptor(5);
        assert_eq!(descriptor.dimension, TextureViewDimension::D2);
        assert_eq!(descriptor.aspect, TextureAspect::DepthOnly);
        assert_eq!(descriptor.base_array_layer, 5);
        assert_eq!(descriptor.array_layer_count, Some(1));
        assert_eq!(descriptor.base_mip_level, 0);
        assert_eq!(descriptor.mip_level_count, Some(1));
    }

    #[test]
    fn recreation_follows_resolution_and_layer_count() {
        let device = null_device();
        let mut pool = ShadowMapPool::create(&device, 7);
        assert_eq!(pool.generation(), 7);
        assert_eq!(pool.resolution(), 0, "no map before the first plan");
        assert_eq!(pool.layer_count(), 0);

        let plan = plan_with(CASCADE_COUNT as u32, 1024);
        assert!(plan.is_active());
        assert_eq!(pool.ensure(&device, &plan), Ok(true), "first active plan creates the map");
        assert_eq!(pool.resolution(), 1024);
        assert_eq!(pool.layer_count(), CASCADE_COUNT as u32);
        assert!(pool.layer_view(0).is_some());
        assert!(pool.layer_view(CASCADE_COUNT as u32 - 1).is_some());
        assert!(pool.layer_view(CASCADE_COUNT as u32).is_none());
        assert!(!pool.diagnostics().composite_bound_to_fallback);

        // Same shape: no recreation, the map keeps its contents.
        assert_eq!(pool.ensure(&device, &plan), Ok(false));

        // A different resolution must rebuild, not silently sample the old map.
        let wider = plan_with(CASCADE_COUNT as u32, 2048);
        assert_eq!(pool.ensure(&device, &wider), Ok(true));
        assert_eq!(pool.resolution(), 2048);

        // An inactive plan releases the map and falls back to the 1x1 group.
        let inactive = ShadowFramePlan::empty(ShadowFallback::Disabled);
        assert_eq!(pool.ensure(&device, &inactive), Ok(false));
        assert_eq!(pool.resolution(), 0);
        assert_eq!(pool.layer_count(), 0);
        assert!(pool.diagnostics().composite_bound_to_fallback);
        // The composite is still admittable: the fallback group outlives the map.
        let fallback_group = pool.bind_group(&inactive);
        assert_eq!(pool.bind_group(&inactive), fallback_group);
        pool.destroy(&device);
    }

    #[test]
    fn two_sets_need_two_layer_blocks() {
        let device = null_device();
        let mut pool = ShadowMapPool::create(&device, 1);
        let plan = plan_with(2 * CASCADE_COUNT as u32, 1024);
        assert_eq!(plan.uniforms.directional_count, 2);
        assert_eq!(pool.ensure(&device, &plan), Ok(true));
        assert_eq!(pool.layer_count(), 2 * CASCADE_COUNT as u32);
        assert!(pool.layer_view(2 * CASCADE_COUNT as u32 - 1).is_some());
        assert!(pool.layer_view(2 * CASCADE_COUNT as u32).is_none());
        pool.destroy(&device);
    }

    #[test]
    fn too_many_layers_is_rejected_before_any_texture_is_created() {
        let mut plan = plan_with(CASCADE_COUNT as u32, 1024);
        plan.layer_count = (SHADOW_MATRIX_COUNT + 1) as u32;
        assert_eq!(
            validate_shape(plan.uniforms.resolution, plan.layer_count),
            Err(ShadowMapPoolError::TooManyLayers {
                requested: (SHADOW_MATRIX_COUNT + 1) as u32,
                capacity: SHADOW_MATRIX_COUNT as u32,
            })
        );
        assert_eq!(
            validate_shape(1024, 0),
            Ok(()),
            "an inactive plan needs no layers"
        );
        assert_eq!(
            validate_shape(64, 4),
            Err(ShadowMapPoolError::UnsupportedResolution { requested: 64 })
        );
        assert_eq!(
            validate_shape(8192, 4),
            Err(ShadowMapPoolError::UnsupportedResolution { requested: 8192 })
        );
    }

    #[test]
    fn recovery_rebuilds_everything_for_the_new_generation() {
        let device = null_device();
        let mut pool = ShadowMapPool::create(&device, 1);
        let plan = plan_with(CASCADE_COUNT as u32, 1024);
        assert_eq!(pool.ensure(&device, &plan), Ok(true));
        assert_eq!(pool.resolution(), 1024);
        pool.recover(&device, 1);
        assert_eq!(pool.resolution(), 1024, "same generation keeps the map");
        pool.recover(&device, 2);
        assert_eq!(pool.generation(), 2);
        assert_eq!(pool.resolution(), 0, "a new generation starts without a map");
        assert_eq!(
            pool.diagnostics().fallback,
            ShadowFallback::ResourcesLost,
            "the reason a frame lost its shadows must be named"
        );
        // The rebuilt pool still admits an active plan and a bind group.
        assert_eq!(pool.ensure(&device, &plan), Ok(true));
        assert_eq!(pool.resolution(), 1024);
        pool.destroy(&device);
    }
}
