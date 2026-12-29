//! Configuration for the render sub-app.

use prism_ecs::prelude::Resource;
use prism_render_architecture::lighting::contract::{
    FrameResourceBudget, PlanCaps, SceneStats, Tier,
};
use prism_render_architecture::lighting::ocio::OcioConfig;
use prism_render_driver::Extent3d;
use prism_render_runtime::DEFAULT_FRAMES_IN_FLIGHT;
use prism_render_shading::ShadingQuality;

use crate::material::virtual_texture::NativeVtConfig;

/// The render sub-app's startup configuration: the initial frame size and the
/// frames-in-flight bound.
///
/// The default is a 1280×720 frame with the runtime's
/// [`DEFAULT_FRAMES_IN_FLIGHT`] bound; a real app overrides the extent to match
/// its window (or backbuffer) size.
#[derive(Clone, Copy, PartialEq, Debug, Resource)]
pub struct RenderAppConfig {
    /// The initial size of the offscreen frame target.
    pub extent: Extent3d,
    /// The maximum number of frames the runtime may keep outstanding at once.
    pub max_frames_in_flight: usize,
    /// How many material slots the ABI buffers are created for.
    ///
    /// The header buffer holds one row per slot and a material handle indexes it,
    /// so this is the scene's material budget; the buffers grow past it if a
    /// scene publishes more.
    pub material_capacity: u32,
    /// How many texture rows the material texture table starts with.
    ///
    /// A material owns a run of rows, one per texture it references, so this is
    /// the scene's total texture-reference budget rather than a per-material
    /// bound; the table grows when a scene needs more.
    pub material_texture_rows: u32,
    /// How many words the material parameter heap buffer starts with.
    ///
    /// A material's packed footprint is determined by its schema and active
    /// lobes, so this is a starting budget rather than a bound:
    /// the heap grows the buffer when a scene needs more.
    pub material_parameter_words: u32,
    /// Native material virtual-texture page geometry and resident atlas budget.
    pub material_virtual_texture: NativeVtConfig,
    /// Scene statistics consumed by the lighting/GI budget compiler.
    pub lighting_scene_stats: SceneStats,
    /// Per-frame lighting/GI resource budget.
    pub lighting_budget: FrameResourceBudget,
    /// Hardware and content capability policy for recipe admission.
    pub lighting_caps: PlanCaps,
    /// Initial lighting/GI quality tier.
    pub lighting_tier: Tier,
    /// Initial expensive-lobe shading quality used by native composite.
    pub shading_quality: ShadingQuality,
    /// Display transform shared by window presentation and offscreen output.
    pub display_transform: OcioConfig,
    /// Fixed GPU particle pool capacity used by the built-in Ember bridge.
    pub particle_capacity: u32,
    /// Minimum world-space corner used by the portable sprite particle pass.
    pub particle_world_min: [f32; 2],
    /// Positive world-space extent covered by the portable sprite particle pass.
    pub particle_world_size: [f32; 2],
    /// Default sprite diameter in world units when an extracted particle has no size.
    pub particle_size: f32,
}

impl RenderAppConfig {
    /// The default 1280×720 frame with the runtime's default pacing.
    pub const DEFAULT: Self = Self {
        extent: Extent3d::new_2d(1280, 720),
        max_frames_in_flight: DEFAULT_FRAMES_IN_FLIGHT,
        material_capacity: 4096,
        material_parameter_words: 64 * 1024,
        material_texture_rows: 16 * 1024,
        material_virtual_texture: NativeVtConfig::DEFAULT,
        lighting_scene_stats: SceneStats {
            lights: 0,
            punctual_max: 64,
            npr_materials: 0,
            proxy_page_ratio: 0.0,
            triangle_density: 0.0,
        },
        lighting_budget: FrameResourceBudget {
            gpu_ms: 16.666,
            bandwidth: 512 * 1024 * 1024,
            resident_bytes: 512 * 1024 * 1024,
            io_ops: 4096,
            shading_rate_budget: 1.0,
        },
        lighting_caps: PlanCaps {
            ray_tracing: false,
            virtual_shadow: false,
            offline: false,
            deterministic_npr: false,
            prefiltered_environment: false,
        },
        lighting_tier: Tier::Balanced,
        shading_quality: ShadingQuality::High,
        display_transform: OcioConfig::srgb(),
        particle_capacity: 65_536,
        particle_world_min: [-1.0, -1.0],
        particle_world_size: [2.0, 2.0],
        particle_size: 0.025,
    };

    /// A configuration for `extent`, keeping the default frames-in-flight bound.
    #[must_use]
    pub const fn new(extent: Extent3d) -> Self {
        Self {
            extent,
            max_frames_in_flight: DEFAULT_FRAMES_IN_FLIGHT,
            material_capacity: Self::DEFAULT.material_capacity,
            material_parameter_words: Self::DEFAULT.material_parameter_words,
            material_texture_rows: Self::DEFAULT.material_texture_rows,
            material_virtual_texture: Self::DEFAULT.material_virtual_texture,
            lighting_scene_stats: Self::DEFAULT.lighting_scene_stats,
            lighting_budget: Self::DEFAULT.lighting_budget,
            lighting_caps: Self::DEFAULT.lighting_caps,
            lighting_tier: Self::DEFAULT.lighting_tier,
            shading_quality: Self::DEFAULT.shading_quality,
            display_transform: Self::DEFAULT.display_transform,
            particle_capacity: Self::DEFAULT.particle_capacity,
            particle_world_min: Self::DEFAULT.particle_world_min,
            particle_world_size: Self::DEFAULT.particle_world_size,
            particle_size: Self::DEFAULT.particle_size,
        }
    }

    /// Sets the material slot budget, returning `self` for chaining.
    #[must_use]
    pub const fn with_material_capacity(mut self, material_capacity: u32) -> Self {
        self.material_capacity = material_capacity;
        self
    }

    /// Sets the starting parameter word budget, returning `self` for chaining.
    #[must_use]
    pub const fn with_material_parameter_words(mut self, words: u32) -> Self {
        self.material_parameter_words = words;
        self
    }

    /// Sets the starting texture row budget, returning `self` for chaining.
    #[must_use]
    pub const fn with_material_texture_rows(mut self, rows: u32) -> Self {
        self.material_texture_rows = rows;
        self
    }

    /// Sets native material VT geometry and capacity for source capture and upload.
    #[must_use]
    pub const fn with_material_virtual_texture(mut self, config: NativeVtConfig) -> Self {
        self.material_virtual_texture = config;
        self
    }

    /// Sets the frames-in-flight bound, returning `self` for chaining.
    ///
    /// The runtime clamps the value to at least one.
    #[must_use]
    pub const fn with_max_frames_in_flight(mut self, max_frames_in_flight: usize) -> Self {
        self.max_frames_in_flight = max_frames_in_flight;
        self
    }

    /// Sets the scene statistics consumed by the lighting planner.
    #[must_use]
    pub const fn with_lighting_scene_stats(mut self, stats: SceneStats) -> Self {
        self.lighting_scene_stats = stats;
        self
    }

    /// Sets the lighting/GI frame budget.
    #[must_use]
    pub const fn with_lighting_budget(mut self, budget: FrameResourceBudget) -> Self {
        self.lighting_budget = budget;
        self
    }

    /// Sets the lighting recipe capability policy.
    #[must_use]
    pub const fn with_lighting_caps(mut self, caps: PlanCaps) -> Self {
        self.lighting_caps = caps;
        self
    }

    /// Sets the initial lighting/GI quality tier.
    #[must_use]
    pub const fn with_lighting_tier(mut self, tier: Tier) -> Self {
        self.lighting_tier = tier;
        self
    }

    /// Sets the initial native expensive-lobe shading quality.
    #[must_use]
    pub const fn with_shading_quality(mut self, quality: ShadingQuality) -> Self {
        self.shading_quality = quality;
        self
    }

    /// Sets the display transform shared by every output path.
    #[must_use]
    pub const fn with_display_transform(mut self, transform: OcioConfig) -> Self {
        self.display_transform = transform;
        self
    }

    /// Sets the fixed GPU particle pool capacity.
    #[must_use]
    pub const fn with_particle_capacity(mut self, capacity: u32) -> Self {
        self.particle_capacity = capacity;
        self
    }

    /// Sets the world-space rectangle used by the portable particle projection.
    #[must_use]
    pub const fn with_particle_world_rect(
        mut self,
        world_min: [f32; 2],
        world_size: [f32; 2],
    ) -> Self {
        self.particle_world_min = world_min;
        self.particle_world_size = world_size;
        self
    }

    /// Sets the default world-space particle diameter.
    #[must_use]
    pub const fn with_particle_size(mut self, size: f32) -> Self {
        self.particle_size = size;
        self
    }
}

impl Default for RenderAppConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}
