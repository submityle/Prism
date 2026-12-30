//! The shadow sampling contract shared by the CPU planner and the composite.
//!
//! Three things live here and nowhere else:
//!
//! 1. the exact uniform bytes the composite shader reads ([`ShadowUniforms`]),
//! 2. the bias policy derived from each cascade's texel size, and
//! 3. the documented fallback: every ambiguous case resolves to `1.0`
//!    (unshadowed) and names itself in [`ShadowFallback`].
//!
//! # Why the fallback is `1.0` and not `0.0`
//!
//! A shadow lookup can be unavailable for reasons the artist did not author:
//! the device was lost and the map has not been rebuilt, the directional light
//! has a degenerate direction, the fragment is past the last split, or its
//! projection fell outside the cascade's texel rectangle. Treating any of those
//! as "fully shadowed" would black out the frame, which is both the worse
//! failure and the one that hides its own cause. Treating them as "fully lit"
//! degrades contrast and is *visible in the diagnostics*, which is the only
//! failure mode that can be debugged. The design document's rule — removing a
//! shadow must be authorised and explained, never silently leaked — is enforced
//! by [`ShadowDiagnostics::summary`] naming every non-`None` fallback reason.

use alloc::string::String;
use core::fmt::Write as _;

use bytemuck::{Pod, Zeroable};
use prism_math::{Mat4, Vec3};

use super::cascade::{
    CASCADE_COUNT, CascadeChain, CascadeConfig, CascadeError, MAX_SHADOW_DIRECTIONALS,
};

/// Maximum number of cascade slots the uniform block can describe.
///
/// `MAX_SHADOW_DIRECTIONALS * CASCADE_COUNT`; the shader indexes
/// `set * CASCADE_COUNT + cascade`.
pub const SHADOW_CASCADE_SLOTS: usize = MAX_SHADOW_DIRECTIONALS * CASCADE_COUNT;

/// Maximum number of dedicated area-light layers in the same atlas.
///
/// Area lights append their layers *after* the cascade layers, so this budget
/// is spent on top of [`SHADOW_CASCADE_SLOTS`]. Eight is the smallest number
/// that lets a room lit by a window plus a few fixtures keep more than one
/// shadowed emitter: the composite gives each tile only the four nearest
/// shadowed area lights, so two tiles rarely need the same eight.
pub const AREA_SHADOW_SLOTS: usize = 8;

/// Total number of array layers the shadow atlas can hold.
///
/// Cascade layers come first, area layers after them; the caster pass and the
/// composite both walk this many layers.
pub const SHADOW_TOTAL_SLOTS: usize = SHADOW_CASCADE_SLOTS + AREA_SHADOW_SLOTS;

/// Byte stride of one [`ShadowCascadeSlot`] in the uniform block.
///
/// The stride is 32 rather than the 28 bytes of payload so that the slot is a
/// multiple of 16, which the uniform address space requires of array elements.
pub const SHADOW_CASCADE_STRIDE: usize = 32;

/// Byte stride of one [`ShadowAreaSlot`] in the uniform block.
///
/// Eight `f32` of payload, so 32 bytes already satisfies the 16-byte alignment
/// rule and no padding field is needed.
pub const SHADOW_AREA_STRIDE: usize = 32;

/// Byte size of the shadow uniform block.
///
/// `16` bytes of header, then the cascade slots, then the area slots.
pub const SHADOW_UNIFORM_BYTES: usize =
    16 + SHADOW_CASCADE_SLOTS * SHADOW_CASCADE_STRIDE + AREA_SHADOW_SLOTS * SHADOW_AREA_STRIDE;

/// Number of `mat4x4<f32>` matrices in the storage buffer.
///
/// One per atlas layer: cascade layer `i` is also matrix `i`, and area layer
/// `l` is matrix `l`, so the caster pass indexes both by array layer and needs
/// no second table.
pub const SHADOW_MATRIX_COUNT: usize = SHADOW_TOTAL_SLOTS;

/// Byte stride of one matrix in the storage buffer (column-major `mat4x4`).
pub const SHADOW_MATRIX_STRIDE: usize = 64;

/// PCF is enabled in this frame's uniform block.
pub const SHADOW_FLAG_PCF: u32 = 1;

/// Normal-offset bias is enabled in this frame's uniform block.
pub const SHADOW_FLAG_NORMAL_OFFSET: u32 = 2;

/// `flags` bit shift of the area-slot count.
///
/// The count lives in the spare high half of `flags` rather than in a fifth
/// header word: the header must stay 16 bytes so that the cascade array keeps
/// its 16-byte alignment, and turning the header into 32 bytes would spend 16
/// bytes of uniform budget on padding. `AREA_SHADOW_SLOTS` is 8, so four bits
/// are enough and the low bits stay free for more flags.
pub const SHADOW_AREA_COUNT_SHIFT: u32 = 8;

/// Mask of the area-slot count inside `flags`.
pub const SHADOW_AREA_COUNT_MASK: u32 = 0xf << SHADOW_AREA_COUNT_SHIFT;

/// Golden-ratio fraction used by both the blocker search and the area PCF.
///
/// The same constant as [`prism_render_architecture::lighting::shadow_area`]'s
/// `GOLDEN_ANGLE`; the CPU mirror next to it repeats this value so the two can
/// be compared sample by sample.
pub const SHADOW_AREA_GOLDEN_ANGLE: f32 = 0.381_966_02;

/// Number of golden-angle taps the blocker search takes.
pub const SHADOW_AREA_BLOCKER_TAPS: usize = 5;

/// Texel radius of the blocker search kernel.
pub const SHADOW_AREA_BLOCKER_RADIUS_TEXELS: f32 = 2.0;

/// Largest penumbra the PCF kernel is allowed to grow to, in texels.
///
/// The kernel is a 3x3 grid, so a radius above three texels would undersample
/// the penumbra and read as banding; the four emitter taps already soften the
/// far-field edge, so the kernel stays small and the layer count stays sane.
pub const SHADOW_AREA_MAX_PCF_TEXELS: f32 = 3.0;

/// Slope-scaled depth bias, in shadow-map texels of world depth.
///
/// One and a half texels is the smallest value that removes acne on a surface
/// facing the light at ~30 degrees with a 1024-texel cascade while leaving a
/// caster's contact shadow attached (a larger value detaches it — "peter
/// panning"). It is expressed in texels so that it scales with cascade
/// resolution instead of being a magic constant in NDC units.
pub const SLOPE_DEPTH_BIAS_TEXELS: f32 = 1.5;

/// Normal-offset bias, in shadow-map texels of world space.
///
/// Moving the receiver one and a half texels along its own normal replaces the
/// depth-only fix on surfaces nearly parallel to the light, where no depth bias
/// can distinguish the receiver from its own depth.
pub const NORMAL_OFFSET_TEXELS: f32 = 1.5;

/// Lower bound on the normalised depth bias, so a degenerate cascade cannot
/// produce a zero bias and self-shadow the whole surface.
pub const MIN_DEPTH_BIAS: f32 = 1.0e-6;

/// Upper bound on the normalised depth bias, so a hostile cascade cannot push
/// receivers through their casters.
pub const MAX_DEPTH_BIAS: f32 = 5.0e-2;

/// One cascade as the composite shader sees it.
///
/// The layout is asserted by `uniform_layout_matches_the_shader_contract`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowCascadeSlot {
    /// Near split of the cascade, in camera-distance units.
    pub split_near: f32,
    /// Far split of the cascade, in camera-distance units.
    pub split_far: f32,
    /// World size of one shadow texel, for the normal-offset bias.
    pub texel_world_size: f32,
    /// Normalised depth bias at slope one; the shader scales it by the slope.
    pub depth_bias: f32,
    /// World-space normal-offset distance.
    pub normal_bias: f32,
    /// `1.0` when this cascade has a rendered map, `0.0` otherwise.
    pub enabled: f32,
    /// First array layer of this set (`set * CASCADE_COUNT`).
    pub layer_base: f32,
    /// Reserved; keeps the slot 16-byte aligned.
    pub _pad: f32,
}

/// The uniform block bound at `@group(3) @binding(0)` of the composite.
/// One area light's dedicated atlas layer, as the shader sees it.
///
/// The projection is an orthographic view straight down the emitter's own
/// emission axis, which makes light-space depth *linear*: the shader needs that
/// to turn a depth difference into a world-space blocker distance without a
/// division per tap, and the CPU mirror needs it to reproduce the same numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowAreaSlot {
    /// Array layer holding this emitter's depth map.
    pub layer: f32,
    /// `1.0` when the layer was rendered this frame, `0.0` otherwise.
    pub enabled: f32,
    /// World size of one texel, for the penumbra radius and normal offset.
    pub texel_world_size: f32,
    /// Normalised depth bias at slope one.
    pub depth_bias: f32,
    /// World-space normal-offset distance.
    pub normal_bias: f32,
    /// Light-space depth of the map's near plane, in world units.
    pub depth_near: f32,
    /// Light-space depth spanned by the map, in world units.
    pub depth_span: f32,
    /// Emitter radius, which sets how wide the penumbra may grow.
    pub emitter_radius: f32,
}

impl ShadowAreaSlot {
    /// Light-space distance, in world units, of a normalised map depth.
    #[must_use]
    pub fn distance_of(&self, depth: f32) -> f32 {
        self.depth_near + depth * self.depth_span
    }
}

/// The uniform block bound at `@group(3) @binding(0)` of the composite.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ShadowUniforms {
    /// Number of directional lights that may own a cascade set. Sets are 1:1
    /// with the directional light index the shader already iterates.
    pub directional_count: u32,
    /// Cascades per set. `0` disables shadow sampling entirely.
    pub cascade_count: u32,
    /// Per-cascade shadow map edge length, in texels.
    pub resolution: u32,
    /// Bit set of `SHADOW_FLAG_*`.
    pub flags: u32,
    /// Cascade slots, `set * CASCADE_COUNT + cascade`.
    pub cascades: [ShadowCascadeSlot; SHADOW_CASCADE_SLOTS],
    /// Area-light slots, packed in importance order; slot `i`'s matrix and
    /// layer are named by the slot itself.
    pub areas: [ShadowAreaSlot; AREA_SHADOW_SLOTS],
}

impl Default for ShadowUniforms {
    fn default() -> Self {
        Self {
            directional_count: 0,
            cascade_count: 0,
            resolution: 0,
            flags: 0,
            cascades: [ShadowCascadeSlot::default(); SHADOW_CASCADE_SLOTS],
            areas: [ShadowAreaSlot::default(); AREA_SHADOW_SLOTS],
        }
    }
}

impl ShadowUniforms {
    /// The block for a frame with no shadow map: every lookup returns `1.0`.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            directional_count: 0,
            cascade_count: 0,
            resolution: 0,
            flags: 0,
            cascades: [ShadowCascadeSlot {
                split_near: 0.0,
                split_far: 0.0,
                texel_world_size: 0.0,
                depth_bias: 0.0,
                normal_bias: 0.0,
                enabled: 0.0,
                layer_base: 0.0,
                _pad: 0.0,
            }; SHADOW_CASCADE_SLOTS],
            areas: [ShadowAreaSlot {
                layer: 0.0,
                enabled: 0.0,
                texel_world_size: 0.0,
                depth_bias: 0.0,
                normal_bias: 0.0,
                depth_near: 0.0,
                depth_span: 0.0,
                emitter_radius: 0.0,
            }; AREA_SHADOW_SLOTS],
        }
    }

    /// The cascade slot for `(set, cascade)`, if it is in range.
    #[must_use]
    pub fn slot(&self, set: u32, cascade: u32) -> Option<&ShadowCascadeSlot> {
        if cascade as usize >= CASCADE_COUNT {
            return None;
        }
        self.cascades.get(set as usize * CASCADE_COUNT + cascade as usize)
    }

    /// The area slot for `index`, if it holds a rendered layer.
    #[must_use]
    pub fn area_slot(&self, index: u32) -> Option<&ShadowAreaSlot> {
        let slot = self.areas.get(index as usize)?;
        (slot.enabled > 0.5).then_some(slot)
    }

    /// Number of area layers this frame filled.
    #[must_use]
    pub const fn area_slot_count(&self) -> u32 {
        (self.flags & SHADOW_AREA_COUNT_MASK) >> SHADOW_AREA_COUNT_SHIFT
    }

    /// Store the area-layer count in the spare bits of `flags`.
    pub fn set_area_slot_count(&mut self, count: u32) {
        debug_assert!(count as usize <= AREA_SHADOW_SLOTS);
        self.flags = (self.flags & !SHADOW_AREA_COUNT_MASK)
            | ((count << SHADOW_AREA_COUNT_SHIFT) & SHADOW_AREA_COUNT_MASK);
    }
}

/// Why shadow sampling did not run, or why a fragment is unshadowed.
///
/// Every variant except [`Self::None`] is reported through
/// [`ShadowDiagnostics::summary`], so "the shadow disappeared" always has a
/// named cause attached to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShadowFallback {
    /// Shadow sampling is active for at least one directional light.
    None,
    /// The view or quality tier asked for no shadows.
    Disabled,
    /// No shadow map exists for this device generation yet.
    Unbound {
        /// Short, stable explanation (no formatted strings: it must stay
        /// comparable in tests and telemetry).
        reason: &'static str,
    },
    /// Every cascade fit for this view failed; the first failure is kept.
    FitFailed(CascadeError),
    /// A fragment is farther than the last cascade's split.
    BeyondRange,
    /// A fragment projected outside its cascade's texel rectangle.
    OutsideRect,
    /// The device was lost and the shadow resources were retired.
    ResourcesLost,
}

impl ShadowFallback {
    /// Whether this reason means shadows are missing from the frame.
    #[must_use]
    pub const fn is_degraded(self) -> bool {
        !matches!(self, Self::None)
    }
}

impl core::fmt::Display for ShadowFallback {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::None => formatter.write_str("active"),
            Self::Disabled => formatter.write_str("disabled"),
            Self::Unbound { reason } => write!(formatter, "unbound({reason})"),
            Self::FitFailed(error) => write!(formatter, "fit_failed({error})"),
            Self::BeyondRange => formatter.write_str("beyond_range"),
            Self::OutsideRect => formatter.write_str("outside_rect"),
            Self::ResourcesLost => formatter.write_str("resources_lost"),
        }
    }
}

/// One directional light, as the shadow planner needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowDirectional {
    /// Direction from the surface toward the light (matches
    /// `LightingDirectionalInput::direction_to_light`).
    pub direction_to_light: Vec3,
    /// Whether this light asked for a shadow map.
    pub cast_shadows: bool,
}

/// What the caster pass must render and the composite must sample.
///
/// The matrices are column-major `[f32; 16]` blocks so the storage buffer is a
/// plain `cast_slice` away, with no `Pod` requirement on `prism_math::Mat4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowFramePlan {
    /// Uniform block for `@group(3) @binding(0)`.
    pub uniforms: ShadowUniforms,
    /// World-to-light-clip matrices for `@group(3) @binding(1)`.
    pub matrices: [f32; SHADOW_MATRIX_COUNT * 16],
    /// Structured reason when part (or all) of the shadow path is absent.
    pub fallback: ShadowFallback,
    /// Directional lights whose cascade fit failed this frame. A partial
    /// failure leaves the remaining sets active, so this is reported next to
    /// `fallback` rather than folded into it.
    pub fit_failures: u32,
    /// The last fit failure, for `explain`.
    pub last_fit_error: Option<CascadeError>,
    /// Number of 2D array layers the map needs.
    pub layer_count: u32,
}

impl ShadowFramePlan {
    /// A plan that renders nothing and samples nothing.
    #[must_use]
    pub fn empty(reason: ShadowFallback) -> Self {
        Self {
            uniforms: ShadowUniforms::disabled(),
            matrices: [0.0; SHADOW_MATRIX_COUNT * 16],
            fallback: reason,
            fit_failures: 0,
            last_fit_error: None,
            layer_count: 0,
        }
    }

    /// Whether any cascade set was fitted.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.uniforms.directional_count > 0 && self.uniforms.cascade_count > 0
    }

    /// The uniform block as bytes for `write_buffer`.
    #[must_use]
    pub fn uniform_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(&self.uniforms)
    }

    /// The matrix block as bytes for `write_buffer`.
    #[must_use]
    pub fn matrix_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.matrices)
    }
}

/// Turns a camera position and the frame's directional lights into a plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowFramePolicy {
    /// Cascade splits, resolution and transition policy.
    pub config: CascadeConfig,
    /// How many directional lights may own a cascade set.
    ///
    /// One by default: four cascades at 1024 texels already cost
    /// `4 * 1024 * 1024 * 4` bytes of `Depth32Float`, and a second set doubles
    /// that without evidence that the extra light is the one that matters.
    pub max_sets: u32,
    /// Sample a 3x3 PCF kernel instead of one comparison.
    pub pcf: bool,
    /// Offset the receiver along its normal before projecting.
    pub normal_offset: bool,
}

impl Default for ShadowFramePolicy {
    fn default() -> Self {
        Self {
            config: CascadeConfig::default(),
            max_sets: 1,
            pcf: true,
            normal_offset: true,
        }
    }
}

impl ShadowFramePolicy {
    /// Fits every shadow-casting directional light and packs the result.
    ///
    /// Set slots stay 1:1 with the directional light index the composite
    /// already uses, so a light that fails to fit leaves its own slot disabled
    /// instead of shifting every later light onto the wrong cascade layers. The
    /// cost of that choice is at most `CASCADE_COUNT` unused layers.
    #[must_use]
    pub fn plan(&self, camera_position: Vec3, directionals: &[ShadowDirectional]) -> ShadowFramePlan {
        if self.config.resolution == 0 {
            return ShadowFramePlan::empty(ShadowFallback::Unbound {
                reason: "zero shadow resolution",
            });
        }
        let max_sets = self
            .max_sets
            .min(MAX_SHADOW_DIRECTIONALS as u32)
            .max(1) as usize;
        let mut uniforms = ShadowUniforms::disabled();
        uniforms.resolution = self.config.resolution;
        uniforms.flags = u32::from(self.pcf) * SHADOW_FLAG_PCF
            | u32::from(self.normal_offset) * SHADOW_FLAG_NORMAL_OFFSET;
        let mut matrices = [0.0_f32; SHADOW_MATRIX_COUNT * 16];
        let mut set_count = 0u32;
        let mut cascade_count = 0u32;
        let mut last_failure = None;
        let mut failures = 0u32;
        let mut any_fit = false;
        for (index, light) in directionals.iter().take(max_sets).enumerate() {
            if !light.cast_shadows {
                continue;
            }
            // Keep the slot 1:1 with the light index; see the doc comment.
            set_count = set_count.max(index as u32 + 1);
            match CascadeChain::build(self.config, camera_position, light.direction_to_light) {
                Ok(chain) => {
                    any_fit = true;
                    let count = chain.splits().count() as u32;
                    cascade_count = cascade_count.max(count);
                    for cascade in 0..count {
                        let Some(fit) = chain.fit(cascade as usize) else {
                            continue;
                        };
                        let slot_index = index * CASCADE_COUNT + cascade as usize;
                        debug_assert!(slot_index < SHADOW_CASCADE_SLOTS);
                        uniforms.cascades[slot_index] = ShadowCascadeSlot {
                            split_near: fit.near,
                            split_far: fit.far,
                            texel_world_size: fit.texel_world_size,
                            depth_bias: cascade_depth_bias(fit.texel_world_size, fit.depth_extent),
                            normal_bias: cascade_normal_bias(fit.texel_world_size),
                            enabled: 1.0,
                            layer_base: (index * CASCADE_COUNT) as f32,
                            _pad: 0.0,
                        };
                        let matrix: Mat4 = fit.view_proj;
                        matrices[slot_index * 16..slot_index * 16 + 16]
                            .copy_from_slice(&matrix.to_cols_array());
                    }
                }
                Err(error) => {
                    failures += 1;
                    last_failure = Some(error);
                }
            }
        }
        uniforms.directional_count = set_count;
        uniforms.cascade_count = cascade_count;
        let fallback = if any_fit {
            ShadowFallback::None
        } else if set_count == 0 {
            ShadowFallback::Disabled
        } else {
            ShadowFallback::FitFailed(last_failure.unwrap_or(CascadeError::DegenerateLightBounds))
        };
        ShadowFramePlan {
            uniforms,
            matrices,
            fallback,
            fit_failures: failures,
            last_fit_error: last_failure,
            layer_count: set_count * cascade_count,
        }
    }
}

/// Normalised shadow-map depth bias for one cascade.
///
/// A bias expressed in *texels of world size* has to be converted into
/// normalised depth before it can be subtracted from `uv_depth.z`: one texel of
/// world size spans `texel_world_size / depth_extent` of the cascade's depth
/// range. Clamping keeps a hostile cascade from erasing (or overwhelming) the
/// bias.
#[must_use]
pub fn cascade_depth_bias(texel_world_size: f32, depth_extent: f32) -> f32 {
    if !texel_world_size.is_finite()
        || !depth_extent.is_finite()
        || texel_world_size <= 0.0
        || depth_extent <= 0.0
    {
        return MIN_DEPTH_BIAS;
    }
    (SLOPE_DEPTH_BIAS_TEXELS * texel_world_size / depth_extent)
        .clamp(MIN_DEPTH_BIAS, MAX_DEPTH_BIAS)
}

/// World-space normal-offset distance for one cascade.
#[must_use]
pub fn cascade_normal_bias(texel_world_size: f32) -> f32 {
    if !texel_world_size.is_finite() || texel_world_size <= 0.0 {
        return 0.0;
    }
    NORMAL_OFFSET_TEXELS * texel_world_size
}

/// Everything the renderer must be able to say about this frame's shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowDiagnostics {
    /// Why shadows are missing, if they are.
    pub fallback: ShadowFallback,
    /// Cascade sets with a rendered map.
    pub cascade_sets: u32,
    /// Cascades per set.
    pub cascades: u32,
    /// Per-cascade edge length in texels.
    pub resolution: u32,
    /// Array layers the map occupies.
    pub layer_count: u32,
    /// Number of directional lights whose fit failed this frame.
    pub fit_failures: u32,
    /// The last fit failure, if any.
    pub last_fit_error: Option<CascadeError>,
    /// Whether the composite is bound to the no-shadow fallback group.
    pub composite_bound_to_fallback: bool,
    /// Draws recorded into the shadow maps this frame.
    pub caster_draws: u32,
    /// Cast items skipped because their mesh layout was unknown.
    pub caster_skipped: u32,
}

impl Default for ShadowDiagnostics {
    fn default() -> Self {
        Self {
            fallback: ShadowFallback::Disabled,
            cascade_sets: 0,
            cascades: 0,
            resolution: 0,
            layer_count: 0,
            fit_failures: 0,
            last_fit_error: None,
            composite_bound_to_fallback: true,
            caster_draws: 0,
            caster_skipped: 0,
        }
    }
}

impl ShadowDiagnostics {
    /// The diagnostics for a frame that planned `plan`.
    #[must_use]
    pub fn from_plan(plan: &ShadowFramePlan) -> Self {
        Self {
            fallback: plan.fallback,
            cascade_sets: plan.uniforms.directional_count,
            cascades: plan.uniforms.cascade_count,
            resolution: plan.uniforms.resolution,
            layer_count: plan.layer_count,
            fit_failures: plan.fit_failures,
            last_fit_error: plan.last_fit_error,
            ..Self::default()
        }
    }

    /// A one-line, stable summary for `explain`/telemetry.
    ///
    /// Field order is part of the contract: it is parsed by humans looking for
    /// the reason a shadow went missing.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut summary = String::new();
        let _ = write!(
            summary,
            "shadow fallback={} sets={} cascades={} res={} layers={} fit_failures={} \
             composite_fallback={} caster_draws={} caster_skipped={}",
            self.fallback,
            self.cascade_sets,
            self.cascades,
            self.resolution,
            self.layer_count,
            self.fit_failures,
            self.composite_bound_to_fallback,
            self.caster_draws,
            self.caster_skipped,
        );
        if let Some(error) = self.last_fit_error {
            let _ = write!(summary, " last_fit_error={error}");
        }
        summary
    }

    /// Whether this frame's shadows are degraded in any way.
    #[must_use]
    pub fn is_degraded(&self) -> bool {
        self.fallback.is_degraded()
            || self.fit_failures > 0
            || self.composite_bound_to_fallback
            || self.caster_skipped > 0
    }
}

/// The WGSL the composite links for shadow sampling.
///
/// It is a separate string so that a test can assert the *assembled* production
/// shader contains it verbatim, instead of a copy of it drifting inside a
/// nine-thousand-line raw string literal.
pub const SHADOW_SAMPLING_WGSL: &str = r#"
// ---------------------------------------------------------------------------
// Directional shadow maps (group 3).
//
// Visibility here is a multiplier on the light's artistic `visibility`, which
// stays available as an authoring knob. Every early return yields 1.0
// (unshadowed): a missing map must never black out the frame.
// ---------------------------------------------------------------------------
struct ShadowCascadeSlot {
    split_near: f32,
    split_far: f32,
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    enabled: f32,
    layer_base: f32,
    _pad: f32,
};

// One area light's dedicated layer. Light-space depth is linear here (the map
// is orthographic down the emitter's emission axis), so `depth_near` and
// `depth_span` turn a normalised depth back into a world distance without a
// division.
struct ShadowAreaSlot {
    layer: f32,
    enabled: f32,
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    depth_near: f32,
    depth_span: f32,
    emitter_radius: f32,
};

struct ShadowUniforms {
    directional_count: u32,
    cascade_count: u32,
    resolution: u32,
    flags: u32,
    cascades: array<ShadowCascadeSlot, 16>,
    areas: array<ShadowAreaSlot, 8>,
};

const SHADOW_FLAG_PCF: u32 = 1u;
const SHADOW_FLAG_NORMAL_OFFSET: u32 = 2u;
const SHADOW_PCF_RADIUS: i32 = 1;
const SHADOW_AREA_COUNT_SHIFT: u32 = 8u;
const SHADOW_AREA_COUNT_MASK: u32 = 0xfu << SHADOW_AREA_COUNT_SHIFT;
const SHADOW_AREA_GOLDEN_ANGLE: f32 = 0.38196602;
const SHADOW_AREA_BLOCKER_TAPS: u32 = 5u;
const SHADOW_AREA_BLOCKER_RADIUS_TEXELS: f32 = 2.0;
const SHADOW_AREA_MAX_PCF_TEXELS: f32 = 3.0;

@group(3) @binding(0) var<uniform> shadow_uniforms: ShadowUniforms;
@group(3) @binding(1) var<uniform> shadow_matrices: array<mat4x4<f32>, 24>;
@group(3) @binding(2) var shadow_map: texture_depth_2d_array;
@group(3) @binding(3) var shadow_sampler: sampler_comparison;

fn shadow_project(world_position: vec3<f32>, view_proj: mat4x4<f32>) -> vec3<f32> {
    let clip = view_proj * vec4<f32>(world_position, 1.0);
    let inverse_w = 1.0 / clip.w;
    let ndc = clip.xyz * inverse_w;
    // Clip-space y grows upward, shadow-map rows grow downward.
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

fn shadow_compare(uv: vec2<f32>, layer: i32, depth: f32) -> f32 {
    // `textureSampleCompareLevel` has no implicit derivatives, which is what a
    // compute shader requires; the level form compares at mip 0.
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, layer, depth);
}

fn shadow_visibility(
    light_index: u32,
    world_position: vec3<f32>,
    normal: vec3<f32>,
    to_light: vec3<f32>,
    camera_position: vec3<f32>,
) -> f32 {
    if (shadow_uniforms.cascade_count == 0u) {
        // No cascade map is resident: disabled, not yet created, or the frame
        // declared shadows off. Unshadowed light, never a black frame.
        return 1.0;
    }
    if (light_index >= shadow_uniforms.directional_count) {
        // This light was not allotted a shadow set (no caster or no fit).
        return 1.0;
    }
    let distance = length(world_position - camera_position);
    let base = light_index * 4u;
    var chosen: i32 = -1;
    for (var index = 0u; index < shadow_uniforms.cascade_count; index += 1u) {
        let candidate = shadow_uniforms.cascades[base + index];
        if (candidate.enabled > 0.5 && distance <= candidate.split_far) {
            chosen = i32(index);
        }
    }
    if (chosen < 0) {
        // Past the last split, or every cascade of this set is disabled.
        return 1.0;
    }
    let slot = shadow_uniforms.cascades[base + u32(chosen)];
    var offset_position = world_position;
    if ((shadow_uniforms.flags & SHADOW_FLAG_NORMAL_OFFSET) != 0u) {
        offset_position = world_position + normal * slot.normal_bias;
    }
    let uv_depth = shadow_project(offset_position, shadow_matrices[base + u32(chosen)]);
    if (any(uv_depth < vec3<f32>(0.0)) || any(uv_depth > vec3<f32>(1.0))) {
        return 1.0;
    }
    let layer = i32(slot.layer_base) + chosen;
    // Slope-scaled depth bias: a surface lit at grazing incidence spans more
    // depth per texel, so it needs a larger bias to stop shadowing itself.
    let ndotl = clamp(dot(normal, to_light), 0.0, 1.0);
    let slope = sqrt(max(1.0 - ndotl * ndotl, 0.0)) / max(ndotl, 0.15);
    let depth = uv_depth.z - slot.depth_bias * (1.0 + slope);
    if ((shadow_uniforms.flags & SHADOW_FLAG_PCF) == 0u) {
        return shadow_compare(uv_depth.xy, layer, depth);
    }
    let texel = 1.0 / f32(max(shadow_uniforms.resolution, 1u));
    var sum = 0.0;
    for (var y = -SHADOW_PCF_RADIUS; y <= SHADOW_PCF_RADIUS; y += 1) {
        for (var x = -SHADOW_PCF_RADIUS; x <= SHADOW_PCF_RADIUS; x += 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel;
            sum = sum + shadow_compare(uv_depth.xy + offset, layer, depth);
        }
    }
    return sum / 9.0;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    fn light(x: f32, y: f32, z: f32) -> ShadowDirectional {
        ShadowDirectional {
            direction_to_light: Vec3::new(x, y, z).normalize(),
            cast_shadows: true,
        }
    }

    #[test]
    fn uniform_layout_matches_the_shader_contract() {
        assert_eq!(size_of::<ShadowCascadeSlot>(), SHADOW_CASCADE_STRIDE);
        assert_eq!(align_of::<ShadowCascadeSlot>(), 4);
        assert_eq!(size_of::<ShadowAreaSlot>(), SHADOW_AREA_STRIDE);
        assert_eq!(align_of::<ShadowAreaSlot>(), 4);
        assert_eq!(size_of::<ShadowUniforms>(), SHADOW_UNIFORM_BYTES);
        // 16-byte header, 16 cascade slots, 8 area slots. The reported budget
        // for the whole feature is this number, so it is asserted literally
        // instead of being recomputed from the same constants it checks.
        assert_eq!(SHADOW_UNIFORM_BYTES, 16 + 16 * 32 + 8 * 32);
        assert_eq!(SHADOW_UNIFORM_BYTES, 784);
        assert_eq!(SHADOW_TOTAL_SLOTS, 24);
        assert_eq!(SHADOW_MATRIX_STRIDE, 64);
        // The uniform block must stay far below the 64 KiB uniform limit even
        // after the driver rounds it up.
        assert!(SHADOW_UNIFORM_BYTES < 65536);
        // Field offsets the shader relies on.
        let uniforms = ShadowUniforms {
            directional_count: 1,
            cascade_count: 2,
            resolution: 3,
            flags: 4,
            cascades: [ShadowCascadeSlot::default(); SHADOW_CASCADE_SLOTS],
            areas: [ShadowAreaSlot::default(); AREA_SHADOW_SLOTS],
        };
        let bytes = bytemuck::bytes_of(&uniforms);
        assert_eq!(&bytes[0..4], &1u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &3u32.to_le_bytes());
        assert_eq!(&bytes[12..16], &4u32.to_le_bytes());
        assert_eq!(bytes.len(), SHADOW_UNIFORM_BYTES);
        // The area slots start right after the last cascade slot, and the
        // shader's `areas` field must land on that same offset.
        let areas_at = 16 + SHADOW_CASCADE_SLOTS * SHADOW_CASCADE_STRIDE;
        let mut marked = ShadowUniforms::disabled();
        marked.areas[0].layer = 7.0;
        let marked_bytes = bytemuck::bytes_of(&marked);
        assert_eq!(
            &marked_bytes[areas_at..areas_at + 4],
            &7.0f32.to_le_bytes()
        );
    }

    #[test]
    fn area_slot_count_shares_flags_without_disturbing_the_flags() {
        let mut uniforms = ShadowUniforms::disabled();
        uniforms.flags = SHADOW_FLAG_PCF | SHADOW_FLAG_NORMAL_OFFSET;
        assert_eq!(uniforms.area_slot_count(), 0);
        for count in 0..=AREA_SHADOW_SLOTS as u32 {
            uniforms.set_area_slot_count(count);
            assert_eq!(uniforms.area_slot_count(), count);
            assert_eq!(
                uniforms.flags & !SHADOW_AREA_COUNT_MASK,
                SHADOW_FLAG_PCF | SHADOW_FLAG_NORMAL_OFFSET,
                "packing the area count must not disturb the PCF or bias flags"
            );
        }
        // A slot that was never rendered is not handed to the shader.
        assert!(uniforms.area_slot(0).is_none());
        uniforms.areas[0].enabled = 1.0;
        assert!(uniforms.area_slot(0).is_some());
        assert!(uniforms.area_slot(AREA_SHADOW_SLOTS as u32).is_none());
    }

    #[test]
    fn plan_packs_one_set_per_shadow_casting_light() {
        let policy = ShadowFramePolicy::default();
        let plan = policy.plan(
            Vec3::new(0.0, 1.0, 0.0),
            &[light(0.3, 1.0, 0.2), light(-0.5, 0.4, 0.1)],
        );
        assert_eq!(plan.uniforms.directional_count, 1, "default max_sets is one");
        assert_eq!(plan.uniforms.cascade_count, CASCADE_COUNT as u32);
        assert_eq!(plan.layer_count, CASCADE_COUNT as u32);
        assert_eq!(plan.fallback, ShadowFallback::None);
        assert!(plan.is_active());
        let slot = plan.uniforms.slot(0, 0).expect("first cascade");
        assert_eq!(slot.enabled, 1.0);
        assert_eq!(slot.layer_base, 0.0);
        assert!(slot.split_far > slot.split_near);
        // The second set was not requested by policy, so its slot stays disabled
        // and its layer base is never sampled.
        let unused = plan.uniforms.slot(1, 0).expect("second set slot");
        assert_eq!(unused.enabled, 0.0);
        assert_eq!(plan.uniforms.slot(0, CASCADE_COUNT as u32), None);
    }

    #[test]
    fn a_non_casting_light_keeps_its_slot_empty() {
        let mut policy = ShadowFramePolicy::default();
        policy.max_sets = 2;
        let second_only = ShadowDirectional {
            cast_shadows: false,
            ..light(0.3, 1.0, 0.2)
        };
        let plan = policy.plan(Vec3::ZERO, &[second_only, light(0.0, 1.0, 0.0)]);
        assert_eq!(plan.uniforms.directional_count, 2, "sets stay 1:1 with the light index");
        assert_eq!(plan.uniforms.cascades[0].enabled, 0.0);
        assert_eq!(plan.uniforms.slot(1, 0).expect("set one").enabled, 1.0);
        assert_eq!(plan.layer_count, 2 * CASCADE_COUNT as u32);
        // The second set's layers start after the first set's whole block.
        assert_eq!(
            plan.uniforms.slot(1, 0).expect("set one").layer_base,
            CASCADE_COUNT as f32
        );
    }

    #[test]
    fn a_failed_fit_names_its_cause_and_stays_unshadowed() {
        let degenerate = ShadowDirectional {
            direction_to_light: Vec3::ZERO,
            cast_shadows: true,
        };
        let plan = ShadowFramePolicy::default().plan(Vec3::ZERO, &[degenerate]);
        assert_eq!(
            plan.fallback,
            ShadowFallback::FitFailed(CascadeError::DegenerateLightDirection { length: 0.0 })
        );
        assert!(!plan.is_active());
        assert_eq!(plan.layer_count, 0);
        // Every cascade slot is disabled, so the shader returns 1.0 rather than
        // sampling an unrendered layer.
        assert_eq!(plan.uniforms.cascades[0].enabled, 0.0);
        let diagnostics = ShadowDiagnostics::from_plan(&plan);
        assert!(diagnostics.is_degraded());
        assert_eq!(diagnostics.fit_failures, 1);
        assert_eq!(
            diagnostics.last_fit_error,
            Some(CascadeError::DegenerateLightDirection { length: 0.0 })
        );
        let summary = diagnostics.summary();
        assert!(summary.contains("fallback=fit_failed"), "{summary}");
        assert!(summary.contains("last_fit_error=directional light direction"), "{summary}");
    }

    #[test]
    fn no_casting_light_is_disabled_not_failed() {
        let plan = ShadowFramePolicy::default().plan(Vec3::ZERO, &[]);
        assert_eq!(plan.fallback, ShadowFallback::Disabled);
        assert!(!plan.is_active());
        assert_eq!(ShadowFramePolicy::default().plan(Vec3::ZERO, &[]).layer_count, 0);
    }

    #[test]
    fn an_empty_plan_samples_nothing() {
        for reason in [
            ShadowFallback::Disabled,
            ShadowFallback::Unbound {
                reason: "device generation not ready",
            },
            ShadowFallback::ResourcesLost,
        ] {
            let plan = ShadowFramePlan::empty(reason);
            assert_eq!(plan.fallback, reason);
            assert!(!plan.is_active());
            assert_eq!(plan.uniforms.cascade_count, 0);
            assert_eq!(plan.uniform_bytes().len(), SHADOW_UNIFORM_BYTES);
            assert_eq!(plan.matrix_bytes().len(), SHADOW_MATRIX_COUNT * SHADOW_MATRIX_STRIDE);
            assert!(reason.is_degraded());
        }
    }

    #[test]
    fn zero_resolution_is_rejected_before_it_reaches_the_gpu() {
        let policy = ShadowFramePolicy {
            config: CascadeConfig {
                resolution: 0,
                ..CascadeConfig::default()
            },
            ..ShadowFramePolicy::default()
        };
        let plan = policy.plan(Vec3::ZERO, &[light(0.0, 1.0, 0.0)]);
        assert_eq!(
            plan.fallback,
            ShadowFallback::Unbound {
                reason: "zero shadow resolution"
            }
        );
        assert!(!plan.is_active());
    }

    #[test]
    fn bias_grows_with_texel_size_and_shrinks_with_depth_extent() {
        let small = cascade_depth_bias(0.1, 100.0);
        let large = cascade_depth_bias(0.4, 100.0);
        assert!(large > small, "bias must follow the texel size: {small} vs {large}");
        let deeper = cascade_depth_bias(0.1, 200.0);
        assert!(
            deeper < small,
            "one texel spans less normalised depth in a deeper cascade: {small} vs {deeper}"
        );
        // Degenerate inputs fall back to the documented floor, never to zero
        // (zero would self-shadow the whole surface).
        for (texel, extent) in [(0.0, 1.0), (1.0, 0.0), (f32::NAN, 1.0), (-1.0, 1.0)] {
            assert_eq!(cascade_depth_bias(texel, extent), MIN_DEPTH_BIAS);
        }
        assert_eq!(cascade_depth_bias(1.0e9, 0.001), MAX_DEPTH_BIAS);
        assert_eq!(cascade_normal_bias(0.1), NORMAL_OFFSET_TEXELS * 0.1);
        assert_eq!(cascade_normal_bias(f32::NAN), 0.0);
    }

    #[test]
    fn wgsl_declares_the_group_three_contract() {
        for binding in [
            "@group(3) @binding(0) var<uniform> shadow_uniforms",
            "@group(3) @binding(1) var<uniform> shadow_matrices: array<mat4x4<f32>, 24>",
            "@group(3) @binding(2) var shadow_map: texture_depth_2d_array",
            "@group(3) @binding(3) var shadow_sampler: sampler_comparison",
        ] {
            assert!(
                SHADOW_SAMPLING_WGSL.contains(binding),
                "missing group 3 declaration: {binding}"
            );
        }
        // Every unavailable path returns the documented unshadowed 1.0. Four
        // early returns: no cascades, light without a set, past the last split,
        // and outside the texel rectangle.
        assert_eq!(
            SHADOW_SAMPLING_WGSL.matches("return 1.0;").count(),
            4,
            "each documented fallback must return 1.0"
        );
        assert!(SHADOW_SAMPLING_WGSL.contains("textureSampleCompareLevel"));
        assert!(!SHADOW_SAMPLING_WGSL.contains("return 0.0;"));
        // The uniform array stride the shader assumes must match the Rust side.
        assert!(SHADOW_SAMPLING_WGSL.contains("array<ShadowCascadeSlot, 16>"));
        assert!(SHADOW_SAMPLING_WGSL.contains("array<ShadowAreaSlot, 8>"));
        assert_eq!(SHADOW_CASCADE_SLOTS, 16);
        assert_eq!(AREA_SHADOW_SLOTS, 8);
    }

    #[test]
    fn production_composite_links_the_shadow_snippet_and_multiplies_by_it() {
        let source = crate::lighting_gpu::composite_shader_source_for_test();
        assert!(
            source.contains(SHADOW_SAMPLING_WGSL.trim()),
            "the production composite must link the tested shadow snippet verbatim"
        );
        // The light's artistic `visibility` survives as a multiplier: the
        // sampled visibility replaces it as the primary term, it is not dropped.
        // Whitespace is collapsed first because rustfmt wraps the product
        // across source lines; this asserts the operator, not the line breaks.
        let normalised: String = source.split_whitespace().collect::<alloc::vec::Vec<_>>().join(" ");
        assert_eq!(
            normalised
                .matches("clamp(light.visibility, 0.0, 1.0) * shadow_visibility(")
                .count(),
            2,
            "both directional arms (principled and NPR) must multiply the artistic visibility"
        );
        assert!(
            !source.contains("clamp(light.visibility, 0.0, 1.0),\n                );"),
            "no directional arm may still pass the artistic visibility alone"
        );
    }
}
