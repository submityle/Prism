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

/// Maximum number of dedicated spot-light layers in the same atlas.
///
/// A spot light is a punctual emitter with a cone, so its map is a perspective
/// fit from the light itself — the same shape as an area light's fit and a
/// strict subset of its work. Eight is the same budget the area lights get:
/// a room lit by a few spots plus one window keeps every shadowed emitter
/// (the composite shadows up to [`SHADOW_AREA_PIXEL_BUDGET`] of them per
/// pixel), and the atlas stays a single array texture.
pub const SHADOW_SPOT_SLOTS: usize = 8;

/// Byte stride of one [`ShadowSpotSlot`] in the uniform block.
///
/// Eight `f32`/`u32` words — the same shape as [`ShadowAreaSlot`], so 32 bytes
/// already satisfies the 16-byte uniform array rule and no padding is needed.
/// The near plane is *derived* (`point_near_plane(far)`) rather than
/// stored, exactly like the area slot's, so the two layouts cannot drift.
pub const SHADOW_SPOT_STRIDE: usize = 32;

/// First array layer a spot light may own.
///
/// Spot layers follow the cascade layers and precede the area layers, so the
/// three groups stay contiguous and each keeps its own budget.
pub const SHADOW_SPOT_LAYER_BASE: u32 = SHADOW_CASCADE_SLOTS as u32;

/// First array layer an area light may own.
pub const SHADOW_AREA_LAYER_BASE: u32 = SHADOW_SPOT_LAYER_BASE + SHADOW_SPOT_SLOTS as u32;

/// Number of faces in a point light's cube.
///
/// One per [`prism_render_architecture::lighting::shadow_point::CubeFace`], and
/// pinned against `CubeFace::ALL.len()` by a test: the atlas layout, the caster
/// loop and the sampler all walk the face table, so a cube that grew a seventh
/// face would silently overwrite the next block.
pub const SHADOW_CUBE_FACES: usize = 6;

/// Number of atlas layers one point light occupies.
///
/// A point light has no single perspective frustum, so its map is a cube: six
/// 90-degree faces, one per [`prism_render_architecture::lighting::shadow_point::CubeFace`].
/// The six layers are consecutive — face `f` of a point light based at layer
/// `b` lives in layer `b + f` — so the caster pass needs one matrix per face and
/// no indirection, exactly like every other group in the atlas.
///
/// Six, not a multiple of six: the composite shadows *one* point light per frame
/// (see [`ShadowFramePlan::point_candidates`]). A room with many fixtures would
/// otherwise spend the whole atlas on cube maps, and the six faces of the
/// strongest emitter buy more contrast than one face each of six emitters.
pub const SHADOW_POINT_SLOTS: usize = SHADOW_CUBE_FACES;

/// Number of point lights the atlas can carry at once.
///
/// One. The frame picks the strongest shadow-casting point light; the rest keep
/// their scalar `visibility`.
pub const SHADOW_POINT_CUBES: usize = SHADOW_POINT_SLOTS / SHADOW_CUBE_FACES;

/// Byte stride of one [`ShadowPointSlot`] in the uniform block.
///
/// Eight `f32`/`u32` words like the spot slot, so 32 bytes already satisfies the
/// 16-byte uniform array rule. The near plane is derived from `far`
/// (`point_near_plane(far)`) rather than stored, so the six face matrices of a
/// fit and the sampler cannot disagree about it.
pub const SHADOW_POINT_STRIDE: usize = 32;

/// First array layer a point light's cube may own.
///
/// Point layers follow everything else: cascades, then spots, then areas, then
/// the cube. Blocks are appended rather than interleaved so a frame with no
/// point light keeps every earlier layer index — and therefore every earlier
/// uniform offset — exactly where it was.
pub const SHADOW_POINT_LAYER_BASE: u32 = SHADOW_AREA_LAYER_BASE + AREA_SHADOW_SLOTS as u32;

/// Total number of array layers the shadow atlas can hold.
///
/// Cascade layers come first, spot layers after them, area layers after those,
/// and the point light's six cube faces last; the caster pass and the composite
/// both walk this many layers.
pub const SHADOW_TOTAL_SLOTS: usize =
    SHADOW_CASCADE_SLOTS + SHADOW_SPOT_SLOTS + AREA_SHADOW_SLOTS + SHADOW_POINT_SLOTS;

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
/// `16` bytes of header, then the cascade slots, then the spot slots, then the
/// area slots, then the point slots (1232 bytes).
pub const SHADOW_UNIFORM_BYTES: usize = 16
    + SHADOW_CASCADE_SLOTS * SHADOW_CASCADE_STRIDE
    + SHADOW_SPOT_SLOTS * SHADOW_SPOT_STRIDE
    + AREA_SHADOW_SLOTS * SHADOW_AREA_STRIDE
    + SHADOW_POINT_SLOTS * SHADOW_POINT_STRIDE;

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

/// `flags` bit shift of the spot-slot count.
///
/// The area count owns bits 8..12; the spot count takes the next four. Both fit
/// in the 16-byte header for the same reason (see
/// [`SHADOW_AREA_COUNT_SHIFT`]), and [`SHADOW_SPOT_SLOTS`] is 8, so four bits
/// are exactly enough.
pub const SHADOW_SPOT_COUNT_SHIFT: u32 = 12;

/// Mask of the spot-slot count inside `flags`.
pub const SHADOW_SPOT_COUNT_MASK: u32 = 0xf << SHADOW_SPOT_COUNT_SHIFT;

/// `flags` bit shift of the point-slot count.
///
/// The spot count owns bits 12..16; the point count takes the next four. One
/// point light never needs more than the single bit this field can hold, but
/// keeping the field a whole nibble keeps the header arithmetic readable and
/// leaves bits 20..32 free.
pub const SHADOW_POINT_COUNT_SHIFT: u32 = 16;

/// Mask of the point-slot count inside `flags`.
pub const SHADOW_POINT_COUNT_MASK: u32 = 0xf << SHADOW_POINT_COUNT_SHIFT;

/// Depth ratio between the spot map's near and far planes.
///
/// The spot map is fit to the light's own cone, so its far plane is the light's
/// range and its near plane is this much closer
/// ([`prism_render_architecture::lighting::shadow_point::POINT_SHADOW_NEAR_RATIO`],
/// shared with the point-light cube). A spot light fits two orders of magnitude
/// of depth in a single 32-bit depth buffer; half precision would need a bigger
/// ratio. The shader mirrors it as its own `SHADOW_SPOT_DEPTH_RATIO`.
pub const SHADOW_SPOT_DEPTH_RATIO: f32 = 64.0;

/// Widest aperture one spot layer may fit, as a field of view.
///
/// A cone whose half-angle approaches 90 degrees cannot be covered by a single
/// perspective layer, so a light beyond this aperture is **not fitted at all**
/// (it keeps the scalar `visibility`, i.e. it stays unshadowed) rather than being
/// rendered into a map that covers less than the light and leaks light outside
/// it. Negative `cos_outer` — a cone wider than a hemisphere half-angle — is
/// legitimate up to this cap and is deliberately not clamped to a positive
/// cosine: clamping would silently narrow a 120 degree spot into a 90 degree
/// one.
pub const SHADOW_SPOT_MAX_FOV_RADIANS: f32 = 170.0 * core::f32::consts::PI / 180.0;

/// Radius of the spot map's 3x3 PCF neighbourhood, in texels.
///
/// One texel: the map is a perspective fit whose texel size grows with depth
/// exactly like a cascade's, so a radius-1 cross-plus-centre square covers the
/// same footprint the cascade filter does.
pub const SHADOW_SPOT_PCF_RADIUS: i32 = 1;

/// Shadow taps one spot light spends per pixel.
pub const SHADOW_SPOT_PCF_TAPS: usize = ((SHADOW_SPOT_PCF_RADIUS * 2 + 1) * (SHADOW_SPOT_PCF_RADIUS * 2 + 1)) as usize;

/// Total spot shadow taps a fully shadowed pixel may spend.
///
/// Every spot light the composite visits costs its own 3x3 PCF, and the loop has
/// no per-pixel budget of its own: a punctual light is shadowed iff it owns a
/// layer, so the worst case is every [`SHADOW_SPOT_SLOTS`] layer, each sampled by
/// a pixel that all of them reach.
pub const SHADOW_SPOT_TAP_BUDGET: usize = SHADOW_SPOT_SLOTS * SHADOW_SPOT_PCF_TAPS;

/// Radius of the point map's 3x3 PCF neighbourhood, in texels.
///
/// One texel, like the spot filter and for the same reason: a cube face is a
/// perspective fit whose texel world size grows with the axis distance. The
/// neighbour span has to bridge the cube's own seams, where two faces meet at
/// 90 degrees and their texel grids are not continuous — a radius-1 kernel keeps
/// that discontinuity inside a single texel of error instead of smearing it.
pub const SHADOW_POINT_PCF_RADIUS: i32 = 1;

/// Shadow taps one point light spends per pixel.
pub const SHADOW_POINT_PCF_TAPS: usize =
    ((SHADOW_POINT_PCF_RADIUS * 2 + 1) * (SHADOW_POINT_PCF_RADIUS * 2 + 1)) as usize;

/// Total point shadow taps a fully shadowed pixel may spend.
///
/// The composite samples one cube per pixel, so this is
/// [`SHADOW_POINT_SLOTS`] face taps' worth — six comparison setups' worth of
/// bookkeeping for one nine-tap kernel, since a pixel only ever lives on one
/// face.
pub const SHADOW_POINT_TAP_BUDGET: usize = SHADOW_POINT_PCF_TAPS;

/// Golden-ratio fraction used by both the blocker search and the area PCF.
///
/// The same constant as [`prism_render_architecture::lighting::shadow_area`]'s
/// `GOLDEN_ANGLE`; the CPU mirror next to it repeats this value so the two can
/// be compared sample by sample.
pub const SHADOW_AREA_GOLDEN_ANGLE: f32 = 0.381_966_02;

/// Number of golden-angle taps the blocker search takes.
///
/// Eight taps over the emitter's own angular footprint: the search has to cover
/// a disc whose radius is the light's radius seen at the receiver, and five taps
/// over that disc leave whole quadrants unsampled, so a blocker that only clips
/// one side of the penumbra is missed and its receiver stays lit. Eight is the
/// smallest Vogel count whose gaps stay below one quarter of the radius.
pub const SHADOW_AREA_BLOCKER_TAPS: usize = 8;

/// Smallest texel radius the blocker search may use.
///
/// The search radius is derived from the emitter's angular size at the receiver
/// (see [`SHADOW_SAMPLING_WGSL`]), which collapses to a few texels for a small
/// emitter. This floor keeps the search from degenerating into a single texel
/// compare, which would find the blocker at the receiver's own ray but not the
/// ones beside it.
pub const SHADOW_AREA_BLOCKER_RADIUS_TEXELS: f32 = 2.0;

/// Number of golden-angle taps in the variable-radius area PCF.
///
/// Sixteen taps over the penumbra disc instead of the old fixed 3x3 grid: a 3x3
/// grid only spans the penumbra when the penumbra is a couple of texels wide,
/// and on a real emitter it is tens to hundreds of texels wide, so the grid
/// sampled the middle of the soft edge and left the rest a hard step. The
/// resulting coverage is a staircase of `1/16` steps in the penumbra, which is
/// what a filtered comparison can express per pixel.
pub const SHADOW_AREA_PCF_TAPS: usize = 16;

/// Largest penumbra kernel the area path may request, in texels.
///
/// The kernel is clamped to half the atlas edge so a tap can never fold past the
/// opposite side of the map (or into the next layer's texels); at the 1024-texel
/// atlas that is 512 texels, which on a four-metre emitter covers the whole
/// geometry-derived penumbra of the acceptance scene instead of the 32 texels
/// the fixed 3x3 grid used to clamp to. The shader takes the *minimum* of this
/// and half the live resolution, so a smaller atlas keeps the same invariant.
pub const SHADOW_AREA_MAX_PCF_TEXELS: f32 = 512.0;

/// Worst-case taps a pixel spends on area shadows, per area light slot.
///
/// One blocker search plus one PCF kernel per shadowed light, up to
/// [`SHADOW_AREA_PIXEL_BUDGET`] lights. Reported through
/// [`ShadowDiagnostics::area_taps_per_pixel`] and
/// [`crate::stats::RenderFrameStats::area_shadow_tap_budget_per_pixel`] so a
/// frame can say what the softness cost, instead of hiding it in the shader.
pub const SHADOW_AREA_TAP_BUDGET: u32 =
    SHADOW_AREA_PIXEL_BUDGET * (SHADOW_AREA_BLOCKER_TAPS + SHADOW_AREA_PCF_TAPS) as u32;

/// Far-to-near ratio of an area light's perspective fit.
///
/// The emitter is a plane, so a perspective map from its centre has to start
/// somewhere: `/ 64` puts the near plane at `1/64` of the reach, which keeps a
/// contact caster (a quarter of a metre off a four-metre emitter) inside the
/// map while leaving enough depth precision for a 16-bit comparison.
pub const SHADOW_AREA_DEPTH_RATIO: f32 = 64.0;
/// Vertical field of view of an area light's perspective fit.
///
/// A right angle at `fovy / 2 = 45°` covers exactly `reach` at the far plane,
/// which is the same square the orthographic fit used to cover, so the reach
/// budget did not change with the projection.
pub const AREA_SHADOW_FOV_RADIANS: f32 = core::f32::consts::FRAC_PI_2;

/// Shadowed area lights one pixel may sample before the rest degrade.
///
/// Each shadowed area light costs one blocker search plus one penumbra kernel,
/// so the budget caps the worst case at four of them per pixel
/// ([`SHADOW_AREA_TAP_BUDGET`] is the tap count that follows from it). A light
/// past the budget keeps its scalar `visibility`: it is lit as if unshadowed,
/// which is the same degradation as a light that lost the layer lottery.
pub const SHADOW_AREA_PIXEL_BUDGET: u32 = 4;

/// Whether the transmission lobe of an area light is left unshadowed.
///
/// It is, and the reason is not laziness: a depth map of the emitter records
/// where the direct light was blocked, not whether light that entered the
/// surface at one point and left at another would have been blocked. The
/// composite therefore multiplies only the opaque lanes by the area shadow and
/// keeps the transmission lanes at the artist's `visibility`. This constant
/// names that limitation so a caller can report it instead of implying a
/// shadowed transmission term exists.
pub const AREA_TRANSMISSION_LOBE_UNSHADOWED: bool = true;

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
    /// Index into the composite's area table (`lights.areas[i]`) that owns this
    /// layer, or `u32::MAX` when the slot is unused.
    ///
    /// The ownership is stored here instead of in the light table's
    /// `shape_kind.z` because the light table is uploaded incrementally: a
    /// per-frame slot number written into it would defeat the change detection
    /// that keeps the upload small, and the shader can find its own slot by
    /// scanning eight uniform words, which costs no texture read.
    pub light_index: u32,
    /// Array layer holding this emitter's depth map.
    pub layer: u32,
    /// `1.0` when the layer was rendered this frame, `0.0` otherwise.
    pub enabled: f32,
    /// World size of one texel, for the penumbra radius and normal offset.
    pub texel_world_size: f32,
    /// Normalised depth bias at slope one.
    pub depth_bias: f32,
    /// World-space normal-offset distance.
    pub normal_bias: f32,
    /// Light-space depth spanned by the map, in world units. The near plane is
    /// the emitter plane, so depth `d` is the world distance `d * depth_span`.
    pub depth_span: f32,
    /// Penumbra radius, which sets how wide the kernel may grow.
    ///
    /// Not necessarily the fitted emitter radius: a capsule stores its tube
    /// radius here while its fitted radius only sized the map (`depth_span`).
    pub emitter_radius: f32,
}

impl ShadowAreaSlot {
    /// Light-space distance, in world units, of a normalised map depth.
    #[must_use]
    pub fn distance_of(&self, depth: f32) -> f32 {
        depth * self.depth_span
    }

    /// Whether this slot is the one `light_index` owns.
    #[must_use]
    pub const fn is_owned_by(&self, light_index: u32) -> bool {
        self.light_index == light_index
    }
}

/// One spot light's dedicated atlas layer, as the shader sees it.
///
/// A spot light is fitted from the light's own position down its own cone, so
/// unlike [`ShadowAreaSlot`] its map is a *perspective* depth map: the shader
/// reconstructs the receiver's light-space distance through
/// `near * far / (far - depth * (far - near))` rather than multiplying by a
/// span. `near` is derived from `far` by
/// [`prism_render_architecture::lighting::shadow_point::point_near_plane`], so
/// the slot does not store it and a spot and a point at the same range cannot
/// disagree about their depth range.
///
/// The emitter geometry — position, cone axis and the two cone widths — is *not*
/// duplicated here: the shader already holds the light's own table entry when it
/// asks for the shadow, so it passes it in and the cone test cannot read a
/// neighbouring light's axis. What the slot does duplicate is the decoded
/// `cos_outer`, because the CPU fit needs the same number and decoding it twice
/// from `spot_scale`/`spot_offset` is how the two sides drift apart.
///
/// The layout is asserted by `uniform_layout_matches_the_shader_contract`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowSpotSlot {
    /// Index into the composite's punctual table (`lights.punctuals[i]`) that
    /// owns this layer, or `u32::MAX` when the slot is unused.
    pub light_index: u32,
    /// Array layer holding this light's depth map.
    pub layer: u32,
    /// `1.0` when the layer was rendered this frame, `0.0` otherwise.
    pub enabled: f32,
    /// Cosine of the cone's outer half-angle, the fit's field-of-view limit.
    pub cos_outer: f32,
    /// Far plane of the fit, which is the light's range (or
    /// [`prism_render_architecture::lighting::shadow_point::punctual_far_plane`]'s
    /// default when the light has none), in world units.
    pub far: f32,
    /// World size of one texel, for the normal-offset bias.
    pub texel_world_size: f32,
    /// Normalised depth bias at slope one; the shader scales it by the slope.
    pub depth_bias: f32,
    /// World-space normal-offset distance.
    pub normal_bias: f32,
}

impl ShadowSpotSlot {
    /// Near plane of this slot's fit, in world units.
    #[must_use]
    pub fn near(&self) -> f32 {
        prism_render_architecture::lighting::shadow_point::point_near_plane(self.far)
    }

    /// Whether this slot is the one `light_index` owns.
    #[must_use]
    pub const fn is_owned_by(&self, light_index: u32) -> bool {
        self.light_index == light_index
    }
}

/// One point light's cube, reduced to the fields the sampler needs.
///
/// A point light's map is six 90-degree faces packed in six consecutive array
/// layers; the slot names the first of them and the face index is added at
/// sample time. There is no `cos_outer` here and no axis: an omnidirectional
/// emitter has no cone to test, so the only spatial gate is the range window the
/// shader already applies for attenuation.
///
/// Both biases are per-slot rather than per-face even though the six faces have
/// slightly different texel footprints (a face's corner is `sqrt(3)` further
/// from the light than its centre): one slot is one light, and a per-face bias
/// table would be another six words of uniform budget for a correction the
/// slope term already covers.
///
/// The layout is asserted by `uniform_layout_matches_the_shader_contract`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadowPointSlot {
    /// Index into the composite's punctual table (`lights.punctuals[i]`) that
    /// owns these six layers, or `u32::MAX` when the slot is unused.
    pub light_index: u32,
    /// Array layer of the cube's first face. Face `f` lives at `layer_base + f`,
    /// so the sampler adds the face index to this and the caster pass writes the
    /// face's matrix at the same index.
    pub layer_base: u32,
    /// `1.0` when all six layers were rendered this frame, `0.0` otherwise.
    pub enabled: f32,
    /// Far plane of the cube, which is the light's range (or
    /// [`prism_render_architecture::lighting::shadow_point::punctual_far_plane`]'s
    /// default when the light has none), in world units.
    pub far: f32,
    /// World size of one texel on a face, for the normal-offset bias.
    pub texel_world_size: f32,
    /// Normalised depth bias at slope one; the shader scales it by the slope.
    pub depth_bias: f32,
    /// World-space normal-offset distance.
    pub normal_bias: f32,
    /// Padding to the 32-byte stride. Written as `0.0` and never read.
    pub reserved: f32,
}

impl ShadowPointSlot {
    /// Near plane of this slot's cube, in world units.
    #[must_use]
    pub fn near(&self) -> f32 {
        prism_render_architecture::lighting::shadow_point::point_near_plane(self.far)
    }

    /// Whether this slot is the one `light_index` owns.
    #[must_use]
    pub const fn is_owned_by(&self, light_index: u32) -> bool {
        self.light_index == light_index
    }

    /// Array layer of one cube face of this light.
    ///
    /// `face` is a
    /// [`prism_render_architecture::lighting::shadow_point::CubeFace::index`];
    /// `face` must be in `0..SHADOW_CUBE_FACES`; the debug assertion names the
    /// invariant because a face index past the block would sample the next
    /// light's layers and leak a shadow from an unrelated emitter.
    #[must_use]
    pub const fn layer_of(&self, face: u32) -> u32 {
        debug_assert!((face as usize) < SHADOW_CUBE_FACES);
        self.layer_base + face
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
    /// Spot-light slots, packed in importance order; slot `i`'s matrix and
    /// layer are named by the slot itself.
    pub spots: [ShadowSpotSlot; SHADOW_SPOT_SLOTS],
    /// Area-light slots, packed in importance order; slot `i`'s matrix and
    /// layer are named by the slot itself.
    pub areas: [ShadowAreaSlot; AREA_SHADOW_SLOTS],
    /// Point-light slot: the frame's one shadowed point light, if any, whose six
    /// cube faces own six consecutive layers.
    pub points: [ShadowPointSlot; SHADOW_POINT_SLOTS],
}

impl Default for ShadowUniforms {
    fn default() -> Self {
        Self {
            directional_count: 0,
            cascade_count: 0,
            resolution: 0,
            flags: 0,
            cascades: [ShadowCascadeSlot::default(); SHADOW_CASCADE_SLOTS],
            spots: [ShadowSpotSlot::default(); SHADOW_SPOT_SLOTS],
            areas: [ShadowAreaSlot::default(); AREA_SHADOW_SLOTS],
            points: [ShadowPointSlot::default(); SHADOW_POINT_SLOTS],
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
            spots: [ShadowSpotSlot {
                light_index: u32::MAX,
                layer: 0,
                enabled: 0.0,
                cos_outer: 0.0,
                far: 0.0,
                texel_world_size: 0.0,
                depth_bias: 0.0,
                normal_bias: 0.0,
            }; SHADOW_SPOT_SLOTS],
            areas: [ShadowAreaSlot {
                light_index: u32::MAX,
                layer: 0,
                enabled: 0.0,
                texel_world_size: 0.0,
                depth_bias: 0.0,
                normal_bias: 0.0,
                depth_span: 0.0,
                emitter_radius: 0.0,
            }; AREA_SHADOW_SLOTS],
            points: [ShadowPointSlot {
                light_index: u32::MAX,
                layer_base: 0,
                enabled: 0.0,
                far: 0.0,
                texel_world_size: 0.0,
                depth_bias: 0.0,
                normal_bias: 0.0,
                reserved: 0.0,
            }; SHADOW_POINT_SLOTS],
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

    /// The spot slot for `index`, if it holds a rendered layer.
    #[must_use]
    pub fn spot_slot(&self, index: u32) -> Option<&ShadowSpotSlot> {
        let slot = self.spots.get(index as usize)?;
        (slot.enabled > 0.5).then_some(slot)
    }

    /// The spot slot that `light_index` owns, if any.
    ///
    /// The scan mirrors the shader's own (`shadow_spot_slot_index`): eight
    /// uniform words, no texture read, so a light that owns no layer costs
    /// nothing at the sampling site.
    #[must_use]
    pub fn spot_slot_of(&self, light_index: u32) -> Option<&ShadowSpotSlot> {
        self.spots
            .iter()
            .take(self.spot_slot_count() as usize)
            .find(|slot| slot.enabled > 0.5 && slot.is_owned_by(light_index))
    }

    /// Number of spot layers this frame filled.
    #[must_use]
    pub const fn spot_slot_count(&self) -> u32 {
        (self.flags & SHADOW_SPOT_COUNT_MASK) >> SHADOW_SPOT_COUNT_SHIFT
    }

    /// Store the spot-layer count in the spare bits of `flags`.
    pub fn set_spot_slot_count(&mut self, count: u32) {
        debug_assert!(count as usize <= SHADOW_SPOT_SLOTS);
        self.flags = (self.flags & !SHADOW_SPOT_COUNT_MASK)
            | ((count << SHADOW_SPOT_COUNT_SHIFT) & SHADOW_SPOT_COUNT_MASK);
    }

    /// The point slot for `index`, if it holds a rendered cube.
    #[must_use]
    pub fn point_slot(&self, index: u32) -> Option<&ShadowPointSlot> {
        let slot = self.points.get(index as usize)?;
        (slot.enabled > 0.5).then_some(slot)
    }

    /// The point slot that `light_index` owns, if any.
    ///
    /// The scan mirrors the shader's own (`shadow_point_slot_index`): six
    /// uniform words, no texture read, so a light that owns no cube — which is
    /// every light in a frame with no shadowed point emitter — costs nothing at
    /// the sampling site.
    #[must_use]
    pub fn point_slot_of(&self, light_index: u32) -> Option<&ShadowPointSlot> {
        self.points
            .iter()
            .take(self.point_slot_count() as usize)
            .find(|slot| slot.enabled > 0.5 && slot.is_owned_by(light_index))
    }

    /// Number of point cubes this frame fitted.
    ///
    /// Counted in *cubes*, not layers: a fitted point light owns all
    /// [`SHADOW_POINT_SLOTS`] face layers at once, so the value is 0 or 1 and
    /// the six layers are addressed as `slot.layer_base + face`.
    #[must_use]
    pub const fn point_slot_count(&self) -> u32 {
        (self.flags & SHADOW_POINT_COUNT_MASK) >> SHADOW_POINT_COUNT_SHIFT
    }

    /// Store the point-cube count in the spare bits of `flags`.
    pub fn set_point_slot_count(&mut self, count: u32) {
        debug_assert!(count as usize <= SHADOW_POINT_CUBES);
        self.flags = (self.flags & !SHADOW_POINT_COUNT_MASK)
            | ((count << SHADOW_POINT_COUNT_SHIFT) & SHADOW_POINT_COUNT_MASK);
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

/// One area light, as the shadow planner needs it.
///
/// The planner only needs the emitter's plane and size: the map is a
/// perspective view from [`Self::center`] down [`Self::emission_normal`], so a
/// rect, a disc and a capsule all reduce to the same three numbers. The shape
/// enters twice, through **two different radii**:
///
/// - [`Self::emitter_radius`] sizes the map: the reach
///   (`AREA_SHADOW_REACH_SCALE × radius`), the texel size and the depth span,
///   which is what keeps the whole emitter outline inside the map's
///   `±radius / depth` cone for any receiver at or past `radius`;
/// - [`Self::penumbra_radius`] sizes the PCSS blocker-search disc and the
///   penumbra width, i.e. how soft the edge is at the receiver.
///
/// For a rectangle and a disc the two are the same number: their silhouette is
/// isotropic, so the widest part of the outline is also the part that softens
/// the edge. A capsule is the case where they differ, because its *outline* is
/// `|b - a| + 2·tube` long while the silhouette the penumbra sees across the
/// axis is only `2·tube` wide.
///
/// Build one with [`Self::rect`], [`Self::disk`] or [`Self::capsule`] rather
/// than by hand: those constructors are where each outline is reduced to
/// (centre, radius) and where the reduction is documented — a hand-built light
/// with a radius smaller than its own outline would let the outline fall
/// outside its map and clip its own shadow.
///
/// **Slot policy.** One emitter owns one layer. Two emitters never share a
/// layer, and one emitter never splits across layers: a layer is a single
/// `view_proj`, so a "quadrant of a layer" would need a second projection that
/// the atlas does not have. With [`AREA_SHADOW_SLOTS`] reserved layers that
/// bounds the frame at eight area emitters, ranked by [`Self::importance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowAreaLight {
    /// Emitter centre in world space.
    pub center: Vec3,
    /// Direction the emitter radiates toward.
    ///
    /// For a rect or a disc this is the plane normal. For a capsule it is the
    /// direction of the hemisphere the map covers; [`Self::capsule`] projects
    /// it perpendicular to the axis, so a caller may pass any non-parallel
    /// direction.
    pub emission_normal: Vec3,
    /// Radius that sizes the map's reach, texel size and depth span.
    ///
    /// It is the radius of the sphere containing the emitter's whole outline,
    /// so a receiver anywhere inside the reach projects onto the map. It does
    /// **not** decide how soft the penumbra is; that is
    /// [`Self::penumbra_radius`].
    pub emitter_radius: f32,
    /// Radius the PCSS kernel integrates over, i.e. the penumbra's size.
    ///
    /// A rectangle and a disc are isotropic, so this equals
    /// [`Self::emitter_radius`] for them. A capsule's silhouette across its
    /// axis is only `2·tube_radius` wide, and a kernel sized by the fitted
    /// radius would soften its edge as if the emitter were as wide as the tube
    /// is long — so [`Self::capsule`] passes the tube radius here while
    /// [`Self::emitter_radius`] keeps the fitted reach.
    pub penumbra_radius: f32,
    /// Higher wins when more lights ask for a layer than the atlas has room for.
    pub importance: f32,
    /// Whether this light asked for a shadow map.
    pub cast_shadows: bool,
}

impl ShadowAreaLight {
    /// A rectangular emitter of `half_extent` (half width × half height).
    ///
    /// The radius is the half **diagonal** `hypot(half_x, half_y)`: the rect's
    /// corners are the farthest emitter points, so the circle this radius draws
    /// contains the whole rectangle and the map cannot clip a corner's shadow.
    ///
    /// Returns `None` for a non-finite input or a non-positive extent, which is
    /// exactly what the planner would otherwise have to guess at.
    #[must_use]
    pub fn rect(
        center: Vec3,
        emission_normal: Vec3,
        half_extent: [f32; 2],
        importance: f32,
        cast_shadows: bool,
    ) -> Option<Self> {
        let [half_x, half_y] = half_extent;
        if !(half_x > 0.0 && half_y > 0.0) || !half_x.is_finite() || !half_y.is_finite() {
            return None;
        }
        let radius = half_x.hypot(half_y);
        // Isotropic outline: the kernel radius is the fitted radius.
        Self::new(
            center,
            emission_normal,
            radius,
            radius,
            importance,
            cast_shadows,
        )
    }

    /// An elliptical disc emitter with `radii` (two semi-axes).
    ///
    /// The radius is the **larger** semi-axis, not the mean: the long axis is
    /// what the map has to reach, and a mean radius would place the ellipse's
    /// ends outside the map's own cone.
    ///
    /// Returns `None` for a non-finite input or a non-positive radius.
    #[must_use]
    pub fn disk(
        center: Vec3,
        emission_normal: Vec3,
        radii: [f32; 2],
        importance: f32,
        cast_shadows: bool,
    ) -> Option<Self> {
        let [radius_x, radius_y] = radii;
        if !(radius_x > 0.0 && radius_y > 0.0)
            || !radius_x.is_finite()
            || !radius_y.is_finite()
        {
            return None;
        }
        let radius = radius_x.max(radius_y);
        // Isotropic outline: the kernel radius is the fitted radius.
        Self::new(
            center,
            emission_normal,
            radius,
            radius,
            importance,
            cast_shadows,
        )
    }

    /// A capsule emitter: the segment `a`..`b` swept by `tube_radius`.
    ///
    /// This is the fit the task's "two endpoints plus tube radius" rule asks
    /// for. The emitter is reduced to its **bounding sphere around the segment
    /// midpoint**:
    ///
    /// - `center = (a + b) / 2`;
    /// - `emitter_radius = |b - a| / 2 + tube_radius`, i.e. half length plus
    ///   tube, which is the distance from the midpoint to a rim point of either
    ///   end disc.
    ///
    /// Both end discs are therefore inside the radius, so for any receiver at
    /// distance `d ≥ emitter_radius` the whole capsule footprint projects
    /// inside the map (`|x| ≤ radius ⇒ uv ∈ [0, 1]` at depth `d ≥ radius`, see
    /// the `±radius / depth` cone of the perspective fit) and neither endpoint
    /// can be clipped by a cone fitted to a single point.
    ///
    /// `emission_normal` names the hemisphere the single map covers; it is
    /// projected perpendicular to the axis because a tube radiates *radially*
    /// and has no propagation direction of its own. A normal parallel to the
    /// axis (or a zero vector) is refused: it would fit a map down the tube's
    /// own axis, which sees neither side of it.
    ///
    /// Returns `None` for a non-finite input, a zero-length segment with no
    /// tube (a point, not an area), or a normal that cannot be made
    /// perpendicular to the axis.
    #[must_use]
    pub fn capsule(
        a: Vec3,
        b: Vec3,
        tube_radius: f32,
        emission_normal: Vec3,
        importance: f32,
        cast_shadows: bool,
    ) -> Option<Self> {
        let segment = b - a;
        let length_squared = segment.length_squared();
        // Guards below stay explicit instead of `is_finite`-only so a NaN
        // endpoint fails here rather than producing a NaN matrix later.
        if !length_squared.is_finite()
            || !tube_radius.is_finite()
            || tube_radius < 0.0
            || !(a.is_finite() && b.is_finite())
        {
            return None;
        }
        let half_length = 0.5 * length_squared.sqrt();
        let radius = half_length + tube_radius;
        if !(radius > 0.0) || !radius.is_finite() {
            return None;
        }
        let center = (a + b) * 0.5;
        let axis = if half_length > 0.0 {
            segment / (2.0 * half_length)
        } else {
            // A tube with no length is all cross-section: "perpendicular to the
            // axis" is vacuous, so only the tube's own radius decides whether
            // this is an area at all.
            Vec3::ZERO
        };
        let normal = emission_normal - axis * emission_normal.dot(axis);
        let normal_length_squared = normal.length_squared();
        if !normal_length_squared.is_finite() || normal_length_squared <= 1.0e-12 {
            return None;
        }
        Self::new(
            center,
            normal,
            radius,
            // The penumbra is set by the tube, not by the fitted sphere: across
            // the axis the emitter is only `2 * tube_radius` wide, so a kernel
            // as large as `radius` would soften it like a tube as wide as it is
            // long. The floor keeps a hair-thin tube from dividing by zero.
            tube_radius.max(MIN_AREA_EMITTER_RADIUS),
            importance,
            cast_shadows,
        )
    }

    /// Shared tail of the three shape constructors.
    fn new(
        center: Vec3,
        emission_normal: Vec3,
        emitter_radius: f32,
        penumbra_radius: f32,
        importance: f32,
        cast_shadows: bool,
    ) -> Option<Self> {
        if !center.is_finite()
            || !emission_normal.is_finite()
            || !emitter_radius.is_finite()
            || !penumbra_radius.is_finite()
            || !importance.is_finite()
            || emitter_radius <= 0.0
            || penumbra_radius <= 0.0
        {
            return None;
        }
        Some(Self {
            center,
            emission_normal,
            emitter_radius,
            penumbra_radius,
            importance,
            cast_shadows,
        })
    }
}

/// How far an area map reaches, as a multiple of the emitter radius.
///
/// The reach is a *policy* number, not a derived one: an area map is a small
/// slab around its emitter, and a receiver past the reach is reported
/// unshadowed rather than sampled against a map that cannot see it. Eight
/// radii covers the falloff region of a physically sized emitter (a 1 m wide
/// window lights the floor several metres away) while keeping a texel at 1024
/// resolution small enough for the penumbra kernel to be meaningful.
pub const AREA_SHADOW_REACH_SCALE: f32 = 8.0;

/// Smallest emitter radius the planner will build a map for.
///
/// A point-like emitter that still asked for area soft shadows would otherwise
/// divide its whole reach by zero; the floor keeps the map finite and lets the
/// penumbra collapse to a hard edge, which is the correct limit.
pub const MIN_AREA_EMITTER_RADIUS: f32 = 1.0e-3;

/// One area light's fitted map, before it is packed into the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AreaFit {
    view_proj: Mat4,
    /// Texel size at the far plane of the perspective map.
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    /// Distance from the emitter to the far plane; the slot's `depth_span`.
    depth_span: f32,
    /// Distance from the emitter to the near plane (`depth_span / 64`).
    near: f32,
    emitter_radius: f32,
}

/// Fits one area light's perspective depth map.
///
/// The view sits at the emitter's centre looking down the emission axis and the
/// projection has a right-angle field of view, so the map covers the same
/// `reach` square the earlier orthographic fit did — but it is centred on the
/// emitter, which is what makes the receiver's own uv the texel that lies along
/// the ray from the light. Depth is *not* linear in distance; the shader undoes
/// the projection (`near * far / (far - z * (far - near))`) before it compares
/// blocker and receiver distances.
fn fit_area(light: &ShadowAreaLight, resolution: u32) -> Option<AreaFit> {
    if resolution == 0 {
        return None;
    }
    let normal_length_squared = light.emission_normal.length_squared();
    if !normal_length_squared.is_finite() || normal_length_squared <= 1.0e-12 {
        return None;
    }
    let forward = light.emission_normal / normal_length_squared.sqrt();
    let radius = if light.emitter_radius.is_finite() {
        light.emitter_radius.max(MIN_AREA_EMITTER_RADIUS)
    } else {
        MIN_AREA_EMITTER_RADIUS
    };
    let reach = radius * AREA_SHADOW_REACH_SCALE;
    if !reach.is_finite() || reach <= 0.0 {
        return None;
    }
    // A perspective fit from the emitter's centre, not an orthographic one
    // straight down: the map has to answer "what lies along the ray from this
    // light point to this receiver", and only a projection centred on the
    // emitter makes the receiver's own uv the right lookup. An orthographic fit
    // instead samples the receiver's *column*, so a blocker casts exactly its
    // own straight-down footprint and the whole penumbra lands outside it.
    let far = reach;
    let near = far * (1.0 / SHADOW_AREA_DEPTH_RATIO);
    if !near.is_finite() || near <= 0.0 || near >= far {
        return None;
    }
    let texel_world_size = 2.0 * far / resolution as f32;
    if !texel_world_size.is_finite() || texel_world_size <= 0.0 {
        return None;
    }
    let view = prism_math::look_to_rh(light.center, forward, area_stable_up(forward));
    let projection = prism_math::perspective_rh(AREA_SHADOW_FOV_RADIANS, 1.0, near, far);
    let view_proj = projection * view;
    if !view_proj.to_cols_array().iter().all(|value| value.is_finite()) {
        return None;
    }
    Some(AreaFit {
        view_proj,
        texel_world_size,
        depth_bias: cascade_depth_bias(texel_world_size, far),
        normal_bias: cascade_normal_bias(texel_world_size),
        depth_span: far,
        near,
        emitter_radius: radius,
    })
}

/// Up vector for an area map, chosen to stay well conditioned when the emitter
/// faces straight up or down (the same rule as the cascade fit uses).
fn area_stable_up(forward: Vec3) -> Vec3 {
    if forward.dot(Vec3::Y).abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    }
}

/// One spot light as the planner sees it.
///
/// The geometry the map is fitted from. `cos_outer` is decoded once, by
/// [`Self::new`], from the shader's own cone encoding, so the CPU and the GPU
/// cannot disagree about where the cone ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSpotLight {
    /// Emitter position in world space (`lights.punctuals[i].position_range.xyz`).
    pub position: Vec3,
    /// Cone axis, pointing **from the emitter into the scene**.
    pub axis: Vec3,
    /// Cosine of the cone's outer half-angle, in `(0, 1)`.
    pub cos_outer: f32,
    /// Influence radius in world units; `0` means "no range window".
    pub range: f32,
    /// Higher wins when more lights ask for a layer than the atlas has room for.
    pub importance: f32,
    /// Whether this light asked for a shadow map.
    pub cast_shadows: bool,
}

impl ShadowSpotLight {
    /// A light that owns no layer.
    ///
    /// The planner is fed one of these for every *punctual* light so its
    /// position in the slice stays the composite's table index: a point light
    /// and a spot light that cannot be fitted both take the identity slot with
    /// `cast_shadows == false` instead of shortening the list and shifting every
    /// later light's index.
    #[must_use]
    pub const fn inactive() -> Self {
        Self {
            position: Vec3::ZERO,
            axis: Vec3::NEG_Z,
            cos_outer: 1.0,
            range: 0.0,
            importance: 0.0,
            cast_shadows: false,
        }
    }

    /// A spot light from the shader's cone encoding.
    ///
    /// # The encoding, and why the axis convention matters
    ///
    /// The composite attenuates a spot with
    ///
    ///     let cone = clamp(dot(light.direction_spot_offset.xyz, -direction)
    ///         * light.intensity_spot_scale.w + light.direction_spot_offset.w, 0.0, 1.0);
    ///
    /// where `direction = normalize(light_position - pixel)` points **from the
    /// receiver back to the light**. Inverting the scene builder's encoding
    /// (`spot_scale = 1 / (cos_inner - cos_outer)`,
    /// `spot_offset = -cos_outer / (cos_inner - cos_outer)`):
    ///
    ///     cone = dot(axis, -direction) * spot_scale + spot_offset
    ///          = (cos(theta) - cos_outer) / (cos_inner - cos_outer)
    ///
    /// so the cone is *open* (`cone > 0`) exactly when `cos(theta) > cos_outer`,
    /// i.e. when the receiver is within the outer half-angle of the axis that
    /// `dot(axis, -direction)` measures — the emitter to scene direction. That
    /// is the convention [`ShadowSpotLight::axis`] uses, and the fit's
    /// projection looks along it, so "inside the cone" and "inside the map" are
    /// the same test.
    ///
    /// Returns `None` — a light with no cone to fit — when `spot_scale` is zero
    /// (a point light), when either coefficient is non-finite, or when the
    /// decoded angle collapses onto the axis or onto the horizon.
    #[must_use]
    pub fn new(
        position: Vec3,
        axis: Vec3,
        spot_scale: f32,
        spot_offset: f32,
        range: f32,
        importance: f32,
    ) -> Option<Self> {
        let cos_outer = spot_cos_outer(spot_scale, spot_offset)?;
        Some(Self {
            position,
            axis,
            cos_outer,
            range,
            importance,
            cast_shadows: true,
        })
    }
}

/// Decodes the shader's `spot_scale`/`spot_offset` pair into `cos_outer`.
///
/// Delegates to [`prism_render_architecture::lighting::shadow_point::spot_cone_cosines`],
/// which inverts the same linear ramp the direct-light shader evaluates
/// (`cone = dot(axis, -direction) * spot_scale + spot_offset`, clamped to
/// `[0, 1]`): `cos_outer = -spot_offset / spot_scale`. One decoder serves the
/// point-light cube map and this one, so the two paths cannot disagree about
/// where a cone ends.
///
/// A negative `cos_outer` is a cone wider than a hemisphere half-angle and is
/// allowed here; whether it can be *fitted* is [`fit_spot`]'s decision
/// ([`SHADOW_SPOT_MAX_FOV_RADIANS`]). Returns `None` for a point light
/// (`spot_scale <= 0`), a non-finite coefficient pair, or a cone with no cutoff.
#[must_use]
pub fn spot_cos_outer(spot_scale: f32, spot_offset: f32) -> Option<f32> {
    let (cos_inner, cos_outer) =
        prism_render_architecture::lighting::shadow_point::spot_cone_cosines(
            spot_scale,
            spot_offset,
        )?;
    debug_assert!(cos_inner > cos_outer);
    Some(cos_outer)
}

/// One spot light's fitted map, before it is packed into the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpotFit {
    view_proj: Mat4,
    /// Texel size at the far plane of the perspective map.
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    /// Far plane, i.e. the light's range (or the unbounded reach).
    far: f32,
    /// Near plane (`point_near_plane(far)`).
    near: f32,
    /// The decoded cone width the fit was built for.
    cos_outer: f32,
}

/// Fits one spot light's perspective depth map.
///
/// The view sits at the **light's own position** looking down its cone axis, and
/// the projection's field of view is the cone's own aperture
/// (`2 * acos(cos_outer)`), so the map's uv square and the cone are aligned: a
/// receiver inside the cone projects inside `[0, 1]`, and one outside it is
/// either rejected by the cone test or lands outside the square. The near plane
/// is `point_near_plane(far)` so the map keeps its precision in the near field,
/// where the light's own falloff is brightest.
///
/// Returns `None` when the fit cannot be built: zero resolution, a degenerate
/// axis, a non-finite range, or a matrix that came out non-finite.
fn fit_spot(light: &ShadowSpotLight, resolution: u32) -> Option<SpotFit> {
    if resolution == 0 {
        return None;
    }
    let axis_length_squared = light.axis.length_squared();
    if !axis_length_squared.is_finite() || axis_length_squared <= 1.0e-12 {
        return None;
    }
    let axis = light.axis / axis_length_squared.sqrt();
    if !light.cos_outer.is_finite() {
        return None;
    }
    let cos_outer = light.cos_outer;
    // `cos_outer` is the cosine of the *half* angle, so the aperture is twice
    // its arc cosine. A cone wider than [`SHADOW_SPOT_MAX_FOV_RADIANS`] needs
    // more than one perspective layer, so it is refused here — the planner then
    // leaves the light unshadowed instead of rendering a map that covers less
    // than the light.
    let half_angle = cos_outer.acos();
    let field_of_view = 2.0 * half_angle;
    if !field_of_view.is_finite() || field_of_view <= 0.0 {
        return None;
    }
    if field_of_view >= SHADOW_SPOT_MAX_FOV_RADIANS {
        return None;
    }
    // The far and near planes are the point-light cube's own, so a spot and a
    // point at the same range share a depth range instead of drifting apart.
    let far = prism_render_architecture::lighting::shadow_point::punctual_far_plane(light.range);
    let near = prism_render_architecture::lighting::shadow_point::point_near_plane(far);
    if !near.is_finite() || near <= 0.0 || near >= far {
        return None;
    }
    // World size of a texel at the far plane: the frustum is
    // `2 * far * tan(fov / 2)` wide there, and `tan(acos(c)) = sqrt(1 - c^2)/c`.
    let texel_world_size = 2.0 * far * half_angle.tan() / resolution as f32;
    if !texel_world_size.is_finite() || texel_world_size <= 0.0 {
        return None;
    }
    let view = prism_math::look_to_rh(light.position, axis, area_stable_up(axis));
    let projection = prism_math::perspective_rh(field_of_view, 1.0, near, far);
    let view_proj = projection * view;
    if !view_proj.to_cols_array().iter().all(|value| value.is_finite()) {
        return None;
    }
    Some(SpotFit {
        view_proj,
        texel_world_size,
        depth_bias: cascade_depth_bias(texel_world_size, far),
        normal_bias: cascade_normal_bias(texel_world_size),
        far,
        near,
        cos_outer,
    })
}

/// One point light as the planner sees it.
///
/// A point light is an omnidirectional emitter, so there is no axis and no cone
/// to decode: the fit is a cube of six 90-degree faces around the light. The
/// only geometry the planner needs is where the light is and how far it reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowPointLight {
    /// Emitter position in world space (`lights.punctuals[i].position_range.xyz`).
    pub position: Vec3,
    /// Influence radius in world units; `0` means "no range window".
    pub range: f32,
    /// Higher wins: emitted power, so a bright fixture outranks a dim one.
    pub importance: f32,
    /// Whether this light asked for a shadow map.
    pub cast_shadows: bool,
}

impl ShadowPointLight {
    /// A light that owns no cube.
    ///
    /// The planner is fed one of these for every *punctual* light so its
    /// position in the slice stays the composite's table index, exactly like
    /// [`ShadowSpotLight::inactive`]: a spot light is not a point light, but it
    /// still has to occupy its slot rather than shifting every later light's
    /// index.
    #[must_use]
    pub const fn inactive() -> Self {
        Self {
            position: Vec3::ZERO,
            range: 0.0,
            importance: 0.0,
            cast_shadows: false,
        }
    }

    /// A point light from the data the punctual table already holds.
    ///
    /// No decoding: unlike a spot, a point light has no cone whose coefficients
    /// could be inverted. A non-finite position is not rejected here — the
    /// planner runs on the render thread and must not panic on a stray value —
    /// [`fit_point`] refuses it and the light keeps its scalar `visibility`.
    #[must_use]
    pub const fn new(position: Vec3, range: f32, importance: f32) -> Self {
        Self {
            position,
            range,
            importance,
            cast_shadows: true,
        }
    }
}

/// One point light's fitted cube, before it is packed into the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PointFit {
    /// World-to-light-clip matrix of each face, in
    /// [`prism_render_architecture::lighting::shadow_point::CubeFace::ALL`] order.
    faces: [Mat4; SHADOW_CUBE_FACES],
    /// Texel size at the far plane of a face.
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    /// Far plane, i.e. the light's range (or the unbounded reach).
    far: f32,
    /// Near plane (`point_near_plane(far)`).
    near: f32,
}

/// Fits the six faces of one point light's cube map.
///
/// Each face is a 90-degree perspective at the light's own position looking
/// down a [`CubeFace`] axis, built by the architecture crate's
/// [`point_face_matrix`] so the caster's matrices, the sampler's inversion and
/// the CPU reference projection all come from one table. The six frusta tile the
/// sphere exactly: every direction from the light lands in exactly one of them,
/// which is what makes "one face per pixel" a complete answer rather than an
/// approximation.
///
/// The texel size is `2 * far / resolution`: a 90-degree face spans
/// `2 * far * tan(45°)` at its far plane. That is the *centre* footprint; a
/// face's corners are `sqrt(3)` further from the light, and the slope-scaled
/// bias absorbs the difference rather than a per-texel table.
///
/// Returns `None` when the fit cannot be built: zero resolution, a non-finite
/// position or range, or a matrix that came out non-finite. The planner then
/// refuses the light and leaves it unshadowed, which is the same contract as
/// [`fit_spot`].
fn fit_point(light: &ShadowPointLight, resolution: u32) -> Option<PointFit> {
    use prism_render_architecture::lighting::shadow_point::{
        point_face_matrix, point_near_plane, punctual_far_plane, CubeFace,
    };

    if resolution == 0 {
        return None;
    }
    if light
        .position
        .to_array()
        .iter()
        .any(|value| !value.is_finite())
    {
        return None;
    }
    // The far and near planes are the spot fit's own, so a spot and a point at
    // the same range share a depth range instead of drifting apart.
    let far = punctual_far_plane(light.range);
    let near = point_near_plane(far);
    if !near.is_finite() || near <= 0.0 || near >= far {
        return None;
    }
    let texel_world_size = 2.0 * far / resolution as f32;
    if !texel_world_size.is_finite() || texel_world_size <= 0.0 {
        return None;
    }
    let position = light.position.to_array();
    let mut faces = [Mat4::IDENTITY; SHADOW_CUBE_FACES];
    for (face, slot) in CubeFace::ALL.into_iter().zip(faces.iter_mut()) {
        let matrix = point_face_matrix(position, face, far);
        if !matrix.iter().all(|value| value.is_finite()) {
            return None;
        }
        *slot = Mat4::from_cols_array(&matrix);
    }
    Some(PointFit {
        faces,
        texel_world_size,
        depth_bias: cascade_depth_bias(texel_world_size, far),
        normal_bias: cascade_normal_bias(texel_world_size),
        far,
        near,
    })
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
    /// Number of 2D array layers the map spans, as an *extent*: the highest
    /// occupied layer plus one.
    ///
    /// This is an extent rather than a count because the atlas reserves
    /// [`SHADOW_CASCADE_SLOTS`] layers for cascades and the area lights live
    /// above them; on a frame with fewer cascade sets than the reserve, the
    /// occupied layers are not contiguous. Use [`Self::layer_count`] to size
    /// the map and [`Self::occupied_layer_count`] to count the passes.
    pub layer_count: u32,
    /// Area lights that asked for a shadow this frame, before the top-k cap.
    ///
    /// The difference against the slot count is the number of lights that fell
    /// back to the scalar `visibility` term: it is reported rather than hidden,
    /// because "this light is unshadowed" is a decision the artist should be
    /// able to see in `explain`.
    pub area_candidates: u32,
    /// Spot lights that asked for a shadow this frame, before the top-k cap.
    ///
    /// The difference against the spot-slot count is the number of spot lights
    /// that fell back to the scalar `visibility` term, reported for the same
    /// reason as [`Self::area_candidates`].
    pub spot_candidates: u32,
    /// Point lights that asked for a shadow this frame, before the top-1 cap.
    ///
    /// The difference against the point-cube count is the number of point lights
    /// that fell back to the scalar `visibility` term. A frame with one point
    /// light and no cube is therefore distinguishable from a frame with no point
    /// light at all: `point_candidates == 0` versus `1` with no slot.
    pub point_candidates: u32,
    /// One bit per occupied array layer, indexed by layer.
    ///
    /// A layer is occupied when a cascade, a spot, an area light or a point-light
    /// cube face was fitted into it; the caster pass renders exactly these
    /// layers, so a frame that fits one cascade set does not pay for the eleven
    /// reserved layers above it.
    ///
    /// A `u64`, not a `u32`: [`SHADOW_TOTAL_SLOTS`] is 38 once the point light's
    /// six cube faces are reserved, and a mask that lost layers 32..38 would
    /// silently skip every point-light pass — the frame would sample a map
    /// nothing rendered into and read the clear value instead, which is the
    /// "unshadowed but looks shaded" failure the diagnostics exist to prevent.
    pub layer_mask: u64,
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
            layer_mask: 0,
            area_candidates: 0,
            spot_candidates: 0,
            point_candidates: 0,
        }
    }

    /// Whether `layer` holds a fitted light this frame.
    #[must_use]
    pub const fn layer_occupied(&self, layer: u32) -> bool {
        layer < SHADOW_TOTAL_SLOTS as u32 && self.layer_mask & (1_u64 << layer) != 0
    }

    /// Number of layers the caster pass must actually render.
    #[must_use]
    pub const fn occupied_layer_count(&self) -> u32 {
        self.layer_mask.count_ones()
    }

    /// The `ordinal`-th occupied layer, ascending.
    #[must_use]
    pub fn occupied_layer(&self, ordinal: u32) -> Option<u32> {
        let mut seen = 0_u32;
        for layer in 0..SHADOW_TOTAL_SLOTS as u32 {
            if self.layer_mask & (1_u64 << layer) == 0 {
                continue;
            }
            if seen == ordinal {
                return Some(layer);
            }
            seen += 1;
        }
        None
    }

    /// Whether any cascade set was fitted.
    ///
    /// A frame whose only shadowed lights are area lights is active too: the
    /// atlas, the caster passes and the composite binding all follow this flag,
    /// and an area-only frame still needs its layers rendered.
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.uniforms.directional_count > 0 && self.uniforms.cascade_count > 0)
            || self.uniforms.spot_slot_count() > 0
            || self.uniforms.area_slot_count() > 0
            || self.uniforms.point_slot_count() > 0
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
    /// Fits the frame's directional lights and no area lights.
    ///
    /// Kept as the narrow entry point so callers that have no area lights (and
    /// the tests that pin the directional contract) do not have to spell out an
    /// empty slice.
    #[must_use]
    pub fn plan(&self, camera_position: Vec3, directionals: &[ShadowDirectional]) -> ShadowFramePlan {
        self.plan_with_areas_and_spots(camera_position, directionals, &[], &[])
    }

    /// Fits every shadow-casting directional and area light and packs the
    /// result.
    ///
    /// Kept as the entry point for callers with no spot lights; see
    /// [`Self::plan_with_areas_and_spots`].
    #[must_use]
    pub fn plan_with_areas(
        &self,
        camera_position: Vec3,
        directionals: &[ShadowDirectional],
        areas: &[ShadowAreaLight],
    ) -> ShadowFramePlan {
        self.plan_with_areas_and_spots(camera_position, directionals, &[], areas)
    }

    /// Fits every shadow-casting directional, spot and area light and packs the
    /// result, with no point-light cube.
    ///
    /// Kept as the entry point for callers (and tests) that have no point
    /// lights; see [`Self::plan_with_punctuals`] for the full planner.
    #[must_use]
    pub fn plan_with_areas_and_spots(
        &self,
        camera_position: Vec3,
        directionals: &[ShadowDirectional],
        spots: &[ShadowSpotLight],
        areas: &[ShadowAreaLight],
    ) -> ShadowFramePlan {
        self.plan_with_punctuals(camera_position, directionals, spots, areas, &[])
    }

    /// Fits every shadow-casting directional, spot, area and point light and
    /// packs the result.
    ///
    /// Set slots stay 1:1 with the directional light index the composite
    /// already uses, so a light that fails to fit leaves its own slot disabled
    /// instead of shifting every later light onto the wrong cascade layers. The
    /// cost of that choice is at most `CASCADE_COUNT` unused layers.
    ///
    /// `spots` is 1:1 with the composite's punctual table, so `index` names
    /// both `lights.punctuals[index]` and the light the shader will ask about;
    /// a point light passes [`ShadowSpotLight::inactive`] and takes the slot
    /// without owning a layer.
    ///
    /// Spot lights come after the cascade layers and before the area lights,
    /// each group with its own budget (see [`SHADOW_SPOT_LAYER_BASE`] and
    /// [`SHADOW_AREA_LAYER_BASE`]): a frame with four cascades, one spot and no
    /// area light occupies layers `0..4` and `16`, which is what lets the caster
    /// pass clear exactly the layers the plan names.
    ///
    /// Area lights come after the cascade layers and are allotted at most
    /// [`AREA_SHADOW_SLOTS`] of them, most important first; a light that loses
    /// the lottery keeps its scalar `visibility` and no shadow, which is the
    /// documented degradation rather than a wrong shadow.
    ///
    /// `points` is 1:1 with the composite's punctual table for the same reason
    /// `spots` is, and at most one of them wins: the cube needs
    /// [`SHADOW_POINT_SLOTS`] consecutive layers, so a point light either gets
    /// all six or none. The winner is the most important shadow-casting point
    /// light, and a fit failure leaves the block unused rather than handing it
    /// to the runner-up — the atlas contents must not depend on a fit failure.
    ///
    /// With no point light the plan is byte-for-byte the one this function
    /// produced before the point block existed: the flag bits, the layer mask
    /// and every earlier offset are unchanged, so a frame that never had a
    /// point shadow cannot regress.
    #[must_use]
    pub fn plan_with_punctuals(
        &self,
        camera_position: Vec3,
        directionals: &[ShadowDirectional],
        spots: &[ShadowSpotLight],
        areas: &[ShadowAreaLight],
        points: &[ShadowPointLight],
    ) -> ShadowFramePlan {
        if self.config.resolution == 0 {
            return ShadowFramePlan::empty(ShadowFallback::Unbound {
                reason: "zero shadow resolution",
            });
        }
        let max_sets = self.max_sets.min(MAX_SHADOW_DIRECTIONALS as u32).max(1) as usize;
        let mut uniforms = ShadowUniforms::disabled();
        uniforms.resolution = self.config.resolution;
        uniforms.flags = u32::from(self.pcf) * SHADOW_FLAG_PCF
            | u32::from(self.normal_offset) * SHADOW_FLAG_NORMAL_OFFSET;
        let mut matrices = [0.0_f32; SHADOW_MATRIX_COUNT * 16];
        let mut layer_mask = 0_u64;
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
                        layer_mask |= 1_u64 << slot_index;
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
        // Spot layers start at the reserved cascade reserve too, and the area
        // layers start above the spot reserve: the fixed bases are what keep a
        // light on the same layer when the composition of the frame changes, and
        // the caster pass clears what it uses.
        let cascade_layers = set_count * cascade_count;
        debug_assert!(cascade_layers as usize <= SHADOW_CASCADE_SLOTS);
        // Spot lights: the same top-k by importance the area lights use, over
        // their own budget. A spot that loses the lottery, or that cannot be
        // fitted, keeps its scalar `visibility` only.
        let mut spot_top_index = [0_usize; SHADOW_SPOT_SLOTS];
        let mut spot_top_importance = [f32::NEG_INFINITY; SHADOW_SPOT_SLOTS];
        let mut spot_top_count = 0_usize;
        let mut spot_candidates = 0u32;
        for (index, light) in spots.iter().enumerate() {
            if !light.cast_shadows {
                continue;
            }
            spot_candidates = spot_candidates.saturating_add(1);
            let importance = if light.importance.is_finite() {
                light.importance
            } else {
                f32::NEG_INFINITY
            };
            let mut position = spot_top_count.min(SHADOW_SPOT_SLOTS);
            while position > 0 && spot_top_importance[position - 1] < importance {
                if position < SHADOW_SPOT_SLOTS {
                    spot_top_importance[position] = spot_top_importance[position - 1];
                    spot_top_index[position] = spot_top_index[position - 1];
                }
                position -= 1;
            }
            if position < SHADOW_SPOT_SLOTS {
                spot_top_importance[position] = importance;
                spot_top_index[position] = index;
                spot_top_count = (spot_top_count + 1).min(SHADOW_SPOT_SLOTS);
            }
        }
        let mut spot_slot_count = 0_usize;
        for index in spot_top_index[..spot_top_count].iter().copied() {
            let Some(fit) = fit_spot(&spots[index], self.config.resolution) else {
                // Same rule as the area lights: a light that cannot be fitted
                // leaves its layer unused instead of handing it to a light that
                // did not win it.
                continue;
            };
            let layer = SHADOW_SPOT_LAYER_BASE + spot_slot_count as u32;
            if layer as usize >= SHADOW_AREA_LAYER_BASE as usize {
                break;
            }
            uniforms.spots[spot_slot_count] = ShadowSpotSlot {
                light_index: index as u32,
                layer,
                enabled: 1.0,
                cos_outer: fit.cos_outer,
                far: fit.far,
                texel_world_size: fit.texel_world_size,
                depth_bias: fit.depth_bias,
                normal_bias: fit.normal_bias,
            };
            matrices[layer as usize * 16..layer as usize * 16 + 16]
                .copy_from_slice(&fit.view_proj.to_cols_array());
            layer_mask |= 1_u64 << layer;
            spot_slot_count += 1;
        }
        uniforms.set_spot_slot_count(spot_slot_count as u32);
        // Top-k by importance, without an allocation: at most
        // `AREA_SHADOW_SLOTS` entries, insertion-sorted descending. A tie keeps
        // the earlier light, so the choice is stable frame to frame.
        let mut top_index = [0_usize; AREA_SHADOW_SLOTS];
        let mut top_importance = [f32::NEG_INFINITY; AREA_SHADOW_SLOTS];
        let mut top_count = 0_usize;
        let mut area_candidates = 0u32;
        for (index, light) in areas.iter().enumerate() {
            if !light.cast_shadows {
                continue;
            }
            area_candidates = area_candidates.saturating_add(1);
            let importance = if light.importance.is_finite() {
                light.importance
            } else {
                f32::NEG_INFINITY
            };
            let mut position = top_count.min(AREA_SHADOW_SLOTS);
            while position > 0 && top_importance[position - 1] < importance {
                if position < AREA_SHADOW_SLOTS {
                    top_importance[position] = top_importance[position - 1];
                    top_index[position] = top_index[position - 1];
                }
                position -= 1;
            }
            if position < AREA_SHADOW_SLOTS {
                top_importance[position] = importance;
                top_index[position] = index;
                top_count = (top_count + 1).min(AREA_SHADOW_SLOTS);
            }
        }
        let mut area_slot_count = 0_usize;
        for index in top_index[..top_count].iter().copied() {
            let Some(fit) = fit_area(&areas[index], self.config.resolution) else {
                // A degenerate emitter keeps its layer unused rather than
                // shifting the ranking: handing the layer to a light that did
                // not win it would make the atlas contents depend on fit
                // failures, and an unshadowed light is the documented
                // degradation anyway.
                continue;
            };
            let layer = SHADOW_AREA_LAYER_BASE + area_slot_count as u32;
            if layer as usize >= SHADOW_TOTAL_SLOTS {
                break;
            }
            uniforms.areas[area_slot_count] = ShadowAreaSlot {
                light_index: index as u32,
                layer,
                enabled: 1.0,
                texel_world_size: fit.texel_world_size,
                depth_bias: fit.depth_bias,
                normal_bias: fit.normal_bias,
                depth_span: fit.depth_span,
                // The shader's blocker search and penumbra width read this
                // word, so a capsule's edge follows its tube while the map's
                // reach above still follows the fitted sphere.
                emitter_radius: areas[index].penumbra_radius,
            };
            matrices[layer as usize * 16..layer as usize * 16 + 16]
                .copy_from_slice(&fit.view_proj.to_cols_array());
            layer_mask |= 1_u64 << layer;
            area_slot_count += 1;
        }
        uniforms.set_area_slot_count(area_slot_count as u32);
        // The point light's cube, last and separate from the top-k above: six
        // layers are all-or-nothing, so the choice is a *maximum*, not a
        // lottery. A tie keeps the earlier light, so the winner is stable frame
        // to frame and two equal fixtures cannot flicker.
        let mut point_candidates = 0u32;
        let mut point_index = None;
        let mut point_importance = f32::NEG_INFINITY;
        for (index, light) in points.iter().enumerate() {
            if !light.cast_shadows {
                continue;
            }
            point_candidates = point_candidates.saturating_add(1);
            let importance = if light.importance.is_finite() {
                light.importance
            } else {
                f32::NEG_INFINITY
            };
            if importance > point_importance {
                point_importance = importance;
                point_index = Some(index);
            }
        }
        let mut point_slot_count = 0_usize;
        // One `if let` chain rather than two nested ones: the fit is only
        // meaningful for the winner, and the two conditions are a single
        // decision — "the winning light fits a cube".
        if let Some(index) = point_index
            && let Some(fit) = fit_point(&points[index], self.config.resolution)
        {
            // All six faces or none: a half-fitted cube would sample the
            // clear value on the missing faces, which reads as "shadowed
            // nowhere" and is worse than no cube at all.
            let layer_base = SHADOW_POINT_LAYER_BASE;
            debug_assert_eq!(layer_base as usize + SHADOW_CUBE_FACES, SHADOW_TOTAL_SLOTS);
            uniforms.points[0] = ShadowPointSlot {
                light_index: index as u32,
                layer_base,
                enabled: 1.0,
                far: fit.far,
                texel_world_size: fit.texel_world_size,
                depth_bias: fit.depth_bias,
                normal_bias: fit.normal_bias,
                reserved: 0.0,
            };
            for (face, matrix) in fit.faces.iter().enumerate() {
                let layer = layer_base as usize + face;
                debug_assert!(layer < SHADOW_TOTAL_SLOTS);
                matrices[layer * 16..layer * 16 + 16].copy_from_slice(&matrix.to_cols_array());
                layer_mask |= 1_u64 << layer;
            }
            point_slot_count = 1;
        }
        uniforms.set_point_slot_count(point_slot_count as u32);
        let fallback =
            if any_fit || spot_slot_count > 0 || area_slot_count > 0 || point_slot_count > 0 {
                ShadowFallback::None
            } else if set_count == 0 {
                ShadowFallback::Disabled
            } else {
                ShadowFallback::FitFailed(
                    last_failure.unwrap_or(CascadeError::DegenerateLightBounds),
                )
            };
        // The extent has to cover the reserved spot and area layers even when no
        // cascade was fitted; `layer_mask` keeps that from costing empty
        // passes.
        let spot_extent = if spot_slot_count > 0 {
            SHADOW_SPOT_LAYER_BASE + spot_slot_count as u32
        } else {
            0
        };
        let area_extent = if area_slot_count > 0 {
            SHADOW_AREA_LAYER_BASE + area_slot_count as u32
        } else {
            0
        };
        let point_extent = if point_slot_count > 0 {
            SHADOW_POINT_LAYER_BASE + SHADOW_CUBE_FACES as u32
        } else {
            0
        };
        ShadowFramePlan {
            uniforms,
            matrices,
            fallback,
            fit_failures: failures,
            last_fit_error: last_failure,
            layer_count: cascade_layers
                .max(spot_extent)
                .max(area_extent)
                .max(point_extent),
            layer_mask,
            area_candidates,
            spot_candidates,
            point_candidates,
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
    /// Array layers the map spans, as an extent.
    ///
    /// This is the shape of the atlas, not the number of caster passes: an
    /// area-only frame spans `[0, SHADOW_CASCADE_SLOTS + slots)` but renders
    /// only the area layers. See [`Self::layer_passes`].
    pub layer_count: u32,
    /// Layers the caster pass renders this frame ([`ShadowFramePlan::layer_mask`]).
    pub layer_passes: u32,
    /// Area-light layers that hold a rendered map this frame.
    pub area_slots: u32,
    /// Area lights that asked for a shadow but lost the slot cap, i.e. the
    /// lights that silently fall back to the scalar `visibility` term.
    pub area_refused: u32,
    /// Whether the area transmission lobe is left unshadowed
    /// ([`AREA_TRANSMISSION_LOBE_UNSHADOWED`]).
    pub area_transmission_unshadowed: bool,
    /// Taps one pixel may spend on area shadows ([`SHADOW_AREA_TAP_BUDGET`]).
    ///
    /// This is the worst case the shader can reach, not a measurement: the
    /// per-pixel tap counts are branches inside the composite, and the frame
    /// has no storage buffer to count them in. It is still the number that
    /// bounds the softness cost, and a *higher* number here is the only way the
    /// penumbra can be wider.
    pub area_taps_per_pixel: u32,
    /// Largest penumbra kernel the area path may request, in texels
    /// ([`SHADOW_AREA_MAX_PCF_TEXELS`]).
    ///
    /// The live cap is the minimum of this and half the atlas resolution. A
    /// receiver whose geometry-derived penumbra exceeds it gets a narrower
    /// shadow than the light would cast; the CPU mirror reports that per tap
    /// (`PenumbraKernel::clamped`), because the composite has nowhere to count
    /// it without a new buffer.
    pub area_penumbra_clamp_texels: f32,
    /// Spot-light layers that hold a rendered map this frame.
    pub spot_slots: u32,
    /// Spot lights that asked for a shadow but lost the slot cap, i.e. the
    /// lights that silently fall back to the scalar `visibility` term.
    pub spot_refused: u32,
    /// Taps one pixel may spend on spot shadows ([`SHADOW_SPOT_TAP_BUDGET`]).
    ///
    /// Like the area budget, this is the worst case the shader can reach rather
    /// than a measurement: a pixel reached by every spot layer pays a full 3x3
    /// per layer, and the loop has no counter to report the actual count.
    pub spot_taps_per_pixel: u32,
    /// Point lights whose cube was fitted and rendered this frame.
    ///
    /// `0` or `1`: the atlas carries one cube. A frame with `point_candidates
    /// == 1` and `point_slots == 0` is the "there *is* a point light but it was
    /// refused" case, which is why this is reported next to
    /// [`Self::point_refused`] rather than folded into [`Self::layer_passes`].
    pub point_slots: u32,
    /// Atlas layers the point cube occupies this frame
    /// ([`SHADOW_POINT_SLOTS`] per fitted cube).
    ///
    /// The caster pass count and the atlas extent both have to agree with this,
    /// so it is reported separately from the cube count: `point_slots == 1` with
    /// `point_layers == 0` would mean a cube that owns no face.
    pub point_layers: u32,
    /// Point lights that asked for a shadow this frame.
    ///
    /// Reported next to [`Self::point_slots`] so the two reasons a point light
    /// ends up unshadowed can be told apart: `candidates == 1 && slots == 0` is
    /// a refused fit, while `candidates > slots` is the atlas running out (the
    /// second point light loses to the brighter one and falls back to the
    /// scalar term).
    pub point_candidates: u32,
    /// Point lights that asked for a shadow but did not get a cube: either the
    /// fit failed or [`Self::point_slots`] was already spent on a brighter
    /// light. Those lights fall back to the scalar `visibility` term.
    pub point_refused: u32,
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
            layer_passes: 0,
            area_slots: 0,
            area_refused: 0,
            area_transmission_unshadowed: AREA_TRANSMISSION_LOBE_UNSHADOWED,
            area_taps_per_pixel: SHADOW_AREA_TAP_BUDGET,
            area_penumbra_clamp_texels: SHADOW_AREA_MAX_PCF_TEXELS,
            spot_slots: 0,
            spot_refused: 0,
            spot_taps_per_pixel: SHADOW_SPOT_TAP_BUDGET as u32,
            point_slots: 0,
            point_layers: 0,
            point_candidates: 0,
            point_refused: 0,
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
            layer_passes: plan.occupied_layer_count(),
            area_slots: plan.uniforms.area_slot_count(),
            area_refused: plan
                .area_candidates
                .saturating_sub(plan.uniforms.area_slot_count()),
            area_transmission_unshadowed: AREA_TRANSMISSION_LOBE_UNSHADOWED,
            spot_slots: plan.uniforms.spot_slot_count(),
            spot_refused: plan
                .spot_candidates
                .saturating_sub(plan.uniforms.spot_slot_count()),
            point_slots: plan.uniforms.point_slot_count(),
            point_layers: plan.uniforms.point_slot_count() * SHADOW_POINT_SLOTS as u32,
            point_candidates: plan.point_candidates,
            point_refused: plan
                .point_candidates
                .saturating_sub(plan.uniforms.point_slot_count()),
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
            "shadow fallback={} sets={} cascades={} res={} layers={} passes={} area_slots={} \
             area_refused={} area_transmission_unshadowed={} area_taps={} \
             area_penumbra_clamp_texels={} spot_slots={} spot_refused={} spot_taps={} \
             point_slots={} point_layers={} point_candidates={} point_refused={} \
             fit_failures={} composite_fallback={} caster_draws={} caster_skipped={}",
            self.fallback,
            self.cascade_sets,
            self.cascades,
            self.resolution,
            self.layer_count,
            self.layer_passes,
            self.area_slots,
            self.area_refused,
            self.area_transmission_unshadowed,
            self.area_taps_per_pixel,
            self.area_penumbra_clamp_texels,
            self.spot_slots,
            self.spot_refused,
            self.spot_taps_per_pixel,
            self.point_slots,
            self.point_layers,
            self.point_candidates,
            self.point_refused,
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

// One area light's dedicated layer. The map is a perspective fit from the
// emitter's centre, so a stored depth is *not* linear in distance:
// `shadow_area_distance` undoes the projection before two depths are compared.
// `emitter_radius` is the *penumbra* radius: it turns a blocker gap into a
// penumbra width and sizes the blocker search. For a rectangle or a disc it is
// the fitted emitter radius; for a capsule it is the tube radius, because the
// fit is only there to reach the end discs.
struct ShadowAreaSlot {
    light_index: u32,
    layer: u32,
    enabled: f32,
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    depth_span: f32,
    emitter_radius: f32,
};

// One spot light's dedicated layer. The map is fitted from the light's own
// position down its own cone, so it is a *perspective* map like the cascades:
// `depth_bias` is normalised depth (a fraction of the map's depth range), not a
// world distance.
//
// The emitter geometry is not duplicated here. The composite already holds the
// light's own table entry when it asks, so it passes it in: the cone test can
// never read a neighbouring light's axis, which is the failure a slot-held axis
// would have under a permuted light table. `cos_outer` is stored because it is
// the *decoded* cone (`-spot_offset / spot_scale`, clamped into the range a
// perspective fit can represent) and the CPU fit and the shader must agree on
// exactly one number.
struct ShadowSpotSlot {
    light_index: u32,
    layer: u32,
    enabled: f32,
    cos_outer: f32,
    far: f32,
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
};

// One point light's cube. The six faces live in six consecutive array layers
// starting at `layer_base`, so the sampler adds the chosen face's index to it and
// the caster pass writes that face's matrix at the same index: one number names
// both the layer and the matrix, and a face can never be paired with the wrong
// projection.
//
// No axis and no cone: an omnidirectional emitter has neither. `far` is the
// light's range, and the face's near plane is derived from it
// (`far / SHADOW_POINT_DEPTH_RATIO`), which is why the two cannot drift.
struct ShadowPointSlot {
    light_index: u32,
    layer_base: u32,
    enabled: f32,
    far: f32,
    texel_world_size: f32,
    depth_bias: f32,
    normal_bias: f32,
    reserved: f32,
};

struct ShadowUniforms {
    directional_count: u32,
    cascade_count: u32,
    resolution: u32,
    flags: u32,
    cascades: array<ShadowCascadeSlot, 16>,
    spots: array<ShadowSpotSlot, 8>,
    areas: array<ShadowAreaSlot, 8>,
    points: array<ShadowPointSlot, 6>,
};

const SHADOW_FLAG_PCF: u32 = 1u;
const SHADOW_FLAG_NORMAL_OFFSET: u32 = 2u;
const SHADOW_PCF_RADIUS: i32 = 1;
const SHADOW_AREA_COUNT_SHIFT: u32 = 8u;
const SHADOW_AREA_COUNT_MASK: u32 = 0xfu << SHADOW_AREA_COUNT_SHIFT;
const SHADOW_SPOT_COUNT_SHIFT: u32 = 12u;
const SHADOW_SPOT_COUNT_MASK: u32 = 0xfu << SHADOW_SPOT_COUNT_SHIFT;
const SHADOW_POINT_COUNT_SHIFT: u32 = 16u;
const SHADOW_POINT_COUNT_MASK: u32 = 0xfu << SHADOW_POINT_COUNT_SHIFT;
// The spot map is a perspective fit from the light, so its depth is projective.
// The bias stays *normalised* like the cascades' — a fraction of the map's depth
// range — and the slot's `far` and `texel_world_size` are what the CPU used to
// derive it.
const SHADOW_SPOT_PCF_RADIUS: i32 = 1;
const SHADOW_SPOT_PCF_TAPS: u32 = 9u;
const SHADOW_SPOT_DEPTH_RATIO: f32 = 64.0;
// The cube's near/far ratio is the spot map's, because both are a perspective
// fit from a punctual emitter and the architecture crate derives both near
// planes from one constant (`point_near_plane`).
const SHADOW_POINT_PCF_RADIUS: i32 = 1;
const SHADOW_POINT_PCF_TAPS: u32 = 9u;
const SHADOW_POINT_DEPTH_RATIO: f32 = 64.0;
// A cube's six faces, in `CubeFace::ALL` order (+X, -X, +Y, -Y, +Z, -Z). The
// face is picked by the *largest* component of the light-to-receiver offset, so
// a receiver always lands on the face that covers it and its projected uv stays
// inside the face's square — no "inside the cube but outside this face" hole
// that would read as a lit seam.
const SHADOW_POINT_FACE_POSITIVE_X: u32 = 0u;
const SHADOW_POINT_FACE_NEGATIVE_X: u32 = 1u;
const SHADOW_POINT_FACE_POSITIVE_Y: u32 = 2u;
const SHADOW_POINT_FACE_NEGATIVE_Y: u32 = 3u;
const SHADOW_POINT_FACE_POSITIVE_Z: u32 = 4u;
const SHADOW_POINT_FACE_NEGATIVE_Z: u32 = 5u;
const SHADOW_AREA_GOLDEN_ANGLE: f32 = 0.38196602;
const SHADOW_AREA_BLOCKER_TAPS: u32 = 8u;
const SHADOW_AREA_PCF_TAPS: u32 = 16u;
const SHADOW_AREA_BLOCKER_RADIUS_TEXELS: f32 = 2.0;
const SHADOW_AREA_MAX_PCF_TEXELS: f32 = 512.0;
const SHADOW_AREA_DEPTH_RATIO: f32 = 64.0;
const SHADOW_AREA_PIXEL_BUDGET: u32 = 4u;
// The penumbra policy's own literals, repeated rather than inlined so the CPU
// mirror can hold this evaluation and `shadow_area::penumbra_width` bit-equal:
// a nearest-value difference in the blocker floor would move the penumbra's
// edge by whole texels on a grazing receiver.
const SHADOW_AREA_MIN_BLOCKER_DISTANCE: f32 = 1.0e-3;
const SHADOW_AREA_MIN_RECEIVER_DISTANCE: f32 = 1.0e-4;
const SHADOW_AREA_MIN_TEXEL_WORLD_SIZE: f32 = 1.0e-9;
// The penumbra kernel's layout follows the emitter's own outline, which the
// light table already carries (`shape_kind.x`: 0 rectangle, 1 disc, 2 capsule).
// The slot has no room for it — it is eight words, all spoken for — and it does
// not need it: `light_index` is the composite table index, so the outline is one
// indexed load away.
const SHADOW_AREA_LIGHT_CAPACITY: u32 = 1024u;
const SHADOW_AREA_SHAPE_DISK: u32 = 1u;
const SHADOW_AREA_SHAPE_CAPSULE: u32 = 2u;
// `shadow_area::TapLayout` and `shadow_area::TAP_GRID_ROWS`: a rectangle and a
// capsule are rectangles in their own axes, so a grid covers them and reaches
// their corners; a disc is not, so it keeps its area-uniform spiral. Four rows
// because the *short* side of a capsule's frame carries the steep ramp: two rows
// quantised it into half-coverage plateaus and moved the measured silhouette by
// 0.4 m.
const SHADOW_AREA_TAP_GRID: u32 = 0u;
const SHADOW_AREA_TAP_DISC: u32 = 1u;
const SHADOW_AREA_TAP_GRID_ROWS: u32 = 4u;

@group(3) @binding(0) var<uniform> shadow_uniforms: ShadowUniforms;
@group(3) @binding(1) var<uniform> shadow_matrices: array<mat4x4<f32>, 38>;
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
    // The first cascade that still contains the receiver wins: a set's splits
    // ascend with distance, so that cascade is the tightest resident map, and it
    // is the one whose texel density was fitted for this distance. Scanning past
    // the first match used to leave the *last* match in `chosen`, which on an
    // ascending ladder is the widest cascade of the set, so a receiver near the
    // camera sampled the coarsest map and the tighter cascades were never read.
    for (var index = 0u; index < shadow_uniforms.cascade_count; index += 1u) {
        let candidate = shadow_uniforms.cascades[base + index];
        if (candidate.enabled > 0.5 && distance <= candidate.split_far) {
            chosen = i32(index);
            break;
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

// ---------------------------------------------------------------------------
// Spot-light maps (group 3, the layers between the cascades and the areas).
//
// A spot map is fitted from the light's own position down its own cone, so it
// is the same species of map as a cascade: perspective, compared in normalised
// depth with the comparison sampler. What differs is *which* pixels may ask.
// A directional light lights every pixel, so its map is consulted everywhere;
// a spot light lights only the inside of its cone and its range. Outside both,
// `punctual_attenuation` is exactly zero, and a zero-illuminance sample must
// not be able to change a pixel: every one of those cases returns 1.0 *before*
// the map is touched, so the frame is bit-identical to one with no spot map at
// all.
// ---------------------------------------------------------------------------
fn shadow_spot_slot_index(light_index: u32) -> i32 {
    let count = (shadow_uniforms.flags & SHADOW_SPOT_COUNT_MASK) >> SHADOW_SPOT_COUNT_SHIFT;
    var slot = 0u;
    loop {
        if (slot >= count) { return -1; }
        let entry = shadow_uniforms.spots[slot];
        if (entry.enabled > 0.5 && entry.light_index == light_index) {
            return i32(slot);
        }
        slot = slot + 1u;
    }
    return -1;
}

// Visibility of `world_position` from the spot light `light_index`.
//
// `light` is the caller's own table entry (`lights.punctuals[light_index]`), not
// a second lookup: the cone test then cannot read a neighbouring light's axis if
// the table ever permutes.
fn shadow_spot_visibility(
    light_index: u32,
    world_position: vec3<f32>,
    normal: vec3<f32>,
    light: PunctualLight,
) -> f32 {
    if (light.intensity_spot_scale.w == 0.0) {
        // A point light has no cone to fit and owns no layer.
        return 1.0;
    }
    let slot_index = shadow_spot_slot_index(light_index);
    if (slot_index < 0) {
        // This light was not allotted a layer (no caster, or the fit failed).
        return 1.0;
    }
    let slot = shadow_uniforms.spots[u32(slot_index)];
    let to_light = light.position_range.xyz - world_position;
    let distance_squared = dot(to_light, to_light);
    if (!finite(distance_squared) || distance_squared <= 1.0e-8) {
        return 1.0;
    }
    let to_light_direction = to_light * inverseSqrt(distance_squared);
    // The cone test is the light's own (`punctual_attenuation`), evaluated here
    // from the decoded `cos_outer` so the CPU fit and the sample cannot disagree:
    // `dot(axis, -to_light)` is `cos(theta)` about the emitter-to-scene axis, and
    // `cos(theta) >= cos_outer` is the inside of the outer cone. Outside it the
    // light delivers exactly zero, so the map must not participate at all.
    if (dot(light.direction_spot_offset.xyz, -to_light_direction) < slot.cos_outer) {
        return 1.0;
    }
    let range = light.position_range.w;
    if (range > 0.0 && distance_squared >= range * range) {
        // Past the range window the attenuation is exactly zero as well.
        return 1.0;
    }
    var offset_position = world_position;
    if ((shadow_uniforms.flags & SHADOW_FLAG_NORMAL_OFFSET) != 0u) {
        offset_position = world_position + normal * slot.normal_bias;
    }
    let uv_depth = shadow_project(offset_position, shadow_matrices[slot.layer]);
    if (any(uv_depth < vec3<f32>(0.0)) || any(uv_depth > vec3<f32>(1.0))) {
        // Outside the fit: behind the near plane, past the far plane, or outside
        // the cone's uv square. Nothing was rendered there, so nothing is known.
        return 1.0;
    }
    // Slope-scaled depth bias, in normalised depth like the cascades': a
    // receiver lit at grazing incidence spans more depth per texel.
    let ndotl = clamp(dot(normal, to_light_direction), 0.0, 1.0);
    let slope = sqrt(max(1.0 - ndotl * ndotl, 0.0)) / max(ndotl, 0.15);
    let depth = uv_depth.z - slot.depth_bias * (1.0 + slope);
    let layer = i32(slot.layer);
    let texel = 1.0 / f32(max(shadow_uniforms.resolution, 1u));
    var sum = 0.0;
    for (var y = -SHADOW_SPOT_PCF_RADIUS; y <= SHADOW_SPOT_PCF_RADIUS; y += 1) {
        for (var x = -SHADOW_SPOT_PCF_RADIUS; x <= SHADOW_SPOT_PCF_RADIUS; x += 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel;
            sum = sum + shadow_compare(uv_depth.xy + offset, layer, depth);
        }
    }
    return sum / f32(SHADOW_SPOT_PCF_TAPS);
}

// ---------------------------------------------------------------------------
// Point-light cube maps (group 3, the layers above the area reserve).
//
// A point light's map is six perspective faces in six consecutive layers: the
// slot names the first one, and the face index is added to it. Unlike the spot
// path the face is not fixed, so the receiver has to be assigned to a face
// before the projection can be looked up — and the assignment has to match the
// caster's, or a receiver would be compared against another face's depth.
//
// The face is chosen from the *biased* receiver: the cube's six faces partition
// the sphere, so the largest normalised component always lands inside that
// face's square. Choosing from the unbiased position instead would put receivers
// within `normal_bias` of a face edge just outside the square, where the map is
// unreadable and the pixel would stay lit — a texel-wide bright line along every
// cube edge.
//
// Every fallback still yields 1.0, and every gate that can reject the light is
// decided *before* the comparison sampler is touched, so the CPU mirror can
// assert "no texel read" rather than "read and discarded".
// ---------------------------------------------------------------------------
fn shadow_point_slot_index(light_index: u32) -> i32 {
    let count = (shadow_uniforms.flags & SHADOW_POINT_COUNT_MASK) >> SHADOW_POINT_COUNT_SHIFT;
    var slot = 0u;
    loop {
        if (slot >= count) { return -1; }
        let entry = shadow_uniforms.points[slot];
        if (entry.enabled > 0.5 && entry.light_index == light_index) {
            return i32(slot);
        }
        slot = slot + 1u;
    }
    return -1;
}

// The cube face that owns `offset`, the light-to-receiver vector.
//
// This is `CubeFace::of_direction` spelled out: the largest absolute component
// wins, and ties go to the earlier face in `CubeFace::ALL` order (+X before +Y
// before +Z, and every positive axis before its negative), which is why each
// test is `>=` against the axis that precedes it. A receiver exactly on the
// 45-degree ridge therefore always reports the same face on CPU and GPU.
fn shadow_point_face(offset: vec3<f32>) -> u32 {
    let magnitude = abs(offset);
    if (magnitude.x >= magnitude.y && magnitude.x >= magnitude.z) {
        return select(
            SHADOW_POINT_FACE_POSITIVE_X,
            SHADOW_POINT_FACE_NEGATIVE_X,
            offset.x < 0.0,
        );
    }
    if (magnitude.y >= magnitude.z) {
        return select(
            SHADOW_POINT_FACE_POSITIVE_Y,
            SHADOW_POINT_FACE_NEGATIVE_Y,
            offset.y < 0.0,
        );
    }
    return select(
        SHADOW_POINT_FACE_POSITIVE_Z,
        SHADOW_POINT_FACE_NEGATIVE_Z,
        offset.z < 0.0,
    );
}

// Visibility of `world_position` from the point light `light_index`.
//
// `light` is again the caller's own table entry, so the range window and the
// emitter position cannot come from a different light than the cube.
fn shadow_point_visibility(
    light_index: u32,
    world_position: vec3<f32>,
    normal: vec3<f32>,
    light: PunctualLight,
) -> f32 {
    if (light.intensity_spot_scale.w != 0.0) {
        // A spot light has a cone and owns a spot layer, never a cube.
        return 1.0;
    }
    let slot_index = shadow_point_slot_index(light_index);
    if (slot_index < 0) {
        // Not allotted a cube this frame (no caster, or the fit was refused).
        return 1.0;
    }
    let slot = shadow_uniforms.points[u32(slot_index)];
    let to_light = light.position_range.xyz - world_position;
    let distance_squared = dot(to_light, to_light);
    if (!finite(distance_squared) || distance_squared <= 1.0e-8) {
        return 1.0;
    }
    let to_light_direction = to_light * inverseSqrt(distance_squared);
    let range = light.position_range.w;
    if (range > 0.0 && distance_squared >= range * range) {
        // Past the range window the light delivers exactly zero, so its map must
        // not participate: return before any texel is read.
        return 1.0;
    }
    var offset_position = world_position;
    if ((shadow_uniforms.flags & SHADOW_FLAG_NORMAL_OFFSET) != 0u) {
        offset_position = world_position + normal * slot.normal_bias;
    }
    let face = shadow_point_face(offset_position - light.position_range.xyz);
    let uv_depth = shadow_project(offset_position, shadow_matrices[slot.layer_base + face]);
    if (any(uv_depth < vec3<f32>(0.0)) || any(uv_depth > vec3<f32>(1.0))) {
        // Behaves like the spot path: behind the face's near plane, past the far
        // plane (this is the "past far" gate: the face's depth is the axis
        // distance, which is what the projection clipped against), or outside
        // the face's square — which the face choice above rules out up to
        // rounding. Nothing was rendered there, so nothing is known: stay lit.
        return 1.0;
    }
    // Slope-scaled depth bias, identical in shape to the spot and cascade paths.
    let ndotl = clamp(dot(normal, to_light_direction), 0.0, 1.0);
    let slope = sqrt(max(1.0 - ndotl * ndotl, 0.0)) / max(ndotl, 0.15);
    let depth = uv_depth.z - slot.depth_bias * (1.0 + slope);
    let layer = i32(slot.layer_base + face);
    let texel = 1.0 / f32(max(shadow_uniforms.resolution, 1u));
    var sum = 0.0;
    for (var y = -SHADOW_POINT_PCF_RADIUS; y <= SHADOW_POINT_PCF_RADIUS; y += 1) {
        for (var x = -SHADOW_POINT_PCF_RADIUS; x <= SHADOW_POINT_PCF_RADIUS; x += 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel;
            sum = sum + shadow_compare(uv_depth.xy + offset, layer, depth);
        }
    }
    return sum / f32(SHADOW_POINT_PCF_TAPS);
}

// ---------------------------------------------------------------------------
// Area-light maps (group 3, the layers above the spot reserve).
//
// An area map is a perspective fit from the emitter's centre, so its texels
// shrink with distance and a stored depth is a projective depth rather than a
// distance. Every fallback still yields 1.0: a light without a layer keeps its
// scalar `visibility` instead of a shadow that cannot see it.
// ---------------------------------------------------------------------------
fn shadow_area_slot_index(light_index: u32) -> i32 {
    let count = (shadow_uniforms.flags & SHADOW_AREA_COUNT_MASK) >> SHADOW_AREA_COUNT_SHIFT;
    var slot = 0u;
    loop {
        if (slot >= count) { return -1; }
        let entry = shadow_uniforms.areas[slot];
        if (entry.enabled > 0.5 && entry.light_index == light_index) {
            return i32(slot);
        }
        slot = slot + 1u;
    }
    return -1;
}

// One stored depth, clamped to the map. The area path loads texels instead of
// using the comparison sampler so the blocker search, the PCF and the CPU
// mirror in `shadow::area_reference` all evaluate the same arithmetic.
// Distance from the emitter to a stored normalised depth.
//
// The area fit is a perspective projection from the emitter's centre, so the
// depth it stores is not linear in world distance: `near` maps to 0 and `far` to
// 1. Both the blocker distances and the receiver distance have to be brought
// back into world units before they can be compared or subtracted, which is what
// makes the penumbra formula dimensionally meaningful.
fn shadow_area_distance(depth: f32, near: f32, far: f32) -> f32 {
    return near * far / max(far - depth * (far - near), 1.0e-6);
}

// Penumbra half-width of one blocker, in world metres: an occluder at
// `blocker_distance` shows the emitter of `radius` as
// `radius * (receiver - blocker) / blocker` at the receiver, which is zero for a
// contact shadow and approaches `radius` at grazing occlusion.
//
// This is `prism_render_architecture::lighting::shadow_area::penumbra_width`
// spelled out: same guards, same literals, same operation order, so the CPU
// mirror can hold the two *bit-identical* instead of merely close. The old
// inline expression here had neither the finite guard nor the `4 * radius`
// clamp, which is how a grazing receiver could request a kernel wider than the
// map while the CPU policy said it was bounded.
fn shadow_area_penumbra_width(radius: f32, blocker_distance: f32, receiver_distance: f32) -> f32 {
    if (!finite(radius) || !finite(blocker_distance) || !finite(receiver_distance)) {
        return 0.0;
    }
    let clamped_radius = max(radius, 0.0);
    if (clamped_radius <= 0.0) {
        return 0.0;
    }
    let blocker = max(blocker_distance, SHADOW_AREA_MIN_BLOCKER_DISTANCE);
    let receiver = max(receiver_distance, SHADOW_AREA_MIN_RECEIVER_DISTANCE);
    if (receiver <= blocker) {
        return 0.0;
    }
    return min(clamped_radius * (receiver - blocker) / blocker, clamped_radius * 4.0);
}

fn shadow_area_depth(uv: vec2<f32>, layer: i32) -> f32 {
    let resolution = i32(max(shadow_uniforms.resolution, 1u));
    let coord = clamp(
        vec2<i32>(uv * f32(resolution)),
        vec2<i32>(0),
        vec2<i32>(resolution - 1),
    );
    return textureLoad(shadow_map, coord, layer, 0);
}

// `1.0` when the receiver is not behind the stored depth: the comparison
// sampler's `LessEqual`, spelled out because the area path reads texels.
fn shadow_area_compare(uv: vec2<f32>, layer: i32, depth: f32, inside: bool) -> f32 {
    if (!inside) { return 1.0; }
    return select(0.0, 1.0, shadow_area_depth(uv, layer) >= depth);
}

// The emitter's outline, as a filter frame in the shadow map's own uv space.
//
// `axis` is the uv image of the outline's first in-plane axis, `scale` its two
// half extents as fractions of its largest one (`<= 1` each). The second axis is
// `axis` turned a quarter, which is the uv image of the outline's second axis up
// to the fit's own foreshortening: an area fit is a circle around the emitter,
// so its uv metric is a similarity on the receiver's plane and the two images
// stay perpendicular.
//
// Everything a kernel needs to know about *shape* lives here, and all of it is
// per-light-per-pixel: one extra `shadow_project` plus the light table's own
// `shape`/`shape_kind`/`vector_*` words. The tap count is not part of it.
struct ShadowAreaKernel {
    pattern: u32,
    axis: vec2<f32>,
    scale: vec2<f32>,
};

// The per-axis extent fractions of an outline, against the width the penumbra
// scalar already covers (`shadow_area::PenumbraTapFrame::scale_over`).
//
// The width is a scalar — `shadow_area_penumbra_width` is fed the slot's one
// radius — so the frame is expressed as fractions of *that* radius and the
// `4 * radius` clamp plus `SHADOW_AREA_MAX_PCF_TEXELS` keep bounding the frame
// as a whole. For a rectangle and a disc the slot's radius is the frame's
// largest extent, so the fractions are `<= 1` and the kernel only shrinks. For a
// capsule it is the tube, the *narrow* side, so the cross fraction is exactly 1
// (the tube's penumbra stays what it already measured) and the axis fraction is
// `(length + tube) / tube` — the long side, which is the anisotropy.
fn shadow_area_kernel_scale(half_axis: f32, half_cross: f32, radius: f32) -> vec2<f32> {
    var base = max(half_axis, half_cross);
    if (radius > 0.0) { base = radius; }
    if (!(base > 0.0)) {
        // Degenerate emitter: every tap lands on the receiver, so the filter is
        // the single comparison. Same answer the isotropic kernel gave.
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(half_axis / base, half_cross / base);
}

// The kernel a slot falls back to when its outline cannot be read: a disc of
// `emitter_radius` in the map's own uv axes. This is the kernel every slot had
// before the outline was known, and a stale light index, a shape the table does
// not describe, or a degenerate emitter must all degrade to it rather than to a
// hard edge.
fn shadow_area_kernel_default() -> ShadowAreaKernel {
    return ShadowAreaKernel(
        SHADOW_AREA_TAP_DISC,
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
}

// The uv image of one world-space axis at `uv`, as a unit vector.
//
// The axis is projected as a unit step away from the receiver through the same
// fit, and the difference of the two uv samples is its image; normalising makes
// the frame independent of the step's length. A step that does not move (axis
// into the emitter's own view direction) leaves the map's axes as the frame,
// which is the circular case.
fn shadow_area_axis_uv(
    offset_position: vec3<f32>,
    axis: vec3<f32>,
    uv: vec2<f32>,
    view_proj: mat4x4<f32>,
) -> vec2<f32> {
    let extent = length(axis);
    if (!(extent > 0.0)) {
        return vec2<f32>(1.0, 0.0);
    }
    let stepped = shadow_project(offset_position + axis / extent, view_proj);
    if (!finite(stepped.x) || !finite(stepped.y)) {
        return vec2<f32>(1.0, 0.0);
    }
    let delta = stepped.xy - uv;
    let delta_length = length(delta);
    if (!(delta_length > 1.0e-3)) {
        return vec2<f32>(1.0, 0.0);
    }
    return delta / delta_length;
}

// The penumbra kernel's frame for the slot's emitter.
fn shadow_area_kernel_frame(
    slot: ShadowAreaSlot,
    offset_position: vec3<f32>,
    uv: vec2<f32>,
    view_proj: mat4x4<f32>,
) -> ShadowAreaKernel {
    if (slot.light_index >= SHADOW_AREA_LIGHT_CAPACITY) {
        return shadow_area_kernel_default();
    }
    let light = lights.areas[slot.light_index];
    let kind = light.shape_kind.x;
    if (kind == SHADOW_AREA_SHAPE_DISK) {
        // A disc has no distinguished axis, so the map's own axes are its
        // frame: this is exactly the kernel the disc had before, and an
        // elliptical emitter only stretches it.
        let radius = max(light.shape.x, 0.0);
        let cross = select(radius, max(light.shape.y, 0.0), light.shape.y > 0.0);
        return ShadowAreaKernel(
            SHADOW_AREA_TAP_DISC,
            vec2<f32>(1.0, 0.0),
            shadow_area_kernel_scale(radius, cross, slot.emitter_radius),
        );
    }
    // `vector_b` is the rectangle's right axis with `shape.xy` its half extents;
    // the capsule's axis is its own segment, half of it plus the tube that the
    // slot already publishes as the penumbra radius (the farthest emitter point
    // is an endpoint's rim).
    var outline = vec2<f32>(max(light.shape.x, 0.0), max(light.shape.y, 0.0));
    var axis = light.vector_b.xyz;
    if (kind == SHADOW_AREA_SHAPE_CAPSULE) {
        let tube = max(slot.emitter_radius, 0.0);
        let segment = light.vector_a.xyz - light.origin.xyz;
        outline = vec2<f32>(0.5 * length(segment) + tube, tube);
        axis = segment;
    }
    return ShadowAreaKernel(
        SHADOW_AREA_TAP_GRID,
        shadow_area_axis_uv(offset_position, axis, uv, view_proj),
        shadow_area_kernel_scale(outline.x, outline.y, slot.emitter_radius),
    );
}

// One axis of the grid layout, endpoints included.
fn shadow_area_grid_axis(cell: u32, cells: u32) -> f32 {
    if (cells < 2u) { return 0.0; }
    return 2.0 * f32(cell) / f32(cells - 1u) - 1.0;
}

// One tap of the penumbra kernel, in uv units.
//
// This is `shadow_area::penumbra_tap_uv` spelled out: a `count / 2` by two grid
// whose outermost taps sit exactly on the outline (so the kernel's reach is the
// emitter, not a shrunken copy of it), or the Vogel spiral inside the outline's
// disc. `texels` is the per-axis reach already converted to uv units, so a
// capsule is filtered three times further along its tube than across it while
// spending the same `count` taps.
fn shadow_area_tap_offset(
    kernel: ShadowAreaKernel,
    texels: vec2<f32>,
    index: u32,
    count: u32,
) -> vec2<f32> {
    let cross = vec2<f32>(-kernel.axis.y, kernel.axis.x);
    var unit = vec2<f32>(0.0, 0.0);
    if (kernel.pattern == SHADOW_AREA_TAP_DISC) {
        // `SHADOW_AREA_GOLDEN_ANGLE` is the golden *fraction*, so a full turn is
        // what turns consecutive taps into a Vogel spiral instead of a line.
        let angle = f32(index) * SHADOW_AREA_GOLDEN_ANGLE * 6.2831855;
        // Square-root radial spacing: equal area per tap rather than crowding
        // the centre of the disc.
        let radius = sqrt((f32(index) + 0.5) / f32(max(count, 1u)));
        unit = vec2<f32>(cos(angle), sin(angle)) * radius;
    } else {
        let rows = min(SHADOW_AREA_TAP_GRID_ROWS, max(count, 1u));
        let columns = max(count / rows, 1u);
        let column = index % columns;
        let row = min(index / columns, rows - 1u);
        unit = vec2<f32>(
            shadow_area_grid_axis(column, columns),
            shadow_area_grid_axis(row, rows),
        );
    }
    return kernel.axis * (unit.x * texels.x) + cross * (unit.y * texels.y);
}

// Visibility of `world_position` from one area light, `1.0` when that light has
// no layer (`light_index` is the composite table index, so the shader can find
// its own slot without the light table holding a per-frame slot number).
fn shadow_area_visibility(
    light_index: u32,
    world_position: vec3<f32>,
    normal: vec3<f32>,
) -> f32 {
    let slot_index = shadow_area_slot_index(light_index);
    if (slot_index < 0) { return 1.0; }
    let slot = shadow_uniforms.areas[u32(slot_index)];
    let layer = i32(slot.layer);
    var offset_position = world_position;
    if ((shadow_uniforms.flags & SHADOW_FLAG_NORMAL_OFFSET) != 0u) {
        offset_position = world_position + normal * slot.normal_bias;
    }
    let uv_depth = shadow_project(offset_position, shadow_matrices[slot.layer]);
    // A receiver exactly on the emitter plane has `w = 0` in the fit, so its
    // uv is not a number. That is not an occlusion: nothing can sit between the
    // emitter and itself, and a NaN would otherwise fall through the `[0, 1]`
    // test (both comparisons are false) and read as a black tap. The honest
    // answer for the degenerate case is the unshadowed one.
    if (!finite(uv_depth.x) || !finite(uv_depth.y) || !finite(uv_depth.z)) {
        return 1.0;
    }
    if (any(uv_depth < vec3<f32>(0.0)) || any(uv_depth > vec3<f32>(1.0))) {
        return 1.0;
    }
    let texel = 1.0 / f32(max(shadow_uniforms.resolution, 1u));
    let far = slot.depth_span;
    let near = far * (1.0 / SHADOW_AREA_DEPTH_RATIO);
    let depth = uv_depth.z - slot.depth_bias;
    let receiver = shadow_area_distance(depth, near, far);
    // `texel_world_size` is the texel size at the far plane; a perspective map
    // shrinks its texels linearly with distance, so the kernel and the penumbra
    // have to be converted with the texel size at the receiver, not at the edge
    // of the slab.
    let texel_at_receiver = slot.texel_world_size * max(receiver / far, 1.0e-4);
    if ((shadow_uniforms.flags & SHADOW_FLAG_PCF) == 0u) {
        return shadow_area_compare(uv_depth.xy, layer, depth, true);
    }
    // The kernel's frame is the emitter's outline, read from the light table the
    // slot's `light_index` names. It costs one extra projection per lit
    // receiver and no taps at all: the two loops below spend exactly the taps
    // `SHADOW_AREA_BLOCKER_TAPS` and `SHADOW_AREA_PCF_TAPS` they always did,
    // only over the outline's shape instead of over a disc.
    let kernel = shadow_area_kernel_frame(slot, offset_position, uv_depth.xy, shadow_matrices[slot.layer]);
    // Blocker search: the mean distance of the occluders inside the emitter's
    // own angular footprint. The light of radius `r` spans
    // `r / texel_at_receiver` texels at the receiver, and that disc is exactly
    // the region a complete penumbra has to filter, so a blocker clipping the
    // far half of the penumbra is still found. The old fixed two-texel window
    // could only see the receiver's own ray, which is why the shadow never grew
    // past the emitter's straight-down footprint.
    let max_texels = min(
        SHADOW_AREA_MAX_PCF_TEXELS,
        0.5 * f32(max(shadow_uniforms.resolution, 1u)),
    );
    let search_texels = min(
        max(
            slot.emitter_radius / max(texel_at_receiver, SHADOW_AREA_MIN_TEXEL_WORLD_SIZE),
            SHADOW_AREA_BLOCKER_RADIUS_TEXELS,
        ),
        max_texels,
    );
    var blocker_sum = 0.0;
    var blocker_taps = 0.0;
    let search_extent = vec2<f32>(search_texels, search_texels) * kernel.scale * texel;
    for (var tap = 0u; tap < SHADOW_AREA_BLOCKER_TAPS; tap += 1u) {
        let sample_uv = uv_depth.xy
            + shadow_area_tap_offset(kernel, search_extent, tap, SHADOW_AREA_BLOCKER_TAPS);
        if (any(sample_uv < vec2<f32>(0.0)) || any(sample_uv > vec2<f32>(1.0))) { continue; }
        let stored = shadow_area_depth(sample_uv, layer);
        if (stored < depth) {
            blocker_sum = blocker_sum + shadow_area_distance(stored, near, far);
            blocker_taps = blocker_taps + 1.0;
        }
    }
    if (blocker_taps <= 0.0) { return 1.0; }
    let blocker = max(blocker_sum / blocker_taps, 1.0e-4);
    let penumbra_world = shadow_area_penumbra_width(slot.emitter_radius, blocker, receiver);
    let requested_texels = penumbra_world / max(texel_at_receiver, SHADOW_AREA_MIN_TEXEL_WORLD_SIZE);
    // The clamp is a `select` and not a `min` on purpose: the truncation is a
    // named branch the CPU mirror transcribes and `PenumbraKernel::clamped`
    // reports. A silent `min` is how a wide penumbra turns into a hard edge with
    // nothing in the frame saying so.
    let penumbra_texels = select(requested_texels, max_texels, requested_texels > max_texels);
    // The same layout, now over the penumbra: `1 / SHADOW_AREA_PCF_TAPS` coverage
    // steps across the outline. A zero penumbra (contact) collapses every tap
    // onto the receiver, which degrades to the single comparison instead of to a
    // wider kernel.
    let penumbra_extent = vec2<f32>(penumbra_texels, penumbra_texels) * kernel.scale * texel;
    var sum = 0.0;
    for (var tap = 0u; tap < SHADOW_AREA_PCF_TAPS; tap += 1u) {
        let sample_uv = uv_depth.xy
            + shadow_area_tap_offset(kernel, penumbra_extent, tap, SHADOW_AREA_PCF_TAPS);
        let inside = all(sample_uv >= vec2<f32>(0.0)) && all(sample_uv <= vec2<f32>(1.0));
        sum = sum + shadow_area_compare(sample_uv, layer, depth, inside);
    }
    return sum / f32(SHADOW_AREA_PCF_TAPS);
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
        assert_eq!(size_of::<ShadowSpotSlot>(), SHADOW_SPOT_STRIDE);
        assert_eq!(align_of::<ShadowSpotSlot>(), 4);
        assert_eq!(size_of::<ShadowAreaSlot>(), SHADOW_AREA_STRIDE);
        assert_eq!(align_of::<ShadowAreaSlot>(), 4);
        assert_eq!(size_of::<ShadowPointSlot>(), SHADOW_POINT_STRIDE);
        assert_eq!(align_of::<ShadowPointSlot>(), 4);
        assert_eq!(size_of::<ShadowUniforms>(), SHADOW_UNIFORM_BYTES);
        // 16-byte header, 16 cascade slots, 8 spot slots, 8 area slots, 6 point
        // face slots. The
        // reported budget for the whole feature is this number, so it is
        // asserted literally instead of being recomputed from the same
        // constants it checks.
        assert_eq!(
            SHADOW_UNIFORM_BYTES,
            16 + 16 * 32 + 8 * 32 + 8 * 32 + 6 * 32
        );
        assert_eq!(SHADOW_UNIFORM_BYTES, 1232);
        assert_eq!(SHADOW_TOTAL_SLOTS, 38);
        assert_eq!(SHADOW_MATRIX_COUNT, SHADOW_TOTAL_SLOTS);
        assert_eq!(SHADOW_MATRIX_STRIDE, 64);
        // The uniform block must stay far below the 64 KiB uniform limit even
        // after the driver rounds it up.
        assert!(SHADOW_UNIFORM_BYTES < 65536);
        // Spot layers sit in the reserve between the cascades and the areas, so
        // a spot-only frame stays a 17-layer atlas and the area path's own
        // layer arithmetic is untouched by it except for its base.
        assert_eq!(SHADOW_SPOT_LAYER_BASE, SHADOW_CASCADE_SLOTS as u32);
        assert_eq!(
            SHADOW_AREA_LAYER_BASE,
            SHADOW_SPOT_LAYER_BASE + SHADOW_SPOT_SLOTS as u32
        );
        assert_eq!(SHADOW_AREA_LAYER_BASE, SHADOW_CASCADE_SLOTS as u32 + 8);
        // One point light owns the six layers directly above the area reserve: a
        // whole cube, contiguous, so the shader's `layer_base + face` is an
        // addition rather than a lookup and the last layer is `38 - 1`.
        assert_eq!(
            SHADOW_POINT_LAYER_BASE,
            SHADOW_AREA_LAYER_BASE + AREA_SHADOW_SLOTS as u32
        );
        assert_eq!(SHADOW_POINT_LAYER_BASE, 32);
        assert_eq!(SHADOW_CUBE_FACES, 6);
        assert_eq!(SHADOW_POINT_SLOTS, SHADOW_CUBE_FACES);
        assert_eq!(SHADOW_POINT_CUBES, 1);
        assert_eq!(
            SHADOW_POINT_LAYER_BASE + SHADOW_CUBE_FACES as u32,
            SHADOW_TOTAL_SLOTS as u32
        );
        assert_eq!(SHADOW_MATRIX_COUNT, SHADOW_TOTAL_SLOTS);
        // Field offsets the shader relies on.
        let uniforms = ShadowUniforms {
            directional_count: 1,
            cascade_count: 2,
            resolution: 3,
            flags: 4,
            cascades: [ShadowCascadeSlot::default(); SHADOW_CASCADE_SLOTS],
            spots: [ShadowSpotSlot::default(); SHADOW_SPOT_SLOTS],
            areas: [ShadowAreaSlot::default(); AREA_SHADOW_SLOTS],
            points: [ShadowPointSlot::default(); SHADOW_POINT_SLOTS],
        };
        let bytes = bytemuck::bytes_of(&uniforms);
        assert_eq!(&bytes[0..4], &1u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &3u32.to_le_bytes());
        assert_eq!(&bytes[12..16], &4u32.to_le_bytes());
        assert_eq!(bytes.len(), SHADOW_UNIFORM_BYTES);
        // The spot slots start right after the last cascade slot and the area
        // slots right after the last spot slot; the shader's `spots` and `areas`
        // fields must land on those same offsets.
        let spots_at = 16 + SHADOW_CASCADE_SLOTS * SHADOW_CASCADE_STRIDE;
        let areas_at = spots_at + SHADOW_SPOT_SLOTS * SHADOW_SPOT_STRIDE;
        let points_at = areas_at + AREA_SHADOW_SLOTS * SHADOW_AREA_STRIDE;
        assert_eq!(spots_at, 528);
        assert_eq!(areas_at, 784);
        assert_eq!(points_at, 1040);
        let mut marked = ShadowUniforms::disabled();
        marked.spots[0].layer = 6;
        marked.areas[0].layer = 7;
        marked.points[0].layer_base = SHADOW_POINT_LAYER_BASE;
        let marked_bytes = bytemuck::bytes_of(&marked);
        assert_eq!(
            &marked_bytes[spots_at + 4..spots_at + 8],
            &6u32.to_le_bytes()
        );
        assert_eq!(
            &marked_bytes[areas_at + 4..areas_at + 8],
            &7u32.to_le_bytes()
        );
        assert_eq!(
            &marked_bytes[points_at + 4..points_at + 8],
            &SHADOW_POINT_LAYER_BASE.to_le_bytes()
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
    fn spot_slot_count_shares_flags_without_disturbing_anything_else() {
        let mut uniforms = ShadowUniforms::disabled();
        uniforms.flags = SHADOW_FLAG_PCF | SHADOW_FLAG_NORMAL_OFFSET;
        assert_eq!(uniforms.spot_slot_count(), 0);
        for count in 0..=SHADOW_SPOT_SLOTS as u32 {
            uniforms.set_spot_slot_count(count);
            assert_eq!(uniforms.spot_slot_count(), count);
            assert_eq!(
                uniforms.flags & !SHADOW_SPOT_COUNT_MASK,
                SHADOW_FLAG_PCF | SHADOW_FLAG_NORMAL_OFFSET,
                "packing the spot count must not disturb the PCF or bias flags"
            );
            // The two counts share the flag word, so one must never read back
            // the other's bits.
            uniforms.set_area_slot_count(AREA_SHADOW_SLOTS as u32);
            assert_eq!(uniforms.spot_slot_count(), count);
            assert_eq!(uniforms.area_slot_count(), AREA_SHADOW_SLOTS as u32);
            uniforms.set_area_slot_count(0);
        }
        // A slot that was never rendered is not handed to the shader, and a
        // slot is found by the light it owns rather than by scan order.
        assert!(uniforms.spot_slot(0).is_none());
        uniforms.spots[0].enabled = 1.0;
        uniforms.spots[0].light_index = 5;
        uniforms.set_spot_slot_count(1);
        assert!(uniforms.spot_slot(0).is_some());
        assert_eq!(uniforms.spot_slot_of(5).map(|slot| slot.light_index), Some(5));
        assert!(uniforms.spot_slot_of(6).is_none());
        assert!(uniforms.spot_slot(SHADOW_SPOT_SLOTS as u32).is_none());
        // Nothing is found past the published count, even if a stale slot is
        // still marked enabled.
        uniforms.spots[1].enabled = 1.0;
        uniforms.spots[1].light_index = 6;
        assert!(uniforms.spot_slot_of(6).is_none());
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

    fn area_light(radius: f32, importance: f32) -> ShadowAreaLight {
        ShadowAreaLight {
            center: Vec3::new(0.0, 3.0, 0.0),
            emission_normal: Vec3::NEG_Y,
            emitter_radius: radius,
            penumbra_radius: radius,
            importance,
            cast_shadows: true,
        }
    }

    #[test]
    fn an_area_only_frame_renders_and_samples_its_own_layer() {
        let policy = ShadowFramePolicy::default();
        let plan = policy.plan_with_areas(
            Vec3::new(0.0, 1.0, 0.0),
            &[],
            &[area_light(0.5, 1.0)],
        );
        assert_eq!(plan.fallback, ShadowFallback::None);
        assert!(
            plan.is_active(),
            "an area-only frame still needs its layer cleared and filled"
        );
        assert_eq!(plan.uniforms.area_slot_count(), 1);
        // The atlas is an extent: the area layers are reserved above the
        // cascade *and* spot reserves, so a single area light alone spans
        // [0, SHADOW_AREA_LAYER_BASE + 1).
        assert_eq!(plan.layer_count, SHADOW_AREA_LAYER_BASE + 1);
        assert_eq!(plan.occupied_layer_count(), 1, "only the area layer is drawn");
        assert_eq!(plan.occupied_layer(0), Some(SHADOW_AREA_LAYER_BASE));
        assert!(plan.layer_occupied(SHADOW_AREA_LAYER_BASE));
        assert!(!plan.layer_occupied(0), "the cascade reserve stays empty");
        let slot = plan.uniforms.area_slot(0).expect("first area slot");
        assert_eq!(slot.light_index, 0);
        assert_eq!(
            slot.layer, SHADOW_AREA_LAYER_BASE,
            "the area layers stay at the reserved offset even with no cascades"
        );
        let reach = 0.5 * AREA_SHADOW_REACH_SCALE;
        assert_eq!(slot.emitter_radius, 0.5);
        assert_eq!(slot.depth_span, reach);
        assert_eq!(
            slot.texel_world_size,
            2.0 * reach / policy.config.resolution as f32
        );
        assert!(slot.depth_bias > 0.0 && slot.normal_bias > 0.0);
        // The slot's matrix is the fitted projection, not a leftover zero.
        let matrix = &plan.matrices
            [SHADOW_AREA_LAYER_BASE as usize * 16..SHADOW_AREA_LAYER_BASE as usize * 16 + 16];
        assert!(matrix.iter().all(|value| value.is_finite()));
        assert!(matrix.iter().any(|value| *value != 0.0));
        let diagnostics = ShadowDiagnostics::from_plan(&plan);
        assert_eq!(diagnostics.area_slots, 1);
        assert!(
            diagnostics.summary().contains("area_slots=1"),
            "{}",
            diagnostics.summary()
        );
    }

    #[test]
    fn area_layers_sit_at_the_reserved_offset_in_importance_order() {
        let mut policy = ShadowFramePolicy::default();
        policy.max_sets = 2;
        let areas = [area_light(0.5, 1.0), area_light(0.25, 2.0)];
        let plan = policy.plan_with_areas(
            Vec3::ZERO,
            &[light(0.0, 1.0, 0.0), light(0.4, 1.0, 0.3)],
            &areas,
        );
        let cascade_layers = 2 * CASCADE_COUNT as u32;
        assert_eq!(plan.uniforms.area_slot_count(), 2);
        // The extent reaches past the reserved area offset; it does not stop at
        // the last fitted cascade just because the reserve is partly empty.
        assert_eq!(
            plan.layer_count,
            (SHADOW_AREA_LAYER_BASE + 2).max(cascade_layers)
        );
        assert_eq!(plan.occupied_layer_count(), cascade_layers + 2);
        // Ranked by importance, not by table order.
        let first = plan.uniforms.area_slot(0).expect("slot");
        let second = plan.uniforms.area_slot(1).expect("slot");
        assert_eq!(first.light_index, 1);
        assert_eq!(first.layer, SHADOW_AREA_LAYER_BASE);
        assert_eq!(second.light_index, 0);
        assert_eq!(second.layer, SHADOW_AREA_LAYER_BASE + 1);
        // The area matrices must not have overwritten a cascade matrix.
        let cascade_matrix = &plan.matrices[0..16];
        let area_start = SHADOW_AREA_LAYER_BASE as usize * 16;
        assert!(cascade_matrix.iter().any(|value| *value != 0.0));
        assert_ne!(cascade_matrix, &plan.matrices[area_start..area_start + 16]);
    }

    #[test]
    fn a_full_cascade_atlas_still_holds_all_area_layers() {
        let mut policy = ShadowFramePolicy::default();
        policy.max_sets = MAX_SHADOW_DIRECTIONALS as u32;
        let directionals: alloc::vec::Vec<_> = (0..MAX_SHADOW_DIRECTIONALS)
            .map(|index| light(index as f32 * 0.1, 1.0, 0.2))
            .collect();
        let areas: alloc::vec::Vec<_> = (0..AREA_SHADOW_SLOTS)
            .map(|index| area_light(0.25, index as f32))
            .collect();
        let plan = policy.plan_with_areas(Vec3::ZERO, &directionals, &areas);
        assert_eq!(
            plan.uniforms.directional_count as usize,
            MAX_SHADOW_DIRECTIONALS
        );
        assert_eq!(plan.uniforms.cascade_count as usize, CASCADE_COUNT);
        assert_eq!(plan.uniforms.area_slot_count() as usize, AREA_SHADOW_SLOTS);
        // Four sets of four cascades plus eight area layers is exactly the
        // pre-point atlas: the cube block above the area reserve stays dark, so
        // the extent stops at the last area layer rather than at the atlas end.
        assert_eq!(
            plan.layer_count as usize,
            SHADOW_AREA_LAYER_BASE as usize + AREA_SHADOW_SLOTS
        );
        assert_eq!(plan.uniforms.point_slot_count(), 0);
        assert_eq!(
            plan.uniforms
                .area_slot(AREA_SHADOW_SLOTS as u32 - 1)
                .expect("last slot")
                .layer,
            SHADOW_AREA_LAYER_BASE + AREA_SHADOW_SLOTS as u32 - 1
        );
        // Everything past the pool's capacity stays absent instead of aliasing.
        assert!(plan.uniforms.area_slot(AREA_SHADOW_SLOTS as u32).is_none());
    }

    #[test]
    fn only_the_most_important_area_lights_win_a_layer() {
        let areas: alloc::vec::Vec<_> = (0..AREA_SHADOW_SLOTS * 2)
            .map(|index| area_light(0.25, index as f32))
            .collect();
        let plan = ShadowFramePolicy::default().plan_with_areas(Vec3::ZERO, &[], &areas);
        assert_eq!(plan.uniforms.area_slot_count() as usize, AREA_SHADOW_SLOTS);
        // The winners are the eight greatest importances, descending.
        for (order, slot_index) in (0..AREA_SHADOW_SLOTS as u32).enumerate() {
            let slot = plan.uniforms.area_slot(slot_index).expect("slot");
            let expected = AREA_SHADOW_SLOTS * 2 - 1 - order;
            assert_eq!(slot.light_index as usize, expected);
        }
        // The lights that lost the cap are counted, not silently dropped: the
        // number is what tells an artist why their sixteenth light has no
        // shadow while the fifteenth does.
        assert_eq!(plan.area_candidates as usize, AREA_SHADOW_SLOTS * 2);
        let diagnostics = ShadowDiagnostics::from_plan(&plan);
        assert_eq!(diagnostics.area_slots as usize, AREA_SHADOW_SLOTS);
        assert_eq!(diagnostics.area_refused as usize, AREA_SHADOW_SLOTS);
        assert!(
            diagnostics.summary().contains("area_refused=8"),
            "{}",
            diagnostics.summary()
        );
        // The transmission lobe is not shadowed, and the summary says so
        // instead of letting a reader assume every lobe is covered.
        assert_eq!(
            diagnostics.area_transmission_unshadowed,
            AREA_TRANSMISSION_LOBE_UNSHADOWED
        );
        assert!(diagnostics
            .summary()
            .contains("area_transmission_unshadowed=true"));
    }

    #[test]
    fn a_casting_area_light_without_a_fittable_emitter_keeps_no_shadow() {
        let mut policy = ShadowFramePolicy::default();
        policy.max_sets = 2;
        let broken = ShadowAreaLight {
            emission_normal: Vec3::ZERO,
            ..area_light(0.5, 10.0)
        };
        let idle = ShadowAreaLight {
            cast_shadows: false,
            ..area_light(0.5, 9.0)
        };
        // A directional cascade still exists, so the frame stays active.
        let plan = policy.plan_with_areas(
            Vec3::ZERO,
            &[light(0.0, 1.0, 0.0)],
            &[broken, idle, area_light(0.5, 1.0)],
        );
        assert_eq!(plan.uniforms.area_slot_count(), 1);
        assert_eq!(plan.uniforms.area_slot(0).expect("slot").light_index, 2);
        assert_eq!(
            plan.uniforms.area_slot(0).expect("slot").layer,
            SHADOW_AREA_LAYER_BASE
        );
        assert_eq!(
            plan.fallback,
            ShadowFallback::None,
            "the directional set still fits, so the frame is not a fallback"
        );
    }

    #[test]
    fn an_area_fit_is_a_perspective_slab_around_its_emitter() {
        let policy = ShadowFramePolicy::default();
        let radius = 2.0;
        let center = Vec3::new(1.0, 4.0, -2.0);
        let fit = fit_area(
            &ShadowAreaLight {
                center,
                ..area_light(radius, 1.0)
            },
            policy.config.resolution,
        )
        .expect("a well formed emitter fits");
        let reach = radius * AREA_SHADOW_REACH_SCALE;
        assert_eq!(fit.depth_span, reach);
        assert_eq!(fit.emitter_radius, radius);
        assert_eq!(fit.near, reach / SHADOW_AREA_DEPTH_RATIO);
        // The near and far planes of the perspective map are the distances the
        // shader reconstructs, so they have to project to zero and one exactly.
        let project = |distance: f32| {
            let point = center + Vec3::NEG_Y * distance;
            let projected = fit.view_proj * point.extend(1.0);
            let ndc = projected.truncate() / projected.w;
            assert!(ndc.x.abs() < 1.0e-5 && ndc.y.abs() < 1.0e-5, "on axis: {ndc:?}");
            ndc.z
        };
        assert!(project(fit.near).abs() < 1.0e-4, "near plane must be depth zero");
        assert!(
            (project(fit.depth_span) - 1.0).abs() < 1.0e-4,
            "far plane must be depth one"
        );
        // Halfway through the slab is *not* halfway in depth: that non-linearity
        // is exactly what `shadow_area_distance` inverts in the shader.
        let middle = fit.depth_span * 0.5;
        let middle_depth = project(middle);
        let near = fit.near;
        let far = fit.depth_span;
        let reconstructed = near * far / (far - middle_depth * (far - near));
        assert!(
            (reconstructed - middle).abs() < 1.0e-2,
            "the shader's depth-to-distance must invert this projection: {reconstructed} vs {middle}"
        );
        // A synthetic receiver further than the far plane is clipped by the
        // depth range rather than silently shadowed.
        assert!(project(fit.depth_span * 1.5) > 1.0);
        // Degenerate emitters are refused instead of producing a NaN matrix.
        assert!(fit_area(&ShadowAreaLight { emission_normal: Vec3::ZERO, ..area_light(radius, 1.0) }, 1024).is_none());
        assert!(fit_area(&area_light(radius, 1.0), 0).is_none());
        let tiny = fit_area(&area_light(0.0, 1.0), 1024).expect("the radius floor keeps it finite");
        assert_eq!(tiny.emitter_radius, MIN_AREA_EMITTER_RADIUS);
    }

    #[test]
    fn wgsl_declares_the_group_three_contract() {
        for binding in [
            "@group(3) @binding(0) var<uniform> shadow_uniforms",
            "@group(3) @binding(1) var<uniform> shadow_matrices: array<mat4x4<f32>, 38>",
            "@group(3) @binding(2) var shadow_map: texture_depth_2d_array",
            "@group(3) @binding(3) var shadow_sampler: sampler_comparison",
        ] {
            assert!(
                SHADOW_SAMPLING_WGSL.contains(binding),
                "missing group 3 declaration: {binding}"
            );
        }
        // Every unavailable path returns the documented unshadowed 1.0: four
        // for the cascades (no cascades, light without a set, past the last
        // split, outside the texel rectangle), six for the spot layers (a point
        // light with no cone, no layer for this light, a non-finite projection,
        // outside the cone, past the range, outside the fitted uv square) and
        // five for the area layers (no layer for this light, a non-finite
        // projection, outside the slab, no blocker in front, and a PCF tap
        // outside the map), and five for the point cube (a spot light with no
        // cube, no cube for this light, a non-finite distance, past the range,
        // and outside the fitted face).
        assert_eq!(
            SHADOW_SAMPLING_WGSL.matches("return 1.0;").count(),
            20,
            "each documented fallback must return 1.0"
        );
        // The area path loads texels instead of using the comparison sampler,
        // which is what lets the CPU mirror repeat the arithmetic exactly.
        assert!(SHADOW_SAMPLING_WGSL.contains("textureLoad(shadow_map, coord, layer, 0)"));
        // The shader's constants must be the Rust ones, not copies that drift.
        assert!(
            SHADOW_SAMPLING_WGSL.contains(if SHADOW_AREA_PIXEL_BUDGET == 4 {
                "const SHADOW_AREA_PIXEL_BUDGET: u32 = 4u;"
            } else {
                "unreachable budget"
            })
        );
        assert!(SHADOW_SAMPLING_WGSL.contains("textureSampleCompareLevel"));
        // No fallback inside the area entry point may return a hard zero: a hard
        // zero is a fully dark pixel, and every documented fallback there is
        // unshadowed. The penumbra *width* is a different contract — a zero
        // width is a contact shadow, not a fallback — so it is excluded, and the
        // mirror proves that zero is a real zero rather than a stub.
        let visibility = SHADOW_SAMPLING_WGSL
            .split("fn shadow_area_visibility")
            .nth(1)
            .expect("the area visibility entry point must exist");
        assert!(
            !visibility.contains("return 0.0;"),
            "no area fallback may return a hard zero"
        );
        // The uniform array stride the shader assumes must match the Rust side,
        // in the same field order as `ShadowUniforms` (that order is what fixes
        // the byte offsets the layout test pins).
        assert!(SHADOW_SAMPLING_WGSL.contains("array<ShadowCascadeSlot, 16>"));
        assert!(SHADOW_SAMPLING_WGSL.contains("array<ShadowSpotSlot, 8>"));
        assert!(SHADOW_SAMPLING_WGSL.contains("array<ShadowAreaSlot, 8>"));
        assert!(SHADOW_SAMPLING_WGSL.contains("array<ShadowPointSlot, 6>"));
        assert_eq!(SHADOW_CASCADE_SLOTS, 16);
        assert_eq!(SHADOW_SPOT_SLOTS, 8);
        assert_eq!(AREA_SHADOW_SLOTS, 8);
        assert_eq!(SHADOW_POINT_SLOTS, 6);
        assert!(
            SHADOW_SAMPLING_WGSL
                .find("spots: array<ShadowSpotSlot, 8>")
                .expect("the spot array must be declared")
                < SHADOW_SAMPLING_WGSL
                    .find("areas: array<ShadowAreaSlot, 8>")
                    .expect("the area array must be declared"),
            "the spot array must precede the area array, matching ShadowUniforms"
        );
        assert!(
            SHADOW_SAMPLING_WGSL
                .find("areas: array<ShadowAreaSlot, 8>")
                .expect("the area array must be declared")
                < SHADOW_SAMPLING_WGSL
                    .find("points: array<ShadowPointSlot, 6>")
                    .expect("the point array must be declared"),
            "the point array must follow the area array, matching ShadowUniforms"
        );
        // The spot entry point must be the perspective, comparison-sampled
        // sibling of the cascades: 3x3 taps at the cascade texel size, and the
        // cone test *before* the map is touched, so a pixel outside the cone
        // cannot observe the depth buffer at all.
        let spot = SHADOW_SAMPLING_WGSL
            .split("fn shadow_spot_visibility")
            .nth(1)
            .expect("the spot visibility entry point must exist");
        let spot = &spot[..spot.find("// Area-light maps").unwrap_or(spot.len())];
        assert!(
            SHADOW_SAMPLING_WGSL.contains("fn shadow_spot_slot_index"),
            "the slot lookup must be declared once for the whole snippet"
        );
        assert!(
            spot.contains("shadow_spot_slot_index(light_index)"),
            "the spot entry point must look its own slot up by light index"
        );
        assert!(spot.contains("dot(light.direction_spot_offset.xyz, -to_light_direction) < slot.cos_outer"));
        assert!(spot.contains("SHADOW_SPOT_PCF_RADIUS"));
        assert!(spot.contains("shadow_compare(uv_depth.xy + offset, layer, depth)"));
        assert!(!spot.contains("return 0.0;"), "no spot fallback may return a hard zero");
        let cone = spot
            .find("< slot.cos_outer")
            .expect("the cone test must exist");
        let project = spot
            .find("shadow_project(")
            .expect("the projection must exist");
        assert!(cone < project, "the cone must be tested before projecting");
        // The point entry point is the same shape with a face chosen instead of a
        // cone: the cube slot is looked up by light index, every rejection
        // happens before the comparison sampler is touched, and the face is
        // chosen *before* the projection, because the matrix the projection uses
        // is the face's.
        let point = SHADOW_SAMPLING_WGSL
            .split("fn shadow_point_visibility")
            .nth(1)
            .expect("the point visibility entry point must exist");
        let point = &point[..point.find("// Area-light maps").unwrap_or(point.len())];
        assert!(
            SHADOW_SAMPLING_WGSL.contains("fn shadow_point_slot_index"),
            "the cube slot lookup must be declared once for the whole snippet"
        );
        assert!(
            point.contains("shadow_point_slot_index(light_index)"),
            "the point entry point must look its own cube up by light index"
        );
        assert!(point.contains("shadow_matrices[slot.layer_base + face]"));
        assert!(point.contains("SHADOW_POINT_PCF_RADIUS"));
        assert!(point.contains("shadow_compare(uv_depth.xy + offset, layer, depth)"));
        assert!(
            !point.contains("return 0.0;"),
            "no point fallback may return a hard zero"
        );
        let face = point
            .find("shadow_point_face(")
            .expect("the face choice must exist");
        let project = point
            .find("shadow_project(")
            .expect("the projection must exist");
        assert!(
            face < project,
            "the face must be chosen before projecting, the projection is the face's"
        );
        let runs_out = point
            .find("if (slot_index < 0)")
            .expect("the no-cube gate must exist");
        assert!(
            runs_out < project,
            "a light with no cube must not touch the map at all"
        );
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
        // The punctual arms multiply the two samplers rather than choosing one:
        // exactly one of them owns a given light, so the product is the owner's
        // value. With no point cube `shadow_point_visibility` returns the literal
        // `1.0` before it touches the map, and `1.0 * x` is `x` bit for bit in
        // `f32`, which is what keeps a frame with no point shadow identical to the
        // frame before this path existed. Dropping either term breaks that quietly,
        // because the arm still compiles and still darkens the right receivers.
        assert_eq!(
            normalised
                .matches("* shadow_point_visibility(index, world_position,")
                .count(),
            2,
            "both punctual arms (principled and NPR) must multiply in the point cube"
        );
        assert!(
            !normalised.contains("let spot_shadow = shadow_spot_visibility("),
            "no punctual arm may still name the spot result alone"
        );
    }

    #[test]
    fn each_outline_reduces_to_its_bounding_circle() {
        // The rect is reduced to its half *diagonal*: the corners are the
        // farthest emitter points, so the map's cone has to reach them.
        let rect = ShadowAreaLight::rect(Vec3::ZERO, Vec3::NEG_Y, [1.0, 1.0], 1.0, true)
            .expect("a square emitter is well formed");
        assert!(
            (rect.emitter_radius - 2.0f32.sqrt()).abs() < 1.0e-6,
            "{}",
            rect.emitter_radius
        );
        // A disc is reduced to its *long* semi-axis, not its mean radius: the
        // ellipse's ends are what must stay inside the map.
        let disc = ShadowAreaLight::disk(Vec3::ZERO, Vec3::NEG_Y, [0.5, 2.0], 1.0, true)
            .expect("an elliptical emitter is well formed");
        assert_eq!(disc.emitter_radius, 2.0);
        // Both isotropic outlines soften their edge by the same radius they are
        // fitted with, so the kernel radius is not a second decision for them.
        assert_eq!(rect.penumbra_radius, rect.emitter_radius);
        assert_eq!(disc.penumbra_radius, disc.emitter_radius);
        // A capsule is reduced to the sphere around its midpoint that reaches a
        // rim point of either end disc: half the segment plus the tube.
        let capsule = ShadowAreaLight::capsule(
            Vec3::new(0.0, 3.0, -2.0),
            Vec3::new(0.0, 3.0, 2.0),
            0.5,
            Vec3::NEG_Y,
            1.0,
            true,
        )
        .expect("a capsule emitter is well formed");
        assert_eq!(capsule.center, Vec3::new(0.0, 3.0, 0.0));
        assert_eq!(capsule.emitter_radius, 2.5);
        // ... but its kernel is only as wide as the tube: the fit radius exists
        // to reach the end discs, and softening by it would make a 2 m tube as
        // soft as a 2 m ball.
        assert_eq!(
            capsule.penumbra_radius, 0.5,
            "the capsule kernel follows its tube, not the fitted sphere"
        );
        assert_eq!(
            capsule.emission_normal, Vec3::NEG_Y,
            "a perpendicular normal is already the map's forward"
        );
        // The radius is what the slot publishes, so the uniform and the fit
        // agree instead of drifting apart.
        let fit = fit_area(&capsule, ShadowFramePolicy::default().config.resolution)
            .expect("the fitted capsule fits");
        assert_eq!(fit.emitter_radius, capsule.emitter_radius);
        assert_eq!(fit.depth_span, capsule.emitter_radius * AREA_SHADOW_REACH_SCALE);
    }

    #[test]
    fn a_capsule_fit_reaches_both_end_discs() {
        let light = ShadowAreaLight::capsule(
            Vec3::new(0.0, 3.0, -2.0),
            Vec3::new(0.0, 3.0, 2.0),
            0.5,
            Vec3::NEG_Y,
            1.0,
            true,
        )
        .expect("well formed");
        let fit = fit_area(&light, 1024).expect("fits");
        // A perspective map is a cone: at distance `d` it covers `|x| <= d` on
        // both axes (a right-angle field of view with a unit aspect). The claim
        // is that the radius contains the *whole* capsule, so every rim point of
        // both end discs taken to a receiver at `d >= radius` has to land inside
        // `[-1, 1]`. Points on the emitter's own plane are at the horizon of a
        // downward map (w = 0), which is why the outline is carried to a
        // receiver distance instead of being projected where it sits.
        let radius = light.emitter_radius;
        let mut checked = 0;
        for end in [-1.0f32, 1.0] {
            for step in 0..8 {
                let angle = core::f32::consts::TAU * step as f32 / 8.0;
                let offset = Vec3::Z * 2.0 * end
                    + (Vec3::X * angle.cos() + Vec3::Y * angle.sin()) * 0.5;
                assert!(
                    offset.length() <= radius + 1.0e-6,
                    "the outline must fit inside the fitted radius: {} > {radius}",
                    offset.length()
                );
                // Distances stay below the far plane: the outline's own forward
                // component would otherwise push a rim point past the slab.
                for distance in [radius, radius * 1.5, radius * 4.0] {
                    let point = light.center + Vec3::NEG_Y * distance + offset;
                    let clip = fit.view_proj * point.extend(1.0);
                    let ndc = clip.truncate() / clip.w;
                    assert!(
                        ndc.x.abs() <= 1.0 + 1.0e-5 && ndc.y.abs() <= 1.0 + 1.0e-5,
                        "the capsule outline left the map at end {end} step {step} \
                         distance {distance}: {ndc:?}"
                    );
                    assert!(
                        (-1.0e-5..=1.0 + 1.0e-5).contains(&ndc.z),
                        "the capsule outline left the depth slab: {ndc:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 48, "sixteen outline points at three depths");
    }

    #[test]
    fn degenerate_outlines_are_refused_by_their_constructors() {
        // A point is not an area light: no silhouette, nothing to soften.
        assert!(
            ShadowAreaLight::capsule(Vec3::ZERO, Vec3::ZERO, 0.0, Vec3::NEG_Y, 1.0, true).is_none()
        );
        assert!(
            ShadowAreaLight::capsule(Vec3::ZERO, Vec3::Z, 0.5, Vec3::NEG_Y, 1.0, true).is_some(),
            "a short tube is still an area"
        );
        // A negative tube is a sign error, not a thin tube.
        assert!(
            ShadowAreaLight::capsule(Vec3::ZERO, Vec3::Z, -0.5, Vec3::NEG_Y, 1.0, true).is_none()
        );
        // A non-finite tube or endpoint must fail here rather than reach the
        // fit as a NaN matrix.
        assert!(
            ShadowAreaLight::capsule(Vec3::ZERO, Vec3::Z, f32::NAN, Vec3::NEG_Y, 1.0, true)
                .is_none()
        );
        assert!(
            ShadowAreaLight::capsule(
                Vec3::ZERO,
                Vec3::new(f32::INFINITY, 0.0, 1.0),
                0.5,
                Vec3::NEG_Y,
                1.0,
                true
            )
            .is_none()
        );
        // A normal down the capsule's own axis sees neither side of the tube.
        assert!(
            ShadowAreaLight::capsule(
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::new(0.0, 0.0, 1.0),
                0.2,
                Vec3::Z,
                1.0,
                true
            )
            .is_none()
        );
        // A normal that is *not* perpendicular is projected, not refused: the
        // map only needs the perpendicular part.
        let skewed = ShadowAreaLight::capsule(
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 2.0),
            0.5,
            Vec3::new(0.0, -1.0, 1.0),
            1.0,
            true,
        )
        .expect("the axis component is projected away");
        assert!((skewed.emission_normal.dot(Vec3::Z)).abs() < 1.0e-6);
        // Non-positive extents and non-finite inputs are refusals, not NaNs.
        assert!(ShadowAreaLight::rect(Vec3::ZERO, Vec3::NEG_Y, [0.0, 1.0], 1.0, true).is_none());
        assert!(ShadowAreaLight::rect(Vec3::ZERO, Vec3::NEG_Y, [1.0, -1.0], 1.0, true).is_none());
        assert!(ShadowAreaLight::disk(Vec3::ZERO, Vec3::NEG_Y, [f32::NAN, 1.0], 1.0, true).is_none());
        assert!(ShadowAreaLight::disk(Vec3::ZERO, Vec3::NEG_Y, [1.0, 0.0], 1.0, true).is_none());
        assert!(ShadowAreaLight::rect(
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::NEG_Y,
            [1.0, 1.0],
            1.0,
            true
        )
        .is_none());
    }

    #[test]
    fn three_shapes_take_three_layers_and_a_ninth_emitter_is_refused() {
        let policy = ShadowFramePolicy::default();
        let lights = [
            ShadowAreaLight::rect(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, [1.0, 1.0], 3.0, true)
                .expect("rect"),
            ShadowAreaLight::disk(Vec3::new(4.0, 3.0, 0.0), Vec3::NEG_Y, [0.5, 0.5], 2.0, true)
                .expect("disk"),
            ShadowAreaLight::capsule(
                Vec3::new(-4.0, 3.0, -1.0),
                Vec3::new(-4.0, 3.0, 1.0),
                0.25,
                Vec3::NEG_Y,
                1.0,
                true,
            )
            .expect("capsule"),
        ];
        let plan = policy.plan_with_areas(Vec3::ZERO, &[], &lights);
        assert_eq!(plan.fallback, ShadowFallback::None);
        assert_eq!(plan.uniforms.area_slot_count(), 3);
        assert_eq!(plan.area_candidates, 3);
        for (slot_index, light_index) in [0usize, 1, 2].into_iter().enumerate() {
            let slot = plan
                .uniforms
                .area_slot(slot_index as u32)
                .expect("fitted slot");
            assert_eq!(slot.light_index, light_index as u32);
            assert_eq!(
                slot.layer,
                SHADOW_AREA_LAYER_BASE + slot_index as u32,
                "one emitter owns one layer, in ranking order"
            );
            // The slot publishes the *penumbra* radius, which only differs from
            // the fitted radius for the capsule among these three.
            assert_eq!(
                slot.emitter_radius,
                lights[light_index].penumbra_radius,
                "the slot must size the kernel by the penumbra radius"
            );
            assert!(plan.layer_occupied(slot.layer));
        }
        // The extent covers the reserved cascade block, but only the fitted
        // layers are actually rendered.
        assert_eq!(
            plan.layer_count,
            SHADOW_AREA_LAYER_BASE + 3,
            "the area block starts above the cascade and spot reserves"
        );
        assert_eq!(plan.occupied_layer_count(), 3);
        // Nine emitters: the atlas holds eight, so the ninth is refused rather
        // than folded into another emitter's layer.
        let many: Vec<ShadowAreaLight> = (0..9)
            .map(|index| {
                ShadowAreaLight::rect(
                    Vec3::new(index as f32, 3.0, 0.0),
                    Vec3::NEG_Y,
                    [0.5, 0.5],
                    9.0 - index as f32,
                    true,
                )
                .expect("rect")
            })
            .collect();
        let plan = policy.plan_with_areas(Vec3::ZERO, &[], &many);
        assert_eq!(plan.uniforms.area_slot_count() as usize, AREA_SHADOW_SLOTS);
        assert_eq!(plan.area_candidates, 9);
        assert_eq!(
            plan.layer_count,
            SHADOW_AREA_LAYER_BASE + AREA_SHADOW_SLOTS as u32,
            "eight area layers fill the area reserve exactly, and the cube block \
             above it stays empty because no point light was submitted"
        );
        assert_eq!(plan.occupied_layer_count() as usize, AREA_SHADOW_SLOTS);
        let layers: Vec<u32> = (0..AREA_SHADOW_SLOTS)
            .map(|index| plan.uniforms.area_slot(index as u32).expect("slot").layer)
            .collect();
        assert_eq!(
            layers,
            (0..AREA_SHADOW_SLOTS)
                .map(|index| SHADOW_AREA_LAYER_BASE + index as u32)
                .collect::<Vec<_>>(),
            "every emitter keeps its own layer, no layer is shared"
        );
        // The refused light keeps no layer at all: nothing samples it.
        assert!(
            plan.uniforms
                .areas
                .iter()
                .all(|slot| slot.light_index != 8),
            "the refused emitter owns no slot at all"
        );
    }
}
