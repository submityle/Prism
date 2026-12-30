//! Area-light soft shadows: penumbra policy plus a CPU reference visibility.
//!
//! The engine's shadow planner ([`super::shadow`]) plans *pages* for light
//! slots. Directional lights already render real cascades, but the area lights
//! (rect / disk / capsule) have no shadow representation at all: their
//! contribution is multiplied by a scalar `visibility` supplied by the caller.
//! A scalar cannot express what makes area lights interesting — the penumbra
//! that widens with the blocker-to-receiver distance — so this module fixes the
//! *policy* for that term and provides the CPU reference the GPU twin must
//! reproduce.
//!
//! Two pieces live here:
//!
//! 1. [`penumbra_width`] is the PCSS-style estimate every area-shadow sampler
//!    needs: a blocker at `blocker_distance` seen from a receiver at
//!    `receiver_distance` widens the light's radius by
//!    `(receiver - blocker) / blocker`, which is zero when the blocker touches
//!    the receiver (contact) and approaches the light's own radius at grazing
//!    occlusion. [`penumbra_kernel`] converts that width into the map's texels
//!    at the receiver and *reports* the clamp, so a sampler cannot hide a
//!    penumbra it had to truncate.
//! 2. [`area_visibility_reference`] is a deterministic quadrature over the
//!    light's surface: it samples the emitter, weights each sample by its
//!    cosine-corrected solid-angle contribution, and averages the occluded
//!    fraction. It is deliberately slow and exact-ish (no interpolation, no
//!    screen-space approximation), so a GPU implementation can be validated
//!    against it (evidence level D1 in
//!    `docs/prism_lighting_gi_design_v21_aaa_zh.md` §15).
//!
//! Everything in this module is a pure function of its inputs: sampling
//! positions come from a deterministic stratified grid, so repeated calls and
//! different platforms produce bit-identical sample sets.

use alloc::vec::Vec;

use prism_math::ops;

/// Which emitter shape an area light has.
///
/// The discriminator mirrors the renderer's `LightingAreaInput` kinds
/// (`shape_kind[0]`: 0 rect, 1 disk, 2 capsule).
///
/// The kinds do not share a single "radius" field, so each one names the fields
/// it owns (see [`AreaLightShape`] for the full table):
///
/// - [`Self::Rect`] owns `half_extent` (half width/height). `length` and
///   `tube_radius` are meaningless and ignored.
/// - [`Self::Disk`] owns `half_extent` as the two radii of the ellipse.
///   `length` and `tube_radius` are meaningless and ignored.
/// - [`Self::Capsule`] owns `length` (half length along `right`) **and**
///   `tube_radius` (the radius swept around that axis). `half_extent` is
///   meaningless and ignored. A capsule is a *thick* line: its emitter surface
///   is the tube around the axis, not the axis itself, which is exactly the
///   thickness that makes its shadow softer than a line's.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AreaShapeKind {
    /// Axis-aligned rectangle with half extents `half_extent`.
    Rect,
    /// Elliptical disk with radii `half_extent`.
    Disk,
    /// Thick line segment: half length [`AreaLightShape::length`] along
    /// `right`, tube radius [`AreaLightShape::tube_radius`].
    Capsule,
}

impl AreaShapeKind {
    /// Stable tag used by serialized plans and diagnostics.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Rect => "rect",
            Self::Disk => "disk",
            Self::Capsule => "capsule",
        }
    }
}

/// One area light described in world space.
///
/// `normal` points along the emitted direction (away from the emitter),
/// `right`/`up` span the emitter plane, and the pair is orthonormalized by
/// [`AreaLightShape::orthonormal`] before use.
///
/// Field ownership is per kind — a field that a kind does not own is ignored,
/// never read, so a caller that leaves it at `0.0` cannot make the shape
/// degenerate:
///
/// | field | rect | disk | capsule |
/// | --- | --- | --- | --- |
/// | `center` | yes | yes | yes (midpoint of the axis) |
/// | `normal` | plane normal, emission side | plane normal, emission side | one emission side (`right` ⟂ `normal` always holds after orthonormalization) |
/// | `right` | in-plane x axis | in-plane x axis (ellipse major/minor) | **axis** of the capsule |
/// | `up` | in-plane y axis | in-plane y axis | second cross-section axis (⟂ `right` and `normal`) |
/// | `half_extent` | half width/height | radii | ignored |
/// | `length` | ignored | ignored | half length along `right` |
/// | `tube_radius` | ignored | ignored | radius of the tube around `right` |
///
/// The capsule's cross-section plane is spanned by `up` and `normal` because
/// `right` is its axis; a zero `tube_radius` therefore degenerates to the plain
/// line segment of half length `length` (`area = 2 * length`, samples on the
/// axis, see [`AreaLightShape::area`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaLightShape {
    /// Emitter kind.
    pub kind: AreaShapeKind,
    /// Emitter centre in world space.
    pub center: [f32; 3],
    /// Emitted direction (not required to be normalized).
    pub normal: [f32; 3],
    /// First in-plane axis.
    pub right: [f32; 3],
    /// Second in-plane axis.
    pub up: [f32; 3],
    /// Rectangle half extents / disk radii.
    pub half_extent: [f32; 2],
    /// Capsule half length along `right`.
    pub length: f32,
    /// Capsule tube radius around the `right` axis.
    ///
    /// Ignored by every other kind. It is the radius of the cylinder the
    /// capsule's axis is swept with, so it inflates [`Self::bounds`] in all
    /// three axes, adds to [`Self::emitter_radius`] (and therefore widens
    /// [`penumbra_width`]), and moves the quadrature samples off the axis onto
    /// the tube's surface (see [`area_sample_position`]).
    ///
    /// `0.0` is legal and means "a line segment": the tube contributes nothing,
    /// the samples collapse back onto the axis, and [`Self::area`] reports the
    /// segment's one-dimensional measure.
    pub tube_radius: f32,
}

/// A conservative axis-aligned box used as an occluder.
///
/// Screen-space shadowing reads depth, not boxes; the box form exists so the
/// reference can be evaluated without a depth buffer and so the GPU
/// implementation has an exact target to match for axis-aligned geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Occluder {
    /// Box minimum corner.
    pub min: [f32; 3],
    /// Box maximum corner.
    pub max: [f32; 3],
}

/// Result of a reference visibility quadrature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaVisibility {
    /// Cosine-weighted visible fraction in `[0, 1]`.
    pub visibility: f32,
    /// Samples that were on the emitting hemisphere of the receiver.
    pub facing_samples: u32,
    /// Samples whose shadow ray reached the light unoccluded.
    pub visible_samples: u32,
    /// Samples evaluated in total (always equal to the requested count).
    pub samples: u32,
}

impl AreaVisibility {
    /// Visibility for an unshadowed light with no facing samples.
    ///
    /// A receiver that faces away from the emitter must not receive light, so
    /// the degenerate quadrature resolves to zero rather than to "unshadowed".
    const UNLIT: Self = Self {
        visibility: 0.0,
        facing_samples: 0,
        visible_samples: 0,
        samples: 0,
    };
}

/// Smallest blocker distance the penumbra estimate will use, in metres.
///
/// Below this the `(receiver - blocker) / blocker` ratio diverges; clamping
/// keeps the penumbra bounded by the light's own radius instead of by the
/// reciprocal of a contact distance.
pub const MIN_BLOCKER_DISTANCE: f32 = 1.0e-3;

/// Smallest receiver distance the penumbra estimate accepts, in metres.
pub const MIN_RECEIVER_DISTANCE: f32 = 1.0e-4;

/// Smallest texel size the penumbra kernel will divide by, in metres.
///
/// A perspective area fit shrinks its texels linearly with distance, so the
/// texel size at the receiver is a product of two ratios and can underflow to
/// zero on a degenerate fit. Dividing by this floor instead keeps the kernel
/// finite; the shader uses the same literal so the two stay bit-identical.
pub const MIN_TEXEL_WORLD_SIZE: f32 = 1.0e-9;

/// Widening factor applied to a contact shadow (blocker touching the receiver).
pub const CONTACT_PENUMBRA: f32 = 0.0;

/// PCSS-style penumbra width for one blocker.
///
/// Returns how much wider than the light's own radius the shadow becomes when
/// the blocker sits at `blocker_distance` and the receiver at
/// `receiver_distance`. The result is `0` for a contact blocker (hard shadow),
/// grows monotonically with the gap, and is clamped to `4 × radius` so a far
/// background blocker cannot turn a small emitter into a shadow that swallows
/// the frame.
#[must_use]
pub fn penumbra_width(radius: f32, blocker_distance: f32, receiver_distance: f32) -> f32 {
    // A non-finite input is a caller bug, not a shadow: report a contact
    // shadow (zero widening) instead of letting a NaN reach the frame.
    if !radius.is_finite() || !blocker_distance.is_finite() || !receiver_distance.is_finite() {
        return CONTACT_PENUMBRA;
    }
    let radius = radius.max(0.0);
    if radius <= 0.0 {
        return CONTACT_PENUMBRA;
    }
    let blocker = blocker_distance.max(MIN_BLOCKER_DISTANCE);
    let receiver = receiver_distance.max(MIN_RECEIVER_DISTANCE);
    if receiver <= blocker {
        return CONTACT_PENUMBRA;
    }
    (radius * (receiver - blocker) / blocker).min(radius * 4.0)
}

/// A penumbra width converted into the shadow map's own sampling units.
///
/// [`penumbra_width`] answers in metres because that is what the geometry says;
/// a sampler needs the same width in texels of the depth map, and the map's
/// texels shrink with distance, so the conversion is a separate step that every
/// sampler has to agree on. It is also the only place where the width can hit a
/// hardware/logical limit, which is why the clamp is reported instead of being
/// folded into the width: a caller that silently loses a wide penumbra produces
/// a hard shadow with no record of why.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenumbraKernel {
    /// Penumbra half-width in world metres ([`penumbra_width`]).
    pub width: f32,
    /// The same half-width in texels of the map's texel size at the receiver.
    pub texels: f32,
    /// Whether [`Self::texels`] had to be reduced to the caller's limit.
    pub clamped: bool,
}

/// Converts a penumbra into a texel-space kernel, clamping it to `max_texels`.
///
/// `texel_world_size` is the world size of one map texel *at the receiver*, not
/// at the map's far plane. `max_texels` is the kernel limit the map imposes
/// (the app passes half its atlas edge so a tap can never fold past the
/// opposite side); it must be finite and positive, which the callers guarantee
/// because they derive it from the same resolution they size the atlas with.
///
/// The clamp is not silent: [`PenumbraKernel::clamped`] reports it, so a caller
/// can count how many receivers lost their penumbra to the limit instead of
/// discovering it as a hard edge in the frame.
#[must_use]
pub fn penumbra_kernel(
    radius: f32,
    blocker_distance: f32,
    receiver_distance: f32,
    texel_world_size: f32,
    max_texels: f32,
) -> PenumbraKernel {
    let width = penumbra_width(radius, blocker_distance, receiver_distance);
    let texels = width / texel_world_size.max(MIN_TEXEL_WORLD_SIZE);
    let clamped = texels > max_texels;
    PenumbraKernel {
        width,
        texels: texels.min(max_texels),
        clamped,
    }
}

impl AreaLightShape {
    /// Validates the shape and returns it with an orthonormal `right`/`up`
    /// basis and a normalized `normal`.
    ///
    /// Returns `None` when the emitter is degenerate: a non-finite field, a
    /// zero-length normal, a zero-area rectangle/disk, or a zero-length capsule
    /// segment. Callers must treat that as "this light cannot cast shadows"
    /// rather than silently falling back to full visibility.
    ///
    /// A capsule with a positive `length` and `tube_radius == 0.0` is **not**
    /// degenerate: it is a line segment and stays valid (see
    /// [`Self::area`]). A capsule with `length == 0.0` is a sphere of radius
    /// `tube_radius`, except that its quadrature measure degenerates to the
    /// segment's, so it is rejected here as well.
    #[must_use]
    pub fn orthonormal(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let normal = normalize(self.normal)?;
        let right = normalize(sub3(self.right, scale3(normal, dot3(self.right, normal))))?;
        let up = cross3(normal, right);
        if self.kind == AreaShapeKind::Capsule && !(self.length > 0.0) {
            // The capsule quadrature sweeps a *segment*; with no segment left it
            // would sample a ring of the tube and no longer measure the emitter
            // it claims to be.
            return None;
        }
        let area = self.area();
        if area <= 0.0 {
            return None;
        }
        Some(Self {
            normal,
            right,
            up,
            ..self
        })
    }

    /// Conservative world-space bounds of the emitter.
    ///
    /// A capsule's bounds are its axis segment inflated by `tube_radius` on
    /// every axis, so they contain the whole tube (not just the sampled axis).
    #[must_use]
    pub fn bounds(self) -> ([f32; 3], [f32; 3]) {
        let extent = match self.kind {
            AreaShapeKind::Rect | AreaShapeKind::Disk => add3(
                abs3(scale3(self.right, self.half_extent[0])),
                abs3(scale3(self.up, self.half_extent[1])),
            ),
            AreaShapeKind::Capsule => {
                let tube = self.tube_radius.max(0.0);
                add3(abs3(scale3(self.right, self.length)), [tube, tube, tube])
            }
        };
        (sub3(self.center, extent), add3(self.center, extent))
    }

    /// Area of the emitting surface in square metres.
    ///
    /// The capsule's measure is its silhouette: the `2 * length`-long axis
    /// swept by the `2 * tube_radius` diameter, plus the `π * tube_radius²`
    /// pair of half-disc ends, i.e.
    /// `2 * length * 2 * tube_radius + π * tube_radius²`.
    ///
    /// A `tube_radius` of exactly `0.0` has no silhouette left, so the measure
    /// degenerates to the segment's one-dimensional length `2 * length` — the
    /// same value the pre-tube code reported. That branch is *deliberately*
    /// discontinuous at `0.0`, because a length and an area are not comparable
    /// quantities: a zero measure would make [`solid_angle_pdf`] reject every
    /// sample and report an unlit receiver, so the degenerate case keeps its
    /// segment measure instead. The jump cannot bias a result — the measure
    /// appears only as one common factor of the quadrature's weights, so every
    /// visibility ratio this module reports is independent of it.
    #[must_use]
    pub fn area(self) -> f32 {
        match self.kind {
            AreaShapeKind::Rect => 4.0 * self.half_extent[0] * self.half_extent[1],
            AreaShapeKind::Disk => {
                core::f32::consts::PI * self.half_extent[0] * self.half_extent[1]
            }
            AreaShapeKind::Capsule => {
                let tube = self.tube_radius.max(0.0);
                if tube > 0.0 {
                    // `2 * length * 2 * tube` plus the pair of half discs.
                    4.0 * self.length * tube + core::f32::consts::PI * tube * tube
                } else {
                    2.0 * self.length
                }
            }
        }
    }

    /// Largest in-plane radius, used as the PCSS emitter radius.
    ///
    /// A capsule reports its bounding radius `length + tube_radius`: the
    /// farthest emitter point from the centre is an endpoint's rim, which is
    /// `length` down the axis and `tube_radius` off it. Both terms widen the
    /// penumbra, which is why [`penumbra_width`] grows monotonically with the
    /// tube radius.
    #[must_use]
    pub fn emitter_radius(self) -> f32 {
        match self.kind {
            AreaShapeKind::Rect | AreaShapeKind::Disk => {
                self.half_extent[0].max(self.half_extent[1])
            }
            AreaShapeKind::Capsule => self.length + self.tube_radius.max(0.0),
        }
    }
}

/// Deterministic stratified emitter sample, in `[-1, 1]²` light-plane units.
///
/// `index` must be below `count`. The grid is a `ceil(sqrt(count))` square with
/// a per-index golden-ratio jitter so the low sample counts used by the GPU
/// (4, 8, 16) still spread over the emitter instead of forming a visible grid.
///
/// This is the *emitter quadrature*, not the penumbra kernel: its samples are
/// weighted by [`solid_angle_pdf`] and integrated into a visibility, so it has
/// to cover the emitter's surface. The kernel that reconstructs that visibility
/// from a depth map is laid out by [`penumbra_tap_uv`], and the two are
/// deliberately different: a quadrature wants area, a filter wants reach.
#[must_use]
pub fn area_sample_uv(index: u32, count: u32) -> [f32; 2] {
    let count = count.max(1);
    let side = {
        let mut side = 1_u32;
        while side * side < count {
            side += 1;
        }
        side
    };
    let column = index % side;
    let row = index / side;
    let cell = 2.0 / side as f32;
    let jitter = golden_jitter(index);
    [
        -1.0 + cell * (column as f32 + 0.5) + jitter[0] * cell * 0.5,
        -1.0 + cell * (row as f32 + 0.5) + jitter[1] * cell * 0.5,
    ]
}

/// Which unit tap layout covers an emitter's outline.
///
/// The penumbra kernel has a fixed tap budget, so *how* the taps are
/// distributed is a decision the GPU and the CPU reference have to share. It
/// follows the emitter's outline: a rectangle and a capsule are rectangles in
/// their own axes, which a grid covers (and reaches the corners of), while a
/// disc is not — the corners of that grid would fall outside it — so it keeps
/// the area-uniform Vogel disc it has always had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapLayout {
    /// A grid over `[-1, 1]²` with [`TAP_GRID_ROWS`] rows.
    Grid,
    /// The Vogel disc: area-uniform taps inside the unit circle.
    Disc,
}

/// Rows of [`TapLayout::Grid`]; the columns take the rest of the budget.
///
/// Four, so sixteen taps cover a `4 x 4` grid: the cross axis is the *short*
/// side of a capsule's frame — the side whose ramp is steep — and it is the one
/// that needs the rows. Two rows were tried first, on the theory that the long
/// axis deserves the remaining columns, and the GPU profile rejected it: with
/// eight columns and two rows the capsule's 0.6 m cross ramp quantises into two
/// plateaus, so the first sample at or above half coverage lands 0.4 m off the
/// 2.4 m silhouette and the acceptance bounds (±0.35 m) fail. Four rows put the
/// crossing back within a quarter of a ramp step. The rows still sit at
/// `v = ±1` after scaling, so the kernel's reach stays the emitter's own extent.
pub const TAP_GRID_ROWS: u32 = 4;

/// The emitter outline a penumbra kernel is laid out over.
///
/// [`Self::half_axis`] and [`Self::half_cross`] are world metres — the
/// emitter's own half extent along the layout's two axes — so a tap at
/// `(u, v)` in `[-1, 1]²` sits `u * half_axis` along the first axis and
/// `v * half_cross` along the second. The kernel's reach in the shadow map is
/// this frame divided by the map's texel size *at the receiver*, which is what
/// keeps a wide emitter from being filtered as if it were round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenumbraTapFrame {
    /// How the taps are arranged inside the outline.
    pub layout: TapLayout,
    /// Half extent along the outline's first axis, in world metres.
    pub half_axis: f32,
    /// Half extent along the outline's second axis, in world metres.
    pub half_cross: f32,
}

impl PenumbraTapFrame {
    /// Largest extent: the frame's common scale.
    #[must_use]
    pub fn reach(self) -> f32 {
        self.half_axis.max(self.half_cross)
    }

    /// Per-axis extent as a fraction of [`Self::reach`], each in `[0, 1]`.
    ///
    /// The penumbra width is a scalar ([`penumbra_width`]), so it is derived
    /// once from the frame's largest extent and only *scaled down* per axis.
    /// Folding the ratios here is what keeps the `4 × radius` clamp of the
    /// width and the sampler's texel cap applying to the frame as a whole
    /// instead of letting one axis ask for a kernel wider than the map.
    #[must_use]
    pub fn scale(self) -> [f32; 2] {
        let reach = self.reach();
        if !(reach > 0.0) {
            // A degenerate emitter has no kernel: every tap lands on the
            // receiver and the filter collapses to the single comparison.
            return [0.0, 0.0];
        }
        [self.half_axis / reach, self.half_cross / reach]
    }

    /// Per-axis extent as a fraction of the published penumbra radius.
    ///
    /// This is the scale the filter actually uses, and it is *not* [`Self::scale`]:
    /// the penumbra width the shader derives is
    /// `penumbra_width(slot.emitter_radius, blocker, receiver)`, and the slot's
    /// radius is not the frame's largest extent for every shape. A capsule
    /// publishes its **tube** — the narrow side, because that is what sets the
    /// penumbra across the tube — while its frame is `length + tube` along the
    /// axis. Normalising by the frame's own reach would shrink the tube's
    /// penumbra to `tube / (length + tube)` of the width already measured for it
    /// (a factor of three on the acceptance fixture), which is exactly the bug
    /// this function exists to avoid. Dividing by the published radius instead
    /// keeps the narrow side bit-for-bit what the isotropic kernel produced and
    /// grows only the long side, so a capsule's shadow is three times softer
    /// along its axis than across it.
    ///
    /// `radius <= 0` falls back to [`Self::scale`]: with no published radius
    /// there is no width to scale, and the frame's own proportions are the only
    /// ones left to describe.
    #[must_use]
    pub fn scale_over(self, radius: f32) -> [f32; 2] {
        let base = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            self.reach()
        };
        if !(base > 0.0) {
            return [0.0, 0.0];
        }
        [self.half_axis / base, self.half_cross / base]
    }
}

/// The penumbra kernel's frame for one emitter outline.
///
/// The mapping is the shape's own parameterisation, not its bounding circle:
/// a rectangle contributes its two half extents, a disc its two radii, and a
/// capsule its half length *plus* tube along the axis and the tube across it —
/// the farthest emitter point from the centre is an endpoint's rim, which is
/// how [`AreaLightShape::emitter_radius`] is already defined. The capsule
/// therefore gets a kernel three times wider along its axis than across it for
/// the acceptance fixture, which is the whole point of the frame.
#[must_use]
pub fn penumbra_tap_frame(shape: AreaLightShape) -> PenumbraTapFrame {
    let half = |value: f32| if value.is_finite() { value.max(0.0) } else { 0.0 };
    match shape.kind {
        AreaShapeKind::Rect => PenumbraTapFrame {
            layout: TapLayout::Grid,
            half_axis: half(shape.half_extent[0]),
            half_cross: half(shape.half_extent[1]),
        },
        AreaShapeKind::Disk => {
            // A disc is stored as two radii; a missing second radius is a
            // circle, not a zero-width sliver.
            let cross = if shape.half_extent[1] > 0.0 {
                half(shape.half_extent[1])
            } else {
                half(shape.half_extent[0])
            };
            PenumbraTapFrame {
                layout: TapLayout::Disc,
                half_axis: half(shape.half_extent[0]),
                half_cross: cross,
            }
        }
        AreaShapeKind::Capsule => {
            let tube = half(shape.tube_radius);
            PenumbraTapFrame {
                layout: TapLayout::Grid,
                half_axis: half(shape.length) + tube,
                half_cross: tube,
            }
        }
    }
}

/// One tap of the penumbra kernel, in `[-1, 1]²` frame units.
///
/// `index` must be below `count`. Multiplying the result by the frame's
/// [`PenumbraTapFrame::half_axis`]/[`PenumbraTapFrame::half_cross`] gives the
/// tap's offset in metres; the shader transcribes this function and the CPU
/// mirror calls it, so the layout has exactly one source.
///
/// * [`TapLayout::Grid`] — `count / TAP_GRID_ROWS` columns and
///   [`TAP_GRID_ROWS`] rows over the full `[-1, 1]` square with the endpoints
///   included, so the outermost taps sit exactly on the outline and the
///   kernel's reach is the emitter's extent rather than a fraction of it.
/// * [`TapLayout::Disc`] — the Vogel spiral: the square root of the radial
///   fraction, so the taps are area-uniform instead of crowding the centre.
#[must_use]
pub fn penumbra_tap_uv(layout: TapLayout, index: u32, count: u32) -> [f32; 2] {
    let count = count.max(1);
    match layout {
        TapLayout::Disc => {
            let radius = ops::sqrt((index as f32 + 0.5) / count as f32);
            let angle = index as f32 * GOLDEN_ANGLE * core::f32::consts::TAU;
            [radius * ops::cos(angle), radius * ops::sin(angle)]
        }
        TapLayout::Grid => {
            let rows = TAP_GRID_ROWS.min(count).max(1);
            let columns = (count / rows).max(1);
            [
                grid_axis(index % columns, columns),
                grid_axis((index / columns).min(rows - 1), rows),
            ]
        }
    }
}

/// One axis of [`TapLayout::Grid`], endpoints included.
fn grid_axis(cell: u32, cells: u32) -> f32 {
    if cells < 2 {
        return 0.0;
    }
    2.0 * cell as f32 / (cells - 1) as f32 - 1.0
}

/// World-space position of one emitter sample.
///
/// The capsule kind samples *the tube*, not the axis: `uv[0]` runs along the
/// axis over `[-length, length]` and `uv[1]` sweeps the cross-section plane
/// spanned by `up`/`normal`. A `tube_radius` of `0.0` collapses that sweep and
/// leaves the plain segment, so the thick and thin capsule share one code path
/// and cannot drift apart.
#[must_use]
pub fn area_sample_position(shape: AreaLightShape, uv: [f32; 2]) -> [f32; 3] {
    match shape.kind {
        AreaShapeKind::Rect => add3(
            shape.center,
            add3(
                scale3(shape.right, uv[0] * shape.half_extent[0]),
                scale3(shape.up, uv[1] * shape.half_extent[1]),
            ),
        ),
        AreaShapeKind::Disk => {
            // Map the square sample onto the unit disk (concentric mapping keeps
            // the stratification instead of collapsing it at the centre).
            let (x, y) = concentric_disk(uv[0], uv[1]);
            add3(
                shape.center,
                add3(
                    scale3(shape.right, x * shape.half_extent[0]),
                    scale3(shape.up, y * shape.half_extent[1]),
                ),
            )
        }
        AreaShapeKind::Capsule => {
            let axis = scale3(shape.right, uv[0] * shape.length);
            let tube = shape.tube_radius.max(0.0);
            if tube <= 0.0 {
                return add3(shape.center, axis);
            }
            // Sweep the whole cross-section: a single angle would only draw one
            // line of the tube and make a thick capsule behave like a thin one
            // rotated about its axis.
            let angle = core::f32::consts::PI * uv[1];
            let radial = add3(
                scale3(shape.up, ops::cos(angle)),
                scale3(shape.normal, ops::sin(angle)),
            );
            add3(add3(shape.center, axis), scale3(radial, tube))
        }
    }
}

/// Solid-angle measure of one emitter sample as seen from `surface_point`.
///
/// For an area emitter the sample carries probability mass
/// `d² / (cos_light · A)` per steradian; `None` means the sample is at or behind
/// the emitter plane relative to the receiver, which cannot happen for a
/// well-formed light and must be rejected rather than clamped.
#[must_use]
pub fn solid_angle_pdf(
    shape: AreaLightShape,
    sample: [f32; 3],
    surface_point: [f32; 3],
) -> Option<f32> {
    let to_surface = sub3(surface_point, sample);
    let distance_squared = dot3(to_surface, to_surface);
    if distance_squared <= 1.0e-12 {
        return None;
    }
    let distance = distance_squared.sqrt();
    let cos_light = dot3(shape.normal, scale3(to_surface, 1.0 / distance));
    if cos_light <= 1.0e-6 {
        return None;
    }
    let area = shape.area();
    if area <= 0.0 {
        return None;
    }
    Some(distance_squared / (cos_light * area))
}

/// CPU reference area-light visibility.
///
/// Averages the cosine-weighted visible fraction over `samples` deterministic
/// emitter samples (see [`area_sample_uv`]). Weighting by `cos(receiver)` and
/// by the solid-angle measure is what makes the result comparable to an
/// irradiance-weighted GPU estimate; a plain "fraction of samples visible"
/// would over-weight grazing samples.
///
/// `occluders` are tested with an exact ray/box intersection over the segment
/// between receiver and sample. A receiver facing away from the emitter (or a
/// sample behind the receiver) contributes zero weight; if every sample is
/// rejected that way the result is [`AreaVisibility::UNLIT`].
#[must_use]
pub fn area_visibility_reference(
    surface_point: [f32; 3],
    surface_normal: [f32; 3],
    shape: AreaLightShape,
    occluders: &[Occluder],
    samples: u32,
) -> AreaVisibility {
    let Some(shape) = shape.orthonormal() else {
        return AreaVisibility::UNLIT;
    };
    let Some(normal) = normalize(surface_normal) else {
        return AreaVisibility::UNLIT;
    };
    let samples = samples.max(1);
    let mut weight_total = 0.0_f64;
    let mut weight_visible = 0.0_f64;
    let mut facing = 0_u32;
    let mut visible = 0_u32;
    for index in 0..samples {
        let uv = area_sample_uv(index, samples);
        let sample = area_sample_position(shape, uv);
        let to_sample = sub3(sample, surface_point);
        let Some(direction) = normalize(to_sample) else {
            continue;
        };
        let cos_receiver = dot3(normal, direction);
        if cos_receiver <= 1.0e-6 {
            continue;
        }
        let Some(pdf) = solid_angle_pdf(shape, sample, surface_point) else {
            continue;
        };
        facing += 1;
        // Irradiance weight: a cosine at both ends divided by the squared
        // distance is exactly `cos_receiver / pdf`; using the pdf keeps the
        // quadrature consistent with the emitter's own probability measure.
        let weight = f64::from(cos_receiver) / f64::from(pdf);
        weight_total += weight;
        let distance = length3(to_sample);
        if !ray_blocked(surface_point, direction, distance, occluders) {
            weight_visible += weight;
            visible += 1;
        }
    }
    if weight_total <= 0.0 {
        return AreaVisibility {
            samples,
            ..AreaVisibility::UNLIT
        };
    }
    AreaVisibility {
        visibility: (weight_visible / weight_total) as f32,
        facing_samples: facing,
        visible_samples: visible,
        samples,
    }
}

/// Deterministic blocker-search offsets on the light plane, in emitter units.
///
/// A PCSS blocker search needs a small, fixed, well-spread kernel; a
/// golden-angle spiral gives that for any `count` without a table.
#[must_use]
pub fn blocker_search_offsets(count: u32) -> Vec<[f32; 2]> {
    let count = count.max(1);
    let mut offsets = Vec::with_capacity(count as usize);
    for index in 0..count {
        let radius = (index as f32 + 0.5) / count as f32;
        let angle = index as f32 * GOLDEN_ANGLE * core::f32::consts::TAU;
        offsets.push([radius * ops::cos(angle), radius * ops::sin(angle)]);
    }
    offsets
}

/// Exact ray/axis-aligned-box intersection over `[0, max_distance]`.
///
/// Degenerate (zero-thickness) boxes are accepted: a plane-thin occluder is a
/// legitimate depth-buffer proxy and must still block.
#[must_use]
pub fn ray_blocked(
    origin: [f32; 3],
    direction: [f32; 3],
    max_distance: f32,
    occluders: &[Occluder],
) -> bool {
    for occluder in occluders {
        if ray_hits_box(origin, direction, max_distance, *occluder) {
            return true;
        }
    }
    false
}

fn ray_hits_box(
    origin: [f32; 3],
    direction: [f32; 3],
    max_distance: f32,
    occluder: Occluder,
) -> bool {
    let mut t_min = 0.0_f32;
    let mut t_max = if max_distance.is_finite() {
        max_distance
    } else {
        f32::INFINITY
    };
    for axis in 0..3 {
        let origin_axis = origin[axis];
        let direction_axis = direction[axis];
        let min = occluder.min[axis].min(occluder.max[axis]);
        let max = occluder.min[axis].max(occluder.max[axis]);
        if direction_axis.abs() <= 1.0e-9 {
            if origin_axis < min || origin_axis > max {
                return false;
            }
            continue;
        }
        let inverse = 1.0 / direction_axis;
        let mut near = (min - origin_axis) * inverse;
        let mut far = (max - origin_axis) * inverse;
        if near > far {
            core::mem::swap(&mut near, &mut far);
        }
        t_min = t_min.max(near);
        t_max = t_max.min(far);
        if t_min > t_max {
            return false;
        }
    }
    t_min <= t_max && t_max > 0.0
}

const GOLDEN_ANGLE: f32 = 0.381_966_02;

fn golden_jitter(index: u32) -> [f32; 2] {
    let a = fract(index as f32 * GOLDEN_ANGLE);
    let b = fract(index as f32 * GOLDEN_ANGLE * 7.0 + 0.5);
    [a * 2.0 - 1.0, b * 2.0 - 1.0]
}

fn fract(value: f32) -> f32 {
    value - value.floor()
}

fn concentric_disk(u: f32, v: f32) -> (f32, f32) {
    if u.abs() <= 1.0e-6 && v.abs() <= 1.0e-6 {
        return (0.0, 0.0);
    }
    let (radius, angle) = if u.abs() > v.abs() {
        (u, core::f32::consts::FRAC_PI_4 * (v / u))
    } else {
        (
            v,
            core::f32::consts::FRAC_PI_2 - core::f32::consts::FRAC_PI_4 * (u / v),
        )
    };
    (radius * ops::cos(angle), radius * ops::sin(angle))
}

fn abs3(value: [f32; 3]) -> [f32; 3] {
    [value[0].abs(), value[1].abs(), value[2].abs()]
}

fn add3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
}

fn sub3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn scale3(value: [f32; 3], scalar: f32) -> [f32; 3] {
    [value[0] * scalar, value[1] * scalar, value[2] * scalar]
}

fn dot3(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn cross3(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn length3(value: [f32; 3]) -> f32 {
    dot3(value, value).sqrt()
}

fn normalize(value: [f32; 3]) -> Option<[f32; 3]> {
    let length = length3(value);
    if !length.is_finite() || length <= 1.0e-9 {
        return None;
    }
    Some(scale3(value, 1.0 / length))
}

impl AreaLightShape {
    fn is_finite(self) -> bool {
        self.normal.iter().all(|value| value.is_finite())
            && self.right.iter().all(|value| value.is_finite())
            && self.up.iter().all(|value| value.is_finite())
            && self.center.iter().all(|value| value.is_finite())
            && self.half_extent.iter().all(|value| value.is_finite())
            && self.length.is_finite()
            && self.tube_radius.is_finite()
    }
}

#[cfg(test)]
#[path = "../../text/unit/shadow_area.rs"]
mod shadow_area_tests;
