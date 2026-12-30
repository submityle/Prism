// CPU mirror of the composite's area-shadow sampling schedule.
//
// The GPU acceptance test in `shadow_gpu.rs` can only say "the frame got
// darker". This mirror repeats the arithmetic of the WGSL in
// [`super::composite::SHADOW_SAMPLING_WGSL`]'s area path — same golden angle,
// same tap counts, same blocker-search footprint, same penumbra policy, same
// variable-radius kernel — so a result can be compared tap by tap instead of by
// eye.
//
// It starts at `uv_depth` on purpose: the projection is
// `ShadowFramePlan`'s (`an_area_fit_is_a_perspective_slab_around_its_emitter`
// covers it), while the depth inversion, the blocker search, the penumbra and
// the kernel are what this file exists to pin down.

use super::composite::{
    SHADOW_AREA_BLOCKER_RADIUS_TEXELS, SHADOW_AREA_BLOCKER_TAPS, SHADOW_AREA_DEPTH_RATIO,
    SHADOW_AREA_MAX_PCF_TEXELS, SHADOW_AREA_PCF_TAPS,
    SHADOW_AREA_PIXEL_BUDGET, SHADOW_AREA_TAP_BUDGET,
};

/// The shader's `const SHADOW_PCF_RADIUS: i32 = 1;`, which is a literal inside
/// `SHADOW_SAMPLING_WGSL` rather than a Rust constant; the mirror test asserts
/// the two agree.
///
/// It is the *directional* cascade kernel's radius. The area path no longer uses
/// it: its kernel is a variable-radius Vogel disc, not a 3x3 grid, which is why
/// the area kernel has its own tap count.
const SHADOW_PCF_RADIUS: i32 = 1;
use alloc::vec::Vec;
use prism_render_architecture::lighting::shadow_area::{self, PenumbraTapFrame, TapLayout};

/// One area layer, reduced to the fields the sampling schedule reads.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MirrorSlot {
    /// Composite light-table index that owns this layer.
    light_index: u32,
    /// Atlas layer the matrix and the depth image live in.
    layer: u32,
    /// World size of one texel, used to convert the penumbra into texels.
    texel_world_size: f32,
    /// Receiver-side depth bias, already scaled to the [0, 1] slab.
    depth_bias: f32,
    /// Distance from the emitter to the far plane; the near plane is
    /// `depth_span / SHADOW_AREA_DEPTH_RATIO`.
    depth_span: f32,
    /// Penumbra radius, which widens the kernel. Not the fitted emitter radius
    /// for a capsule, where the fit exists to reach the end discs and only the
    /// tube decides the edge's softness.
    emitter_radius: f32,
}

/// A one-layer depth image addressed exactly like the shader's `textureLoad`.
struct MirrorMap {
    resolution: u32,
    data: Vec<f32>,
}

impl MirrorMap {
    /// A map whose every texel holds `value`.
    fn flat(resolution: u32, value: f32) -> Self {
        Self {
            resolution,
            data: alloc::vec![value; (resolution * resolution) as usize],
        }
    }

    /// A map split down the middle: `left` texels hold `left_depth`.
    fn split(resolution: u32, left: f32, right: f32) -> Self {
        Self::split_at(resolution, resolution / 2, left, right)
    }

    /// A map whose texels left of column `edge` hold `left_depth`.
    ///
    /// The split point is a *texel* column, not a fraction: the shader's
    /// `textureLoad` truncates, so a test that wants the blocked half to end at
    /// a particular uv has to place the edge at the matching column. A blocker's
    /// silhouette in the area map lives at the uv its own *depth* projects to,
    /// which is why the acceptance scene's blocker edge is not at 0.5.
    fn split_at(resolution: u32, edge: u32, left: f32, right: f32) -> Self {
        let mut data = Vec::with_capacity((resolution * resolution) as usize);
        for _y in 0..resolution {
            for x in 0..resolution {
                data.push(if x < edge { left } else { right });
            }
        }
        Self { resolution, data }
    }

    /// A map whose texel columns in `lo..hi` hold `inside`, the rest `outside`:
    /// the silhouette of a finite blocker, with both its edges.
    fn band(resolution: u32, lo: u32, hi: u32, inside: f32, outside: f32) -> Self {
        let mut data = Vec::with_capacity((resolution * resolution) as usize);
        for _y in 0..resolution {
            for x in 0..resolution {
                data.push(if x >= lo && x < hi { inside } else { outside });
            }
        }
        Self { resolution, data }
    }

    /// The shader's `shadow_area_depth`: truncate, then clamp to the map.
    fn load(&self, uv: [f32; 2], _layer: u32) -> f32 {
        let resolution = self.resolution.max(1) as i32;
        let texel = |value: f32| -> i32 {
            let scaled = (value * resolution as f32) as i32;
            scaled.clamp(0, resolution - 1)
        };
        let x = texel(uv[0]);
        let y = texel(uv[1]);
        self.data[(y * resolution + x) as usize]
    }
}

/// The shader's `shadow_area_slot_index`, over a CPU slot table.
fn slot_index(light_index: u32, slots: &[MirrorSlot], count: u32) -> Option<usize> {
    let count = count.min(slots.len() as u32);
    (0..count as usize).find(|slot| slots[*slot].light_index == light_index)
}

/// The shader's `shadow_area_compare`: `1.0` unless the receiver is behind the
/// stored depth, and `1.0` outside the map.
fn compare(map: &MirrorMap, uv: [f32; 2], layer: u32, depth: f32, inside: bool) -> f32 {
    if !inside {
        return 1.0;
    }
    if map.load(uv, layer) >= depth {
        1.0
    } else {
        0.0
    }
}

/// The frame the penumbra kernel is laid out over: the shader's
/// `ShadowAreaKernel`, minus the light table.
///
/// `axis` is the uv image of the emitter outline's first axis (unit length) and
/// `scale` its two half extents as fractions of the *published* penumbra radius
/// (`shadow_area::PenumbraTapFrame::scale_over`). The shader derives both from
/// `lights.areas[slot.light_index]` and one extra projection of a metre step;
/// the mirror takes them as inputs, because the projection needs the view matrix
/// and this reference starts at `uv_depth`. The axis is geometry, the layout and
/// the scale are the policy this file pins down.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MirrorKernel {
    layout: TapLayout,
    axis: [f32; 2],
    scale: [f32; 2],
}

impl MirrorKernel {
    /// The kernel every slot had before the outline existed: a disc of
    /// `emitter_radius` in the map's own axes. This is also the shader's
    /// fallback when the slot's light index names nothing.
    const fn disc() -> Self {
        Self {
            layout: TapLayout::Disc,
            axis: [1.0, 0.0],
            scale: [1.0, 1.0],
        }
    }

    /// The kernel an emitter outline frames, with `axis` supplied by the caller.
    fn of(frame: PenumbraTapFrame, radius: f32, axis: [f32; 2]) -> Self {
        Self {
            layout: frame.layout,
            axis,
            scale: frame.scale_over(radius),
        }
    }

    /// The shader's `shadow_area_tap_offset`.
    ///
    /// `shadow_area::penumbra_tap_uv` is the one source of the unit layout; the
    /// per-axis texel counts are already in uv units here. The second axis is
    /// `axis` turned a quarter, which is how the shader gets the outline's
    /// second direction out of one projected axis.
    fn tap_offset(self, texels: [f32; 2], index: u32, count: u32) -> [f32; 2] {
        let unit = shadow_area::penumbra_tap_uv(self.layout, index, count);
        let along = unit[0] * texels[0];
        let across = unit[1] * texels[1];
        [
            self.axis[0] * along - self.axis[1] * across,
            self.axis[1] * along + self.axis[0] * across,
        ]
    }
}

/// The shader's `shadow_area_visibility` from `uv_depth` onwards.
fn visibility(
    light_index: u32,
    slots: &[MirrorSlot],
    count: u32,
    map: &MirrorMap,
    uv_depth: [f32; 3],
) -> f32 {
    visibility_with_kernel(
        light_index,
        slots,
        count,
        map,
        uv_depth,
        MirrorKernel::disc(),
    )
}

/// [`visibility`] with an explicit kernel frame.
///
/// The disc default is what the mirror's own fixtures use, so every assertion
/// written against the isotropic kernel still describes the shader: an
/// unidentified emitter is filtered exactly as it always was.
fn visibility_with_kernel(
    light_index: u32,
    slots: &[MirrorSlot],
    count: u32,
    map: &MirrorMap,
    uv_depth: [f32; 3],
    kernel: MirrorKernel,
) -> f32 {
    let Some(index) = slot_index(light_index, slots, count) else {
        return 1.0;
    };
    let slot = slots[index];
    if uv_depth.iter().any(|c| !c.is_finite())
        || uv_depth.iter().any(|c| *c < 0.0 || *c > 1.0)
    {
        return 1.0;
    }
    let texel = 1.0 / map.resolution.max(1) as f32;
    let far = slot.depth_span;
    let near = far / SHADOW_AREA_DEPTH_RATIO;
    let depth = uv_depth[2] - slot.depth_bias;
    let receiver = distance(depth, near, far);
    // The map's texels shrink with distance, so the kernel is sized at the
    // receiver rather than at the far plane.
    let texel_at_receiver = slot.texel_world_size * (receiver / far).max(1.0e-4);
    let uv = [uv_depth[0], uv_depth[1]];
    let taps = SHADOW_AREA_BLOCKER_TAPS as u32;
    if taps == 0 {
        return compare(map, uv, slot.layer, depth, true);
    }
    // The kernel may never fold past the opposite side of the map, so its limit
    // is half the atlas edge — the same rule the shader applies to the live
    // resolution.
    let max_texels = SHADOW_AREA_MAX_PCF_TEXELS.min(0.5 * map.resolution.max(1) as f32);
    // Blocker search over the emitter's own angular footprint at the receiver:
    // the disc of blockers that can occlude *any* part of the light, not just
    // the receiver's own ray. Floored at two texels so a small emitter still
    // has a neighbourhood, and capped by the kernel limit.
    let search_texels = (slot.emitter_radius
        / texel_at_receiver.max(shadow_area::MIN_TEXEL_WORLD_SIZE))
    .max(SHADOW_AREA_BLOCKER_RADIUS_TEXELS)
    .min(max_texels);
    let mut blocker_sum = 0.0;
    let mut blocker_taps = 0.0;
    let search_extent = [
        search_texels * texel * kernel.scale[0],
        search_texels * texel * kernel.scale[1],
    ];
    for tap in 0..taps {
        let offset = kernel.tap_offset(search_extent, tap, taps);
        let sample_uv = [uv[0] + offset[0], uv[1] + offset[1]];
        if sample_uv.iter().any(|c| *c < 0.0 || *c > 1.0) {
            continue;
        }
        let stored = map.load(sample_uv, slot.layer);
        if stored < depth {
            blocker_sum += distance(stored, near, far);
            blocker_taps += 1.0;
        }
    }
    if blocker_taps <= 0.0 {
        return 1.0;
    }
    let blocker = (blocker_sum / blocker_taps).max(1.0e-4);
    let penumbra_world = penumbra_world(slot.emitter_radius, blocker, receiver);
    let (penumbra_texels, _clamped) =
        penumbra_kernel_texels(penumbra_world, texel_at_receiver, max_texels);
    // The same layout over the penumbra, so the soft edge resolves in
    // `1 / SHADOW_AREA_PCF_TAPS` coverage steps. A zero penumbra collapses every
    // tap onto the receiver, i.e. back to the single comparison.
    let penumbra_extent = [
        penumbra_texels * texel * kernel.scale[0],
        penumbra_texels * texel * kernel.scale[1],
    ];
    let taps = SHADOW_AREA_PCF_TAPS as u32;
    let mut sum = 0.0;
    for tap in 0..taps {
        let offset = kernel.tap_offset(penumbra_extent, tap, taps);
        let sample_uv = [uv[0] + offset[0], uv[1] + offset[1]];
        let inside = sample_uv.iter().all(|c| *c >= 0.0 && *c <= 1.0);
        sum += compare(map, sample_uv, slot.layer, depth, inside);
    }
    sum / taps as f32
}

/// The shader's `shadow_area_distance`: undoes the perspective depth.
fn distance(depth: f32, near: f32, far: f32) -> f32 {
    near * far / (far - depth * (far - near)).max(1.0e-6)
}

/// The shader's `shadow_area_penumbra_width`, line by line.
///
/// This is a *transcription*, not a call: the mirror has to evaluate what the
/// GPU evaluates, so the guards, the two distance floors and the `4 x radius`
/// clamp are all spelled out here in the shader's order.
/// `the_penumbra_is_the_policy_bit_for_bit` then proves this transcription and
/// [`shadow_area::penumbra_width`] agree on every bit, which is what makes the
/// shader's copy of the policy verifiable at all.
fn penumbra_world(radius: f32, blocker_distance: f32, receiver_distance: f32) -> f32 {
    if !radius.is_finite() || !blocker_distance.is_finite() || !receiver_distance.is_finite() {
        return 0.0;
    }
    let clamped_radius = radius.max(0.0);
    if clamped_radius <= 0.0 {
        return 0.0;
    }
    let blocker = blocker_distance.max(shadow_area::MIN_BLOCKER_DISTANCE);
    let receiver = receiver_distance.max(shadow_area::MIN_RECEIVER_DISTANCE);
    if receiver <= blocker {
        return 0.0;
    }
    (clamped_radius * (receiver - blocker) / blocker).min(clamped_radius * 4.0)
}

/// The shader's two conversion lines: penumbra width to texels, then the
/// explicit `select`-clamp, returned as `(texels, clamped)`.
///
/// The clamp is a branch and not a `min` so it can be *reported*: a caller that
/// silently truncates a wide penumbra renders a hard edge and has no way to say
/// why. [`shadow_area::penumbra_kernel`] is the app-facing form of this same
/// conversion, and `the_penumbra_kernel_is_the_policy` holds the two equal.
fn penumbra_kernel_texels(width: f32, texel_world_size: f32, max_texels: f32) -> (f32, bool) {
    let requested = width / texel_world_size.max(shadow_area::MIN_TEXEL_WORLD_SIZE);
    let clamped = requested > max_texels;
    (if clamped { max_texels } else { requested }, clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(light_index: u32) -> MirrorSlot {
        MirrorSlot {
            light_index,
            layer: 16 + light_index,
            texel_world_size: 0.01,
            depth_bias: 0.0,
            depth_span: 8.0,
            emitter_radius: 0.25,
        }
    }

    /// Evidence for "a frame without area slots is bit-for-bit unchanged": the
    /// shader multiplies the opaque lanes by this term, so the term has to be
    /// exactly `1.0`, not merely close to it.
    #[test]
    fn a_frame_without_a_slot_is_unshadowed_bit_for_bit() {
        let map = MirrorMap::flat(512, 1.0);
        let slots = [slot(0)];
        // No slot for this light at all — the count is zero, exactly like a
        // frame whose planner found nothing to fit.
        assert_eq!(visibility(7, &slots, 0, &map, [0.5, 0.5, 0.5]).to_bits(), 1.0f32.to_bits());
        // A slot exists, but the receiver is outside the emitter's slab, which
        // is the other documented way to fall back.
        assert_eq!(
            visibility(0, &slots, 1, &map, [1.5, 0.5, 0.5]).to_bits(),
            1.0f32.to_bits()
        );
        // The per-pixel budget refuses to shadow past its cap, and the product
        // `direct * 1.0` is the identity on every finite value the composite
        // can hold, so the multiply alone cannot move a pixel.
        assert!(SHADOW_AREA_PIXEL_BUDGET > 0);
        // The kernel radius is a literal in the WGSL, so pin the copy here.
        assert_eq!(SHADOW_PCF_RADIUS, 1);
        assert!(
            super::super::composite::SHADOW_SAMPLING_WGSL
                .contains("const SHADOW_PCF_RADIUS: i32 = 1;"),
            "the mirror's kernel radius must be the shader's"
        );
        for value in [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            1.0e-38,
            f32::MIN_POSITIVE,
            core::f32::consts::PI,
            -3.5e12,
            f32::MAX,
        ] {
            assert_eq!(
                (value * 1.0f32).to_bits(),
                value.to_bits(),
                "{value} must survive the unshadowed multiply bit for bit"
            );
        }
    }

    /// The penumbra is the CPU policy's, bit for bit, and it widens with the
    /// receiver: a contact shadow stays sharp and a distant one softens.
    ///
    /// "Bit for bit" is the claim, so the sweep includes the values that make a
    /// reordered expression diverge: a contact blocker, a blocker at the
    /// distance floor, a unit-radius emitter, non-finite inputs and negatives.
    /// The shader's own copy of the expression is pinned below by its literals,
    /// because a raw WGSL string cannot be executed here.
    #[test]
    fn the_penumbra_is_the_policy_bit_for_bit() {
        let blockers = [
            0.0f32,
            1.0e-6,
            1.0e-3,
            0.25,
            1.0,
            3.0,
            64.0,
            f32::NAN,
            f32::INFINITY,
            -1.0,
        ];
        let receivers = [
            0.0f32,
            1.0e-4,
            1.0e-3,
            0.3,
            1.0,
            4.0,
            16.0,
            1.0e6,
            f32::NAN,
            f32::NEG_INFINITY,
            -2.0,
        ];
        for radius in [0.0f32, 1.0e-6, 0.25, 1.0, 2.0, 1.0e9, f32::NAN, -0.5] {
            for blocker in blockers {
                for receiver in receivers {
                    let mirrored = penumbra_world(radius, blocker, receiver);
                    let policy = shadow_area::penumbra_width(radius, blocker, receiver);
                    assert_eq!(
                        mirrored.to_bits(),
                        policy.to_bits(),
                        "the shader's penumbra must be the CPU policy's, not a copy of it: \
                         radius={radius} blocker={blocker} receiver={receiver}"
                    );
                }
            }
        }
        // The literals the transcription shares with the policy: if either moves,
        // the shader's `SHADOW_AREA_MIN_*` constants must move with it.
        assert_eq!(shadow_area::MIN_BLOCKER_DISTANCE, 1.0e-3);
        assert_eq!(shadow_area::MIN_RECEIVER_DISTANCE, 1.0e-4);
        assert_eq!(shadow_area::MIN_TEXEL_WORLD_SIZE, 1.0e-9);
        let wgsl = super::super::composite::SHADOW_SAMPLING_WGSL;
        for literal in [
            "const SHADOW_AREA_MIN_BLOCKER_DISTANCE: f32 = 1.0e-3;",
            "const SHADOW_AREA_MIN_RECEIVER_DISTANCE: f32 = 1.0e-4;",
            "const SHADOW_AREA_MIN_TEXEL_WORLD_SIZE: f32 = 1.0e-9;",
            // The clamp must stay a `select` so the truncation is a named branch
            // the mirror can transcribe and the policy can report.
            "let penumbra_texels = select(requested_texels, max_texels, requested_texels > max_texels);",
            "let penumbra_world = shadow_area_penumbra_width(slot.emitter_radius, blocker, receiver);",
        ] {
            assert!(wgsl.contains(literal), "the shader lost `{literal}`");
        }
        // Monotone in the receiver at a fixed blocker, and zero at contact.
        let radius = 0.4f32;
        let blocker = 1.0f32;
        let mut previous = 0.0f32;
        for receiver in [1.5f32, 2.0, 4.0, 16.0] {
            let mirrored = penumbra_world(radius, blocker, receiver);
            assert!(
                mirrored > previous,
                "the penumbra must widen with the receiver: {mirrored} at {receiver}"
            );
            previous = mirrored;
        }
        // A receiver touching the blocker is a contact shadow, not a NaN.
        assert_eq!(
            penumbra_world(radius, blocker, blocker).to_bits(),
            0.0f32.to_bits()
        );
    }

    /// The texel conversion is the policy's, and its clamp is reported rather
    /// than folded into the width.
    #[test]
    fn the_penumbra_kernel_is_the_policy() {
        for (radius, blocker, receiver) in [
            (2.0f32, 2.0f32, 4.0f32),
            (2.0, 1.0, 4.0),
            (0.25, 1.0, 4.0),
            (2.0, 3.0, 4.0),
            (2.0, 4.0, 4.0),
            (0.0, 1.0, 4.0),
            (2.0, f32::NAN, 4.0),
        ] {
            for texel in [1.0e-9f32, 1.0e-6, 0.007_812_5, 0.031_25] {
                for cap in [0.5f32, 32.0, 512.0] {
                    let kernel =
                        shadow_area::penumbra_kernel(radius, blocker, receiver, texel, cap);
                    let (texels, clamped) = penumbra_kernel_texels(kernel.width, texel, cap);
                    assert_eq!(kernel.texels.to_bits(), texels.to_bits());
                    assert_eq!(kernel.clamped, clamped);
                    // The width itself is never clamped: a truncated kernel must
                    // not be able to rewrite the geometry it failed to express.
                    assert_eq!(
                        kernel.width.to_bits(),
                        shadow_area::penumbra_width(radius, blocker, receiver).to_bits()
                    );
                    assert!(kernel.texels <= cap);
                }
            }
        }
        // Contact: zero texels, and the clamp is not "true because 0 > 0".
        let contact = shadow_area::penumbra_kernel(2.0, 4.0, 4.0, 0.007_812_5, 512.0);
        assert_eq!(contact.width.to_bits(), 0.0f32.to_bits());
        assert_eq!(contact.texels.to_bits(), 0.0f32.to_bits());
        assert!(!contact.clamped);
        // A receiver far past the atlas: the clamp fires, says so, and the tap
        // count stays inside the budget rather than growing with the geometry.
        let wide = shadow_area::penumbra_kernel(2.0, 1.0e-3, 64.0, 0.007_812_5, 512.0);
        assert!(wide.clamped);
        assert_eq!(wide.texels.to_bits(), 512.0f32.to_bits());
        assert!(wide.width > 512.0 * 0.007_812_5);
    }

    /// The two kernels a pixel can run are the budget's two terms, and the
    /// budget is what `RenderFrameStats` reports.
    #[test]
    fn the_tap_budget_bounds_the_two_kernels() {
        assert_eq!(SHADOW_AREA_BLOCKER_TAPS, 8);
        assert_eq!(SHADOW_AREA_PCF_TAPS, 16);
        assert_eq!(
            SHADOW_AREA_TAP_BUDGET,
            SHADOW_AREA_PIXEL_BUDGET * (SHADOW_AREA_BLOCKER_TAPS + SHADOW_AREA_PCF_TAPS) as u32
        );
        // The penumbra kernel's taps must be the ones the shader loops over.
        let wgsl = super::super::composite::SHADOW_SAMPLING_WGSL;
        assert!(wgsl.contains("const SHADOW_AREA_PCF_TAPS: u32 = 16u;"));
        assert!(wgsl.contains("const SHADOW_AREA_BLOCKER_TAPS: u32 = 8u;"));
        assert!(wgsl.contains("return sum / f32(SHADOW_AREA_PCF_TAPS);"));
        // The budget has to be readable off a live frame, not just off the
        // constant: the per-pixel tap count is the only number that says what
        // the softness cost, and a frame that cannot report it cannot be tuned.
        let defaults = crate::stats::RenderFrameStats::default();
        assert_eq!(
            defaults.area_shadow_tap_budget_per_pixel,
            SHADOW_AREA_TAP_BUDGET
        );
        assert_eq!(
            defaults.area_shadow_penumbra_clamp_texels.to_bits(),
            super::super::composite::SHADOW_AREA_MAX_PCF_TEXELS.to_bits()
        );
        let diagnostics = super::super::composite::ShadowDiagnostics::default();
        assert_eq!(diagnostics.area_taps_per_pixel, SHADOW_AREA_TAP_BUDGET);
        // One blocker search plus one penumbra kernel per shadowed light, so the
        // per-frame cost is the slot cap times that pair and never grows with
        // the lights a scene contains.
        assert_eq!(
            SHADOW_AREA_TAP_BUDGET,
            super::super::composite::SHADOW_AREA_PIXEL_BUDGET * 24
        );
    }

    /// A receiver on the emitter plane has no finite projection (the fit puts
    /// the near plane `far / 64` away), and the emitter itself must never
    /// shadow its own surface: the degenerate case has to answer "unshadowed",
    /// not "black", which is also what keeps a mesh coplanar with the emitter
    /// off the shadow path.
    #[test]
    fn the_emitter_plane_never_shadows_its_own_receiver() {
        let slots = [slot(0)];
        let blocked = MirrorMap::flat(512, 0.0);
        for uv_depth in [
            [f32::NAN, 0.5, 0.5],
            [0.5, f32::INFINITY, 0.5],
            [0.5, 0.5, f32::NEG_INFINITY],
        ] {
            assert_eq!(
                visibility(0, &slots, 1, &blocked, uv_depth).to_bits(),
                1.0f32.to_bits(),
                "a degenerate projection must read as unshadowed: {uv_depth:?}"
            );
        }
        // The shader has the same guard; without it a non-finite uv slips past
        // the range test and the comparison reports an occlusion that is not
        // there.
        assert!(
            super::super::composite::SHADOW_SAMPLING_WGSL
                .contains("if (!finite(uv_depth.x) || !finite(uv_depth.y) || !finite(uv_depth.z))"),
            "the shader must reject a non-finite projection before it samples"
        );
    }

    /// A blocked neighbourhood reads as fully shadowed, a clear one as fully
    /// lit, and the boundary between them as something in between.
    #[test]
    fn a_fully_occluded_neighbourhood_is_dark_and_a_lit_one_is_clear() {
        let slots = [slot(0)];
        let uv_depth = [0.5, 0.5, 1.0];
        // Every texel stores the near plane: everything is in front of the
        // receiver, so the blocker search fills and the kernel goes to zero.
        let blocked = MirrorMap::flat(512, 0.0);
        assert_eq!(visibility(0, &slots, 1, &blocked, uv_depth).to_bits(), 0.0f32.to_bits());
        // Every texel stores the far plane: nothing is in front, which is the
        // shader's early return rather than a busy kernel.
        let clear = MirrorMap::flat(512, 1.0);
        assert_eq!(visibility(0, &slots, 1, &clear, uv_depth).to_bits(), 1.0f32.to_bits());
        // A straight edge through the neighbourhood lands strictly between the
        // two, which is what makes the penumbra a filter and not a step.
        // The receiver sits at mid-slab so the widened kernel straddles the
        // edge: a receiver at the far plane would land every tap past it and
        // read as clear, which is a property of the kernel, not of the edge.
        let edge = MirrorMap::split(512, 0.0, 1.0);
        let middle = visibility(0, &slots, 1, &edge, [0.5, 0.5, 0.5]);
        assert!(middle > 0.0 && middle < 1.0, "an edge must produce a penumbra, got {middle}");
    }

    /// The penumbra now spans metres, and the profile it draws is the geometric
    /// one instead of a step.
    ///
    /// The scene is the acceptance fixture: a 4x4 m area light 4 m above a
    /// receiver, a 2.4x2.4 m blocker 2 m above it. The blocker's silhouette in
    /// the area map sits where its own *depth* projects to the receiver plane —
    /// twice its distance from the axis — so its half width 1.2 m lands at 2.4 m
    /// on the map that covers 8 m at the receiver. In map units the map is 1024
    /// texels over 8 m, so 1 m is 0.125 uv and the silhouette is at uv 0.5 +- 0.3.
    ///
    /// `penumbra_width` for that scene is `2 * (4 - 2) / 2 = 2 m`, i.e. a 4 m
    /// wide transition centred on the silhouette: the ramp runs from 0.4 m to
    /// 4.4 m, which is exactly `(p - 0.4) / 4` across the middle. The old fixed
    /// 3x3 kernel covered 0.3 m, so this test is the mirror's half of "the
    /// bandwidth grows by an order of magnitude".
    #[test]
    fn the_area_profile_is_the_geometric_penumbra() {
        let far = 16.0f32;
        let near = far / SHADOW_AREA_DEPTH_RATIO;
        // The map's texel size at the far plane; the shader rescales it to the
        // receiver's distance, where it is 0.0078 m.
        let slot = MirrorSlot {
            light_index: 0,
            layer: 20,
            texel_world_size: 0.031_25,
            depth_bias: 0.0,
            depth_span: far,
            emitter_radius: 2.0,
        };
        let slots = [slot];
        // Perspective depth for a world distance, the inverse of `distance`.
        let depth_of = |d: f32| far * (1.0 - near / d) / (far - near);
        let blocker_depth = depth_of(2.0);
        let receiver_depth = depth_of(4.0);
        assert_eq!(distance(blocker_depth, near, far).to_bits(), 2.0f32.to_bits());
        assert_eq!(distance(receiver_depth, near, far).to_bits(), 4.0f32.to_bits());
        // The blocker band, both edges: uv 0.2 and 0.8 at the receiver plane.
        let map = MirrorMap::band(1024, 205, 819, blocker_depth, 1.0);
        // World x to the receiver's uv: the map covers -4..4 m there.
        let uv_for = |world_x: f32| 0.5 + world_x / 8.0;

        // Umbra: the kernel's whole disc is inside the silhouette, so the
        // visibility is exactly zero rather than merely dark.
        for world_x in [-0.2f32, 0.0, 0.2, 0.4] {
            let uv = uv_for(world_x);
            assert_eq!(
                visibility(0, &slots, 1, &map, [uv, 0.5, receiver_depth]).to_bits(),
                0.0f32.to_bits(),
                "the umbra must be exactly dark at x={world_x}"
            );
        }
        // Lit: the far side of the map has cleared the silhouette. It cannot
        // reach exactly 1.0 inside the map — the geometric ramp ends at 4.4 m
        // and the map's window ends at 4.0 m — so the last texels read ~0.95.
        // Past the window the receiver leaves the emitter's slab and the
        // shader's range guard returns exactly 1.0, which is the fallback test
        // 1 already covers.
        let near_edge = visibility(0, &slots, 1, &map, [1.0, 0.5, receiver_depth]);
        assert!(
            near_edge > 0.9,
            "the far side of the map must be nearly clear, got {near_edge}"
        );
        assert_eq!(
            visibility(0, &slots, 1, &map, [1.075, 0.5, receiver_depth]).to_bits(),
            1.0f32.to_bits(),
            "past the map's window the receiver must fall back to unshadowed"
        );

        // The ramp, in 0.1 m steps: monotone, and close to the analytic
        // `(x - 0.4) / 4` (the disc-vs-line difference is under 0.06 at every
        // point; the tap discretisation adds at most 1/16).
        let mut profile = Vec::new();
        let mut previous = 0.0f32;
        for step in 0..=44u32 {
            let world_x = step as f32 * 0.1;
            let uv = uv_for(world_x);
            let value = visibility(0, &slots, 1, &map, [uv, 0.5, receiver_depth]);
            assert!(
                value + 1.0e-6 >= previous,
                "the penumbra must be monotone in x: {value} after {previous} at x={world_x}"
            );
            if (1.0..=3.0).contains(&world_x) {
                let expected = (world_x - 0.4) / 4.0;
                // The disc-versus-line difference is under 0.06 and the sixteen
                // taps quantise to 1/16, so a point may sit up to ~0.19 off the
                // analytical ramp. The 50% crossing below is the tight anchor.
                assert!(
                    (value - expected).abs() < 0.2,
                    "the profile must be the geometric ramp at x={world_x}: {value} vs {expected}"
                );
            }
            profile.push((world_x, value));
            previous = value;
        }
        // The silhouette's own crossing: the ramp is centred on it, so the
        // half-way point is the geometry, not a fitted number.
        let crossing = profile
            .iter()
            .find(|(_, v)| *v >= 0.5)
            .map(|(x, _)| *x)
            .expect("the ramp must cross one half");
        assert!(
            (crossing - 2.4).abs() < 0.2,
            "the ramp must be centred on the silhouette at 2.4 m, crossed at {crossing}"
        );
        // Bandwidth: the span between the first and last sample inside the
        // transition. The geometric truth is 4 m; the old kernel managed 0.3 m.
        let first = profile.iter().find(|(_, v)| *v > 0.05).map(|(x, _)| *x);
        let last = profile.iter().rev().find(|(_, v)| *v < 0.95).map(|(x, _)| *x);
        let (first, last) = (first.expect("no soft edge"), last.expect("no soft edge"));
        let bandwidth = last - first;
        assert!(
            bandwidth > 2.5,
            "the penumbra must span metres, got {bandwidth} m ({first}..{last})"
        );
    }

    /// The kernel's frame is the emitter's outline: a square emitter stops
    /// filtering at its own half extent, and a frame turned by a quarter leaves
    /// only its thin axis across the edge.
    ///
    /// The scene is the acceptance fixture above, so the only difference between
    /// the profiles is the frame. [`MirrorKernel::disc`] is the isotropic kernel
    /// every slot used before the outline existed: it reaches the published 2 m
    /// radius, while a 1 m half extent must reach only 1 m and a `[2 m, 0.5 m]`
    /// outline must reach 0.5 m once it is turned across the edge.
    #[test]
    fn the_kernel_frame_is_the_outline_and_not_a_disc() {
        let far = 16.0f32;
        let near = far / SHADOW_AREA_DEPTH_RATIO;
        let slot = MirrorSlot {
            light_index: 0,
            layer: 20,
            texel_world_size: 0.031_25,
            depth_bias: 0.0,
            depth_span: far,
            emitter_radius: 2.0,
        };
        let slots = [slot];
        let depth_of = |d: f32| far * (1.0 - near / d) / (far - near);
        let map = MirrorMap::band(1024, 205, 819, depth_of(2.0), 1.0);
        let receiver_depth = depth_of(4.0);
        // The silhouette's own edge: the blocker's half width 1.2 m projects to
        // 2.4 m at the receiver, which the map covers as `-4..4 m` in `u`.
        let edge = 2.4f32;
        let at = |world_x: f32, kernel| {
            visibility_with_kernel(
                0,
                &slots,
                1,
                &map,
                [0.5 + world_x / 8.0, 0.5, receiver_depth],
                kernel,
            )
        };
        let rect = |half_extent: [f32; 2]| shadow_area::AreaLightShape {
            kind: shadow_area::AreaShapeKind::Rect,
            center: [0.0, 4.0, 0.0],
            normal: [0.0, -1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            half_extent,
            length: 0.0,
            tube_radius: 0.0,
        };

        // A one-metre square: the frame is a grid, and its scale is the outline
        // over the published radius — exactly one half on both axes.
        let square = shadow_area::penumbra_tap_frame(rect([1.0, 1.0]));
        assert_eq!(
            square.layout,
            TapLayout::Grid,
            "a rectangle is a grid of taps, not a disc"
        );
        let narrow = MirrorKernel::of(square, slot.emitter_radius, [1.0, 0.0]);
        assert_eq!(narrow.scale, [0.5, 0.5]);
        let disc = MirrorKernel::disc();
        // The filter stops at the outline: one metre past the silhouette the
        // square is fully clear and one metre inside it fully dark, while the
        // disc — which reaches twice as far — is still mid-ramp at both.
        assert_eq!(
            at(edge + 1.05, narrow).to_bits(),
            1.0f32.to_bits(),
            "a 1 m half extent must not filter 1.05 m past the silhouette"
        );
        assert_eq!(
            at(edge - 1.05, narrow).to_bits(),
            0.0f32.to_bits(),
            "a 1 m half extent must be fully dark 1.05 m inside the silhouette"
        );
        assert!(
            at(edge + 1.05, disc) < 0.95,
            "the disc must still be filtering where the square has cleared: {}",
            at(edge + 1.05, disc)
        );
        assert!(
            at(edge - 1.05, disc) > 0.05,
            "the disc must not be fully dark where the square is: {}",
            at(edge - 1.05, disc)
        );

        // A `[2 m, 0.5 m]` outline: along the edge it reaches 2 m, across it only
        // 0.5 m. Turning the frame by a quarter must swap which of the two the
        // profile sees, so the same receiver goes clear where the long axis had
        // it dark.
        let wide = shadow_area::penumbra_tap_frame(rect([2.0, 0.5]));
        let along = MirrorKernel::of(wide, slot.emitter_radius, [1.0, 0.0]);
        let turned = MirrorKernel::of(wide, slot.emitter_radius, [0.0, 1.0]);
        assert_eq!(along.scale, [1.0, 0.25]);
        assert_eq!(turned.scale, along.scale);
        assert!(
            at(edge + 0.6, along) < 0.75,
            "the long axis must still filter 0.6 m out: {}",
            at(edge + 0.6, along)
        );
        assert_eq!(
            at(edge + 0.6, turned).to_bits(),
            1.0f32.to_bits(),
            "turned across the edge the thin axis is 0.5 m and must have cleared"
        );
        assert!(
            at(edge - 1.4, along) > 0.0,
            "the long axis must reach 1.4 m inside the silhouette: {}",
            at(edge - 1.4, along)
        );
        assert_eq!(
            at(edge - 1.4, turned).to_bits(),
            0.0f32.to_bits(),
            "turned, the thin axis is only 0.5 m and the receiver sits in umbra"
        );
    }

    /// The penumbra's width still reaches the mirror through the radius alone,
    /// which is now the *scale*'s denominator rather than the whole kernel: the
    /// outline decides the shape, the published radius decides how much of the
    /// penumbra the frame spans. This test pins the radius half from both ends —
    /// the arch radius grows with the tube, and the mirrored kernel widens with
    /// that radius.
    #[test]
    fn a_capsule_reaches_the_mirror_through_its_radius() {
        let capsule = |tube_radius: f32| shadow_area::AreaLightShape {
            kind: shadow_area::AreaShapeKind::Capsule,
            center: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            right: [0.0, 0.0, 1.0],
            up: [0.0, 0.0, 1.0],
            half_extent: [0.0, 0.0],
            length: 2.0,
            tube_radius,
        };
        let thin = capsule(0.0)
            .orthonormal()
            .expect("a zero tube is the plain segment");
        let thick = capsule(1.0)
            .orthonormal()
            .expect("a one metre tube is well formed");
        assert!(
            thick.emitter_radius() > thin.emitter_radius(),
            "the tube must reach the radius: {} vs {}",
            thick.emitter_radius(),
            thin.emitter_radius()
        );
        // The kernel the mirror actually runs: blocker search disc and penumbra
        // width, both sized at the receiver from the radius alone.
        let far = 8.0f32;
        let near = far / SHADOW_AREA_DEPTH_RATIO;
        let receiver = 2.0f32;
        let blocker = 1.0f32;
        // 0.1 m texels at the far plane, i.e. 2.5 cm at this receiver: large
        // enough that neither width clamps, so the comparison is the width's.
        let texel_at_receiver = 0.1 * (receiver / far).max(1.0e-4);
        let texels = |radius: f32| {
            penumbra_kernel_texels(
                penumbra_world(radius, blocker, receiver),
                texel_at_receiver,
                SHADOW_AREA_MAX_PCF_TEXELS,
            )
            .0
        };
        assert!(
            texels(thick.emitter_radius()) > texels(thin.emitter_radius()),
            "a thicker tube must widen the PCF disc: {} vs {}",
            texels(thick.emitter_radius()),
            texels(thin.emitter_radius())
        );
        // And the radius is what the planner publishes into the slot, so the
        // mirror's `MirrorSlot` is the arch radius verbatim.
        let slot = MirrorSlot {
            emitter_radius: thick.emitter_radius(),
            ..slot(0)
        };
        assert_eq!(slot.emitter_radius.to_bits(), thick.emitter_radius().to_bits());
        assert!(near < receiver, "the receiver sits inside the slab");
    }

    /// Every way a projection can fail has to report the *neutral* element, not
    /// a hard shadow: a slot exists, but the uv handed in is not a sample point.
    /// The composite multiplies the opaque lanes by this term, so an
    /// unreachable projector that returned `0.0` would blacken a lit surface.
    #[test]
    fn a_non_finite_or_out_of_slab_projection_is_unshadowed_bit_for_bit() {
        let map = MirrorMap::flat(256, 0.5);
        let slots = [slot(0)];
        let unshadowed = 1.0f32.to_bits();
        for uv_depth in [
            [f32::NAN, 0.5, 0.5],
            [0.5, f32::NAN, 0.5],
            [0.5, 0.5, f32::NAN],
            [f32::INFINITY, 0.5, 0.5],
            [0.5, f32::NEG_INFINITY, 0.5],
            [-0.5, 0.5, 0.5],
            [0.5, 1.5, 0.5],
            [0.5, 0.5, -1.0],
            [0.5, 0.5, 2.0],
        ] {
            assert_eq!(
                visibility(0, &slots, 1, &map, uv_depth).to_bits(),
                unshadowed,
                "a failed projection must be exactly 1.0, not a hard shadow: {uv_depth:?}"
            );
        }
    }

    /// A point-like emitter still asked for a map, so the planner floored its
    /// radius and the kernel collapses onto the receiver's own texel. The result
    /// must be the single comparison — `0.0` or `1.0`, never a fractional
    /// average that would look like a soft edge that is not there.
    #[test]
    fn a_degenerate_emitter_keeps_a_hard_edge() {
        let map = MirrorMap::flat(256, 0.5);
        let light = MirrorSlot {
            emitter_radius: 0.0,
            ..slot(0)
        };
        let mut seen = [false; 2];
        // The flat map stores depth 0.5; sweeping the receiver's own depth past
        // that value crosses the comparison, so both outcomes must appear.
        for step in 0..32 {
            let uv = [0.5, 0.5, 0.2 + 0.02 * step as f32];
            let value = visibility(0, &[light], 1, &map, uv);
            assert!(
                value == 0.0 || value == 1.0,
                "a zero-radius emitter has no penumbra: {value} at {uv:?}"
            );
            seen[if value == 0.0 { 0 } else { 1 }] = true;
        }
        assert!(seen[0] && seen[1], "the sweep must straddle the hard edge");
    }
}
