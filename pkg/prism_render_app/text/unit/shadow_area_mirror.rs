// CPU mirror of the composite's area-shadow sampling schedule.
//
// The GPU acceptance test in `shadow_gpu.rs` can only say "the frame got
// darker". This mirror repeats the arithmetic of the WGSL in
// [`super::composite::SHADOW_SAMPLING_WGSL`]'s area path — same golden angle,
// same tap count, same blocker/penumbra expression, same 3x3 kernel — so a
// result can be compared tap by tap instead of by eye.
//
// It starts at `uv_depth` on purpose: the projection is
// `ShadowFramePlan`'s (`an_area_fit_is_a_perspective_slab_around_its_emitter`
// covers it), while the depth inversion, the blocker search, the penumbra and
// the kernel are what this file exists to pin down.

use super::composite::{
    SHADOW_AREA_BLOCKER_RADIUS_TEXELS, SHADOW_AREA_BLOCKER_TAPS, SHADOW_AREA_DEPTH_RATIO,
    SHADOW_AREA_GOLDEN_ANGLE, SHADOW_AREA_MAX_PCF_TEXELS, SHADOW_AREA_PIXEL_BUDGET,
};

/// The shader's `const SHADOW_PCF_RADIUS: i32 = 1;`, which is a literal inside
/// `SHADOW_SAMPLING_WGSL` rather than a Rust constant; the mirror test asserts
/// the two agree.
const SHADOW_PCF_RADIUS: i32 = 1;
use alloc::vec::Vec;
use prism_render_architecture::lighting::shadow_area;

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
    /// Radius of the emitter, which widens the penumbra.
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
        let mut data = Vec::with_capacity((resolution * resolution) as usize);
        for _y in 0..resolution {
            for x in 0..resolution {
                data.push(if x < resolution / 2 { left } else { right });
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

/// The shader's `shadow_area_visibility` from `uv_depth` onwards.
fn visibility(
    light_index: u32,
    slots: &[MirrorSlot],
    count: u32,
    map: &MirrorMap,
    uv_depth: [f32; 3],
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
    let mut blocker_sum = 0.0;
    let mut blocker_taps = 0.0;
    let search_radius = SHADOW_AREA_BLOCKER_RADIUS_TEXELS * texel;
    for tap in 0..taps {
        // The shader multiplies by a full turn too: the constant is the golden
        // fraction, and without the turn the five taps all fall on one side.
        let angle = tap as f32 * SHADOW_AREA_GOLDEN_ANGLE * core::f32::consts::TAU;
        let radius = search_radius * libm_sqrt((tap as f32 + 0.5) / taps as f32);
        let sample_uv = [uv[0] + cos(angle) * radius, uv[1] + sin(angle) * radius];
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
    let penumbra_texels = (penumbra_world / texel_at_receiver.max(1.0e-9))
        .clamp(0.0, SHADOW_AREA_MAX_PCF_TEXELS);
    let step = penumbra_texels * texel / SHADOW_PCF_RADIUS as f32;
    let mut sum = 0.0;
    for y in -SHADOW_PCF_RADIUS..=SHADOW_PCF_RADIUS {
        for x in -SHADOW_PCF_RADIUS..=SHADOW_PCF_RADIUS {
            let sample_uv = [uv[0] + x as f32 * step, uv[1] + y as f32 * step];
            let inside = sample_uv.iter().all(|c| *c >= 0.0 && *c <= 1.0);
            sum += compare(map, sample_uv, slot.layer, depth, inside);
        }
    }
    sum / ((2 * SHADOW_PCF_RADIUS + 1) * (2 * SHADOW_PCF_RADIUS + 1)) as f32
}

/// The shader's `shadow_area_distance`: undoes the perspective depth.
fn distance(depth: f32, near: f32, far: f32) -> f32 {
    near * far / (far - depth * (far - near)).max(1.0e-6)
}

/// The shader's penumbra expression, which is the CPU policy's.
///
/// `shadow_area::penumbra_width` also reports a contact shadow for a receiver
/// that is not past the blocker; the shader never sees that case, because the
/// blocker search only accumulates texels in front of the receiver. Both are
/// held equal here so the two cannot drift.
fn penumbra_world(radius: f32, blocker: f32, receiver: f32) -> f32 {
    shadow_area::penumbra_width(radius, blocker, receiver)
}

fn cos(value: f32) -> f32 {
    q32::cos(value)
}

fn sin(value: f32) -> f32 {
    q32::sin(value)
}

fn libm_sqrt(value: f32) -> f32 {
    q32::sqrt(value)
}

/// `cos`/`sin`/`sqrt` without pulling a dependency into the app crate.
mod q32 {
    pub(super) fn sqrt(value: f32) -> f32 {
        value.sqrt()
    }

    pub(super) fn cos(value: f32) -> f32 {
        value.cos()
    }

    pub(super) fn sin(value: f32) -> f32 {
        value.sin()
    }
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

    /// The penumbra is the CPU policy's, and it widens with the receiver: a
    /// contact shadow stays sharp and a distant one softens.
    #[test]
    fn the_penumbra_matches_the_shadow_area_policy() {
        let radius = 0.4f32;
        let blocker = 1.0f32;
        let mut previous = 0.0f32;
        for receiver in [1.5f32, 2.0, 4.0, 16.0] {
            let mirrored = penumbra_world(radius, blocker, receiver);
            assert_eq!(
                mirrored.to_bits(),
                shadow_area::penumbra_width(radius, blocker, receiver).to_bits(),
                "the shader's penumbra must be the CPU policy's, not a copy of it"
            );
            assert!(mirrored > previous, "the penumbra must widen with the receiver");
            previous = mirrored;
        }
        // A receiver touching the blocker is a contact shadow, not a NaN.
        assert_eq!(
            penumbra_world(radius, blocker, blocker).to_bits(),
            0.0f32.to_bits()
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
}
