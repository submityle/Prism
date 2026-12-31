//! Point-light (cube) shadows: face policy, projection, and a CPU reference.
//!
//! Punctual emitters are delta lights: a point light has no area, so its shadow
//! has a hard edge and its occluders have to be rendered from the light's own
//! position. A single perspective map cannot do that — a point light shines in
//! every direction — so the standard representation is a cube: six 90° faces
//! around the light, each one an ordinary perspective depth map.
//!
//! This module fixes the *policy* the GPU twin must reproduce bit-for-bit
//! wherever the maths is deterministic, and gives the CPU reference the
//! hardware results are validated against (evidence level D1 in
//! `docs/prism_lighting_gi_design_v21_aaa_zh.md` §15):
//!
//! 1. [`CubeFace::of_direction`] picks the face with the hardware convention
//!    (major axis wins, ties broken by a fixed order). The GPU must use the
//!    same table, otherwise a receiver near a cube edge samples the wrong face
//!    and the seam shows up as a lit line.
//! 2. [`point_face_projection`] maps a receiver into that face: image-space
//!    `uv` in `[0, 1]` and a `[0, 1]` depth, so the sampler compares depths
//!    without needing the projection matrix.
//! 3. [`point_shadow_bias`] is the depth bias the comparison needs. Cube faces
//!    have the worst case of any perspective map at the face corners, where the
//!    texel footprint grows by `sqrt(3)`, so the bias has to be slope-scaled
//!    rather than a constant.
//! 4. [`point_visibility_reference`] is the oracle: an exact ray/box test
//!    between the light and the receiver, with a world-space bias that mirrors
//!    the texel footprint so a self-intersection is not reported as a shadow.
//!
//! Everything here is a pure function of its inputs.

use super::shadow_area::{Occluder, ray_blocked};

/// Number of layers one point light needs in a shadow atlas.
///
/// One per cube face; a planner that hosts `n` point lights therefore spends
/// `6 * n` atlas layers.
pub const POINT_SHADOW_FACE_COUNT: usize = 6;

/// The near plane of a point-light face, as a fraction of its far plane.
///
/// `1/64` is the same ratio the area-shadow perspective fits use: it keeps
/// enough depth precision in front of the light for a light inside a lamp
/// fixture while pushing the near plane out of the receiver's own surface.
pub const POINT_SHADOW_NEAR_RATIO: f32 = 1.0 / 64.0;

/// Far plane used when a point light declares no finite range.
pub const POINT_SHADOW_DEFAULT_FAR: f32 = 64.0;

/// One face of a point light's cube.
///
/// The discriminants are the hardware layer order (`+X, -X, +Y, -Y, +Z, -Z`),
/// which is what [`Self::layer_offset`] turns into an atlas layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CubeFace {
    /// `+X`
    PositiveX,
    /// `-X`
    NegativeX,
    /// `+Y`
    PositiveY,
    /// `-Y`
    NegativeY,
    /// `+Z`
    PositiveZ,
    /// `-Z`
    NegativeZ,
}

impl CubeFace {
    /// Every face in atlas layer order.
    pub const ALL: [Self; POINT_SHADOW_FACE_COUNT] = [
        Self::PositiveX,
        Self::NegativeX,
        Self::PositiveY,
        Self::NegativeY,
        Self::PositiveZ,
        Self::NegativeZ,
    ];

    /// Layer offset within one point light's run of six layers.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::PositiveX => 0,
            Self::NegativeX => 1,
            Self::PositiveY => 2,
            Self::NegativeY => 3,
            Self::PositiveZ => 4,
            Self::NegativeZ => 5,
        }
    }

    /// Atlas layer of this face for the point light at `first_layer`.
    ///
    /// Saturating so a planner that runs out of layers reports a clamped layer
    /// instead of wrapping onto another light's face.
    #[must_use]
    pub const fn layer_offset(self, first_layer: usize) -> usize {
        first_layer.saturating_add(self.index())
    }

    /// Unit forward axis of the face (light space looks down this axis).
    #[must_use]
    pub const fn forward(self) -> [f32; 3] {
        match self {
            Self::PositiveX => [1.0, 0.0, 0.0],
            Self::NegativeX => [-1.0, 0.0, 0.0],
            Self::PositiveY => [0.0, 1.0, 0.0],
            Self::NegativeY => [0.0, -1.0, 0.0],
            Self::PositiveZ => [0.0, 0.0, 1.0],
            Self::NegativeZ => [0.0, 0.0, -1.0],
        }
    }

    /// Unit up axis of the face (hardware cube convention).
    #[must_use]
    pub const fn up(self) -> [f32; 3] {
        match self {
            Self::PositiveX | Self::NegativeX | Self::PositiveZ | Self::NegativeZ => {
                [0.0, -1.0, 0.0]
            }
            Self::PositiveY => [0.0, 0.0, 1.0],
            Self::NegativeY => [0.0, 0.0, -1.0],
        }
    }

    /// Right axis of the face: the view-space `+X` of a right-handed look-at
    /// that looks down [`Self::forward`] with [`Self::up`].
    ///
    /// That is `forward × up`, not `up × forward`: a right-handed camera looks
    /// down `-Z`, so its `+X` is the negation of the naive cross product. The
    /// sign is load-bearing — [`point_face_projection`] and
    /// [`point_face_matrix`] must agree or the shadow lands mirrored on the
    /// occluder — and the agreement is pinned by a test.
    #[must_use]
    pub fn right(self) -> [f32; 3] {
        let up = self.up();
        let forward = self.forward();
        [
            forward[1] * up[2] - forward[2] * up[1],
            forward[2] * up[0] - forward[0] * up[2],
            forward[0] * up[1] - forward[1] * up[0],
        ]
    }

    /// Face whose axis dominates `direction`.
    ///
    /// Ties are broken by the [`Self::ALL`] order, which keeps a receiver
    /// exactly on a cube edge from flickering between two faces as the camera
    /// moves. A zero or non-finite direction has no face.
    #[must_use]
    pub fn of_direction(direction: [f32; 3]) -> Option<Self> {
        if direction.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mut best = Self::PositiveX;
        let mut best_magnitude = f32::NEG_INFINITY;
        for face in Self::ALL {
            let forward = face.forward();
            let magnitude = direction[0] * forward[0]
                + direction[1] * forward[1]
                + direction[2] * forward[2];
            if magnitude > best_magnitude {
                best_magnitude = magnitude;
                best = face;
            }
        }
        if best_magnitude <= 0.0 {
            None
        } else {
            Some(best)
        }
    }
}

/// Receiver projected into one point-light face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointFaceProjection {
    /// Face the receiver landed on.
    pub face: CubeFace,
    /// Image-space coordinates in `[0, 1]`, `v` growing downward like a texture.
    pub uv: [f32; 2],
    /// Depth in `[0, 1]` between the fit's near and far planes.
    pub depth: f32,
    /// Distance from the light along the face axis.
    pub axis_distance: f32,
}

/// Near plane for a point light whose far plane is `far`.
#[must_use]
pub fn point_near_plane(far: f32) -> f32 {
    let far = if far.is_finite() && far > 0.0 {
        far
    } else {
        POINT_SHADOW_DEFAULT_FAR
    };
    (far * POINT_SHADOW_NEAR_RATIO).max(1.0e-3)
}

/// Far plane for a point or spot light with a declared range.
///
/// A non-positive or non-finite range means "no window": the light reaches the
/// default far plane instead of switching shadows off, because a range-less
/// emitter still lights the scene.
#[must_use]
pub fn punctual_far_plane(range: f32) -> f32 {
    if range.is_finite() && range > 0.0 {
        range
    } else {
        POINT_SHADOW_DEFAULT_FAR
    }
}

/// Spot cone cosines recovered from the shader's window parameters.
///
/// The direct-light shader evaluates a spot as
/// `cone = clamp(dot(axis, -to_light) * spot_scale + spot_offset, 0, 1)`, i.e. a
/// linear ramp from `1` at `cos(inner)` to `0` at `cos(outer)`. Inverting that
/// ramp gives the two cosines a shadow fit needs:
///
/// ```text
/// spot_scale  = 1 / (cos_inner - cos_outer)
/// spot_offset = -cos_outer / (cos_inner - cos_outer)
/// cos_inner   = (1 - spot_offset) / spot_scale
/// cos_outer   = -spot_offset / spot_scale
/// ```
///
/// Returns `(cos_inner, cos_outer)` with `cos_inner > cos_outer`. `None` when
/// the scale is zero (an omnidirectional point light), non-finite, or the pair
/// does not describe a cone — a fit built from a degenerate ramp would produce
/// a 0° or 180° frustum and silently unshadow the light.
#[must_use]
pub fn spot_cone_cosines(spot_scale: f32, spot_offset: f32) -> Option<(f32, f32)> {
    if !spot_scale.is_finite() || !spot_offset.is_finite() || spot_scale <= 0.0 {
        return None;
    }
    let cos_inner = ((1.0 - spot_offset) / spot_scale).clamp(-1.0, 1.0);
    let cos_outer = (-spot_offset / spot_scale).clamp(-1.0, 1.0);
    // For a positive scale the two are always `1 / scale` apart before the
    // clamp, so this guard is defensive: it exists so a future non-linear ramp
    // cannot slip through as a cone with no core.
    if cos_inner.is_nan() || cos_outer.is_nan() || cos_inner <= cos_outer {
        return None;
    }
    // A cone wider than the face frustum cannot be represented by one
    // perspective layer; the planner has to reject or split it rather than
    // render a map that covers less than the light.
    if cos_outer >= 1.0 {
        return None;
    }
    Some((cos_inner, cos_outer))
}

/// Projects `point` into the cube face that covers it.
///
/// Returns `None` when the point coincides with the light, when either input is
/// non-finite, or when the point is behind the face's near plane — a receiver
/// closer to the light than the near plane cannot be sampled from a depth map,
/// and silently clamping it would make the receiver self-shadow.
#[must_use]
pub fn point_face_projection(
    light_position: [f32; 3],
    point: [f32; 3],
    far: f32,
) -> Option<PointFaceProjection> {
    if light_position
        .iter()
        .chain(point.iter())
        .any(|value| !value.is_finite())
    {
        return None;
    }
    let offset = [
        point[0] - light_position[0],
        point[1] - light_position[1],
        point[2] - light_position[2],
    ];
    let face = CubeFace::of_direction(offset)?;
    let forward = face.forward();
    let axis_distance = offset[0] * forward[0] + offset[1] * forward[1] + offset[2] * forward[2];
    let near = point_near_plane(far);
    let far = if far.is_finite() && far > 0.0 {
        far
    } else {
        POINT_SHADOW_DEFAULT_FAR
    };
    if axis_distance <= near || axis_distance > far {
        return None;
    }
    let right = face.right();
    let up = face.up();
    let u = offset[0] * right[0] + offset[1] * right[1] + offset[2] * right[2];
    let v = offset[0] * up[0] + offset[1] * up[1] + offset[2] * up[2];
    Some(PointFaceProjection {
        face,
        uv: [
            0.5 + 0.5 * (u / axis_distance),
            0.5 - 0.5 * (v / axis_distance),
        ],
        depth: (axis_distance - near) / (far - near),
        axis_distance,
    })
}

/// Depth bias a cube-face comparison needs at `axis_distance`.
///
/// A perspective map's texel footprint grows with the distance and with the
/// slope of the receiver relative to the light, so the bias is
/// `texel_world * (1 + slope)` where `slope` is `tan(acos(cos_theta))` clamped
/// to a finite ceiling. `cos_theta` is the receiver's cosine against the face
/// axis; a receiver seen edge-on from the light needs the largest bias.
#[must_use]
pub fn point_shadow_bias(axis_distance: f32, texel_world: f32, cos_theta: f32) -> f32 {
    if !axis_distance.is_finite() || axis_distance <= 0.0 {
        return 0.0;
    }
    let texel_world = if texel_world.is_finite() && texel_world > 0.0 {
        texel_world
    } else {
        return 0.0;
    };
    let cos_theta = if cos_theta.is_finite() {
        cos_theta.abs().clamp(1.0e-3, 1.0)
    } else {
        1.0e-3
    };
    // `tan(acos(c)) == sqrt(1 - c^2) / c`; clamped so a grazing receiver cannot
    // ask for an unbounded bias, which would detach the contact shadow.
    let slope = ((1.0 - cos_theta * cos_theta).max(0.0)).sqrt() / cos_theta;
    let slope = slope.min(8.0);
    texel_world * (1.0 + slope)
}

/// CPU reference point-light visibility.
///
/// A point light is a delta emitter, so the exact answer is binary: the segment
/// from the light to the receiver is either blocked or not. The `bias` argument
/// is the world-space depth tolerance a shadow map would have at this receiver
/// (see [`point_shadow_bias`]): occluders closer to the receiver than `bias`
/// are treated as the receiver's own surface, which is exactly the error a
/// hardware comparison is allowed to make. Passing `0.0` gives the geometric
/// answer.
#[must_use]
pub fn point_visibility_reference(
    light_position: [f32; 3],
    surface_point: [f32; 3],
    occluders: &[Occluder],
    bias: f32,
) -> f32 {
    let offset = [
        surface_point[0] - light_position[0],
        surface_point[1] - light_position[1],
        surface_point[2] - light_position[2],
    ];
    let distance_squared =
        offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
    if !distance_squared.is_finite() || distance_squared <= 1.0e-12 {
        // The receiver sits on the light: nothing can block it and there is no
        // direction to trace.
        return 1.0;
    }
    let distance = distance_squared.sqrt();
    let direction = [
        offset[0] / distance,
        offset[1] / distance,
        offset[2] / distance,
    ];
    let bias = if bias.is_finite() && bias > 0.0 {
        bias.min(distance)
    } else {
        0.0
    };
    if ray_blocked(light_position, direction, distance - bias, occluders) {
        0.0
    } else {
        1.0
    }
}

/// Flattened `[f32; 16]` look-at * perspective matrix for one cube face.
///
/// The caster pass needs the same matrix the sampler inverts, so it is built
/// here once from the face table: `look_at_rh(eye, eye + forward, up)` followed
/// by a 90° perspective with `aspect = 1` and `near = point_near_plane(far)`.
/// The projection maps depth to `[0, 1]` (WebGPU/Metal), which is what the
/// composite's depth compare expects.
#[must_use]
pub fn point_face_matrix(light_position: [f32; 3], face: CubeFace, far: f32) -> [f32; 16] {
    let far = punctual_far_plane(far);
    let near = point_near_plane(far);
    let eye = prism_math::Vec3::new(light_position[0], light_position[1], light_position[2]);
    let forward = face.forward();
    let up = face.up();
    let target = eye + prism_math::Vec3::new(forward[0], forward[1], forward[2]);
    let view = prism_math::look_at_rh(
        eye,
        target,
        prism_math::Vec3::new(up[0], up[1], up[2]),
    );
    let projection =
        prism_math::perspective_rh(core::f32::consts::FRAC_PI_2, 1.0, near, far);
    (projection * view).to_cols_array()
}

/// Hardware depth a point at `axis_distance` gets in a face's map.
///
/// Inverse of [`point_linearize_depth`]; the pair exists so a sampler never
/// has to re-derive the near plane and drift from the caster's matrix.
#[must_use]
pub fn point_hardware_depth(axis_distance: f32, far: f32) -> f32 {
    let far = punctual_far_plane(far);
    let near = point_near_plane(far);
    if !axis_distance.is_finite() || axis_distance <= 0.0 {
        return 1.0;
    }
    // Right-handed [0, 1] perspective: z = far / (far - near) - far * near /
    // ((far - near) * d), which is `(d - near) / (far - near)` after the
    // perspective divide is undone.
    (far * (axis_distance - near)) / (axis_distance * (far - near))
}

/// Linear light-space distance from a sampled hardware depth.
#[must_use]
pub fn point_linearize_depth(hardware_depth: f32, far: f32) -> f32 {
    let far = punctual_far_plane(far);
    let near = point_near_plane(far);
    if !hardware_depth.is_finite() {
        return f32::INFINITY;
    }
    let denominator = far - hardware_depth * (far - near);
    if denominator.abs() <= 1.0e-9 {
        return f32::INFINITY;
    }
    (far * near) / denominator
}

#[cfg(test)]
#[path = "../../text/unit/shadow_point.rs"]
mod shadow_point_tests;
