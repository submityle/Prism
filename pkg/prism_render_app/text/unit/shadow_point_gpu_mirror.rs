// CPU mirror of the composite's point-cube sampling path.
//
// The GPU acceptance test in `shadow_point_gpu.rs` can only say "the receiver
// got darker", "the unoccluded frame is bit-identical" and "the azimuth sweep is
// continuous". This mirror repeats the arithmetic of the point path in
// [`crate::shadow::composite::SHADOW_SAMPLING_WGSL`] — the same slot lookup, the
// same range gate, the same face choice, the same slope-scaled bias and the same
// 3x3 comparison kernel over a nearest-filtered `LessEqual` sampler — so the
// *decisions* can be checked one at a time.
//
// What it deliberately does not re-derive: the fit. `fit_point` and
// `point_face_matrix` are the architecture crate's, and
// `the_fitted_matrix_reproduces_the_architecture_cube_projection` checks the
// matrix against `point_face_projection` instead of re-deriving either.
//
// Two properties are worth calling out because they are the reason this file
// exists rather than trusting the pixels:
//
// - **The face is a partition.** `a_receiver_on_the_ground_is_shadowed_on_every_azimuth`
//   fills all six faces with "everything occludes" and sweeps 24 azimuths around
//   the light. A face that is missing, mistranscribed, or gated away by a uv
//   epsilon turns that azimuth back into `1.0`, which no amount of "the receiver
//   got darker" would catch.
// - **Rejection happens before the read.** The map counts texel fetches, so "a
//   light with no cube touches nothing" is a property of the schedule rather
//   than of the returned number.

use super::composite::{
    SHADOW_CUBE_FACES, SHADOW_POINT_LAYER_BASE, SHADOW_POINT_PCF_RADIUS, SHADOW_POINT_PCF_TAPS,
};
use prism_math::{Mat4, Vec3};
use prism_render_architecture::lighting::shadow_point::{
    point_face_projection, point_hardware_depth, point_near_plane, CubeFace,
};

/// One point cube, reduced to the fields the sampling path reads.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MirrorPointSlot {
    /// Composite light-table index that owns this cube.
    light_index: u32,
    /// Atlas layer of the cube's `+X` face; the other five follow it.
    layer_base: u32,
    /// Far plane, which is the light's reach.
    far: f32,
    /// World size of one texel on a face at the far plane.
    texel_world_size: f32,
    /// Normalised-depth bias, slope-scaled at sample time like the cascades'.
    depth_bias: f32,
    /// World-space offset along the receiver's normal.
    normal_bias: f32,
}

impl MirrorPointSlot {
    /// The shader's `slot.near()`.
    fn near(self) -> f32 {
        point_near_plane(self.far)
    }

    /// `slot.layer_base + face`, the shader's only layer arithmetic.
    fn layer_of(self, face: u32) -> u32 {
        self.layer_base + face
    }
}

/// One punctual light, reduced to the fields the point path reads.
#[derive(Clone, Copy, Debug)]
struct MirrorLight {
    position: Vec3,
    /// `intensity_spot_scale.w`; non-zero means "a spot light, no cube".
    spot_scale: f32,
    /// `position_range.w`; zero means unbounded.
    range: f32,
}

/// The six-face depth atlas with the real atlas' addressing mode
/// (`ClampToEdge`) and the sampler's filters (`Nearest`, `LessEqual`).
///
/// Faces get their own slab of `resolution * resolution` texels so that reading
/// the wrong face is a *different* answer rather than the same answer.
struct MirrorMap {
    resolution: u32,
    data: Vec<f32>,
    reads: core::cell::Cell<u32>,
}

impl MirrorMap {
    fn new(resolution: u32) -> Self {
        Self {
            resolution,
            data: alloc::vec![f32::INFINITY; (resolution * resolution) as usize * SHADOW_CUBE_FACES],
            reads: core::cell::Cell::new(0),
        }
    }

    /// Writes one face from a closure over the face's uv grid.
    fn fill_face<F: Fn(u32, u32) -> f32>(&mut self, face: u32, values: F) {
        assert!((face as usize) < SHADOW_CUBE_FACES);
        let base = face as usize * (self.resolution * self.resolution) as usize;
        for y in 0..self.resolution {
            for x in 0..self.resolution {
                let index = base + (y * self.resolution + x) as usize;
                self.data[index] = values(x, y);
            }
        }
    }

    /// The texel a `textureSampleCompareLevel` with nearest filters fetches from
    /// `face`.
    fn compare(&self, face: u32, uv: [f32; 2], depth: f32) -> f32 {
        self.reads.set(self.reads.get() + 1);
        assert!(
            (face as usize) < SHADOW_CUBE_FACES,
            "face {face} is not in the cube"
        );
        let x = (uv[0] * self.resolution as f32).floor();
        let y = (uv[1] * self.resolution as f32).floor();
        let max = self.resolution as f32 - 1.0;
        let x = x.clamp(0.0, max) as usize;
        let y = y.clamp(0.0, max) as usize;
        let base = face as usize * (self.resolution * self.resolution) as usize;
        let stored = self.data[base + y * self.resolution as usize + x];
        // `CompareFunction::LessEqual`: the reference passes when it is not
        // further from the light than what was rendered.
        if depth <= stored {
            1.0
        } else {
            0.0
        }
    }
}

/// The shader's `shadow_project`, including the y flip.
fn project(world_position: Vec3, view_proj: Mat4) -> [f32; 3] {
    let clip = view_proj * world_position.extend(1.0);
    let inverse_w = 1.0 / clip.w;
    let ndc = clip.truncate() * inverse_w;
    [ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z]
}

/// The shader's `shadow_point_face`: the largest absolute component wins, and
/// ties go to the earlier face in `CubeFace::ALL` order.
fn face_of(offset: Vec3) -> u32 {
    let magnitude = offset.abs();
    if magnitude.x >= magnitude.y && magnitude.x >= magnitude.z {
        return if offset.x < 0.0 {
            CubeFace::NegativeX.index() as u32
        } else {
            CubeFace::PositiveX.index() as u32
        };
    }
    if magnitude.y >= magnitude.z {
        return if offset.y < 0.0 {
            CubeFace::NegativeY.index() as u32
        } else {
            CubeFace::PositiveY.index() as u32
        };
    }
    if offset.z < 0.0 {
        CubeFace::NegativeZ.index() as u32
    } else {
        CubeFace::PositiveZ.index() as u32
    }
}

/// The shader's slope-scaled bias:
/// `depth = uv_depth.z - depth_bias * (1 + slope)`.
fn biased_depth(slot: MirrorPointSlot, uv_depth_z: f32, ndotl: f32) -> f32 {
    let ndotl = ndotl.clamp(0.0, 1.0);
    let slope = (1.0 - ndotl * ndotl).max(0.0).sqrt() / ndotl.max(0.15);
    uv_depth_z - slot.depth_bias * (1.0 + slope)
}

/// The gates and the 3x3 kernel with the face *forced*, so a test can drive the
/// projection out of a face's square without the face choice hiding it.
fn visibility_with_face(
    slot: MirrorPointSlot,
    light: MirrorLight,
    world_position: Vec3,
    normal: Vec3,
    face: u32,
    matrices: &[Mat4; SHADOW_CUBE_FACES],
    map: &MirrorMap,
) -> (f32, u32) {
    let before = map.reads.get();
    let to_light = light.position - world_position;
    let distance_squared = to_light.dot(to_light);
    if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
        return (1.0, 0);
    }
    let to_light_direction = to_light * distance_squared.sqrt().recip();
    if light.range > 0.0 && distance_squared >= light.range * light.range {
        return (1.0, 0);
    }
    let offset_position = world_position + normal * slot.normal_bias;
    let uv_depth = project(offset_position, matrices[face as usize]);
    if uv_depth.iter().any(|value| *value < 0.0 || *value > 1.0) {
        return (1.0, map.reads.get() - before);
    }
    let ndotl = normal.dot(to_light_direction);
    let depth = biased_depth(slot, uv_depth[2], ndotl);
    let texel = 1.0 / (map.resolution.max(1) as f32);
    let mut sum = 0.0;
    for y in -SHADOW_POINT_PCF_RADIUS..=SHADOW_POINT_PCF_RADIUS {
        for x in -SHADOW_POINT_PCF_RADIUS..=SHADOW_POINT_PCF_RADIUS {
            let uv = [
                uv_depth[0] + x as f32 * texel,
                uv_depth[1] + y as f32 * texel,
            ];
            sum += map.compare(face, uv, depth);
        }
    }
    (sum / SHADOW_POINT_PCF_TAPS as f32, map.reads.get() - before)
}

/// The whole entry point: the spot gate, the slot lookup, the range gate, the
/// face choice, then [`visibility_with_face`]. Returns the visibility and the
/// number of texel reads it cost.
fn visibility(
    slots: &[MirrorPointSlot],
    light_index: u32,
    light: MirrorLight,
    world_position: Vec3,
    normal: Vec3,
    matrices: &[Mat4; SHADOW_CUBE_FACES],
    map: &MirrorMap,
) -> (f32, u32) {
    if light.spot_scale != 0.0 {
        return (1.0, 0);
    }
    let Some(slot) = slots.iter().find(|slot| slot.light_index == light_index) else {
        return (1.0, 0);
    };
    let slot = *slot;
    let to_light = light.position - world_position;
    let distance_squared = to_light.dot(to_light);
    if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
        return (1.0, 0);
    }
    if light.range > 0.0 && distance_squared >= light.range * light.range {
        return (1.0, 0);
    }
    let offset_position = world_position + normal * slot.normal_bias;
    // The face is chosen from the *biased* receiver, which is what keeps the uv
    // square a partition instead of leaving a bias-wide lit strip on every seam.
    let face = face_of(offset_position - light.position);
    visibility_with_face(slot, light, world_position, normal, face, matrices, map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::composite::{ShadowFramePolicy, ShadowPointLight};
    use prism_math::ops::{cos, sin};

    const RESOLUTION: u32 = 64;

    fn point_light(range: f32) -> ShadowPointLight {
        ShadowPointLight::new(Vec3::new(0.0, 5.0, 0.0), range, 1.0)
    }

    /// Plans one cube through the production planner and hands back the six
    /// face matrices, the slot and the light the mirror samples with.
    fn fitted(
        light: MirrorLight,
        resolution: u32,
    ) -> (
        [Mat4; SHADOW_CUBE_FACES],
        MirrorPointSlot,
        crate::shadow::ShadowFramePlan,
    ) {
        let plan = ShadowFramePolicy {
            config: crate::shadow::CascadeConfig {
                resolution,
                ..Default::default()
            },
            ..Default::default()
        }
        .plan_with_punctuals(
            Vec3::new(0.0, 5.0, 6.0),
            &[],
            &[],
            &[],
            &[ShadowPointLight::new(
                light.position,
                light.range,
                1.0,
            )],
        );
        assert_eq!(plan.uniforms.point_slot_count(), 1);
        let slot = *plan
            .uniforms
            .point_slot(0)
            .expect("the point light must own a cube");
        let mut matrices = [Mat4::IDENTITY; SHADOW_CUBE_FACES];
        for (face, matrix) in matrices.iter_mut().enumerate() {
            let base = (slot.layer_base as usize + face) * 16;
            let mut columns = [0.0_f32; 16];
            columns.copy_from_slice(&plan.matrices[base..base + 16]);
            *matrix = Mat4::from_cols_array(&columns);
        }
        (
            matrices,
            MirrorPointSlot {
                light_index: slot.light_index,
                layer_base: slot.layer_base,
                far: slot.far,
                texel_world_size: slot.texel_world_size,
                depth_bias: slot.depth_bias,
                normal_bias: slot.normal_bias,
            },
            plan,
        )
    }

    #[test]
    fn the_face_choice_matches_the_architecture_cube_face() {
        // Every canonical axis, every edge, every corner and a spread of interior
        // directions: the shader's chain has to agree with `CubeFace::of_direction`
        // on all of them, including the ties it breaks by order.
        let mut directions = Vec::new();
        for axis in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ] {
            directions.push(axis);
        }
        for value in [1.0_f32, -1.0, 0.5, -0.5, 0.25] {
            for other in [1.0_f32, -1.0, 0.5] {
                directions.push(Vec3::new(value, other, 0.0));
                directions.push(Vec3::new(0.0, value, other));
                directions.push(Vec3::new(value, 0.0, other));
                directions.push(Vec3::new(value, other, other));
            }
        }
        for direction in directions {
            let expected = CubeFace::of_direction(direction.to_array())
                .expect("a non-zero direction has a face")
                .index();
            assert_eq!(
                face_of(direction) as usize,
                expected,
                "face of {direction:?} disagrees with CubeFace::of_direction"
            );
        }
        // The six faces sit in `CubeFace::ALL` order, which is what the shader's
        // `layer_base + face` arithmetic assumes.
        assert_eq!(face_of(Vec3::X), CubeFace::PositiveX.index() as u32);
        assert_eq!(face_of(Vec3::NEG_Y), CubeFace::NegativeY.index() as u32);
        assert_eq!(face_of(Vec3::Z), CubeFace::PositiveZ.index() as u32);
        for (index, face) in CubeFace::ALL.into_iter().enumerate() {
            assert_eq!(face.index(), index);
        }
    }

    #[test]
    fn the_fitted_matrix_reproduces_the_architecture_cube_projection() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 0.0,
        };
        let (matrices, slot, plan) = fitted(light, RESOLUTION);
        assert!(slot.far > 0.0 && slot.far.is_finite());
        // The six matrices are distinct: a cube whose faces shared a projection
        // would still "shadow" a receiver, just from the wrong side.
        for left in 0..SHADOW_CUBE_FACES {
            for right in left + 1..SHADOW_CUBE_FACES {
                assert_ne!(
                    matrices[left].to_cols_array(),
                    matrices[right].to_cols_array(),
                    "faces {left} and {right} share a projection"
                );
            }
        }
        assert_eq!(
            plan.layer_count,
            SHADOW_POINT_LAYER_BASE + SHADOW_CUBE_FACES as u32
        );
        let mut checked = 0_u32;
        for face in CubeFace::ALL {
            let forward = Vec3::from_array(face.forward());
            let right = Vec3::from_array(face.right());
            let up = Vec3::from_array(face.up());
            for du in [-0.3_f32, 0.0, 0.3] {
                for dv in [-0.3_f32, 0.0, 0.3] {
                    // Two metres from the emitter along the face axis, offset
                    // inside the face's square. Two, not one: the cube's near
                    // plane is `far / 64` and the reference projection rejects a
                    // point at or behind it, so a one-metre probe would sit
                    // exactly on the near plane.
                    let point = light.position + forward * 2.0 + right * du + up * dv;
                    let reference = point_face_projection(
                        light.position.to_array(),
                        point.to_array(),
                        slot.far,
                    )
                    .expect("an interior point projects");
                    assert_eq!(reference.face, face);
                    let projected = project(point, matrices[face.index()]);
                    assert!(
                        (projected[0] - reference.uv[0]).abs() < 1.0e-5,
                        "{} face uv.x {} vs reference {}",
                        face.index(),
                        projected[0],
                        reference.uv[0]
                    );
                    assert!(
                        (projected[1] - reference.uv[1]).abs() < 1.0e-5,
                        "{} face uv.y {} vs reference {}",
                        face.index(),
                        projected[1],
                        reference.uv[1]
                    );
                    // The reference hands back a *linear* normalised depth, the
                    // matrix hands back the hardware (hyperbolic) one that the
                    // depth array actually stores, so the expectation has to go
                    // through the same conversion the architecture module exports.
                    let expected_depth = point_hardware_depth(reference.axis_distance, slot.far);
                    assert!(
                        (projected[2] - expected_depth).abs() < 1.0e-5,
                        "{} face depth {} vs hardware {} (linear {})",
                        face.index(),
                        projected[2],
                        expected_depth,
                        reference.depth
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, (SHADOW_CUBE_FACES * 9) as u32);
    }

    #[test]
    fn a_receiver_on_every_azimuth_around_the_light_is_shadowed() {
        // The whole point of the cube: twenty-four positions around the emitter at
        // one radius, sampled twice — once in the horizontal plane through the
        // emitter and once in the vertical plane through it. All six faces are
        // filled with "every texel is in front of the receiver", so any azimuth
        // that comes back unshadowed is a hole: a missing face, a mistranscribed
        // matrix, or a uv gate that rejects the seam.
        //
        // The ring has to pass *through* the emitter. A ground-plane ring cannot
        // do this job: from an emitter five metres up, every ground point is
        // closer to the -Y pole than to any side face (`|y|` dominates), so the
        // whole ring lives in one face and a missing side face would go unseen.
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 0.0,
        };
        let (matrices, slot, _plan) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        for face in 0..SHADOW_CUBE_FACES as u32 {
            map.fill_face(face, |_, _| 0.0);
        }
        // Far enough out that the biased receiver still out-depths its own bias:
        // the normal offset pulls the sample `normal_bias` towards the emitter, and
        // a receiver whose biased depth falls below `depth_bias` would be pushed
        // *in front* of a stored `0.0` and read back as lit.
        let radius = 16.0_f32;
        let biased_radius = radius - slot.normal_bias;
        let biased_depth = (biased_radius - slot.near()) / (slot.far - slot.near());
        assert!(
            biased_depth > slot.depth_bias * 2.0,
            "the ring at {radius} m is too close for a {}-wide bias: depth {biased_depth}",
            slot.depth_bias
        );
        let mut faces_seen = Vec::new();
        let mut previous: Option<f32> = None;
        let mut first: Option<f32> = None;
        for ring in 0..2 {
            for step in 0..24 {
                let azimuth = step as f32 * (core::f32::consts::TAU / 24.0);
                // Ring 0 crosses the four side seams; ring 1 crosses the +X/-X and
                // +Y/-Y seams. Together they touch all twelve cube edges.
                let offset = if ring == 0 {
                    Vec3::new(radius * cos(azimuth), 0.0, radius * sin(azimuth))
                } else {
                    Vec3::new(radius * cos(azimuth), radius * sin(azimuth), 0.0)
                };
                let receiver = light.position + offset;
                let (value, reads) = visibility(
                    &[slot],
                    0,
                    light,
                    receiver,
                    -offset.normalize(),
                    &matrices,
                    &map,
                );
                assert_eq!(
                    value, 0.0,
                    "ring {ring} azimuth {step} ({} deg) came back unshadowed with an occluded cube",
                    step as f32 * 15.0
                );
                assert_eq!(reads, SHADOW_POINT_PCF_TAPS as u32);
                // Not one azimuth may jump back to "lit": the face boundary is
                // where a missing or mistranscribed face shows up.
                let face = face_of(offset);
                if !faces_seen.contains(&face) {
                    faces_seen.push(face);
                }
                // Continuity across the seam: neighbouring azimuths sample the same
                // occluder, so their visibility may differ only by the PCF
                // quantisation, never by a full step.
                if let Some(previous) = previous {
                    assert!(
                        (value - previous).abs() <= 0.15,
                        "ring {ring} azimuth {step} jumps from {previous} to {value}"
                    );
                }
                previous = Some(value);
                first.get_or_insert(value);
            }
        }
        assert_eq!(first, Some(0.0));
        // The sweep has to cross *every* face, otherwise it is not testing the
        // partition.
        faces_seen.sort_unstable();
        assert_eq!(
            faces_seen,
            (0..SHADOW_CUBE_FACES as u32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_receiver_past_the_range_never_reads_the_map() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 8.0,
        };
        let (matrices, slot, _plan) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        for face in 0..SHADOW_CUBE_FACES as u32 {
            map.fill_face(face, |_, _| 0.0);
        }
        // Inside the window: the occluded cube wins.
        let inside = Vec3::new(0.0, 5.0 - 7.9, 0.0);
        let (value, reads) = visibility(&[slot], 0, light, inside, Vec3::Y, &matrices, &map);
        assert_eq!(value, 0.0);
        assert_eq!(reads, SHADOW_POINT_PCF_TAPS as u32);
        // Past it: the light delivers nothing there, so the map must not be read
        // even though the depth image would happily report occlusion.
        let outside = Vec3::new(0.0, 5.0 - 8.1, 0.0);
        let before = map.reads.get();
        let (value, reads) = visibility(&[slot], 0, light, outside, Vec3::Y, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
        assert_eq!(map.reads.get(), before, "the map must not be touched");
    }

    #[test]
    fn a_light_with_no_cube_and_a_spot_light_never_read_the_map() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 0.0,
        };
        let (matrices, slot, _plan) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        for face in 0..SHADOW_CUBE_FACES as u32 {
            map.fill_face(face, |_, _| 0.0);
        }
        let receiver = Vec3::new(0.0, 0.0, 0.0);
        // No slot: the planner refused the cube (no caster, or the fit failed).
        let (value, reads) = visibility(&[], 0, light, receiver, Vec3::Y, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
        // A spot light owns a cone and no cube; the point path must hand it back
        // so the two arms cannot both claim one light.
        let spot = MirrorLight {
            spot_scale: 4.0,
            ..light
        };
        let (value, reads) = visibility(&[slot], 0, spot, receiver, Vec3::Y, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
        // A cube owned by another light index is not this light's cube.
        let (value, reads) = visibility(&[slot], 3, light, receiver, Vec3::Y, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
    }

    #[test]
    fn a_receiver_behind_the_face_or_outside_it_never_reads_the_map() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 0.0,
        };
        let (matrices, slot, _plan) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        for face in 0..SHADOW_CUBE_FACES as u32 {
            map.fill_face(face, |_, _| 0.0);
        }
        let positive_x = CubeFace::PositiveX.index() as u32;
        // Behind the face's near plane: closer to the emitter than `far / 64`.
        let near = slot.near();
        let behind = Vec3::new(
            light.position.x + near * 0.5,
            light.position.y,
            light.position.z,
        );
        let projected = project(behind, matrices[positive_x as usize]);
        assert!(projected[2] < 0.0, "a receiver inside the near plane clips");
        let (value, reads) =
            visibility_with_face(slot, light, behind, Vec3::Y, positive_x, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
        // Past the far plane along the face axis.
        let past = Vec3::new(
            light.position.x + slot.far * 2.0,
            light.position.y,
            light.position.z,
        );
        let (value, reads) =
            visibility_with_face(slot, light, past, Vec3::Y, positive_x, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
        // Inside the depth range but far off the face's axis: outside the square,
        // which is the gate that would hide a mistranscribed matrix.
        // Two metres along the axis, so the depth is strictly inside the near/far
        // window instead of sitting on the near plane (which the depth gate rejects
        // for the *other* reason, and would make this assert vacuous).
        let sideways = Vec3::new(
            light.position.x + 2.0,
            light.position.y + 5.0,
            light.position.z,
        );
        let projected = project(sideways, matrices[positive_x as usize]);
        assert!(
            projected[2] > 0.0 && projected[2] < 1.0,
            "the depth is in range"
        );
        assert!(
            projected[0] > 1.0 || projected[1] > 1.0,
            "the uv is outside the square"
        );
        let (value, reads) =
            visibility_with_face(slot, light, sideways, Vec3::Y, positive_x, &matrices, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
    }

    #[test]
    fn the_bias_grows_as_the_receiver_turns_away_from_the_light() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 0.0,
        };
        let (_matrices, slot, _plan) = fitted(light, RESOLUTION);
        assert!(slot.depth_bias > 0.0);
        // Face-on: exactly one bias.
        let face_on = biased_depth(slot, 0.9, 1.0);
        assert!((0.9 - face_on - slot.depth_bias).abs() <= slot.depth_bias * 1.0e-6);
        // Turning away can only add bias, never remove it, and the sequence is
        // monotone until the 0.15 floor takes over.
        let mut previous = 0.9 - face_on;
        for step in 0..12 {
            let ndotl = 1.0 - step as f32 * 0.07;
            let bias = 0.9 - biased_depth(slot, 0.9, ndotl);
            assert!(
                bias >= previous - 1.0e-6,
                "bias fell from {previous} to {bias} at ndotl {ndotl}"
            );
            previous = bias;
        }
        // The floor keeps a grazing receiver's slope finite instead of dividing by
        // a vanishing cosine.
        let grazing = 0.9 - biased_depth(slot, 0.9, 0.0);
        assert!(grazing.is_finite());
        assert!(
            grazing < 0.9,
            "the bias must stay smaller than the normalised depth range"
        );
    }

    #[test]
    fn the_kernel_averages_nine_comparisons_under_a_nearest_sampler() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 0.0,
        };
        let (matrices, slot, _plan) = fitted(light, RESOLUTION);
        let receiver = Vec3::new(0.0, 0.0, 0.0);
        let face = face_of(receiver - light.position);
        // The receiver is *below* the emitter, so it belongs to the -Y face.
        assert_eq!(face, CubeFace::NegativeY.index() as u32);
        // Everything in front: fully shadowed.
        let mut occluded = MirrorMap::new(RESOLUTION);
        for index in 0..SHADOW_CUBE_FACES as u32 {
            occluded.fill_face(index, |_, _| 0.0);
        }
        let (value, reads) = visibility(&[slot], 0, light, receiver, Vec3::Y, &matrices, &occluded);
        assert_eq!(value, 0.0);
        assert_eq!(reads, SHADOW_POINT_PCF_TAPS as u32);
        // Nothing in front: fully lit, and still nine taps.
        let mut empty = MirrorMap::new(RESOLUTION);
        for index in 0..SHADOW_CUBE_FACES as u32 {
            empty.fill_face(index, |_, _| 1.0);
        }
        let (value, reads) = visibility(&[slot], 0, light, receiver, Vec3::Y, &matrices, &empty);
        assert_eq!(value, 1.0);
        assert_eq!(reads, SHADOW_POINT_PCF_TAPS as u32);
        // A tap that was never rendered stores `INFINITY` and passes, which is the
        // depth array's own initial value and the reason a cleared layer cannot
        // shadow anything.
        let cleared = MirrorMap::new(RESOLUTION);
        let (value, _reads) = visibility(&[slot], 0, light, receiver, Vec3::Y, &matrices, &cleared);
        assert_eq!(value, 1.0);
        // Partial coverage: two of nine corners occluded averages to 7/9, which is
        // the sub-texel transition the penumbra-free point map still has.
        let mut partial = MirrorMap::new(RESOLUTION);
        for index in 0..SHADOW_CUBE_FACES as u32 {
            partial.fill_face(index, |_, _| 1.0);
        }
        // Texel coordinates, not offsets: the receiver lands on the face's centre
        // texel, so the occluded texel has to be `resolution / 2` — writing the
        // corner at `(0, 0)` would leave every tap in the kernel lit.
        let centre = RESOLUTION / 2;
        partial.fill_face(face, |x, y| {
            if y == centre && (x == centre || x == centre + 1) {
                0.0
            } else {
                1.0
            }
        });
        let (value, _reads) = visibility(&[slot], 0, light, receiver, Vec3::Y, &matrices, &partial);
        let expected = 7.0 / SHADOW_POINT_PCF_TAPS as f32;
        assert!(
            (value - expected).abs() < 1.0e-6,
            "two occluded taps of nine must average to {expected}: {value}"
        );
    }

    #[test]
    fn the_six_faces_own_six_consecutive_layers() {
        let light = MirrorLight {
            position: Vec3::new(0.0, 5.0, 0.0),
            spot_scale: 0.0,
            range: 12.0,
        };
        let (_matrices, slot, plan) = fitted(light, RESOLUTION);
        assert_eq!(slot.layer_base, SHADOW_POINT_LAYER_BASE);
        assert_eq!(slot.layer_base, 32);
        for face in 0..SHADOW_CUBE_FACES as u32 {
            assert_eq!(slot.layer_of(face), SHADOW_POINT_LAYER_BASE + face);
            assert!(
                plan.layer_occupied(slot.layer_of(face)),
                "face {face} owns no layer, so its caster pass would not run"
            );
        }
        assert_eq!(
            plan.layer_count,
            SHADOW_POINT_LAYER_BASE + SHADOW_CUBE_FACES as u32
        );
        assert_eq!(plan.uniforms.point_slot_count(), 1);
        assert_eq!(plan.layer_mask.count_ones(), SHADOW_CUBE_FACES as u32);
        assert_eq!(plan.occupied_layer_count(), SHADOW_CUBE_FACES as u32);
        for ordinal in 0..SHADOW_CUBE_FACES as u32 {
            assert_eq!(
                plan.occupied_layer(ordinal),
                Some(SHADOW_POINT_LAYER_BASE + ordinal)
            );
        }
        // The diagnostics separate "there is a point light" from "it was
        // projected" and from "it was refused".
        let diagnostics = crate::shadow::ShadowDiagnostics::from_plan(&plan);
        assert_eq!(diagnostics.point_slots, 1);
        assert_eq!(diagnostics.point_layers, SHADOW_CUBE_FACES as u32);
        assert_eq!(diagnostics.point_refused, 0);
        assert!(diagnostics.summary().contains("point_slots=1"));
        assert!(diagnostics.summary().contains("point_layers=6"));
        assert!(diagnostics.summary().contains("point_refused=0"));
    }

    #[test]
    fn a_spot_and_a_point_share_the_reserve_without_overlapping() {
        let plan = ShadowFramePolicy {
            config: crate::shadow::CascadeConfig {
                resolution: RESOLUTION,
                ..Default::default()
            },
            ..Default::default()
        }
        .plan_with_punctuals(
            Vec3::new(0.0, 5.0, 6.0),
            &[],
            &[crate::shadow::ShadowSpotLight::new(
                Vec3::new(0.0, 5.0, 0.0),
                Vec3::NEG_Y,
                // `cos_outer = -spot_offset / spot_scale`: 5 / -4 gives 0.8, a
                // finite 36-degree cone. The obvious 4 / -4 pair gives exactly 1.0,
                // a zero-width cone, which `ShadowSpotLight::new` refuses.
                5.0,
                -4.0,
                12.0,
                1.0,
            )
            .expect("a finite cone fits")],
            &[],
            &[point_light(12.0)],
        );
        assert_eq!(plan.uniforms.spot_slot_count(), 1);
        assert_eq!(plan.uniforms.point_slot_count(), 1);
        assert_eq!(
            plan.uniforms.spot_slot(0).expect("a spot").layer,
            crate::shadow::SHADOW_SPOT_LAYER_BASE
        );
        assert_eq!(
            plan.uniforms.point_slot(0).expect("a point").layer_base,
            SHADOW_POINT_LAYER_BASE
        );
        assert_eq!(
            plan.layer_count,
            SHADOW_POINT_LAYER_BASE + SHADOW_CUBE_FACES as u32
        );
        // One spot layer plus the six cube layers; there is no directional light in
        // this frame, so the cascade layers are all unoccupied.
        assert_eq!(plan.layer_mask.count_ones(), 1 + SHADOW_CUBE_FACES as u32);
        // One slot each: the two reserves cannot steal from each other because
        // they are addressed by different bases.
        let diagnostics = crate::shadow::ShadowDiagnostics::from_plan(&plan);
        assert_eq!(diagnostics.spot_slots, 1);
        assert_eq!(diagnostics.point_slots, 1);
    }

    #[test]
    fn a_frame_without_a_point_light_publishes_no_cube() {
        // The CPU half of the bit-identity invariant: with no point light the
        // uniform block's cube reserve is disabled, no point layer is occupied,
        // and the layer count is exactly what the cascades asked for — so the
        // composite's point path returns 1.0 before it looks at anything and the
        // frame cannot change.
        let plan = ShadowFramePolicy {
            config: crate::shadow::CascadeConfig {
                resolution: RESOLUTION,
                ..Default::default()
            },
            ..Default::default()
        }
        .plan(
            Vec3::new(0.0, 5.0, 6.0),
            &[crate::shadow::ShadowDirectional {
                direction_to_light: Vec3::Y,
                cast_shadows: true,
            }],
        );
        assert_eq!(plan.uniforms.point_slot_count(), 0);
        assert_eq!(plan.point_candidates, 0);
        for slot in plan.uniforms.points {
            assert_eq!(slot.enabled, 0.0);
        }
        assert_eq!(plan.layer_count, crate::shadow::CASCADE_COUNT as u32);
        for layer in SHADOW_POINT_LAYER_BASE..SHADOW_POINT_LAYER_BASE + SHADOW_CUBE_FACES as u32 {
            assert!(!plan.layer_occupied(layer));
        }
        let diagnostics = crate::shadow::ShadowDiagnostics::from_plan(&plan);
        assert_eq!(diagnostics.point_slots, 0);
        assert_eq!(diagnostics.point_layers, 0);
        assert_eq!(diagnostics.point_refused, 0);
    }

    #[test]
    fn a_refused_point_light_is_reported_rather_than_silently_dropped() {
        // A light that asks for a cube but cannot be fitted must show up as
        // `point_refused` instead of looking like "no point light". The lever is a
        // non-finite position, not a zero resolution: a zero resolution refuses the
        // whole frame before the point scan ever runs, so it would report zero
        // candidates and this assertion would be vacuous.
        let plan = ShadowFramePolicy {
            config: crate::shadow::CascadeConfig {
                resolution: RESOLUTION,
                ..Default::default()
            },
            ..Default::default()
        }
        .plan_with_punctuals(
            Vec3::new(0.0, 5.0, 6.0),
            &[],
            &[],
            &[],
            &[ShadowPointLight::new(
                Vec3::new(f32::NAN, 5.0, 0.0),
                12.0,
                1.0,
            )],
        );
        assert_eq!(plan.uniforms.point_slot_count(), 0);
        assert_eq!(plan.point_candidates, 1);
        let diagnostics = crate::shadow::ShadowDiagnostics::from_plan(&plan);
        assert_eq!(diagnostics.point_slots, 0);
        assert_eq!(diagnostics.point_candidates, 1);
        assert_eq!(diagnostics.point_refused, 1);
        assert!(
            diagnostics.summary().contains("point_refused=1"),
            "the summary must name the refusal: {}",
            diagnostics.summary()
        );
    }
}
