//! `CPU` bake of the cosine-convolved environment used by the reflection
//! channel's multiple-scattering term.
//!
//! The composite reflection term needs `E(N)/π` at the shading normal — the
//! environment convolved with the clamped cosine lobe. The reference path
//! computes it one direction at a time in
//! `recipe_backend::PrefilteredEnvironmentCube::cosine_irradiance_over_pi`
//! (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:138`), which
//! is private and therefore unusable from a `GPU` pass per pixel.
//!
//! [`IrradianceCube::project`] evaluates *the same sum* on a small cube once per
//! environment revision, so the shader can read it with one filtered cube
//! sample. The loop order, the solid-angle weight `(1 + u² + v²)^(-3/2)`, the
//! `max(0, N·direction)` clamp, and the final `1 / weight_sum` rescale follow
//! the reference expression for expression: the reason to bake on the `CPU`
//! rather than in a `GPU` prefilter pass is that the `D1` gate must compare the
//! shader against the *same* texels the oracle integrated, not against a second
//! filter-width decision.
//!
//! # Cost
//!
//! The bake is `O(edge² · source_edge²)`; at the production `16²` output and a
//! `32²` source that is ~9.4M fused multiply-adds, run once per environment
//! revision outside the frame graph. Callers choose the source resolution, and
//! the `D1` test must hand the oracle the *same* faces it handed [`project`],
//! otherwise the two sides integrate different radiance.
//!
//! # Sampling
//!
//! [`IrradianceCube::sample`] bilinearly filters inside one face, clamping taps
//! at the face border. The irradiance lobe is smooth and the cube is small, so
//! the residual seam error sits far below the gate tolerance; the shader's
//! hardware cube filter is seam-aware, which is why the `D1` comparison loosens
//! only for pixels whose reflection or normal direction lands near a face seam.

use core::fmt;

/// A baked cosine-convolved environment cube, one RGB radiance value per texel.
///
/// Faces are row-major with `edge * edge` texels each, matching the cube face
/// layout of `recipe_backend::cube_face_direction` (`+X, -X, +Y, -Y, +Z, -Z`
/// with `u` right and `v` down).
#[derive(Clone, Debug, PartialEq)]
pub struct IrradianceCube {
    /// Face edge in texels.
    edge: u32,
    /// Six row-major faces of `edge * edge` RGB texels.
    faces: [Vec<[f32; 3]>; 6],
}

/// Why an environment upload or bake was rejected.
///
/// The reflection provider fails closed: a rejected environment leaves the
/// shader's `REFLECTION_FLAG_ENVIRONMENT` bit clear, so the reflection channel
/// returns zero instead of 0-sampling a partially written cube.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvironmentUploadError {
    /// The face edge is zero, or `edge²` does not fit in a `usize`.
    InvalidEdge {
        /// The rejected edge.
        edge: u32,
    },
    /// A cube face holds the wrong number of texels.
    FaceLength {
        /// Face index in `0..6`.
        face: usize,
        /// Texels the edge requires.
        expected: usize,
        /// Texels supplied.
        actual: usize,
    },
    /// A source texel holds a non-finite radiance value.
    NonFiniteRadiance {
        /// Face index in `0..6`.
        face: usize,
        /// Row-major texel index inside the face.
        index: usize,
    },
    /// A source texel holds a negative radiance value.
    NegativeRadiance {
        /// Face index in `0..6`.
        face: usize,
        /// Row-major texel index inside the face.
        index: usize,
    },
}

impl fmt::Display for EnvironmentUploadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEdge { edge } => {
                write!(formatter, "irradiance cube face edge {edge} is not usable")
            }
            Self::FaceLength {
                face,
                expected,
                actual,
            } => write!(
                formatter,
                "irradiance cube face {face} holds {actual} texels, expected {expected}"
            ),
            Self::NonFiniteRadiance { face, index } => write!(
                formatter,
                "environment face {face} texel {index} is not finite"
            ),
            Self::NegativeRadiance { face, index } => write!(
                formatter,
                "environment face {face} texel {index} is negative"
            ),
        }
    }
}

impl IrradianceCube {
    /// Face edge in texels.
    #[must_use]
    pub const fn edge(&self) -> u32 {
        self.edge
    }

    /// The six row-major faces, in `+X, -X, +Y, -Y, +Z, -Z` order.
    #[must_use]
    pub const fn faces(&self) -> &[Vec<[f32; 3]>; 6] {
        &self.faces
    }

    /// An all-zero cube of the given edge, used before the first environment
    /// upload.
    ///
    /// The `D2` zero-energy case reads this cube; it is a valid allocation, so
    /// the bind group never needs a placeholder texture.
    pub fn zero(edge: u32) -> Result<Self, EnvironmentUploadError> {
        let texel_count = checked_texel_count(edge)?;
        Ok(Self {
            edge,
            faces: core::array::from_fn(|_| vec![[0.0; 3]; texel_count]),
        })
    }

    /// Bakes the cosine convolution of `source` onto a cube of edge `edge`.
    ///
    /// `source` holds the prefiltered radiance faces at `source_edge`, in the
    /// same `+X, -X, +Y, -Y, +Z, -Z` row-major order. Every source texel must be
    /// finite and non-negative, mirroring
    /// `PrefilteredEnvironmentCube::new`
    /// (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:92`): the
    /// bake must never turn an invalid environment into a plausible-looking
    /// irradiance.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentUploadError`] when an edge is unusable, a face has
    /// the wrong texel count, or a source texel is not a finite non-negative
    /// radiance.
    pub fn project(
        edge: u32,
        source_edge: u32,
        source: &[Vec<[f32; 3]>; 6],
    ) -> Result<Self, EnvironmentUploadError> {
        let texel_count = checked_texel_count(edge)?;
        let source_texel_count = checked_texel_count(source_edge)?;
        for (face, texels) in source.iter().enumerate() {
            if texels.len() != source_texel_count {
                return Err(EnvironmentUploadError::FaceLength {
                    face,
                    expected: source_texel_count,
                    actual: texels.len(),
                });
            }
            for (index, texel) in texels.iter().enumerate() {
                if texel.iter().any(|value| !value.is_finite()) {
                    return Err(EnvironmentUploadError::NonFiniteRadiance { face, index });
                }
                if texel.iter().any(|value| *value < 0.0) {
                    return Err(EnvironmentUploadError::NegativeRadiance { face, index });
                }
            }
        }
        let samples = source_samples(source_edge, source_texel_count, source);
        let mut faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[0.0; 3]; texel_count]);
        for (face, texels) in faces.iter_mut().enumerate() {
            for y in 0..edge {
                for x in 0..edge {
                    let u = 2.0 * (x as f32 + 0.5) / edge as f32 - 1.0;
                    let v = 2.0 * (y as f32 + 0.5) / edge as f32 - 1.0;
                    let normal = normalize(cube_face_direction(face, u, v));
                    texels[y as usize * edge as usize + x as usize] =
                        convolve_cosine(&samples, normal);
                }
            }
        }
        Ok(Self { edge, faces })
    }

    /// Fetches one texel, saturating out-of-range coordinates to the face edge.
    #[must_use]
    pub fn texel(&self, face: usize, x: u32, y: u32) -> [f32; 3] {
        let edge = self.edge;
        let cx = x.min(edge.saturating_sub(1)) as usize;
        let cy = y.min(edge.saturating_sub(1)) as usize;
        self.faces[face][cy * edge as usize + cx]
    }

    /// Bilinearly samples the baked irradiance along `normal`.
    ///
    /// The normal is normalized; a zero or non-finite normal yields zero. Taps
    /// clamp at the face border (see the module note on seams).
    #[must_use]
    pub fn sample(&self, normal: [f32; 3]) -> [f32; 3] {
        let direction = normalize(normal);
        if direction == [0.0; 3] {
            return [0.0; 3];
        }
        let (face, u, v) = cube_direction_uv(direction);
        let edge = self.edge as f32;
        let position_x = u * edge - 0.5;
        let position_y = v * edge - 0.5;
        let base_x = position_x.floor();
        let base_y = position_y.floor();
        let fraction_x = position_x - base_x;
        let fraction_y = position_y - base_y;
        let ix = base_x as i64;
        let iy = base_y as i64;
        let texel = |x: i64, y: i64| {
            self.texel(
                face,
                u32::try_from(x.max(0)).unwrap_or(u32::MAX),
                u32::try_from(y.max(0)).unwrap_or(u32::MAX),
            )
        };
        let texel00 = texel(ix, iy);
        let texel10 = texel(ix + 1, iy);
        let texel01 = texel(ix, iy + 1);
        let texel11 = texel(ix + 1, iy + 1);
        let mut result = [0.0; 3];
        for channel in 0..3 {
            result[channel] = bilerp(
                texel00[channel],
                texel10[channel],
                texel01[channel],
                texel11[channel],
                fraction_x,
                fraction_y,
            );
        }
        result
    }
}

/// One precomputed source texel: direction, solid angle, and radiance.
#[derive(Clone, Copy, Debug)]
struct SourceSample {
    /// Normalized texel-center direction.
    direction: [f32; 3],
    /// Cube-map texel solid angle, `(1 + u² + v²)^(-3/2)`.
    solid_angle: f32,
    /// Radiance of the texel.
    radiance: [f32; 3],
}

/// Precomputes the direction and solid angle of every source texel.
///
/// The oracle recomputes these inside its per-normal loop; hoisting them out
/// cannot change any value (the expressions are identical and independent of
/// the normal) and removes a `sqrt` per output texel.
fn source_samples(
    source_edge: u32,
    source_texel_count: usize,
    source: &[Vec<[f32; 3]>; 6],
) -> Vec<SourceSample> {
    let mut samples = Vec::with_capacity(6 * source_texel_count);
    for (face, texels) in source.iter().enumerate() {
        for y in 0..source_edge {
            for x in 0..source_edge {
                let u = 2.0 * (x as f32 + 0.5) / source_edge as f32 - 1.0;
                let v = 2.0 * (y as f32 + 0.5) / source_edge as f32 - 1.0;
                // Cube-map texel solid angle is proportional to
                // (1 + u² + v²)^(-3/2); common texel-area factors cancel.
                let base = 1.0 + u * u + v * v;
                let root = base.sqrt();
                samples.push(SourceSample {
                    direction: normalize(cube_face_direction(face, u, v)),
                    solid_angle: 1.0 / (base * root),
                    radiance: texels[y as usize * source_edge as usize + x as usize],
                });
            }
        }
    }
    samples
}

/// Accumulates `Σ L·max(0, N·dir)·solid_angle / Σ max(0, N·dir)·solid_angle`.
///
/// This is `cosine_irradiance_over_pi` with the per-texel direction and solid
/// angle hoisted out; the accumulation order (face, then row, then column)
/// matches the reference so the result is bit-comparable.
fn convolve_cosine(samples: &[SourceSample], normal: [f32; 3]) -> [f32; 3] {
    let mut sum = [0.0_f32; 3];
    let mut weight_sum = 0.0_f32;
    for sample in samples {
        let cosine = dot(normal, sample.direction).max(0.0);
        let weight = cosine * sample.solid_angle;
        sum[0] += sample.radiance[0] * weight;
        sum[1] += sample.radiance[1] * weight;
        sum[2] += sample.radiance[2] * weight;
        weight_sum += weight;
    }
    if weight_sum > 0.0 {
        let inverse = 1.0 / weight_sum;
        [sum[0] * inverse, sum[1] * inverse, sum[2] * inverse]
    } else {
        [0.0; 3]
    }
}

/// Validates a face edge and returns its texel count.
fn checked_texel_count(edge: u32) -> Result<usize, EnvironmentUploadError> {
    let texel_count = edge
        .checked_mul(edge)
        .ok_or(EnvironmentUploadError::InvalidEdge { edge })?;
    if edge == 0 {
        return Err(EnvironmentUploadError::InvalidEdge { edge });
    }
    Ok(texel_count as usize)
}

/// Cube face direction for normalized face coordinates, `+X, -X, +Y, -Y, +Z, -Z`.
///
/// Identical to `recipe_backend::cube_face_direction`
/// (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:525`), which
/// is the `D3D`/hardware cube convention the renderer uploads with.
fn cube_face_direction(face: usize, u: f32, v: f32) -> [f32; 3] {
    match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    }
}

/// Inverse of [`cube_face_direction`]: face index and face coordinates in `0..=1`.
///
/// Identical to `recipe_backend::cube_direction_uv`
/// (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:536`).
fn cube_direction_uv(direction: [f32; 3]) -> (usize, f32, f32) {
    let ax = direction[0].abs();
    let ay = direction[1].abs();
    let az = direction[2].abs();
    let (face, sc, tc, major) = if ax >= ay && ax >= az {
        if direction[0] >= 0.0 {
            (0, -direction[2], -direction[1], ax)
        } else {
            (1, direction[2], -direction[1], ax)
        }
    } else if ay >= az {
        if direction[1] >= 0.0 {
            (2, direction[0], direction[2], ay)
        } else {
            (3, direction[0], -direction[2], ay)
        }
    } else if direction[2] >= 0.0 {
        (4, direction[0], -direction[1], az)
    } else {
        (5, -direction[0], -direction[1], az)
    };
    (face, (sc / major + 1.0) * 0.5, (tc / major + 1.0) * 0.5)
}

/// Normalizes a vector, mapping non-finite or degenerate input to zero.
///
/// Identical to `recipe_backend::normalize3`
/// (`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:493`).
fn normalize(value: [f32; 3]) -> [f32; 3] {
    let length_squared = dot(value, value);
    if !length_squared.is_finite() || length_squared <= f32::MIN_POSITIVE {
        [0.0; 3]
    } else {
        let inverse = 1.0 / length_squared.sqrt();
        [value[0] * inverse, value[1] * inverse, value[2] * inverse]
    }
}

/// Dot product of two `[f32; 3]` vectors.
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Separable bilinear blend, matching `env_brdf_split_sum::bilerp`.
fn bilerp(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
    let bottom = v00 + (v10 - v00) * tx;
    let top = v01 + (v11 - v01) * tx;
    bottom + (top - bottom) * ty
}
