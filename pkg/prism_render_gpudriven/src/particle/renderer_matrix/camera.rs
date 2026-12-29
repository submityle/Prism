//! Validated native camera data shared by particle cull and raster kernels.

/// Byte size of the WGSL Camera uniform (two matrices and six vec4s).
pub(super) const CAMERA_BYTES: u64 = 224;

/// A world-space camera using WebGPU clip depth `[0, 1]`.
///
/// `clip_from_world` already includes the view transform. It is never multiplied
/// by a camera transform again. The caller supplies the world-space camera
/// basis explicitly, so perspective, orthographic and off-axis projections do
/// not depend on a hidden handedness convention. Scene depth must use this same
/// projection and viewport; the HDR surface pipeline uses reversed Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleCamera {
    clip_from_world: [[f32; 4]; 4],
    world_from_clip: [[f32; 4]; 4],
    position: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
    viewport: [u32; 4],
    planes: [[f32; 4]; 6],
}

/// Invalid camera data is rejected before uniforms or GPU resources change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleCameraError {
    /// Matrices, pose or basis contain NaN or infinity.
    NonFinite,
    /// Matrix inversion failed or cannot be represented as finite f32 values.
    SingularProjection,
    /// The basis is not orthonormal (within 0.001).
    InvalidBasis,
    /// Viewport is empty, overflows, or cannot address pixel centers in f32.
    InvalidViewport,
    /// A degenerate clipping plane would reject the entire world.
    InvalidFrustum,
}

impl ParticleCamera {
    /// Constructs an immutable camera. Matrices are column-major, just like
    /// WGSL; all three basis vectors must be normalized world-space vectors.
    pub fn new(
        clip_from_world: [[f32; 4]; 4],
        position: [f32; 3],
        right: [f32; 3],
        up: [f32; 3],
        forward: [f32; 3],
        viewport: [u32; 4],
    ) -> Result<Self, ParticleCameraError> {
        if !clip_from_world
            .iter()
            .flatten()
            .chain(position.iter())
            .chain(right.iter())
            .chain(up.iter())
            .chain(forward.iter())
            .all(|value| value.is_finite())
        {
            return Err(ParticleCameraError::NonFinite);
        }
        let dot = |a: [f32; 3], b: [f32; 3]| {
            a.into_iter()
                .zip(b)
                .map(|(a, b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        if [right, up, forward]
            .into_iter()
            .any(|axis| (dot(axis, axis) - 1.0).abs() > 0.001)
            || dot(right, up).abs() > 0.001
            || dot(right, forward).abs() > 0.001
            || dot(up, forward).abs() > 0.001
        {
            return Err(ParticleCameraError::InvalidBasis);
        }
        if viewport[2] == 0
            || viewport[3] == 0
            || viewport[0]
                .checked_add(viewport[2])
                .is_none_or(|end| end > (1 << 23))
            || viewport[1]
                .checked_add(viewport[3])
                .is_none_or(|end| end > (1 << 23))
        {
            return Err(ParticleCameraError::InvalidViewport);
        }
        let world_from_clip = inverse(clip_from_world)?;
        let row = |r: usize| core::array::from_fn::<_, 4, _>(|c| f64::from(clip_from_world[c][r]));
        let x = row(0);
        let y = row(1);
        let z = row(2);
        let w = row(3);
        let raw = [
            core::array::from_fn(|i| w[i] + x[i]),
            core::array::from_fn(|i| w[i] - x[i]),
            core::array::from_fn(|i| w[i] + y[i]),
            core::array::from_fn(|i| w[i] - y[i]),
            z,
            core::array::from_fn(|i| w[i] - z[i]),
        ];
        let mut planes = [[0.0; 4]; 6];
        for (output, plane) in planes.iter_mut().zip(raw) {
            let norm = (plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]).sqrt();
            if norm == 0.0 {
                // Infinite-far projections have one always-accept plane.
                if plane[3] < 0.0 {
                    return Err(ParticleCameraError::InvalidFrustum);
                }
                *output = [0.0, 0.0, 0.0, 1.0];
            } else {
                *output = plane.map(|v| (v / norm) as f32);
                if !output.iter().all(|v| v.is_finite()) {
                    return Err(ParticleCameraError::InvalidFrustum);
                }
            }
        }
        Ok(Self {
            clip_from_world,
            world_from_clip,
            position,
            right,
            up,
            forward,
            viewport,
            planes,
        })
    }

    /// World-space origin used for distance culling and linear-depth sorting.
    pub const fn position(self) -> [f32; 3] {
        self.position
    }

    /// Framebuffer rectangle shared by projection, raster and reconstruction.
    pub const fn viewport(self) -> [u32; 4] {
        self.viewport
    }

    /// Normalized inward frustum planes, including nonrestricting infinite far.
    pub const fn planes(self) -> [[f32; 4]; 6] {
        self.planes
    }

    pub(super) fn bytes(camera: Option<Self>) -> [u8; CAMERA_BYTES as usize] {
        let identity =
            core::array::from_fn(|c| core::array::from_fn(|r| if c == r { 1.0 } else { 0.0 }));
        let fallback = Self {
            clip_from_world: identity,
            world_from_clip: identity,
            position: [0.0; 3],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            viewport: [0, 0, 1, 1],
            planes: [[0.0; 4]; 6],
        };
        let value = camera.unwrap_or(fallback);
        let mut words = [0_u32; 56];
        for (out, component) in words[..32].iter_mut().zip(
            value
                .clip_from_world
                .into_iter()
                .flatten()
                .chain(value.world_from_clip.into_iter().flatten()),
        ) {
            *out = component.to_bits();
        }
        for (index, vector) in [value.right, value.up, value.forward, value.position]
            .into_iter()
            .enumerate()
        {
            for (component, v) in vector.into_iter().enumerate() {
                words[32 + index * 4 + component] = v.to_bits();
            }
        }
        for (index, v) in value.viewport.into_iter().enumerate() {
            words[48 + index] = (v as f32).to_bits();
        }
        words[52] = u32::from(camera.is_some());
        let mut bytes = [0; CAMERA_BYTES as usize];
        for (out, word) in bytes.chunks_exact_mut(4).zip(words) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

// f64 pivoting avoids determinant underflow and debug-build inverse panics.
fn inverse(matrix: [[f32; 4]; 4]) -> Result<[[f32; 4]; 4], ParticleCameraError> {
    let mut rows = [[0_f64; 8]; 4];
    for (r, row) in rows.iter_mut().enumerate() {
        for c in 0..4 {
            row[c] = f64::from(matrix[c][r]);
        }
        row[r + 4] = 1.0;
    }
    for c in 0..4 {
        let pivot = (c..4)
            .max_by(|a, b| rows[*a][c].abs().total_cmp(&rows[*b][c].abs()))
            .unwrap();
        rows.swap(c, pivot);
        let divisor = rows[c][c];
        if divisor == 0.0 {
            return Err(ParticleCameraError::SingularProjection);
        }
        for value in &mut rows[c] {
            *value /= divisor;
        }
        for r in 0..4 {
            if r == c {
                continue;
            }
            let factor = rows[r][c];
            for i in 0..8 {
                rows[r][i] -= rows[c][i] * factor;
            }
        }
    }
    let result = core::array::from_fn(|c| core::array::from_fn(|r| rows[r][c + 4] as f32));
    if result.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ParticleCameraError::SingularProjection);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(matrix: [[f32; 4]; 4]) -> Result<ParticleCamera, ParticleCameraError> {
        ParticleCamera::new(
            matrix,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [12, 8, 640, 480],
        )
    }

    #[test]
    fn infinite_reversed_projection_has_normalized_planes_and_roundtrips() {
        let matrix = [
            [1.3, 0.0, 0.0, 0.0],
            [0.0, 1.7, 0.0, 0.0],
            [0.2, -0.1, 0.0, -1.0],
            [0.0, 0.0, 0.1, 0.0],
        ];
        let camera = camera(matrix).unwrap();
        assert_eq!(camera.planes[4], [0.0, 0.0, 0.0, 1.0]);
        for point in [[0.0, 0.0, -0.1, 1.0], [1.0, 2.0, -25.0, 1.0]] {
            let clip: [f32; 4] =
                core::array::from_fn(|r| (0..4).map(|c| matrix[c][r] * point[c]).sum());
            let restored: [f32; 4] = core::array::from_fn(|r| {
                (0..4).map(|c| camera.world_from_clip[c][r] * clip[c]).sum()
            });
            for (actual, expected) in restored.into_iter().zip(point) {
                assert!((actual - expected).abs() < 0.00001);
            }
        }
        let bytes = ParticleCamera::bytes(Some(camera));
        assert_eq!(u32::from_le_bytes(bytes[208..212].try_into().unwrap()), 1);
        assert_eq!(
            f32::from_le_bytes(bytes[192..196].try_into().unwrap()),
            12.0
        );
        assert_eq!(ParticleCamera::bytes(None)[208..212], [0; 4]);
    }

    #[test]
    fn invalid_camera_rejected_without_inverse_panic() {
        assert_eq!(
            camera([[0.0; 4]; 4]),
            Err(ParticleCameraError::SingularProjection)
        );
        assert_eq!(
            camera([[f32::NAN; 4]; 4]),
            Err(ParticleCameraError::NonFinite)
        );
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(
            ParticleCamera::new(
                identity,
                [0.0; 3],
                [1.0; 3],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [0, 0, 1, 1]
            ),
            Err(ParticleCameraError::InvalidBasis)
        );
        assert_eq!(
            ParticleCamera::new(
                identity,
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [0, 0, 0, 1]
            ),
            Err(ParticleCameraError::InvalidViewport)
        );
    }
}
