//! Checked camera projection of a known triangle receiver's pixel footprint.
//!
//! This is a local differential of the actual triangle and interpolated normal,
//! not a distance-based footprint estimate. All arithmetic before the checked
//! output conversion uses `f64`; the function allocates no storage.

use super::raygen::SurfaceRayGenDifferential;

/// The output field whose derivative cannot be represented by `f32`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReceiverDerivativeField {
    /// World-space position.
    Position,
    /// The supplied receiver normal, before raygen normalizes it.
    Normal,
}

/// A receiver has no valid, representable camera-projected footprint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReceiverProjectionError {
    /// The camera matrix contains NaN or infinity.
    NonFiniteMatrix,
    /// A viewport dimension is zero.
    ZeroExtent,
    /// The receiver position contains NaN or infinity.
    NonFinitePosition,
    /// The receiver normal contains NaN or infinity.
    NonFiniteReceiverNormal,
    /// A triangle position contains NaN or infinity.
    NonFiniteGeometry,
    /// A vertex normal contains NaN or infinity.
    NonFiniteVertexNormal,
    /// The triangle's world-space edges do not span a plane.
    DegenerateTriangle,
    /// The receiver does not lie on the triangle's world-space plane.
    PointOutsidePlane,
    /// The receiver's barycentrics lie outside the triangle.
    PointOutsideTriangle,
    /// The supplied receiver normal has zero length.
    DegenerateReceiverNormal,
    /// Interpolating the vertex normals at the receiver gives zero length.
    DegenerateInterpolatedNormal,
    /// The receiver normal disagrees with the normalized interpolated normal.
    ReceiverNormalMismatch,
    /// The receiver's homogeneous clip coordinate has `w <= 0`.
    NonPositiveClipW,
    /// The receiver is outside WebGPU's closed homogeneous clip volume.
    OutsideClipVolume,
    /// Projection restricted to the triangle plane has a singular Jacobian.
    SingularProjection,
    /// An intermediate cannot be represented by finite `f64` arithmetic.
    NumericalOverflow,
    /// Output overflow or underflow would produce infinity or erase a nonzero
    /// derivative. Ordinary rounding to a finite, nonzero `f32` is allowed.
    UnrepresentableDerivative {
        /// Output field that failed conversion.
        field: ReceiverDerivativeField,
        /// Pixel axis: zero is right, one is down.
        axis: usize,
        /// World-space vector component.
        component: usize,
    },
}

type V3 = [f64; 3];

// Dimensionless allowance for f32 receiver/interpolation roundoff. Plane
// validation scales this by the triangle's local edges, never by a world-unit
// floor or its translation. Barycentrics are checked without clamping.
const INPUT_ROUNDOFF: f64 = 64.0 * f32::EPSILON as f64;

/// Computes world-position and input-normal derivatives per screen pixel.
///
/// `clip_from_world` is column-major: `clip[r] = sum(m[c][r] * p[c])`,
/// including homogeneous `p[3] = 1`. Screen x increases right and screen y
/// increases down, with Jacobian factors `width / 2` and `-height / 2`.
/// The point must lie on/in the supplied world triangle and inside WebGPU's
/// clip volume (`-w <= x,y <= w`, `0 <= z <= w`, `w > 0`). Only the receiver
/// must be in clip; triangles may cross the clip planes.
///
/// Vertex normals are linearly interpolated in world-space barycentrics,
/// without independently normalizing each vertex. Their normalized value must
/// match the direction of `receiver_normal`; a reversed/face-forwarded normal
/// requires the caller to supply correspondingly oriented vertex normals.
/// The full normalization Jacobian is applied before scaling derivatives by
/// `length(receiver_normal)`, so raygen's subsequent normalization recovers
/// the unit shading-normal derivatives. No extra normal-map derivative is
/// invented by this function.
///
/// There is no fixed world-scale degeneracy threshold, grazing clamp, heap
/// allocation, matrix inverse, neighbouring-ray approximation, or GPU access.
pub fn projected_receiver_differential(
    clip_from_world: [[f32; 4]; 4],
    extent: [u32; 2],
    position: [f32; 3],
    receiver_normal: [f32; 3],
    positions: [[f32; 3]; 3],
    normals: [[f32; 3]; 3],
) -> Result<SurfaceRayGenDifferential, ReceiverProjectionError> {
    use ReceiverProjectionError as Error;

    if clip_from_world.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteMatrix);
    }
    if extent.contains(&0) {
        return Err(Error::ZeroExtent);
    }
    if position.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinitePosition);
    }
    if receiver_normal.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteReceiverNormal);
    }
    if positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteGeometry);
    }
    if normals.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteVertexNormal);
    }

    let p = position.map(f64::from);
    let vertices = positions.map(|v| v.map(f64::from));
    let edges = [sub(vertices[1], vertices[0]), sub(vertices[2], vertices[0])];
    let scale = max_abs(edges[0]).max(max_abs(edges[1]));
    if scale == 0.0 {
        return Err(Error::DegenerateTriangle);
    }
    let a = mul(edges[0], 1.0 / scale);
    let b = mul(edges[1], 1.0 / scale);
    let cross_edges = cross(a, b);
    let cross_scale = max_abs(cross_edges);
    if cross_scale == 0.0 {
        return Err(Error::DegenerateTriangle);
    }
    // Dominant-axis barycentrics avoid squaring a tiny triangle area or
    // subtracting nearly equal Gram-matrix products for skinny triangles.
    let dropped = if cross_edges[0].abs() >= cross_edges[1].abs()
        && cross_edges[0].abs() >= cross_edges[2].abs()
    {
        0
    } else if cross_edges[1].abs() >= cross_edges[2].abs() {
        1
    } else {
        2
    };
    let i = (dropped + 1) % 3;
    let j = (dropped + 2) % 3;
    let relative = mul(sub(p, vertices[0]), 1.0 / scale);
    let plane_normal = mul(cross_edges, 1.0 / cross_scale);
    let plane_residual = dot(relative, plane_normal);
    let plane_tolerance = INPUT_ROUNDOFF
        * max_abs(relative).max(max_abs(a)).max(max_abs(b))
        * plane_normal.iter().map(|v| v.abs()).sum::<f64>();
    if plane_residual.abs() > plane_tolerance {
        return Err(Error::PointOutsidePlane);
    }
    let u = (relative[i] * b[j] - relative[j] * b[i]) / cross_edges[dropped];
    let v = (a[i] * relative[j] - a[j] * relative[i]) / cross_edges[dropped];
    if !u.is_finite() || !v.is_finite() {
        return Err(Error::NumericalOverflow);
    }
    if u < -INPUT_ROUNDOFF || v < -INPUT_ROUNDOFF || u + v > 1.0 + INPUT_ROUNDOFF {
        return Err(Error::PointOutsideTriangle);
    }

    let vertex_normals = normals.map(|v| v.map(f64::from));
    let normal_edges = [
        sub(vertex_normals[1], vertex_normals[0]),
        sub(vertex_normals[2], vertex_normals[0]),
    ];
    let raw_normal = add(
        mul(vertex_normals[0], 1.0 - u - v),
        add(mul(vertex_normals[1], u), mul(vertex_normals[2], v)),
    );
    let normal_length = dot(raw_normal, raw_normal).sqrt();
    if normal_length == 0.0 {
        return Err(Error::DegenerateInterpolatedNormal);
    }
    let unit_normal = mul(raw_normal, 1.0 / normal_length);
    let input_normal = receiver_normal.map(f64::from);
    let input_length = dot(input_normal, input_normal).sqrt();
    if input_length == 0.0 {
        return Err(Error::DegenerateReceiverNormal);
    }
    let input_unit = mul(input_normal, 1.0 / input_length);
    if max_abs(sub(input_unit, unit_normal)) > INPUT_ROUNDOFF {
        return Err(Error::ReceiverNormalMismatch);
    }

    let clip: [f64; 4] = core::array::from_fn(|row| {
        f64::from(clip_from_world[3][row])
            + (0..3)
                .map(|column| f64::from(clip_from_world[column][row]) * p[column])
                .sum::<f64>()
    });
    if clip.iter().any(|v| !v.is_finite()) {
        return Err(Error::NumericalOverflow);
    }
    if clip[3] <= 0.0 {
        return Err(Error::NonPositiveClipW);
    }
    if clip[0].abs() > clip[3] || clip[1].abs() > clip[3] || clip[2] < 0.0 || clip[2] > clip[3] {
        return Err(Error::OutsideClipVolume);
    }
    let ndc = [clip[0] / clip[3], clip[1] / clip[3]];
    let pixel_scale = [f64::from(extent[0]) * 0.5, -f64::from(extent[1]) * 0.5];
    let mut screen_edges = [[0.0; 2]; 2];
    for edge in 0..2 {
        let dclip: [f64; 4] = core::array::from_fn(|row| {
            (0..3)
                .map(|column| f64::from(clip_from_world[column][row]) * edges[edge][column])
                .sum()
        });
        for axis in 0..2 {
            screen_edges[edge][axis] =
                pixel_scale[axis] * (dclip[axis] - ndc[axis] * dclip[3]) / clip[3];
        }
    }
    if screen_edges.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NumericalOverflow);
    }
    let screen_scale = screen_edges
        .iter()
        .flatten()
        .fold(0.0_f64, |s, v| s.max(v.abs()));
    if screen_scale == 0.0 {
        return Err(Error::SingularProjection);
    }
    let s = screen_edges.map(|edge| edge.map(|v| v / screen_scale));
    let determinant = s[0][0] * s[1][1] - s[1][0] * s[0][1];
    if determinant == 0.0 {
        return Err(Error::SingularProjection);
    }
    // Columns are the barycentric derivatives for one pixel right/down.
    let barycentric_derivatives = [
        [
            s[1][1] / determinant / screen_scale,
            -s[0][1] / determinant / screen_scale,
        ],
        [
            -s[1][0] / determinant / screen_scale,
            s[0][0] / determinant / screen_scale,
        ],
    ];
    if barycentric_derivatives
        .iter()
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(Error::NumericalOverflow);
    }

    let mut position_derivatives = [[0.0; 3]; 2];
    let mut normal_derivatives = [[0.0; 3]; 2];
    for (axis, [du, dv]) in barycentric_derivatives.into_iter().enumerate() {
        let dp = add(mul(edges[0], du), mul(edges[1], dv));
        let dn_raw = add(mul(normal_edges[0], du), mul(normal_edges[1], dv));
        // D normalize(N) = (I - n n^T) / |N|, followed by the caller's
        // receiver-normal length so its next normalization applies once.
        let dn = mul(
            sub(dn_raw, mul(unit_normal, dot(unit_normal, dn_raw))),
            input_length / normal_length,
        );
        for component in 0..3 {
            position_derivatives[axis][component] = checked_output(
                dp[component],
                ReceiverDerivativeField::Position,
                axis,
                component,
            )?;
            normal_derivatives[axis][component] = checked_output(
                dn[component],
                ReceiverDerivativeField::Normal,
                axis,
                component,
            )?;
        }
    }
    Ok(SurfaceRayGenDifferential {
        position_derivatives,
        normal_derivatives,
    })
}

fn checked_output(
    value: f64,
    field: ReceiverDerivativeField,
    axis: usize,
    component: usize,
) -> Result<f32, ReceiverProjectionError> {
    if !value.is_finite() {
        return Err(ReceiverProjectionError::NumericalOverflow);
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() || (value != 0.0 && narrowed == 0.0) {
        return Err(ReceiverProjectionError::UnrepresentableDerivative {
            field,
            axis,
            component,
        });
    }
    Ok(narrowed)
}

fn add(a: V3, b: V3) -> V3 {
    core::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: V3, b: V3) -> V3 {
    core::array::from_fn(|i| a[i] - b[i])
}

fn mul(a: V3, s: f64) -> V3 {
    a.map(|v| v * s)
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn max_abs(a: V3) -> f64 {
    a[0].abs().max(a[1].abs()).max(a[2].abs())
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
#[path = "../../text/unit/receiver_projection.rs"]
mod tests;
