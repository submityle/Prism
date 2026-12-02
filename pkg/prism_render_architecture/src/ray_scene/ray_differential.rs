//! Checked first-order ray differentials for material texture footprints.
//!
//! Derivatives use the caller's two sample coordinates (normally film pixels).
//! They are derivatives, not neighbouring rays. Direction normalization, plane
//! intersection, interpolated normals, reflection and Snell transmission all
//! propagate the same coordinates. Unknown differentials belong in an explicit
//! `Option` at the caller; a known zero derivative is a valid point footprint.
//!
//! No cone widening, roughness heuristic or grazing clamp is applied here.
//! Sampled rough scattering and normal maps require their own differentiated
//! sampling/normal function before these specular operations may be used.

/// Failure to construct or propagate a finite first-order footprint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum RayDifferentialError {
    /// An input component is NaN or infinite.
    NonFiniteInput = 1,
    /// The camera frame, film dimensions or sample is not usable.
    InvalidCamera,
    /// The ray direction has zero length.
    DegenerateDirection,
    /// Triangle edges do not span a numerically representable plane.
    DegenerateTriangle,
    /// Interpolated shading normals cancel to zero.
    DegenerateNormal,
    /// The ray is parallel to the geometric plane.
    GrazingIntersection,
    /// The supplied hit distance does not lie on the forward triangle.
    InvalidHit,
    /// A finite input produced a non-finite intermediate or output.
    NumericalOverflow,
    /// The incident/transmitted index ratio is not finite and positive.
    InvalidIndexRatio,
    /// Snell transmission has no real direction.
    TotalInternalReflection,
    /// Transmission is exactly critical and its first derivative is singular.
    CriticalRefraction,
    /// Face-forwarding a tangent shading normal has no unique transmitted side.
    AmbiguousRefractionSide,
    /// A producer claiming a unit ray supplied a non-unit direction or a
    /// direction derivative outside its sphere's tangent plane.
    InconsistentUnitRay,
}

/// A unit ray with origin and direction derivatives in two sample axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathRayDifferential {
    origin: [f32; 3],
    direction: [f32; 3],
    origin_derivatives: [[f32; 3]; 2],
    direction_derivatives: [[f32; 3]; 2],
}

/// A triangle hit and its projected position, normal and UV derivatives.
///
/// The shading normal faces the incoming ray. Its derivatives include
/// barycentric interpolation and normalization, independently of the winding
/// normal used to differentiate the intersection plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceRayDifferential {
    position: [f32; 3],
    normal: [f32; 3],
    geometry_normal: [f32; 3],
    uv: [f32; 2],
    position_derivatives: [[f32; 3]; 2],
    normal_derivatives: [[f32; 3]; 2],
    uv_derivatives: [[f32; 2]; 2],
    incoming_direction: [f32; 3],
    incoming_derivatives: [[f32; 3]; 2],
}

impl PathRayDifferential {
    /// Retains a producer's already normalized ray bit for bit, including its
    /// differentiated normalization. This rejects inconsistent unit/tangent
    /// data instead of normalizing a ray a second time and shifting its base.
    pub fn from_unit_ray(
        origin: [f32; 3],
        direction: [f32; 3],
        origin_derivatives: [[f32; 3]; 2],
        direction_derivatives: [[f32; 3]; 2],
    ) -> Result<Self, RayDifferentialError> {
        for value in [origin, direction]
            .into_iter()
            .chain(origin_derivatives)
            .chain(direction_derivatives)
        {
            if value.iter().any(|v| !v.is_finite()) {
                return Err(RayDifferentialError::NonFiniteInput);
            }
        }
        if (dot(direction, direction) - 1.0).abs() > 64.0 * f32::EPSILON {
            return Err(RayDifferentialError::InconsistentUnitRay);
        }
        for derivative in direction_derivatives {
            let scale = max_abs(derivative);
            if scale != 0.0 && dot(direction, div(derivative, scale)).abs() > 64.0 * f32::EPSILON {
                return Err(RayDifferentialError::InconsistentUnitRay);
            }
        }
        Ok(Self {
            origin,
            direction,
            origin_derivatives,
            direction_derivatives,
        })
    }

    /// Validates all inputs, normalizes the direction and differentiates that
    /// normalization. Distances used subsequently are therefore world lengths.
    pub fn new(
        origin: [f32; 3],
        direction: [f32; 3],
        origin_derivatives: [[f32; 3]; 2],
        direction_derivatives: [[f32; 3]; 2],
    ) -> Result<Self, RayDifferentialError> {
        for value in [origin, direction]
            .into_iter()
            .chain(origin_derivatives)
            .chain(direction_derivatives)
        {
            if value.iter().any(|v| !v.is_finite()) {
                return Err(RayDifferentialError::NonFiniteInput);
            }
        }
        let (direction, direction_derivatives) = normalized(
            direction,
            direction_derivatives,
            RayDifferentialError::DegenerateDirection,
        )?;
        Ok(Self {
            origin,
            direction,
            origin_derivatives,
            direction_derivatives,
        })
    }

    /// World-space ray origin.
    #[must_use]
    pub const fn origin(self) -> [f32; 3] {
        self.origin
    }
    /// Unit direction; its parameter is world distance.
    #[must_use]
    pub const fn direction(self) -> [f32; 3] {
        self.direction
    }
    /// Origin derivatives in the caller's two sample axes.
    #[must_use]
    pub const fn origin_derivatives(self) -> [[f32; 3]; 2] {
        self.origin_derivatives
    }
    /// Unit-direction derivatives, including normalization's Jacobian.
    #[must_use]
    pub const fn direction_derivatives(self) -> [[f32; 3]; 2] {
        self.direction_derivatives
    }

    /// Differentiates an already known triangle intersection at `distance`.
    ///
    /// Positions and normals are in world space; UVs are unwrapped. The hit
    /// must lie on the triangle, allowing only roundoff in the plane and edge
    /// checks. UV rank loss is valid: a constant UV produces known zero
    /// derivatives rather than an error or an invented texture density.
    pub fn at_triangle(
        self,
        distance: f32,
        positions: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        normals: [[f32; 3]; 3],
    ) -> Result<SurfaceRayDifferential, RayDifferentialError> {
        for value in positions.into_iter().chain(normals) {
            if value.iter().any(|v| !v.is_finite()) {
                return Err(RayDifferentialError::NonFiniteInput);
            }
        }
        if !distance.is_finite() || uvs.iter().flatten().any(|x| !x.is_finite()) {
            return Err(RayDifferentialError::NonFiniteInput);
        }
        if distance < 0.0 {
            return Err(RayDifferentialError::InvalidHit);
        }
        let e1 = finite(sub(positions[1], positions[0]))?;
        let e2 = finite(sub(positions[2], positions[0]))?;
        let scale = max_abs(e1).max(max_abs(e2));
        if scale == 0.0 {
            return Err(RayDifferentialError::DegenerateTriangle);
        }
        let a = div(e1, scale);
        let b = div(e2, scale);
        let normal_cross = cross3(a, b);
        let area2 = dot(normal_cross, normal_cross);
        if area2 == 0.0 {
            return Err(RayDifferentialError::DegenerateTriangle);
        }
        let geometry_normal = div(normal_cross, area2.sqrt());
        // Dual edge vectors solve barycentrics without inverting the UV map.
        let dual_u = finite(div(div(cross3(b, normal_cross), area2), scale))?;
        let dual_v = finite(div(div(cross3(normal_cross, a), area2), scale))?;
        let incidence = dot(geometry_normal, self.direction);
        if incidence == 0.0 {
            return Err(RayDifferentialError::GrazingIntersection);
        }
        let plane_distance = dot(sub(positions[0], self.origin), geometry_normal) / incidence;
        let tolerance = 64.0
            * f32::EPSILON
            * distance
                .abs()
                .max(plane_distance.abs())
                .max(f32::MIN_POSITIVE);
        if !plane_distance.is_finite() {
            return Err(RayDifferentialError::NumericalOverflow);
        }
        if (plane_distance - distance).abs() > tolerance {
            return Err(RayDifferentialError::InvalidHit);
        }
        let position = finite(add(self.origin, mul(self.direction, distance)))?;
        let relative = sub(position, positions[0]);
        let u = dot(relative, dual_u);
        let v = dot(relative, dual_v);
        let edge_tolerance = 64.0 * f32::EPSILON;
        if !u.is_finite() || !v.is_finite() {
            return Err(RayDifferentialError::NumericalOverflow);
        }
        if u < -edge_tolerance || v < -edge_tolerance || u + v > 1.0 + edge_tolerance {
            return Err(RayDifferentialError::InvalidHit);
        }
        let uv_edges = [sub2(uvs[1], uvs[0]), sub2(uvs[2], uvs[0])];
        let normal_edges = [sub(normals[1], normals[0]), sub(normals[2], normals[0])];
        let raw_normal = add(
            normals[0],
            add(mul(normal_edges[0], u), mul(normal_edges[1], v)),
        );
        let uv = [
            uvs[0][0] + uv_edges[0][0] * u + uv_edges[1][0] * v,
            uvs[0][1] + uv_edges[0][1] * u + uv_edges[1][1] * v,
        ];
        let mut position_derivatives = [[0.0; 3]; 2];
        let mut normal_derivatives = [[0.0; 3]; 2];
        let mut uv_derivatives = [[0.0; 2]; 2];
        for axis in 0..2 {
            let travel = finite(add(
                self.origin_derivatives[axis],
                mul(self.direction_derivatives[axis], distance),
            ))?;
            let dt = -dot(geometry_normal, travel) / incidence;
            let dp = finite(add(travel, mul(self.direction, dt)))?;
            let du = dot(dp, dual_u);
            let dv = dot(dp, dual_v);
            position_derivatives[axis] = dp;
            normal_derivatives[axis] = add(mul(normal_edges[0], du), mul(normal_edges[1], dv));
            uv_derivatives[axis] = [
                uv_edges[0][0] * du + uv_edges[1][0] * dv,
                uv_edges[0][1] * du + uv_edges[1][1] * dv,
            ];
        }
        let (mut normal, mut normal_derivatives) = normalized(
            raw_normal,
            normal_derivatives,
            RayDifferentialError::DegenerateNormal,
        )?;
        if dot(normal, self.direction) > 0.0 {
            normal = mul(normal, -1.0);
            normal_derivatives = normal_derivatives.map(|v| mul(v, -1.0));
        }
        if uv
            .into_iter()
            .chain(uv_derivatives.into_iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(RayDifferentialError::NumericalOverflow);
        }
        Ok(SurfaceRayDifferential {
            position,
            normal,
            geometry_normal,
            uv,
            position_derivatives,
            normal_derivatives,
            uv_derivatives,
            incoming_direction: self.direction,
            incoming_derivatives: self.direction_derivatives,
        })
    }
}

impl SurfaceRayDifferential {
    /// Replaces the shading normal with a caller-differentiated normal
    /// function, such as a sampled normal map. Derivatives must use the same
    /// two sample axes as the incoming ray; the geometric plane is unchanged.
    /// Normalization and face-forward orientation also transform derivatives.
    pub fn with_shading_normal(
        mut self,
        normal: [f32; 3],
        derivatives: [[f32; 3]; 2],
    ) -> Result<Self, RayDifferentialError> {
        if normal
            .into_iter()
            .chain(derivatives.into_iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(RayDifferentialError::NonFiniteInput);
        }
        let (mut normal, mut derivatives) =
            normalized(normal, derivatives, RayDifferentialError::DegenerateNormal)?;
        if dot(normal, self.incoming_direction) > 0.0 {
            normal = mul(normal, -1.0);
            derivatives = derivatives.map(|v| mul(v, -1.0));
        }
        self.normal = normal;
        self.normal_derivatives = derivatives;
        Ok(self)
    }

    /// World-space hit position.
    #[must_use]
    pub const fn position(self) -> [f32; 3] {
        self.position
    }
    /// Unit interpolated normal, facing the incoming ray.
    #[must_use]
    pub const fn normal(self) -> [f32; 3] {
        self.normal
    }
    /// Unit winding normal, independent of the shading frame.
    #[must_use]
    pub const fn geometry_normal(self) -> [f32; 3] {
        self.geometry_normal
    }
    /// Unwrapped texture coordinate at the hit.
    #[must_use]
    pub const fn uv(self) -> [f32; 2] {
        self.uv
    }
    /// World-space hit-position derivatives.
    #[must_use]
    pub const fn position_derivatives(self) -> [[f32; 3]; 2] {
        self.position_derivatives
    }
    /// Derivatives of the normalized interpolated normal.
    #[must_use]
    pub const fn normal_derivatives(self) -> [[f32; 3]; 2] {
        self.normal_derivatives
    }
    /// UV derivatives accepted by the material's two-axis footprint planner.
    #[must_use]
    pub const fn uv_derivatives(self) -> [[f32; 2]; 2] {
        self.uv_derivatives
    }
    /// UV parallelogram area for a one-by-one sample cell (including shear).
    pub fn uv_area(self) -> Result<f32, RayDifferentialError> {
        let [dx, dy] = self.uv_derivatives;
        let area = (dx[0] * dy[1] - dx[1] * dy[0]).abs();
        if area.is_finite() {
            Ok(area)
        } else {
            Err(RayDifferentialError::NumericalOverflow)
        }
    }

    /// Exact first derivative of ideal specular reflection. No origin offset
    /// is introduced; the trace interval owns self-intersection policy.
    pub fn reflected(self) -> Result<PathRayDifferential, RayDifferentialError> {
        let d = self.incoming_direction;
        let n = self.normal;
        let cosine = dot(d, n);
        let direction = sub(d, mul(n, 2.0 * cosine));
        let derivatives = core::array::from_fn(|axis| {
            let dd = self.incoming_derivatives[axis];
            let dn = self.normal_derivatives[axis];
            sub(
                dd,
                mul(add(mul(n, dot(dd, n) + dot(d, dn)), mul(dn, cosine)), 2.0),
            )
        });
        finite(direction)?;
        for derivative in derivatives {
            finite(derivative)?;
        }
        PathRayDifferential::new(
            self.position,
            direction,
            self.position_derivatives,
            derivatives,
        )
    }

    /// Exact first derivative of ideal Snell transmission for a locally
    /// constant `eta = incident_index / transmitted_index`. Returning TIR does
    /// not fabricate a transmitted direction; the caller may choose reflection.
    pub fn refracted(self, eta: f32) -> Result<PathRayDifferential, RayDifferentialError> {
        if !eta.is_finite() || eta <= 0.0 {
            return Err(RayDifferentialError::InvalidIndexRatio);
        }
        let d = self.incoming_direction;
        let n = self.normal;
        let cosine = -dot(d, n);
        // The identity interface has no critical-angle singularity, including
        // a shading normal tangent to the ray.
        if eta == 1.0 {
            return PathRayDifferential::new(
                self.position,
                d,
                self.position_derivatives,
                self.incoming_derivatives,
            );
        }
        if cosine == 0.0 && eta < 1.0 {
            return Err(RayDifferentialError::AmbiguousRefractionSide);
        }
        let eta2 = eta * eta;
        if !eta2.is_finite() {
            return Err(RayDifferentialError::NumericalOverflow);
        }
        // Compute sin(theta) from the tangential component, avoiding the
        // subtraction of nearly equal rounded values in 1 - eta²(1 - cos²).
        // This also keeps the exact critical boundary stable under FMA.
        let tangent = finite(add(d, mul(n, cosine)))?;
        let scale = max_abs(tangent);
        let sine = if scale == 0.0 {
            0.0
        } else {
            let scaled = div(tangent, scale);
            scale * dot(scaled, scaled).sqrt()
        };
        let transmitted_sine = eta * sine;
        if !transmitted_sine.is_finite() {
            return Err(RayDifferentialError::NumericalOverflow);
        }
        if transmitted_sine > 1.0 {
            return Err(RayDifferentialError::TotalInternalReflection);
        }
        if transmitted_sine == 1.0 {
            return Err(RayDifferentialError::CriticalRefraction);
        }
        let k = (1.0 - transmitted_sine) * (1.0 + transmitted_sine);
        let transmitted_cosine = k.sqrt();
        let beam = eta * cosine - transmitted_cosine;
        let direction = sub(mul(tangent, eta), mul(n, transmitted_cosine));
        let derivatives = core::array::from_fn(|axis| {
            let dd = self.incoming_derivatives[axis];
            let dn = self.normal_derivatives[axis];
            let dc = -dot(n, dd) - dot(d, dn);
            add(
                mul(dd, eta),
                add(
                    mul(n, eta * dc - eta2 * cosine * dc / transmitted_cosine),
                    mul(dn, beam),
                ),
            )
        });
        finite(direction)?;
        for derivative in derivatives {
            finite(derivative)?;
        }
        PathRayDifferential::new(
            self.position,
            direction,
            self.position_derivatives,
            derivatives,
        )
    }
}

fn finite(value: [f32; 3]) -> Result<[f32; 3], RayDifferentialError> {
    if value.iter().all(|v| v.is_finite()) {
        Ok(value)
    } else {
        Err(RayDifferentialError::NumericalOverflow)
    }
}
fn max_abs(v: [f32; 3]) -> f32 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    core::array::from_fn(|i| a[i] - b[i])
}
fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    core::array::from_fn(|i| a[i] + b[i])
}
fn mul(a: [f32; 3], s: f32) -> [f32; 3] {
    a.map(|v| v * s)
}
fn div(a: [f32; 3], s: f32) -> [f32; 3] {
    a.map(|v| v / s)
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalized(
    value: [f32; 3],
    derivatives: [[f32; 3]; 2],
    zero: RayDifferentialError,
) -> Result<([f32; 3], [[f32; 3]; 2]), RayDifferentialError> {
    finite(value)?;
    let scale = max_abs(value);
    if scale == 0.0 {
        return Err(zero);
    }
    let scaled = div(value, scale);
    let length = dot(scaled, scaled).sqrt();
    let unit = div(scaled, length);
    let mut result = [[0.0; 3]; 2];
    for axis in 0..2 {
        let dv = finite(div(derivatives[axis], scale))?;
        result[axis] = finite(div(sub(dv, mul(unit, dot(unit, dv))), length))?;
    }
    Ok((unit, result))
}
