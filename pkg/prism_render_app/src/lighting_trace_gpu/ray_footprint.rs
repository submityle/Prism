//! Reconstruct the exact sample axes retained by a checked trace ray.
use super::{vec3, BorrowedPackedTraceScene, TraceGpuError, TraceHit, TraceRay, TRIANGLE_WORDS};

pub(super) fn hit_footprint(
    scene: &BorrowedPackedTraceScene<'_>,
    ray: TraceRay,
    hit: TraceHit,
) -> Result<Option<[[f32; 2]; 2]>, TraceGpuError> {
    let Some(differentials) = ray.differentials else {
        return Ok(None);
    };
    let triangle = hit.triangle_index as usize;
    let record = scene
        .hit_attributes
        .and_then(|a| a.get(triangle))
        .ok_or(TraceGpuError::MissingHitAttributePayload)?;
    let base = triangle
        .checked_mul(TRIANGLE_WORDS)
        .ok_or(TraceGpuError::BufferSizeOverflow)?;
    if base + TRIANGLE_WORDS > scene.triangles.len() {
        return Err(TraceGpuError::InvalidTriangle(triangle));
    }
    let surface = differentials
        .at_triangle(
            hit.t,
            [
                vec3(scene.triangles, base),
                vec3(scene.triangles, base + 3),
                vec3(scene.triangles, base + 6),
            ],
            [record.uv0, record.uv1, record.uv2],
            [record.normal0, record.normal1, record.normal2],
        )
        .map_err(|_| TraceGpuError::InvalidHitGeometry(triangle))?;
    surface
        .uv_area()
        .map_err(|_| TraceGpuError::InvalidHitGeometry(triangle))?;
    Ok(Some(surface.uv_derivatives()))
}
