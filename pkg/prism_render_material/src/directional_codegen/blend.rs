//! Dense OpenPBR parameter interpolation, before BSDF or source evaluation.

use super::DirectionalOpticalTerminal;
use crate::OpticalCodegenError;

/// Blend two already sampled, dense OpenPBR parameter payloads in a common
/// frame space. This mixes emission color and luminance separately, never
/// finished radiance. Endpoints return the exact original payload. Interior
/// thin-wall conflicts and degenerate blended frames are explicit failures.
/// All storage is stack owned; sampling resources remains the caller's task.
pub fn blend_openpbr_terminals(
    a: DirectionalOpticalTerminal,
    b: DirectionalOpticalTerminal,
    weight: f32,
) -> Result<DirectionalOpticalTerminal, OpticalCodegenError> {
    a.validate()?;
    b.validate()?;
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    if weight == 0.0 {
        return Ok(a);
    }
    if weight == 1.0 {
        return Ok(b);
    }
    if a.parameters.thin_walled != b.parameters.thin_walled {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    let lerp = |x: f32, y: f32| x * (1.0 - weight) + y * weight;
    let mut result = a;
    let left: &[f32] = bytemuck::cast_slice(core::slice::from_ref(&a.parameters));
    let right: &[f32] = bytemuck::cast_slice(core::slice::from_ref(&b.parameters));
    let values: &mut [f32] =
        bytemuck::cast_slice_mut(core::slice::from_mut(&mut result.parameters));
    for ((output, left), right) in values.iter_mut().zip(left).zip(right) {
        *output = lerp(*left, *right);
    }
    result.parameters.thin_walled = a.parameters.thin_walled;
    // Sampled GPU frames are already unit length. Normalize the CPU inputs
    // first as well, so representation scale cannot bias the mixture weight.
    let (an, at) = normalized_frame(a.normal, a.tangent)?;
    let (bn, bt) = normalized_frame(b.normal, b.tangent)?;
    let n: [f32; 3] = core::array::from_fn(|i| lerp(an[i], bn[i]));
    let t: [f32; 3] = core::array::from_fn(|i| lerp(at[i], bt[i]));
    (result.normal, result.tangent) = normalized_frame(n, t)?;
    result.beam_transmittance =
        core::array::from_fn(|i| lerp(a.beam_transmittance[i], b.beam_transmittance[i]));
    result.validate()?;
    Ok(result)
}

fn normalized_frame(n: [f32; 3], t: [f32; 3]) -> Result<([f32; 3], [f32; 3]), OpticalCodegenError> {
    let n2 = n.iter().map(|v| v * v).sum::<f32>();
    if !n2.is_finite() || n2 <= 1e-12 {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    let length = n2.sqrt();
    let normal = n.map(|v| v / length);
    let dot = t.iter().zip(normal).map(|(a, b)| a * b).sum::<f32>();
    let projected: [f32; 3] = core::array::from_fn(|i| t[i] - normal[i] * dot);
    let t2 = projected.iter().map(|v| v * v).sum::<f32>();
    if !t2.is_finite() || t2 <= 1e-12 {
        return Err(OpticalCodegenError::InvalidTerminalPayload);
    }
    let length = t2.sqrt();
    Ok((normal, projected.map(|v| v / length)))
}
