use super::*;

#[derive(Clone, Copy)]
pub(super) struct PrefixTransfer {
    pub direction: Vec3,
    pub transmittance: Vec3,
}

#[derive(Clone, Copy)]
struct Port {
    rf: f64,
    rb: f64,
    tf: f64,
    tb: f64,
}
impl Port {
    fn then(self, b: Self) -> Result<Self, LayeredPathError> {
        let den = 1.0 - self.rb * b.rf;
        if !den.is_finite() || den <= 0.0 {
            return Err(LayeredPathError::InvalidResult);
        }
        Ok(Self {
            rf: self.rf + self.tf * b.rf * self.tb / den,
            rb: b.rb + b.tb * self.rb * b.tf / den,
            tf: self.tf * b.tf / den,
            tb: b.tb * self.tb / den,
        })
    }
}

impl LayeredPath {
    // Connect through only the delta prefix. Its internal returns are summed
    // without returning to the non-delta connector, which is an absorbing end
    // of this network. Such returns are sampled by the forward walk instead.
    pub(super) fn smooth_prefix(
        &self,
        wi: Vec3,
        normal: Vec3,
        end: usize,
    ) -> Result<Option<PrefixTransfer>, LayeredPathError> {
        let cos_ext = f64::from(normal.dot(wi)).min(1.0);
        let sin2_ext = (1.0 - cos_ext * cos_ext).max(0.0);
        let exterior = f64::from(self.exterior_ior);
        let mut above = exterior;
        let mut cos_above = cos_ext;
        let mut ports = [Port {
            rf: 0.0,
            rb: 0.0,
            tf: 1.0,
            tb: 1.0,
        }; 3];
        for layer in &self.layers[..end] {
            let below = f64::from(layer.ior);
            let sin2 = exterior * exterior / (below * below) * sin2_ext;
            if sin2 >= 1.0 {
                return Ok(None);
            }
            let cos_below = (1.0 - sin2).sqrt();
            let rs =
                (above * cos_above - below * cos_below) / (above * cos_above + below * cos_below);
            let rp =
                (below * cos_above - above * cos_below) / (below * cos_above + above * cos_below);
            let r = 0.5 * (rs * rs + rp * rp);
            let t = 1.0 - r;
            if t <= 0.0 {
                return Ok(None);
            }
            let interface = Port {
                rf: r,
                rb: r,
                tf: t,
                tb: t,
            };
            let attenuation = attenuation(layer.absorption, f64::from(layer.thickness) / cos_below);
            for (port, a) in ports
                .iter_mut()
                .zip([attenuation.x, attenuation.y, attenuation.z])
            {
                *port = port.then(interface)?.then(Port {
                    rf: 0.0,
                    rb: 0.0,
                    tf: f64::from(a),
                    tb: f64::from(a),
                })?;
            }
            above = below;
            cos_above = cos_below;
        }
        let direction = wi
            .sub(normal.scale(cos_ext as f32))
            .scale((exterior / above) as f32)
            .add(normal.scale(cos_above as f32))
            .normalize_or_zero();
        let transmittance = checked(Vec3::new(
            ports[0].tf as f32,
            ports[1].tf as f32,
            ports[2].tf as f32,
        ))?;
        Ok(Some(PrefixTransfer {
            direction,
            transmittance,
        }))
    }
}

pub(super) fn attenuation(sigma: Vec3, distance: f64) -> Vec3 {
    Vec3::new(
        exp_negative(f64::from(sigma.x) * distance),
        exp_negative(f64::from(sigma.y) * distance),
        exp_negative(f64::from(sigma.z) * distance),
    )
}

// Range-reduced Taylor plus squaring: no platform exp/sin/cos. f64 protects
// the small Beer differences; values below the f32 subnormal range are zero.
fn exp_negative(tau: f64) -> f32 {
    if tau >= 104.0 {
        return 0.0;
    }
    let mut x = tau;
    let mut squares = 0;
    while x > 0.125 {
        x *= 0.5;
        squares += 1;
    }
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=14 {
        term *= -x / f64::from(k);
        sum += term;
    }
    for _ in 0..squares {
        sum *= sum;
    }
    sum as f32
}
