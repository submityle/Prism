use super::super::openpbr::OpenPbrMaterial;
use super::*;

/// Checked opaque substrate. Existing independent BSDF families stay available
/// without turning an unsupported transmission into a black/default material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectiveSubstrate {
    pub(super) bsdf: Bsdf,
}
impl ReflectiveSubstrate {
    /// Validate a reflective independent BSDF, including its passive parameters.
    /// Surface/subsurface transmission needs a transmitting-stack model.
    pub fn new(bsdf: Bsdf) -> Result<Self, LayeredPathError> {
        use Bsdf::*;
        let valid = match bsdf {
            Lambert { albedo } => color(albedo),
            Mirror { reflectance } => color(reflectance),
            GgxConductor {
                reflectance,
                roughness,
            }
            | GgxConductorSchlickMultiscatter {
                reflectance,
                roughness,
            } => color(reflectance) && unit(roughness),
            GgxConductorComplex { eta, k, roughness }
            | GgxConductorMultiscatter { eta, k, roughness } => indices(eta, k) && unit(roughness),
            GgxConductorAniso {
                eta,
                k,
                alpha_x,
                alpha_y,
            }
            | GgxConductorAnisoMultiscatter {
                eta,
                k,
                alpha_x,
                alpha_y,
            } => indices(eta, k) && unit(alpha_x) && unit(alpha_y),
            Plastic {
                diffuse,
                specular,
                roughness,
            } => color(diffuse) && color(specular) && unit(roughness),
            OrenNayar { albedo, sigma } | EonDiffuse { albedo, sigma } => {
                color(albedo)
                    && sigma.is_finite()
                    && (0.0..=core::f32::consts::FRAC_PI_2).contains(&sigma)
            }
            ClearcoatConductor {
                eta,
                k,
                roughness,
                coat_roughness,
                coat_ior,
                coat_weight,
                coat_color,
                coat_darkening,
            } => {
                indices(eta, k)
                    && unit(roughness)
                    && coat(
                        coat_roughness,
                        coat_ior,
                        coat_weight,
                        coat_color,
                        coat_darkening,
                    )
            }
            ClearcoatDiffuse {
                albedo,
                sigma,
                base_weight,
                coat_roughness,
                coat_ior,
                coat_weight,
                coat_color,
                coat_darkening,
            } => {
                color(albedo)
                    && unit(base_weight)
                    && sigma.is_finite()
                    && (0.0..=core::f32::consts::FRAC_PI_2).contains(&sigma)
                    && coat(
                        coat_roughness,
                        coat_ior,
                        coat_weight,
                        coat_color,
                        coat_darkening,
                    )
            }
            OpenPbr { material } => {
                if material.transmission != 0.0 || material.subsurface != 0.0 {
                    return Err(LayeredPathError::UnsupportedSubstrate);
                }
                openpbr(material)
            }
            Dielectric { .. }
            | ThinDielectric { .. }
            | RoughDielectric { .. }
            | RoughDielectricMultiscatter { .. }
            | RoughDielectricAniso { .. }
            | RoughDielectricAnisoMultiscatter { .. } => {
                return Err(LayeredPathError::UnsupportedSubstrate)
            }
        };
        if valid {
            Ok(Self { bsdf })
        } else {
            Err(LayeredPathError::InvalidParameters)
        }
    }
    /// The exact independent primitive; no realtime material response is stored.
    pub const fn bsdf(&self) -> Bsdf {
        self.bsdf
    }
}

fn color(v: Vec3) -> bool {
    nonnegative(v) && v.max_component() <= 1.0
}
fn indices(eta: Vec3, k: Vec3) -> bool {
    nonnegative(k) && eta.is_finite() && eta.x > 0.0 && eta.y > 0.0 && eta.z > 0.0
}
fn coat(rough: f32, ior: f32, weight: f32, tint: Vec3, dark: f32) -> bool {
    unit(rough) && ior.is_finite() && ior >= 1.0 && unit(weight) && color(tint) && unit(dark)
}

fn openpbr(m: OpenPbrMaterial) -> bool {
    let units = [
        m.base_weight,
        m.diffuse_roughness,
        m.metallic,
        m.perceptual_roughness,
        m.specular_weight,
        m.transmission,
        m.coat_darkening,
        m.clearcoat,
        m.clearcoat_roughness,
        m.sheen,
        m.fuzz_roughness,
        m.subsurface,
        m.iridescence,
        m.glint_weight,
        m.glint_roughness,
        m.glint_bin_half_width,
    ];
    let colors = [
        m.base_color,
        m.specular_color,
        m.transmission_color,
        m.coat_color,
        m.fuzz_color,
        m.subsurface_color,
    ];
    let positive = [
        m.specular_ior,
        m.index_of_refraction,
        m.transmission_dispersion_abbe_number,
        m.coat_ior,
        m.iridescence_ior,
    ];
    let nonnegative_scalars = [
        m.dispersion,
        m.subsurface_radius,
        m.thickness,
        m.iridescence_thickness_nm,
        m.glint_density,
        m.glint_footprint_area,
    ];
    units.into_iter().all(unit)
        && colors.into_iter().all(color)
        && positive.into_iter().all(|v| v.is_finite() && v > 0.0)
        && nonnegative_scalars
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0)
        && [m.transmission_scatter, m.subsurface_radius_scale]
            .into_iter()
            .all(nonnegative)
        && [m.transmission_scatter_anisotropy, m.scatter_anisotropy]
            .into_iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(&v))
        && matches!(m.thin_walled, 0.0 | 1.0)
        && m.glint_state.is_finite()
        && m.glint_cell.into_iter().all(f32::is_finite)
}
