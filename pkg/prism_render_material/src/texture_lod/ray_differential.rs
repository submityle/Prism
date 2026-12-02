//! Igehy-style ray differentials: screen-space partial derivatives of the UV
//! coordinate, used to estimate `textureGrad` LOD (isotropic and anisotropic)
//! from the screen-axis footprint for a primary visibility-buffer hit.
//!
//! Given `(du/dx, dv/dx)` and `(du/dy, dv/dy)` — the change in UV per screen
//! pixel in x and y — scaled into texel space, the two screen-axis footprint
//! vectors have lengths `p_x` and `p_y`. The isotropic LOD is `log2(max(p_x,
//! p_y))`, clamped at mip 0. For anisotropic filtering, both axis lengths are
//! floored at one texel before computing the capped major/minor ratio. The LOD
//! comes from the effective major length divided by that ratio, while taps
//! walk the original major-axis UV vector. Entirely subtexel footprints therefore
//! use one centre tap; a subtexel minor axis cannot request extra subtexel taps.
//!
//! # Conventions
//! * Derivatives are in UV units per pixel; this type scales them by the
//!   texture dimensions internally.
//! * `max_anisotropy` is clamped to `>= 1`; the returned ratio never exceeds it.
//! * Zero derivatives yield mip 0 and anisotropy 1. With only one zero axis,
//!   the other axis still determines the required minification and tap count.
//!
//! # References
//! Igehy, "Tracing Ray Differentials", SIGGRAPH 1999; Ewins et al.,
//! "MIP-Map Level Selection for Texture Mapping", 1998; OpenGL/Vulkan
//! `textureGrad` LOD definition.

use super::mip::{mip_from_isotropic_footprint, AnisotropicMip};

/// UV partial derivatives with respect to screen x/y, in UV units per pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayDifferential {
    /// `(du/dx, dv/dx)`.
    pub d_dx: [f32; 2],
    /// `(du/dy, dv/dy)`.
    pub d_dy: [f32; 2],
}

impl From<prism_render_architecture::ray_scene::ray_differential::SurfaceRayDifferential>
    for RayDifferential
{
    fn from(
        surface: prism_render_architecture::ray_scene::ray_differential::SurfaceRayDifferential,
    ) -> Self {
        let [d_dx, d_dy] = surface.uv_derivatives();
        Self { d_dx, d_dy }
    }
}

impl RayDifferential {
    /// Build from explicit screen-space UV derivatives.
    #[inline]
    #[must_use]
    pub fn new(d_dx: [f32; 2], d_dy: [f32; 2]) -> Self {
        Self { d_dx, d_dy }
    }

    /// Lengths of the two screen-axis footprint vectors in texels, as
    /// `(len_x, len_y)`.
    #[must_use]
    fn axis_lengths_texels(self, tex_width: u32, tex_height: u32) -> (f32, f32) {
        let w = tex_width as f32;
        let h = tex_height as f32;
        let dx = self.d_dx[0] * w;
        let dy = self.d_dx[1] * h;
        let lx = (dx * dx + dy * dy).sqrt();
        let dx = self.d_dy[0] * w;
        let dy = self.d_dy[1] * h;
        let ly = (dx * dx + dy * dy).sqrt();
        (lx, ly)
    }

    /// Isotropic (trilinear) LOD: `log2(max(len_x, len_y))`, clamped to
    /// `[0, max_mip]`.
    #[must_use]
    pub fn isotropic_mip(self, tex_width: u32, tex_height: u32, max_mip: f32) -> f32 {
        let (lx, ly) = self.axis_lengths_texels(tex_width, tex_height);
        mip_from_isotropic_footprint(lx.max(ly), max_mip)
    }

    /// The major footprint axis in UV units: whichever screen-axis derivative
    /// (`d_dx` or `d_dy`) has the larger texel-space length. This is the step
    /// direction/extent anisotropic filtering walks; feed it to
    /// [`super::anisotropic_taps`]. A degenerate footprint returns `[0, 0]`.
    #[must_use]
    pub fn major_axis_uv(self, tex_width: u32, tex_height: u32) -> [f32; 2] {
        let (lx, ly) = self.axis_lengths_texels(tex_width, tex_height);
        if lx >= ly {
            self.d_dx
        } else {
            self.d_dy
        }
    }

    /// Anisotropic LOD and capped major/minor ratio after flooring both axis
    /// lengths at one texel. Magnification uses one tap; an elongated footprint
    /// uses at most one tap per texel along its major axis, rounded up.
    #[must_use]
    pub fn anisotropic_mip(
        self,
        tex_width: u32,
        tex_height: u32,
        max_mip: f32,
        max_anisotropy: f32,
    ) -> AnisotropicMip {
        let (lx, ly) = self.axis_lengths_texels(tex_width, tex_height);
        let p_max = lx.max(ly).max(1.0);
        let p_min = lx.min(ly).max(1.0);
        let max_aniso = max_anisotropy.max(1.0);
        let anisotropy = (p_max / p_min).clamp(1.0, max_aniso);
        // The per-tap footprint cannot shrink below one texel. If the cap
        // limits the ratio, raise the LOD to cover the remaining major extent.
        let lod = mip_from_isotropic_footprint(p_max / anisotropy, max_mip);
        AnisotropicMip { lod, anisotropy }
    }
}

#[cfg(test)]
mod tests {
    use super::super::anisotropic_taps;
    use super::*;

    #[test]
    fn axis_aligned_derivative_matches_log2() {
        // 1/256 UV per pixel on a 256-texel axis -> 1 texel/pixel footprint.
        let rd = RayDifferential::new([1.0 / 256.0, 0.0], [0.0, 1.0 / 256.0]);
        let lod = rd.isotropic_mip(256, 256, 8.0);
        assert!(lod.abs() < 1.0e-5, "lod={lod}");
    }

    #[test]
    fn doubling_derivative_adds_one_mip() {
        let rd = RayDifferential::new([2.0 / 256.0, 0.0], [0.0, 2.0 / 256.0]);
        let lod = rd.isotropic_mip(256, 256, 8.0);
        assert!((lod - 1.0).abs() < 1.0e-5, "lod={lod}");
    }

    #[test]
    fn isotropic_takes_the_larger_axis() {
        // x axis has 4 texel footprint, y axis 1 texel -> max picks x -> log2(4)=2.
        let rd = RayDifferential::new([4.0 / 256.0, 0.0], [0.0, 1.0 / 256.0]);
        let lod = rd.isotropic_mip(256, 256, 8.0);
        assert!((lod - 2.0).abs() < 1.0e-5, "lod={lod}");
    }

    #[test]
    fn anisotropy_ratio_and_lowered_lod() {
        // major=8 texels, minor=1 texel -> anisotropy 8, lod from 8/8=1 -> 0.
        let rd = RayDifferential::new([8.0 / 256.0, 0.0], [0.0, 1.0 / 256.0]);
        let a = rd.anisotropic_mip(256, 256, 8.0, 16.0);
        assert!(
            (a.anisotropy - 8.0).abs() < 1.0e-4,
            "aniso={}",
            a.anisotropy
        );
        assert!(a.lod.abs() < 1.0e-5, "lod={}", a.lod);
    }

    #[test]
    fn anisotropy_is_capped() {
        let rd = RayDifferential::new([64.0 / 256.0, 0.0], [0.0, 1.0 / 256.0]);
        let a = rd.anisotropic_mip(256, 256, 8.0, 4.0);
        assert!(
            (a.anisotropy - 4.0).abs() < 1.0e-5,
            "aniso={}",
            a.anisotropy
        );
        assert_eq!(a.lod, 4.0, "four taps each cover sixteen texels");
    }

    #[test]
    fn subtexel_axis_ratios_use_one_exact_centre_tap() {
        let center = [0.3, 0.7];
        // Independent texel-space cases include unequal axes, a zero axis,
        // reversed major direction, and the one-texel magnification boundary.
        for (x, y) in [
            (0.5, 0.03125),
            (0.03125, -0.5),
            (0.5, 0.0),
            (0.0, -0.5),
            (0.25, 0.25),
            (1.0, 0.0625),
        ] {
            let rd = RayDifferential::new([x / 256.0, 0.0], [0.0, y / 128.0]);
            for cap in [2.0, 3.0, 8.0, 16.0] {
                let mip = rd.anisotropic_mip(256, 128, 8.0, cap);
                assert_eq!(
                    mip,
                    AnisotropicMip {
                        lod: 0.0,
                        anisotropy: 1.0
                    }
                );
                let taps = anisotropic_taps(center, rd.major_axis_uv(256, 128), &mip);
                assert_eq!(taps.uvs(), &[center], "texel axes=({x}, {y}), cap={cap}");
                assert_eq!(taps.weight(), 1.0);
            }
        }
    }

    #[test]
    fn subtexel_minor_axis_limits_taps_to_the_major_texel_extent() {
        // A one-texel minor floor makes these ratios the major extent until
        // cap16 is reached. Beyond the cap, each tap must cover two texels.
        for (major, minor, ratio, count, lod) in [
            (1.5, 0.03125, 1.5, 2, 0.0),
            (2.5, 0.25, 2.5, 3, 0.0),
            (8.0, 0.5, 8.0, 8, 0.0),
            (8.0, 0.0, 8.0, 8, 0.0),
            (32.0, 0.25, 16.0, 16, 1.0),
        ] {
            for swap_axes in [false, true] {
                let (x, y) = if swap_axes {
                    (minor, major)
                } else {
                    (major, minor)
                };
                let rd = RayDifferential::new([x / 256.0, 0.0], [0.0, y / 128.0]);
                let mip = rd.anisotropic_mip(256, 128, 8.0, 16.0);
                assert_eq!(
                    mip,
                    AnisotropicMip {
                        lod,
                        anisotropy: ratio
                    }
                );
                let axis = rd.major_axis_uv(256, 128);
                assert_eq!(axis, if swap_axes { rd.d_dy } else { rd.d_dx });
                let taps = anisotropic_taps([0.5, 0.5], axis, &mip);
                assert_eq!(taps.len(), count, "major={major}, minor={minor}");
                assert_eq!(taps.lod(), lod);
            }
        }
    }

    #[test]
    fn cap_one_retains_isotropic_lod_and_one_centre_tap() {
        let center = [0.3, 0.7];
        for major in [0.5, 8.0, 32.0] {
            let rd = RayDifferential::new([major / 256.0, 0.0], [0.0, 0.03125 / 128.0]);
            let mip = rd.anisotropic_mip(256, 128, 8.0, 1.0);
            assert_eq!(mip.anisotropy, 1.0);
            assert_eq!(mip.lod, rd.isotropic_mip(256, 128, 8.0));
            let taps = anisotropic_taps(center, rd.major_axis_uv(256, 128), &mip);
            assert_eq!(taps.uvs(), &[center]);
        }
    }

    #[test]
    fn zero_derivative_is_finite_mip_zero() {
        let rd = RayDifferential::new([0.0, 0.0], [0.0, 0.0]);
        let lod = rd.isotropic_mip(1024, 1024, 10.0);
        assert!(lod.is_finite());
        assert_eq!(lod, 0.0);
        for cap in [1.0, 2.0, 16.0] {
            let mip = rd.anisotropic_mip(1024, 1024, 10.0, cap);
            assert_eq!(
                mip,
                AnisotropicMip {
                    lod: 0.0,
                    anisotropy: 1.0
                }
            );
            let center = [0.3, 0.7];
            let taps = anisotropic_taps(center, rd.major_axis_uv(1024, 1024), &mip);
            assert_eq!(taps.uvs(), &[center]);
        }
    }
}
