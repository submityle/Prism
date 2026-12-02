//! A pinhole camera that generates primary rays for the reference tracer.
//!
//! The camera is a classical thin-pinhole model: every primary ray leaves the
//! eye point and passes through a point on a virtual image plane. To honour the
//! crate's determinism policy (no `sin`/`cos`/`tan`), the vertical field of view
//! is supplied as the *tangent* of its half-angle rather than the angle itself,
//! so ray generation needs only multiplies, adds, and a single `sqrt` for
//! direction normalization. Pixel coordinates use the usual convention: `x`
//! grows to the right and `y` grows downward, while the generated rays place
//! `+up` toward the top of the image.

use super::concentric::concentric_disk;
use super::sampler::Sample2;
use super::Vec3;
use crate::ray_scene::ray_differential::{PathRayDifferential, RayDifferentialError};
use crate::ray_scene::traversal::Ray;

/// A pinhole camera defined by an eye point and an orthonormal view frame.
#[derive(Clone, Copy, Debug)]
pub struct PinholeCamera {
    /// Eye (pinhole) position in world space.
    origin: Vec3,
    /// Unit forward (viewing) direction.
    forward: Vec3,
    /// Unit right direction of the image plane.
    right: Vec3,
    /// Unit up direction of the image plane.
    up: Vec3,
    /// Tangent of half the vertical field of view.
    tan_half_fov_y: f32,
    /// Tangent of half the horizontal field of view (`tan_half_fov_y * aspect`).
    tan_half_fov_x: f32,
    /// Lens aperture radius in world units; `0` models an ideal pinhole and
    /// yields an everywhere-sharp image.
    aperture_radius: f32,
    /// Distance along `forward` to the plane that is rendered in perfect focus.
    focus_distance: f32,
}

impl PinholeCamera {
    /// Builds a camera looking from `eye` toward `target`, with `up_hint` giving
    /// the approximate world up, a vertical half-`FOV` of `tan_half_fov_y`
    /// (expressed as a tangent), and an image `aspect` ratio (width / height).
    ///
    /// Returns [`None`] when the frame is degenerate: `eye` coincides with
    /// `target`, `up_hint` is parallel to the view direction, or `aspect` /
    /// `tan_half_fov_y` are non-positive, so no valid frame can be formed.
    /// Non-finite inputs and overflow or underflow that prevents a finite,
    /// nondegenerate frame or horizontal field of view are also rejected.
    #[must_use]
    pub fn look_at(
        eye: Vec3,
        target: Vec3,
        up_hint: Vec3,
        tan_half_fov_y: f32,
        aspect: f32,
    ) -> Option<Self> {
        let tan_half_fov_x = tan_half_fov_y * aspect;
        if !eye.is_finite()
            || !target.is_finite()
            || !up_hint.is_finite()
            || !tan_half_fov_y.is_finite()
            || !aspect.is_finite()
            || !tan_half_fov_x.is_finite()
            || tan_half_fov_y <= 0.0
            || aspect <= 0.0
            || tan_half_fov_x <= 0.0
        {
            return None;
        }
        let forward = target.sub(eye).normalize_or_zero();
        if !forward.is_finite() || forward.length_squared() <= 0.0 {
            return None;
        }
        let right = forward.cross(up_hint).normalize_or_zero();
        if !right.is_finite() || right.length_squared() <= 0.0 {
            return None;
        }
        // Recompute an exactly orthonormal up from the completed frame.
        let up = right.cross(forward);
        if !up.is_finite() || up.length_squared() <= 0.0 {
            return None;
        }
        Some(Self {
            origin: eye,
            forward,
            right,
            up,
            tan_half_fov_y,
            tan_half_fov_x,
            aperture_radius: 0.0,
            focus_distance: 1.0,
        })
    }

    /// The eye position.
    #[must_use]
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Enables a physically based thin-lens model on this camera, giving it a
    /// finite aperture so that only surfaces near the focus plane stay sharp
    /// while nearer and farther geometry blurs into a circle of confusion.
    ///
    /// `aperture_radius` is the lens radius in world units (`0` keeps the ideal
    /// pinhole behaviour), and `focus_distance` is the distance along `forward`
    /// to the plane that is rendered in perfect focus. Returns [`None`] when the
    /// parameters are not usable: a non-finite or negative aperture, or a
    /// non-finite or non-positive focus distance.
    #[must_use]
    pub fn with_thin_lens(mut self, aperture_radius: f32, focus_distance: f32) -> Option<Self> {
        if !aperture_radius.is_finite() || aperture_radius < 0.0 {
            return None;
        }
        if !focus_distance.is_finite() || focus_distance <= 0.0 {
            return None;
        }
        self.aperture_radius = aperture_radius;
        self.focus_distance = focus_distance;
        Some(self)
    }

    /// The lens aperture radius in world units; `0` for an ideal pinhole.
    #[must_use]
    pub fn aperture_radius(&self) -> f32 {
        self.aperture_radius
    }

    /// The focus distance along `forward`, i.e. the depth of the sharp plane.
    #[must_use]
    pub fn focus_distance(&self) -> f32 {
        self.focus_distance
    }

    /// The pinhole image-plane direction for pixel `(px, py)`, expressed in the
    /// view frame so its `forward` component is exactly `1`. This is the shared
    /// core of both the pinhole and thin-lens ray generators.
    fn image_plane_direction(
        &self,
        px: u32,
        py: u32,
        width: u32,
        height: u32,
        sample: Sample2,
    ) -> Vec3 {
        // Guard against a zero-sized film so the mapping never divides by zero.
        let inv_w = if width == 0 {
            1.0
        } else {
            1.0 / (width as f32)
        };
        let inv_h = if height == 0 {
            1.0
        } else {
            1.0 / (height as f32)
        };
        let u = ((px as f32) + sample.x) * inv_w;
        let v = ((py as f32) + sample.y) * inv_h;
        // Normalized device coordinates in `[-1, 1]`, with `+y` pointing up.
        let ndc_x = 2.0 * u - 1.0;
        let ndc_y = 1.0 - 2.0 * v;
        self.forward
            .add(self.right.scale(ndc_x * self.tan_half_fov_x))
            .add(self.up.scale(ndc_y * self.tan_half_fov_y))
    }

    /// Generates the primary ray through pixel `(px, py)` of a `width`×`height`
    /// image, offset within the pixel by the stratified `sample` in `[0, 1)^2`.
    ///
    /// Pixels outside `[0, width) × [0, height)` are still mapped linearly (no
    /// panic); callers normally pass in-range coordinates. Returns a ray with an
    /// infinite `t` interval anchored at the eye.
    #[must_use]
    pub fn primary_ray(&self, px: u32, py: u32, width: u32, height: u32, sample: Sample2) -> Ray {
        let direction = self
            .image_plane_direction(px, py, width, height, sample)
            .normalize_or_zero();
        Ray::new(
            self.origin.to_array(),
            direction.to_array(),
            0.0,
            f32::INFINITY,
        )
    }

    /// Generates a primary ray and its analytic derivatives with respect to
    /// continuous screen coordinates, measured in pixels, in `[x, y]` order.
    /// The pixel jitter is held fixed and increasing `y` moves down the film.
    /// The eye is fixed, so both origin derivatives are exactly zero.
    ///
    /// Finite samples and out-of-film pixel coordinates retain the linear
    /// mapping of [`Self::primary_ray`]. A zero film dimension returns
    /// [`RayDifferentialError::InvalidCamera`], and a non-finite sample returns
    /// [`RayDifferentialError::NonFiniteInput`]. Unrepresentable or degenerate
    /// rays are rejected by [`PathRayDifferential::new`].
    pub fn primary_ray_differential(
        &self,
        px: u32,
        py: u32,
        width: u32,
        height: u32,
        sample: Sample2,
    ) -> Result<PathRayDifferential, RayDifferentialError> {
        self.validate_differential_input(width, height, sample)?;
        let direction = self.image_plane_direction(px, py, width, height, sample);
        let derivatives = self.image_plane_derivatives(width, height);
        // The constructor applies (I - d d^T) / |direction| to each raw
        // direction derivative, including the normalization Jacobian exactly.
        PathRayDifferential::new(
            self.origin.to_array(),
            direction.to_array(),
            [[0.0; 3]; 2],
            derivatives.map(Vec3::to_array),
        )
    }

    fn validate_differential_input(
        &self,
        width: u32,
        height: u32,
        sample: Sample2,
    ) -> Result<(), RayDifferentialError> {
        if !sample.x.is_finite() || !sample.y.is_finite() {
            return Err(RayDifferentialError::NonFiniteInput);
        }
        if width == 0
            || height == 0
            || !self.origin.is_finite()
            || !self.forward.is_finite()
            || !self.right.is_finite()
            || !self.up.is_finite()
            || !self.tan_half_fov_x.is_finite()
            || !self.tan_half_fov_y.is_finite()
            || self.tan_half_fov_x <= 0.0
            || self.tan_half_fov_y <= 0.0
            || !self.aperture_radius.is_finite()
            || self.aperture_radius < 0.0
            || !self.focus_distance.is_finite()
            || self.focus_distance <= 0.0
        {
            return Err(RayDifferentialError::InvalidCamera);
        }
        Ok(())
    }

    /// Derivatives of the unnormalized image-plane direction per screen pixel.
    fn image_plane_derivatives(&self, width: u32, height: u32) -> [Vec3; 2] {
        [
            self.right
                .scale((self.tan_half_fov_x * (1.0 / width as f32)) * 2.0),
            self.up
                .scale((self.tan_half_fov_y * (1.0 / height as f32)) * -2.0),
        ]
    }

    /// Generates a primary ray through pixel `(px, py)` using the thin-lens
    /// model, so the camera's finite aperture produces depth-of-field blur.
    ///
    /// `sample` jitters the sub-pixel position in `[0, 1)^2` exactly as
    /// [`primary_ray`](Self::primary_ray), while `lens` is a second `[0, 1)^2`
    /// sample warped through the area-preserving concentric map
    /// ([`concentric_disk`]) to a uniform point on the lens disk. Driving the
    /// aperture from a dedicated low-discrepancy sample (rather than rejection
    /// sampling an independent stream) keeps the bokeh distribution stratified
    /// and the render deterministic. The pinhole ray is intersected with the
    /// focus
    /// plane at [`focus_distance`](Self::focus_distance) to find the focal point;
    /// the ray is then re-anchored at the sampled lens point and re-aimed at that
    /// focal point. Every ray through a given pixel therefore converges on the
    /// same focal point, keeping surfaces on the focus plane perfectly sharp
    /// regardless of aperture, while off-plane geometry blurs. With a zero
    /// aperture this reduces exactly to the pinhole ray.
    #[must_use]
    pub fn primary_ray_lens(
        &self,
        px: u32,
        py: u32,
        width: u32,
        height: u32,
        sample: Sample2,
        lens: Sample2,
    ) -> Ray {
        // The image-plane direction has a unit `forward` component, so scaling
        // it by `focus_distance` lands exactly on the focus plane (the plane
        // perpendicular to `forward` at that depth).
        let pinhole_dir = self.image_plane_direction(px, py, width, height, sample);
        let focal_point = self.origin.add(pinhole_dir.scale(self.focus_distance));
        // Warp the dedicated lens sample onto the aperture disk with the
        // area-preserving concentric map, preserving its low discrepancy.
        let (lens_x, lens_y) = concentric_disk(lens);
        let lens_offset = self
            .right
            .scale(lens_x * self.aperture_radius)
            .add(self.up.scale(lens_y * self.aperture_radius));
        let lens_origin = self.origin.add(lens_offset);
        let direction = focal_point.sub(lens_origin).normalize_or_zero();
        Ray::new(
            lens_origin.to_array(),
            direction.to_array(),
            0.0,
            f32::INFINITY,
        )
    }

    /// Generates a thin-lens ray and analytic screen derivatives in pixel
    /// units, in `[x, y]` order, with the same mapping as
    /// [`Self::primary_ray_lens`]. The lens sample is held fixed while the
    /// screen position varies: origin derivatives are zero and the raw
    /// direction derivatives are the image-plane derivatives multiplied by
    /// the focus distance. Direction normalization uses its full Jacobian.
    ///
    /// Uses the input errors documented by [`Self::primary_ray_differential`]
    /// and additionally rejects non-finite lens samples, even at zero aperture.
    pub fn primary_ray_lens_differential(
        &self,
        px: u32,
        py: u32,
        width: u32,
        height: u32,
        sample: Sample2,
        lens: Sample2,
    ) -> Result<PathRayDifferential, RayDifferentialError> {
        self.validate_differential_input(width, height, sample)?;
        if !lens.x.is_finite() || !lens.y.is_finite() {
            return Err(RayDifferentialError::NonFiniteInput);
        }
        let pinhole_dir = self.image_plane_direction(px, py, width, height, sample);
        let focal_point = self.origin.add(pinhole_dir.scale(self.focus_distance));
        let (lens_x, lens_y) = concentric_disk(lens);
        let lens_offset = self
            .right
            .scale(lens_x * self.aperture_radius)
            .add(self.up.scale(lens_y * self.aperture_radius));
        let lens_origin = self.origin.add(lens_offset);
        let direction = focal_point.sub(lens_origin);
        let derivatives = self
            .image_plane_derivatives(width, height)
            .map(|derivative| derivative.scale(self.focus_distance).to_array());
        PathRayDifferential::new(
            lens_origin.to_array(),
            direction.to_array(),
            [[0.0; 3]; 2],
            derivatives,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference_pt::sampler::Rng;

    fn basic_camera() -> PinholeCamera {
        PinholeCamera::look_at(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0),
            1.0,
            1.0,
        )
        .expect("valid camera")
    }

    #[test]
    fn degenerate_configurations_are_rejected() {
        // Eye == target.
        assert!(
            PinholeCamera::look_at(Vec3::ZERO, Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), 1.0, 1.0)
                .is_none()
        );
        // Up parallel to view direction.
        assert!(PinholeCamera::look_at(
            Vec3::ZERO,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            1.0,
            1.0,
        )
        .is_none());
        // Non-positive FOV / aspect.
        assert!(PinholeCamera::look_at(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0),
            0.0,
            1.0,
        )
        .is_none());
    }

    #[test]
    fn center_ray_points_forward() {
        let cam = basic_camera();
        // The pixel center of a 1x1 image is the optical axis.
        let ray = cam.primary_ray(0, 0, 1, 1, Sample2 { x: 0.5, y: 0.5 });
        let dir = Vec3::from_array(ray.direction());
        assert!(dir.sub(Vec3::new(0.0, 0.0, -1.0)).length_squared() < 1e-10);
        assert_eq!(ray.origin(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn primary_rays_are_unit_length() {
        let cam = basic_camera();
        for py in 0..16 {
            for px in 0..16 {
                let ray = cam.primary_ray(px, py, 16, 16, Sample2 { x: 0.25, y: 0.75 });
                let dir = Vec3::from_array(ray.direction());
                assert!((dir.length() - 1.0).abs() < 1e-5);
                assert!(dir.is_finite());
            }
        }
    }

    #[test]
    fn image_corners_spread_symmetrically() {
        let cam = basic_camera();
        // Opposite corners mirror through the optical axis.
        let tl = Vec3::from_array(
            cam.primary_ray(0, 0, 2, 2, Sample2 { x: 0.0, y: 0.0 })
                .direction(),
        );
        let br = Vec3::from_array(
            cam.primary_ray(1, 1, 2, 2, Sample2 { x: 1.0, y: 1.0 })
                .direction(),
        );
        assert!((tl.x + br.x).abs() < 1e-6);
        assert!((tl.y + br.y).abs() < 1e-6);
    }

    #[test]
    fn zero_sized_film_does_not_panic() {
        let cam = basic_camera();
        let ray = cam.primary_ray(0, 0, 0, 0, Sample2 { x: 0.5, y: 0.5 });
        assert!(Vec3::from_array(ray.direction()).is_finite());
    }

    #[test]
    fn with_thin_lens_rejects_invalid_parameters() {
        let cam = basic_camera();
        // Negative aperture, non-positive focus distance, and non-finite inputs.
        assert!(cam.with_thin_lens(-0.1, 5.0).is_none());
        assert!(cam.with_thin_lens(0.5, 0.0).is_none());
        assert!(cam.with_thin_lens(0.5, -5.0).is_none());
        assert!(cam.with_thin_lens(f32::NAN, 5.0).is_none());
        assert!(cam.with_thin_lens(0.5, f32::INFINITY).is_none());
        // A pinhole-equivalent zero aperture with a positive focus is accepted.
        let pinhole = cam.with_thin_lens(0.0, 5.0).expect("valid lens");
        assert_eq!(pinhole.aperture_radius(), 0.0);
        assert_eq!(pinhole.focus_distance(), 5.0);
    }

    #[test]
    fn all_lens_rays_converge_on_the_focus_point() {
        // Looking down -z, the focus point of the central pixel is on the axis.
        let focus_distance = 4.0;
        let cam = basic_camera()
            .with_thin_lens(0.75, focus_distance)
            .expect("valid lens");
        let focal_point = Vec3::new(0.0, 0.0, -focus_distance);
        let mut rng = Rng::seed(7);
        for _ in 0..256 {
            let lens = Sample2 {
                x: rng.next_f32(),
                y: rng.next_f32(),
            };
            let ray = cam.primary_ray_lens(0, 0, 1, 1, Sample2 { x: 0.5, y: 0.5 }, lens);
            let origin = Vec3::from_array(ray.origin());
            let dir = Vec3::from_array(ray.direction());
            // March to the focus plane (perpendicular to -z at the focus depth).
            let t = (focal_point.z - origin.z) / dir.z;
            let hit = origin.add(dir.scale(t));
            assert!(hit.sub(focal_point).length_squared() < 1e-6);
            // The lens origin stays within the aperture disk around the eye.
            assert!(origin.sub(cam.origin()).length() <= 0.75 + 1e-4);
            assert!((dir.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn wider_aperture_spreads_the_lens_origin() {
        let narrow = basic_camera().with_thin_lens(0.1, 4.0).expect("valid lens");
        let wide = basic_camera().with_thin_lens(1.0, 4.0).expect("valid lens");
        let mut rng_n = Rng::seed(11);
        let mut rng_w = Rng::seed(11);
        let mut spread_n = 0.0_f32;
        let mut spread_w = 0.0_f32;
        for _ in 0..512 {
            let lens_n = Sample2 {
                x: rng_n.next_f32(),
                y: rng_n.next_f32(),
            };
            let lens_w = Sample2 {
                x: rng_w.next_f32(),
                y: rng_w.next_f32(),
            };
            let rn = narrow.primary_ray_lens(0, 0, 1, 1, Sample2 { x: 0.5, y: 0.5 }, lens_n);
            let rw = wide.primary_ray_lens(0, 0, 1, 1, Sample2 { x: 0.5, y: 0.5 }, lens_w);
            spread_n = spread_n.max(Vec3::from_array(rn.origin()).sub(narrow.origin()).length());
            spread_w = spread_w.max(Vec3::from_array(rw.origin()).sub(wide.origin()).length());
        }
        // The wider lens scatters origins over a visibly larger disk.
        assert!(spread_w > spread_n * 5.0);
    }

    #[test]
    fn zero_aperture_matches_the_pinhole_ray() {
        let cam = basic_camera().with_thin_lens(0.0, 3.0).expect("valid lens");
        let jitter = Sample2 { x: 0.3, y: 0.6 };
        // With a zero aperture the lens sample is scaled away, so any value
        // reproduces the pinhole ray exactly.
        let lens = cam.primary_ray_lens(5, 7, 16, 16, jitter, Sample2 { x: 0.2, y: 0.8 });
        let pin = cam.primary_ray(5, 7, 16, 16, jitter);
        let dl = Vec3::from_array(lens.direction());
        let dp = Vec3::from_array(pin.direction());
        assert!(dl.sub(dp).length_squared() < 1e-10);
        assert_eq!(lens.origin(), pin.origin());
    }

    fn oblique_camera(aspect: f32) -> PinholeCamera {
        PinholeCamera::look_at(
            Vec3::new(1.25, -0.75, 2.0),
            Vec3::new(-0.5, 0.25, -2.0),
            Vec3::new(0.1, 1.0, 0.2),
            0.7,
            aspect,
        )
        .expect("valid oblique camera")
    }

    fn assert_vector_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        let difference = Vec3::from_array(actual)
            .sub(Vec3::from_array(expected))
            .length();
        assert!(
            difference <= tolerance,
            "actual={actual:?}, expected={expected:?}, error={difference}, tolerance={tolerance}"
        );
    }

    fn offset_sample(mut sample: Sample2, axis: usize, offset: f32) -> Sample2 {
        if axis == 0 {
            sample.x += offset;
        } else {
            sample.y += offset;
        }
        sample
    }

    /// Independent oracle: only scalar rays at fractional screen offsets are
    /// differenced; no analytic camera derivative is used to form expectations.
    fn assert_ray_central_differences(
        differential: &PathRayDifferential,
        sample: Sample2,
        scalar_ray: impl Fn(Sample2) -> Ray,
    ) {
        let base = scalar_ray(sample);
        assert_eq!(differential.origin(), base.origin());
        assert_vector_close(differential.direction(), base.direction(), 3e-7);
        assert_eq!(differential.origin_derivatives(), [[0.0; 3]; 2]);
        let direction = Vec3::from_array(differential.direction());
        assert!((direction.length() - 1.0).abs() < 2e-7);
        let epsilon = 1.0 / 32.0;
        for axis in 0..2 {
            let minus = scalar_ray(offset_sample(sample, axis, -epsilon));
            let plus = scalar_ray(offset_sample(sample, axis, epsilon));
            let origin_derivative = Vec3::from_array(plus.origin())
                .sub(Vec3::from_array(minus.origin()))
                .scale(0.5 / epsilon);
            let direction_derivative = Vec3::from_array(plus.direction())
                .sub(Vec3::from_array(minus.direction()))
                .scale(0.5 / epsilon);
            assert_vector_close(
                differential.origin_derivatives()[axis],
                origin_derivative.to_array(),
                1e-6,
            );
            assert_vector_close(
                differential.direction_derivatives()[axis],
                direction_derivative.to_array(),
                3e-6 + 5e-4 * direction_derivative.length(),
            );
            let analytic = Vec3::from_array(differential.direction_derivatives()[axis]);
            assert!(analytic.length() > 0.0);
            assert!(direction.dot(analytic).abs() < 2e-7);
        }
    }

    #[test]
    fn pinhole_differentials_match_scalar_central_differences() {
        for (width, height) in [(9, 9), (37, 19), (19, 37)] {
            let cameras = [basic_camera(), oblique_camera(width as f32 / height as f32)];
            // Include all exact film corners and the exact image center. The
            // corner oracle deliberately samples just outside the film too.
            for cam in cameras {
                for (px, py, sample) in [
                    (0, 0, Sample2 { x: 0.0, y: 0.0 }),
                    (width - 1, 0, Sample2 { x: 1.0, y: 0.0 }),
                    (0, height - 1, Sample2 { x: 0.0, y: 1.0 }),
                    (width - 1, height - 1, Sample2 { x: 1.0, y: 1.0 }),
                    (width / 2, height / 2, Sample2 { x: 0.5, y: 0.5 }),
                ] {
                    let differential = cam
                        .primary_ray_differential(px, py, width, height, sample)
                        .expect("valid primary differential");
                    assert_ray_central_differences(&differential, sample, |jitter| {
                        cam.primary_ray(px, py, width, height, jitter)
                    });
                }
            }
        }
    }

    #[test]
    fn pinhole_center_derivatives_have_pixel_units_and_downward_y() {
        let differential = basic_camera()
            .primary_ray_differential(5, 3, 11, 7, Sample2 { x: 0.5, y: 0.5 })
            .expect("valid primary differential");
        assert_vector_close(
            differential.direction_derivatives()[0],
            [2.0 / 11.0, 0.0, 0.0],
            1e-7,
        );
        assert_vector_close(
            differential.direction_derivatives()[1],
            [0.0, -2.0 / 7.0, 0.0],
            1e-7,
        );
    }

    #[test]
    fn thin_lens_differentials_match_scalar_central_differences_at_fixed_lens() {
        let cam = oblique_camera(37.0 / 19.0)
            .with_thin_lens(0.8, 4.0)
            .expect("valid lens");
        for lens in [
            Sample2 { x: 0.5, y: 0.5 },
            Sample2 { x: 0.1, y: 0.8 },
            Sample2 { x: 1.0, y: 0.0 },
        ] {
            for (px, py, sample) in [
                (0, 0, Sample2 { x: 0.0, y: 0.0 }),
                (18, 9, Sample2 { x: 0.5, y: 0.5 }),
                (36, 18, Sample2 { x: 1.0, y: 1.0 }),
            ] {
                let differential = cam
                    .primary_ray_lens_differential(px, py, 37, 19, sample, lens)
                    .expect("valid thin-lens differential");
                assert_ray_central_differences(&differential, sample, |jitter| {
                    cam.primary_ray_lens(px, py, 37, 19, jitter, lens)
                });
            }
        }
    }

    fn scalar_plane_hit(cam: &PinholeCamera, ray: Ray, depth: f32) -> Vec3 {
        let origin = Vec3::from_array(ray.origin());
        let direction = Vec3::from_array(ray.direction());
        let t = (depth - origin.sub(cam.origin).dot(cam.forward)) / direction.dot(cam.forward);
        origin.add(direction.scale(t))
    }

    /// Differentiate a ray/plane intersection independently of camera mapping.
    fn differential_plane_hit(
        cam: &PinholeCamera,
        ray: &PathRayDifferential,
        depth: f32,
    ) -> (Vec3, [Vec3; 2]) {
        let origin = Vec3::from_array(ray.origin());
        let direction = Vec3::from_array(ray.direction());
        let denominator = direction.dot(cam.forward);
        let t = (depth - origin.sub(cam.origin).dot(cam.forward)) / denominator;
        let derivatives = core::array::from_fn(|axis| {
            let do_ds = Vec3::from_array(ray.origin_derivatives()[axis]);
            let dd_ds = Vec3::from_array(ray.direction_derivatives()[axis]);
            let dt_ds = -(do_ds.dot(cam.forward) + t * dd_ds.dot(cam.forward)) / denominator;
            do_ds.add(dd_ds.scale(t)).add(direction.scale(dt_ds))
        });
        (origin.add(direction.scale(t)), derivatives)
    }

    #[test]
    fn thin_lens_focus_and_defocus_plane_derivatives_match_central_differences() {
        let cam = oblique_camera(37.0 / 19.0)
            .with_thin_lens(0.8, 4.0)
            .expect("valid lens");
        let sample = Sample2 { x: 0.3, y: 0.6 };
        let lenses = [Sample2 { x: 0.1, y: 0.8 }, Sample2 { x: 0.9, y: 0.2 }];
        let epsilon = 1.0 / 32.0;
        for depth in [1.5, 4.0, 9.0] {
            let mut hits = Vec::new();
            for lens in lenses {
                let differential = cam
                    .primary_ray_lens_differential(13, 7, 37, 19, sample, lens)
                    .expect("valid thin-lens differential");
                let (hit, derivatives) = differential_plane_hit(&cam, &differential, depth);
                hits.push((hit, derivatives));
                for (axis, derivative) in derivatives.iter().enumerate() {
                    let minus = scalar_plane_hit(
                        &cam,
                        cam.primary_ray_lens(
                            13,
                            7,
                            37,
                            19,
                            offset_sample(sample, axis, -epsilon),
                            lens,
                        ),
                        depth,
                    );
                    let plus = scalar_plane_hit(
                        &cam,
                        cam.primary_ray_lens(
                            13,
                            7,
                            37,
                            19,
                            offset_sample(sample, axis, epsilon),
                            lens,
                        ),
                        depth,
                    );
                    let expected = plus.sub(minus).scale(0.5 / epsilon);
                    assert_vector_close(
                        derivative.to_array(),
                        expected.to_array(),
                        2e-5 + 5e-4 * expected.length(),
                    );
                }
            }
            if depth == cam.focus_distance() {
                assert_vector_close(hits[0].0.to_array(), hits[1].0.to_array(), 2e-6);
                for axis in 0..2 {
                    assert_vector_close(
                        hits[0].1[axis].to_array(),
                        hits[1].1[axis].to_array(),
                        2e-6,
                    );
                }
            } else {
                assert!(hits[0].0.sub(hits[1].0).length() > 0.1);
            }
        }
    }

    #[test]
    fn zero_aperture_differentials_match_pinhole() {
        let cam = oblique_camera(1.7)
            .with_thin_lens(0.0, 3.0)
            .expect("valid lens");
        let sample = Sample2 { x: 0.3, y: 0.6 };
        let pinhole = cam
            .primary_ray_differential(5, 7, 17, 10, sample)
            .expect("valid primary differential");
        for lens in [Sample2 { x: 0.1, y: 0.8 }, Sample2 { x: 0.9, y: 0.2 }] {
            let differential = cam
                .primary_ray_lens_differential(5, 7, 17, 10, sample, lens)
                .expect("valid thin-lens differential");
            assert_eq!(differential.origin(), pinhole.origin());
            assert_eq!(
                differential.origin_derivatives(),
                pinhole.origin_derivatives()
            );
            assert_vector_close(differential.direction(), pinhole.direction(), 3e-7);
            for axis in 0..2 {
                assert_vector_close(
                    differential.direction_derivatives()[axis],
                    pinhole.direction_derivatives()[axis],
                    3e-7,
                );
            }
        }
    }

    #[test]
    fn differentials_reject_zero_film_and_non_finite_samples() {
        let cam = basic_camera();
        let sample = Sample2 { x: 0.5, y: 0.5 };
        for (width, height) in [(0, 0), (0, 19), (37, 0)] {
            assert!(matches!(
                cam.primary_ray_differential(0, 0, width, height, sample),
                Err(RayDifferentialError::InvalidCamera)
            ));
            assert!(matches!(
                cam.primary_ray_lens_differential(0, 0, width, height, sample, sample),
                Err(RayDifferentialError::InvalidCamera)
            ));
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for invalid in [Sample2 { x: value, y: 0.5 }, Sample2 { x: 0.5, y: value }] {
                assert!(matches!(
                    cam.primary_ray_differential(0, 0, 37, 19, invalid),
                    Err(RayDifferentialError::NonFiniteInput)
                ));
                assert!(matches!(
                    cam.primary_ray_lens_differential(0, 0, 37, 19, invalid, sample),
                    Err(RayDifferentialError::NonFiniteInput)
                ));
                // A zero aperture must still reject an invalid lens sample.
                assert!(matches!(
                    cam.primary_ray_lens_differential(0, 0, 37, 19, sample, invalid),
                    Err(RayDifferentialError::NonFiniteInput)
                ));
            }
        }
        // Preserve the scalar camera's linear extrapolation for finite inputs.
        let outside = Sample2 { x: -0.25, y: 1.25 };
        let differential = cam
            .primary_ray_differential(42, 27, 37, 19, outside)
            .expect("finite extrapolated screen position");
        assert_ray_central_differences(&differential, outside, |jitter| {
            cam.primary_ray(42, 27, 37, 19, jitter)
        });
    }

    #[test]
    fn look_at_rejects_non_finite_inputs_and_overflowed_frames() {
        let eye = Vec3::ZERO;
        let target = Vec3::new(0.0, 0.0, -1.0);
        let up = Vec3::new(0.0, 1.0, 0.0);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for axis in 0..3 {
                let mut bad_eye = eye.to_array();
                bad_eye[axis] = value;
                let mut bad_target = target.to_array();
                bad_target[axis] = value;
                let mut bad_up = up.to_array();
                bad_up[axis] = value;
                assert!(
                    PinholeCamera::look_at(Vec3::from_array(bad_eye), target, up, 1.0, 1.0)
                        .is_none()
                );
                assert!(
                    PinholeCamera::look_at(eye, Vec3::from_array(bad_target), up, 1.0, 1.0)
                        .is_none()
                );
                assert!(
                    PinholeCamera::look_at(eye, target, Vec3::from_array(bad_up), 1.0, 1.0)
                        .is_none()
                );
            }
            assert!(PinholeCamera::look_at(eye, target, up, value, 1.0).is_none());
            assert!(PinholeCamera::look_at(eye, target, up, 1.0, value).is_none());
        }
        assert!(PinholeCamera::look_at(eye, target, up, f32::MAX, 2.0).is_none());
        assert!(
            PinholeCamera::look_at(eye, target, up, f32::MIN_POSITIVE, f32::MIN_POSITIVE).is_none()
        );
        assert!(PinholeCamera::look_at(
            Vec3::new(f32::MAX, 0.0, 0.0),
            Vec3::new(-f32::MAX, 0.0, 0.0),
            up,
            1.0,
            1.0,
        )
        .is_none());
        assert!(PinholeCamera::look_at(eye, Vec3::new(f32::MAX, 0.0, 0.0), up, 1.0, 1.0).is_none());
        assert!(
            PinholeCamera::look_at(eye, target, Vec3::new(f32::MAX, f32::MAX, 0.0), 1.0, 1.0)
                .is_none()
        );
    }
}
