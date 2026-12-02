//! Independent numerical gates for the public ray-differential contract.
//!
//! The oracle traces ordinary f64 rays at displaced sample coordinates. It
//! intersects a plane, obtains barycentrics from signed subtriangle areas,
//! interpolates attributes, and applies scalar reflection/Snell transmission.
//! Only central differences of those complete traces supply reference
//! derivatives: none of the implementation's differential formulas are used.

use prism_render_architecture::ray_scene::ray_differential::{
    PathRayDifferential, RayDifferentialError as Error, SurfaceRayDifferential,
};

type V3 = [f64; 3];

#[test]
fn checked_unit_producer_retains_base_and_rejects_inconsistent_tangent_data() {
    let ray = PathRayDifferential::new(
        [0.1, -0.2, 3.0],
        [0.3, 0.4, -1.0],
        [[0.0; 3]; 2],
        [[0.1, -0.2, 0.3], [-0.1, 0.4, 0.2]],
    )
    .unwrap();
    let retained = PathRayDifferential::from_unit_ray(
        ray.origin(),
        ray.direction(),
        ray.origin_derivatives(),
        ray.direction_derivatives(),
    )
    .unwrap();
    assert_eq!(retained, ray);
    assert_eq!(
        PathRayDifferential::from_unit_ray([0.0; 3], [0.0, 0.0, 2.0], [[0.0; 3]; 2], [[0.0; 3]; 2]),
        Err(Error::InconsistentUnitRay)
    );
    assert_eq!(
        PathRayDifferential::from_unit_ray(
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [[0.0; 3]; 2],
            [[0.0, 0.0, 0.1], [0.0; 3]]
        ),
        Err(Error::InconsistentUnitRay)
    );
    assert_eq!(
        PathRayDifferential::from_unit_ray(
            [f32::NAN, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [[0.0; 3]; 2],
            [[0.0; 3]; 2]
        ),
        Err(Error::NonFiniteInput)
    );
}

const ZERO: [[f32; 3]; 2] = [[0.0; 3]; 2];
const FLAT_UV: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
const FLAT_NORMAL: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
const FLAT_POSITIONS: [[f32; 3]; 3] = [[-4.0, -3.0, 0.0], [5.0, -3.0, 0.0], [-1.0, 6.0, 0.0]];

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
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: V3) -> V3 {
    let length = dot(a, a).sqrt();
    assert!(length.is_finite() && length > 0.0);
    mul(a, length.recip())
}

fn f64v(a: [f32; 3]) -> V3 {
    a.map(f64::from)
}

fn f32v(a: V3) -> [f32; 3] {
    a.map(|v| v as f32)
}

#[derive(Clone, Copy)]
struct Ray {
    origin: V3,
    direction: V3,
}

#[derive(Clone, Copy)]
struct Family {
    origin: [f32; 3],
    direction: [f32; 3],
    do_ds: [[f32; 3]; 2],
    dd_ds: [[f32; 3]; 2],
}

impl Family {
    // Perturb the caller's UNNORMALIZED input, then normalize the new ray.
    fn sample(self, s: [f64; 2]) -> Ray {
        let perturb = |base, derivatives: [[f32; 3]; 2]| {
            add(
                f64v(base),
                add(
                    mul(f64v(derivatives[0]), s[0]),
                    mul(f64v(derivatives[1]), s[1]),
                ),
            )
        };
        Ray {
            origin: perturb(self.origin, self.do_ds),
            direction: unit(perturb(self.direction, self.dd_ds)),
        }
    }

    fn path(self) -> PathRayDifferential {
        PathRayDifferential::new(self.origin, self.direction, self.do_ds, self.dd_ds)
            .expect("finite, nonzero incident ray")
    }
}

#[derive(Clone, Copy)]
struct Triangle {
    positions: [[f32; 3]; 3],
    uvs: [[f32; 2]; 3],
    normals: [[f32; 3]; 3],
}

#[derive(Clone, Copy)]
struct Hit {
    distance: f64,
    position: V3,
    normal: V3,
    geometry_normal: V3,
    uv: [f64; 2],
}

impl Triangle {
    fn trace(self, ray: Ray) -> Hit {
        let p = self.positions.map(f64v);
        let plane = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let distance = dot(sub(p[0], ray.origin), plane) / dot(ray.direction, plane);
        assert!(distance.is_finite() && distance >= 0.0);
        let position = add(ray.origin, mul(ray.direction, distance));
        // Area ratios, rather than the implementation's dual-edge solve.
        let area = dot(plane, plane);
        let weights: [f64; 3] = core::array::from_fn(|i| {
            dot(
                cross(sub(p[(i + 1) % 3], position), sub(p[(i + 2) % 3], position)),
                plane,
            ) / area
        });
        assert!(weights.iter().all(|w| *w >= -1e-9 && *w <= 1.0 + 1e-9));
        let raw_normal = core::array::from_fn(|c| {
            (0..3)
                .map(|i| weights[i] * f64::from(self.normals[i][c]))
                .sum()
        });
        let mut normal = unit(raw_normal);
        if dot(normal, ray.direction) > 0.0 {
            normal = mul(normal, -1.0);
        }
        Hit {
            distance,
            position,
            normal,
            geometry_normal: unit(plane),
            uv: core::array::from_fn(|c| {
                (0..3).map(|i| weights[i] * f64::from(self.uvs[i][c])).sum()
            }),
        }
    }

    fn at(self, path: PathRayDifferential, distance: f64) -> SurfaceRayDifferential {
        path.at_triangle(distance as f32, self.positions, self.uvs, self.normals)
            .expect("reference ray hits the triangle at a physical distance")
    }
}

#[derive(Clone, Copy, Debug)]
enum Scatter {
    Reflect,
    Refract(f64),
}

impl Scatter {
    fn trace(self, incoming: Ray, hit: Hit) -> Ray {
        let normal_component = mul(hit.normal, dot(incoming.direction, hit.normal));
        let tangent = sub(incoming.direction, normal_component);
        let direction = match self {
            Self::Reflect => sub(tangent, normal_component),
            Self::Refract(1.0) => incoming.direction,
            Self::Refract(eta) => {
                let tangent = mul(tangent, eta);
                let normal_squared = 1.0 - dot(tangent, tangent);
                assert!(normal_squared > 0.0, "oracle is away from TIR/critical");
                sub(tangent, mul(hit.normal, normal_squared.sqrt()))
            }
        };
        Ray {
            origin: hit.position,
            direction: unit(direction),
        }
    }

    fn path(self, hit: SurfaceRayDifferential) -> PathRayDifferential {
        match self {
            Self::Reflect => hit.reflected(),
            Self::Refract(eta) => hit.refracted(eta as f32),
        }
        .expect("regular specular event")
    }
}

fn close(label: &str, actual: f64, expected: f64, absolute: f64, relative: f64) {
    let tolerance = absolute + relative * expected.abs();
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:e}, oracle={expected:e}, tolerance={tolerance:e}"
    );
}

fn vector<const N: usize>(label: &str, actual: [f32; N], expected: [f64; N], scale: f64) {
    for c in 0..N {
        close(label, f64::from(actual[c]), expected[c], 4e-6 * scale, 5e-4);
    }
}

// Check two step sizes so a noisy/unconverged oracle cannot approve a result.
fn central<const N: usize>(
    evaluate: impl Fn([f64; 2]) -> [f64; N],
    axis: usize,
    scale: f64,
) -> [f64; N] {
    let differentiate = |h: f64| {
        let mut s = [0.0; 2];
        s[axis] = h;
        let plus = evaluate(s);
        s[axis] = -h;
        let minus = evaluate(s);
        core::array::from_fn::<_, N, _>(|c| (plus[c] - minus[c]) / (2.0 * h))
    };
    let coarse = differentiate(2e-4);
    let fine = differentiate(1e-4);
    for c in 0..N {
        close(
            "central difference convergence",
            coarse[c],
            fine[c],
            2e-7 * scale,
            2e-6,
        );
    }
    fine
}

fn check_path(actual: PathRayDifferential, evaluate: impl Fn([f64; 2]) -> Ray, scale: f64) {
    let expected = evaluate([0.0; 2]);
    vector("path origin", actual.origin(), expected.origin, scale);
    vector(
        "path direction",
        actual.direction(),
        expected.direction,
        1.0,
    );
    close(
        "unit path",
        dot(f64v(actual.direction()), f64v(actual.direction())),
        1.0,
        1e-6,
        0.0,
    );
    for axis in 0..2 {
        vector(
            "origin derivative",
            actual.origin_derivatives()[axis],
            central(|s| evaluate(s).origin, axis, scale),
            scale,
        );
        vector(
            "direction derivative",
            actual.direction_derivatives()[axis],
            central(|s| evaluate(s).direction, axis, 1.0),
            1.0,
        );
        let derivative = f64v(actual.direction_derivatives()[axis]);
        close(
            "direction derivative tangent to sphere",
            dot(f64v(actual.direction()), derivative),
            0.0,
            2e-6 * dot(derivative, derivative).sqrt().max(1.0),
            0.0,
        );
    }
}

fn check_surface(actual: SurfaceRayDifferential, evaluate: impl Fn([f64; 2]) -> Hit, scale: f64) {
    let expected = evaluate([0.0; 2]);
    vector("hit position", actual.position(), expected.position, scale);
    vector("shading normal", actual.normal(), expected.normal, 1.0);
    vector(
        "geometry normal",
        actual.geometry_normal(),
        expected.geometry_normal,
        1.0,
    );
    vector("hit UV", actual.uv(), expected.uv, 1.0);
    let mut uv_derivatives = [[0.0; 2]; 2];
    for (axis, uv_derivative) in uv_derivatives.iter_mut().enumerate() {
        vector(
            "hit position derivative",
            actual.position_derivatives()[axis],
            central(|s| evaluate(s).position, axis, scale),
            scale,
        );
        vector(
            "shading normal derivative",
            actual.normal_derivatives()[axis],
            central(|s| evaluate(s).normal, axis, 1.0),
            1.0,
        );
        *uv_derivative = central(|s| evaluate(s).uv, axis, 1.0);
        vector(
            "UV derivative",
            actual.uv_derivatives()[axis],
            *uv_derivative,
            1.0,
        );
    }
    let [dx, dy] = uv_derivatives;
    close(
        "UV area from traced footprint",
        f64::from(actual.uv_area().unwrap()),
        (dx[0] * dy[1] - dx[1] * dy[0]).abs(),
        2e-7,
        1e-3,
    );
}

fn fixture() -> (Family, Triangle) {
    let triangle = Triangle {
        positions: [[-2.0, -1.0, 0.3], [3.0, -1.2, 1.1], [-0.7, 3.1, -0.4]],
        uvs: [[0.2, -0.7], [2.4, 0.6], [-0.3, 1.7]],
        normals: [[0.2, 0.1, 2.0], [-0.4, 0.3, 1.3], [0.2, -0.3, 0.8]],
    };
    let target = add(
        mul(f64v(triangle.positions[0]), 0.3),
        add(
            mul(f64v(triangle.positions[1]), 0.35),
            mul(f64v(triangle.positions[2]), 0.35),
        ),
    );
    let direction = [0.4, -0.3, -2.7];
    let family = Family {
        origin: f32v(sub(target, mul(unit(f64v(direction)), 3.0))),
        direction,
        do_ds: [[0.2, 0.03, -0.12], [-0.07, 0.11, 0.09]],
        dd_ds: [[0.3, -0.2, 1.1], [0.15, 0.4, -0.7]],
    };
    (family, triangle)
}

fn flat_triangle() -> Triangle {
    Triangle {
        positions: FLAT_POSITIONS,
        uvs: FLAT_UV,
        normals: FLAT_NORMAL,
    }
}

fn flat_family() -> Family {
    Family {
        origin: [0.0, 0.0, 3.0],
        direction: [0.0, 0.0, -2.0],
        do_ds: ZERO,
        dd_ds: ZERO,
    }
}

fn hit(family: Family, triangle: Triangle) -> SurfaceRayDifferential {
    triangle.at(
        family.path(),
        triangle.trace(family.sample([0.0; 2])).distance,
    )
}

#[test]
fn raw_direction_normalization_jacobian_matches_displaced_rays() {
    let (family, _) = fixture();
    for magnitude in [1e-12_f32, 0.25, 1.0, 17.0, 1e12] {
        let family = Family {
            direction: family.direction.map(|v| v * magnitude),
            dd_ds: family.dd_ds.map(|d| d.map(|v| v * magnitude)),
            ..family
        };
        check_path(family.path(), |s| family.sample(s), 1.0);
    }
}

#[test]
fn radial_direction_changes_have_zero_first_order_angular_motion() {
    let family = Family {
        direction: [2.0, -3.0, -6.0],
        dd_ds: [[4.0, -6.0, -12.0], [-1.0, 1.5, 3.0]],
        ..flat_family()
    };
    check_path(family.path(), |s| family.sample(s), 1.0);
    for d in family.path().direction_derivatives() {
        vector("pure radial perturbation", d, [0.0; 3], 1.0);
    }
}

#[test]
fn orthographic_origin_motion_on_a_tilted_plane_matches_retracing() {
    let (family, triangle) = fixture();
    let family = Family {
        dd_ds: ZERO,
        ..family
    };
    check_surface(
        hit(family, triangle),
        |s| triangle.trace(family.sample(s)),
        1.0,
    );
}

#[test]
fn perspective_direction_motion_and_combined_origin_motion_match_retracing() {
    let (family, triangle) = fixture();
    for do_ds in [ZERO, family.do_ds] {
        let family = Family { do_ds, ..family };
        check_surface(
            hit(family, triangle),
            |s| triangle.trace(family.sample(s)),
            1.0,
        );
    }
}

#[test]
fn sheared_reversed_constant_and_rank_one_uv_maps_remain_valid() {
    let (family, triangle) = fixture();
    for uvs in [
        triangle.uvs,
        [[1.3, -0.2], [-2.0, 0.5], [0.6, 2.1]],
        [[7.0, -11.0]; 3],
        [[0.0, 3.0], [2.0, 3.0], [-1.0, 3.0]],
        [[4.0, 0.0], [4.0, -2.0], [4.0, 5.0]],
    ] {
        let triangle = Triangle { uvs, ..triangle };
        check_surface(
            hit(family, triangle),
            |s| triangle.trace(family.sample(s)),
            1.0,
        );
    }
    let constant = hit(
        family,
        Triangle {
            uvs: [[7.0, -11.0]; 3],
            ..triangle
        },
    );
    assert_eq!(constant.uv_derivatives(), [[0.0; 2]; 2]);
    assert_eq!(constant.uv_area(), Ok(0.0));
}

#[test]
fn triangle_scale_sweep_preserves_dimensionless_footprints() {
    let (family, triangle) = fixture();
    for exponent in -12..=12 {
        let scale = 10.0_f32.powi(exponent);
        let family = Family {
            origin: family.origin.map(|v| v * scale),
            do_ds: family.do_ds.map(|d| d.map(|v| v * scale)),
            ..family
        };
        let triangle = Triangle {
            positions: triangle.positions.map(|p| p.map(|v| v * scale)),
            ..triangle
        };
        check_surface(
            hit(family, triangle),
            |s| triangle.trace(family.sample(s)),
            f64::from(scale),
        );
    }
}

#[test]
fn nonunit_smooth_normals_are_interpolated_before_normalizing() {
    let (family, triangle) = fixture();
    let expected = triangle.trace(family.sample([0.0; 2]));
    let pre_normalized = Triangle {
        normals: triangle.normals.map(|n| f32v(unit(f64v(n)))),
        ..triangle
    };
    assert!(
        dot(
            sub(
                expected.normal,
                pre_normalized.trace(family.sample([0.0; 2])).normal
            ),
            sub(
                expected.normal,
                pre_normalized.trace(family.sample([0.0; 2])).normal
            )
        ) > 1e-4,
        "fixture must distinguish interpolation order"
    );
    for magnitude in [1e-12_f32, 0.25, 3.0, 1e12] {
        let triangle = Triangle {
            normals: triangle.normals.map(|n| n.map(|v| v * magnitude)),
            ..triangle
        };
        check_surface(
            hit(family, triangle),
            |s| triangle.trace(family.sample(s)),
            1.0,
        );
    }
}

#[test]
fn shading_normal_orientation_and_triangle_winding_are_independent() {
    let (family, triangle) = fixture();
    for flip_normals in [false, true] {
        for reverse_winding in [false, true] {
            let mut triangle = triangle;
            if flip_normals {
                triangle.normals = triangle.normals.map(|n| n.map(|v| -v));
            }
            if reverse_winding {
                triangle.positions.swap(1, 2);
                triangle.uvs.swap(1, 2);
                triangle.normals.swap(1, 2);
            }
            let surface = hit(family, triangle);
            check_surface(surface, |s| triangle.trace(family.sample(s)), 1.0);
            assert!(dot(f64v(surface.normal()), family.sample([0.0; 2]).direction) < 0.0);
            check_path(
                surface.reflected().unwrap(),
                |s| {
                    let ray = family.sample(s);
                    Scatter::Reflect.trace(ray, triangle.trace(ray))
                },
                1.0,
            );
        }
    }
}

#[test]
fn reflection_matches_independent_scalar_scattering() {
    let (family, triangle) = fixture();
    let actual = hit(family, triangle).reflected().unwrap();
    check_path(
        actual,
        |s| {
            let ray = family.sample(s);
            Scatter::Reflect.trace(ray, triangle.trace(ray))
        },
        1.0,
    );
    assert!(actual
        .direction_derivatives()
        .iter()
        .flatten()
        .any(|v| v.abs() > 0.02));
}

#[test]
fn snell_derivatives_cover_both_index_orderings_and_identity() {
    let (family, triangle) = fixture();
    for eta in [0.5_f32, 0.75, 1.0, 1.25, 1.5] {
        let scatter = Scatter::Refract(f64::from(eta));
        check_path(
            scatter.path(hit(family, triangle)),
            |s| {
                let ray = family.sample(s);
                scatter.trace(ray, triangle.trace(ray))
            },
            1.0,
        );
    }
}

#[test]
fn differentiated_normal_override_keeps_geometry_and_drives_scattering() {
    let (family, triangle) = fixture();
    let original = hit(family, triangle);
    let raw = [0.1, -0.2, 2.0];
    let derivatives = [[0.3, 0.1, -0.2], [-0.2, 0.4, 0.1]];
    for sign in [1.0_f32, -1.0] {
        let changed = original
            .with_shading_normal(
                raw.map(|v| v * sign),
                derivatives.map(|d| d.map(|v| v * sign)),
            )
            .unwrap();
        assert_eq!(changed.position(), original.position());
        assert_eq!(
            changed.position_derivatives(),
            original.position_derivatives()
        );
        assert_eq!(changed.geometry_normal(), original.geometry_normal());
        assert_eq!(changed.uv_derivatives(), original.uv_derivatives());
        let evaluate = |s| {
            let ray = family.sample(s);
            let mut hit = triangle.trace(ray);
            let value = add(
                f64v(raw),
                add(
                    mul(f64v(derivatives[0]), s[0]),
                    mul(f64v(derivatives[1]), s[1]),
                ),
            );
            hit.normal = unit(value);
            if dot(hit.normal, ray.direction) > 0.0 {
                hit.normal = mul(hit.normal, -1.0);
            }
            hit
        };
        check_surface(changed, evaluate, 1.0);
        for scatter in [
            Scatter::Reflect,
            Scatter::Refract(0.75),
            Scatter::Refract(1.25),
        ] {
            check_path(
                scatter.path(changed),
                |s| scatter.trace(family.sample(s), evaluate(s)),
                1.0,
            );
        }
    }
    assert_eq!(
        original.with_shading_normal([0.0; 3], ZERO),
        Err(Error::DegenerateNormal)
    );
    assert_eq!(
        original.with_shading_normal([f32::NAN, 0.0, 1.0], ZERO),
        Err(Error::NonFiniteInput)
    );
    let mut bad = ZERO;
    bad[1][2] = f32::INFINITY;
    assert_eq!(
        original.with_shading_normal([0.0, 0.0, 1.0], bad),
        Err(Error::NonFiniteInput)
    );
}

fn two_hop(scatter: Scatter) {
    let (family, first) = fixture();
    let first_ray = family.sample([0.0; 2]);
    let outgoing = scatter.trace(first_ray, first.trace(first_ray));
    // A separate, oblique receiver with ample interior margin. This geometry
    // is frozen for all samples; it does not follow each perturbed ray.
    let center = add(outgoing.origin, mul(outgoing.direction, 5.0));
    let normal = unit(add(outgoing.direction, [0.12, -0.08, 0.0]));
    let u = unit(cross(normal, [0.0, 1.0, 0.0]));
    let v = unit(cross(normal, u));
    let second = Triangle {
        positions: [
            f32v(add(center, add(mul(u, -8.0), mul(v, -6.0)))),
            f32v(add(center, add(mul(u, 8.0), mul(v, -6.0)))),
            f32v(add(center, mul(v, 10.0))),
        ],
        uvs: [[0.2, 0.7], [3.0, -0.3], [-0.5, 2.0]],
        normals: [
            f32v(add(normal, mul(u, 0.1))),
            f32v(mul(add(normal, mul(v, 0.15)), 2.0)),
            f32v(mul(sub(normal, mul(u, 0.12)), 0.7)),
        ],
    };
    let path = scatter.path(hit(family, first));
    check_surface(
        second.at(path, second.trace(outgoing).distance),
        |s| {
            let ray = family.sample(s);
            second.trace(scatter.trace(ray, first.trace(ray)))
        },
        10.0,
    );
}

#[test]
fn reflection_then_second_triangle_preserves_the_original_sample_axes() {
    two_hop(Scatter::Reflect);
}

#[test]
fn transmission_then_second_triangle_preserves_the_original_sample_axes() {
    for eta in [0.75, 1.0, 1.25] {
        two_hop(Scatter::Refract(eta));
    }
}

#[test]
fn known_zero_footprint_stays_zero_through_both_specular_events() {
    let family = flat_family();
    let surface = hit(family, flat_triangle());
    assert_eq!(surface.position_derivatives(), ZERO);
    assert_eq!(surface.normal_derivatives(), ZERO);
    assert_eq!(surface.uv_derivatives(), [[0.0; 2]; 2]);
    for scatter in [
        Scatter::Reflect,
        Scatter::Refract(0.75),
        Scatter::Refract(1.25),
    ] {
        let path = scatter.path(surface);
        assert_eq!(path.origin_derivatives(), ZERO);
        assert_eq!(path.direction_derivatives(), ZERO);
    }
}

#[test]
fn physical_hit_distance_plane_membership_and_triangle_bounds_are_checked() {
    let triangle = flat_triangle();
    let family = flat_family();
    let path = family.path();
    assert!(path
        .at_triangle(3.0, triangle.positions, triangle.uvs, triangle.normals)
        .is_ok());
    for distance in [-1.0, 0.0, 1.5, 2.9, 3.1, 6.0] {
        assert_eq!(
            path.at_triangle(distance, triangle.positions, triangle.uvs, triangle.normals),
            Err(Error::InvalidHit),
            "distance={distance}"
        );
    }
    let outside = Family {
        origin: [20.0, 0.0, 3.0],
        ..family
    }
    .path();
    assert_eq!(
        outside.at_triangle(3.0, triangle.positions, triangle.uvs, triangle.normals),
        Err(Error::InvalidHit)
    );
    let behind = Family {
        direction: [0.0, 0.0, 2.0],
        ..family
    }
    .path();
    assert_eq!(
        behind.at_triangle(3.0, triangle.positions, triangle.uvs, triangle.normals),
        Err(Error::InvalidHit)
    );
    // Zero distance is a valid hit at the origin, and exact edges/vertices
    // belong to the triangle. The latter intentionally bypass central FD.
    for origin in [
        [0.0, 0.0, 0.0],
        triangle.positions[0],
        triangle.positions[1],
        triangle.positions[2],
        [0.5, -3.0, 0.0],
    ] {
        let path = Family { origin, ..family }.path();
        assert!(
            path.at_triangle(0.0, triangle.positions, triangle.uvs, triangle.normals)
                .is_ok(),
            "origin={origin:?}"
        );
    }
}

#[test]
fn exact_parallelism_is_rejected_but_finite_near_grazing_is_not_clamped() {
    let triangle = flat_triangle();
    let parallel = Family {
        direction: [1.0, 0.0, 0.0],
        ..flat_family()
    }
    .path();
    assert_eq!(
        parallel.at_triangle(3.0, triangle.positions, triangle.uvs, triangle.normals),
        Err(Error::GrazingIntersection)
    );
    for slope in [1e-2_f32, 1e-4, 1e-6] {
        let direction = [1.0, 0.0, -slope];
        let family = Family {
            origin: f32v(mul(unit(f64v(direction)), -1.0)),
            direction,
            // Tiny sample motion remains inside the receiver at both steps.
            do_ds: [[0.0, 0.1, 0.0], [0.0, 0.0, slope * 0.1]],
            dd_ds: ZERO,
        };
        let surface = hit(family, triangle);
        check_surface(surface, |s| triangle.trace(family.sample(s)), 1.0);
        assert!(surface.position_derivatives()[1][0] > 0.09);
    }
}

#[test]
fn degenerate_geometry_zero_directions_and_cancelled_normals_are_rejected() {
    assert_eq!(
        PathRayDifferential::new([0.0; 3], [0.0; 3], ZERO, ZERO),
        Err(Error::DegenerateDirection)
    );
    let path = flat_family().path();
    for positions in [[[0.0; 3]; 3], [[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]] {
        assert_eq!(
            path.at_triangle(3.0, positions, FLAT_UV, FLAT_NORMAL),
            Err(Error::DegenerateTriangle)
        );
    }
    assert_eq!(
        path.at_triangle(3.0, FLAT_POSITIONS, FLAT_UV, [[0.0; 3]; 3]),
        Err(Error::DegenerateNormal)
    );
    // Exact binary barycentrics (1/2, 1/4, 1/4) cancel finite, nonzero
    // vertex normals. This catches validation of vertices alone.
    assert_eq!(
        path.at_triangle(
            3.0,
            [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]],
            FLAT_UV,
            [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]
        ),
        Err(Error::DegenerateNormal)
    );
}

#[test]
fn tir_critical_and_regular_transmission_have_distinct_results() {
    let family = Family {
        origin: [-3.0, 0.0, 4.0],
        direction: [3.0, 0.0, -4.0],
        dd_ds: [[0.03, 0.02, 0.0], [-0.02, 0.01, -0.01]],
        ..flat_family()
    };
    let surface = hit(family, flat_triangle());
    assert_eq!(surface.refracted(2.0), Err(Error::TotalInternalReflection));
    assert!(surface.reflected().is_ok());
    let regular = Scatter::Refract(1.5);
    check_path(
        regular.path(surface),
        |s| {
            let ray = family.sample(s);
            regular.trace(ray, flat_triangle().trace(ray))
        },
        1.0,
    );
    // A 3-4-5 ray and eta=5/4 give eta*sin(theta)=1. These inputs
    // produce exactly zero discriminant in f32 without searching the SUT.
    let critical = hit(
        Family {
            origin: [-4.0, 0.0, 3.0],
            direction: [4.0, 0.0, -3.0],
            ..flat_family()
        },
        flat_triangle(),
    );
    assert_eq!(critical.refracted(1.25), Err(Error::CriticalRefraction));
    assert!(critical
        .refracted(f32::from_bits(1.25_f32.to_bits() - 1))
        .is_ok());
    assert_eq!(
        critical.refracted(f32::from_bits(1.25_f32.to_bits() + 1)),
        Err(Error::TotalInternalReflection)
    );
}

#[test]
fn identity_refraction_remains_regular_for_a_tangent_shading_normal() {
    let family = Family {
        dd_ds: [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]],
        ..flat_family()
    };
    let triangle = Triangle {
        normals: [[2.0, 0.0, 0.0]; 3],
        ..flat_triangle()
    };
    let surface = hit(family, triangle);
    check_path(
        surface.refracted(1.0).unwrap(),
        |s| {
            let ray = family.sample(s);
            Ray {
                origin: triangle.trace(ray).position,
                direction: ray.direction,
            }
        },
        1.0,
    );
    assert_eq!(surface.refracted(1.25), Err(Error::TotalInternalReflection));
    assert_eq!(surface.refracted(0.75), Err(Error::AmbiguousRefractionSide));
}

#[test]
fn nonfinite_components_are_rejected_at_every_input_boundary() {
    let family = flat_family();
    let triangle = flat_triangle();
    let path = family.path();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for c in 0..3 {
            let mut origin = family.origin;
            origin[c] = bad;
            assert_eq!(
                PathRayDifferential::new(origin, family.direction, ZERO, ZERO),
                Err(Error::NonFiniteInput)
            );
            let mut direction = family.direction;
            direction[c] = bad;
            assert_eq!(
                PathRayDifferential::new(family.origin, direction, ZERO, ZERO),
                Err(Error::NonFiniteInput)
            );
            for axis in 0..2 {
                let mut derivative = ZERO;
                derivative[axis][c] = bad;
                assert_eq!(
                    PathRayDifferential::new(family.origin, family.direction, derivative, ZERO),
                    Err(Error::NonFiniteInput)
                );
                assert_eq!(
                    PathRayDifferential::new(family.origin, family.direction, ZERO, derivative),
                    Err(Error::NonFiniteInput)
                );
            }
            for vertex in 0..3 {
                let mut positions = triangle.positions;
                positions[vertex][c] = bad;
                assert_eq!(
                    path.at_triangle(3.0, positions, triangle.uvs, triangle.normals),
                    Err(Error::NonFiniteInput)
                );
                let mut normals = triangle.normals;
                normals[vertex][c] = bad;
                assert_eq!(
                    path.at_triangle(3.0, triangle.positions, triangle.uvs, normals),
                    Err(Error::NonFiniteInput)
                );
            }
        }
        for vertex in 0..3 {
            for c in 0..2 {
                let mut uvs = triangle.uvs;
                uvs[vertex][c] = bad;
                assert_eq!(
                    path.at_triangle(3.0, triangle.positions, uvs, triangle.normals),
                    Err(Error::NonFiniteInput)
                );
            }
        }
        assert_eq!(
            path.at_triangle(bad, triangle.positions, triangle.uvs, triangle.normals),
            Err(Error::NonFiniteInput)
        );
    }
}

#[test]
fn index_ratio_validation_is_separate_from_tir_and_overflow() {
    let surface = hit(flat_family(), flat_triangle());
    for eta in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(surface.refracted(eta), Err(Error::InvalidIndexRatio));
    }
    assert_eq!(surface.refracted(f32::MAX), Err(Error::NumericalOverflow));
}

#[test]
fn finite_inputs_that_overflow_do_not_publish_nonfinite_differentials() {
    let surface = hit(flat_family(), flat_triangle())
        .with_shading_normal([0.0, 0.0, 1.0], [[f32::MAX * 0.75, 0.0, 0.0], [0.0; 3]])
        .unwrap();
    assert_eq!(surface.reflected(), Err(Error::NumericalOverflow));
    assert_eq!(surface.refracted(3.0), Err(Error::NumericalOverflow));
    let mut derivatives = ZERO;
    derivatives[0][0] = f32::MAX;
    assert_eq!(
        PathRayDifferential::new([0.0; 3], [0.0, 0.0, 1e-30], ZERO, derivatives),
        Err(Error::NumericalOverflow)
    );
    let path = flat_family().path();
    assert_eq!(
        path.at_triangle(
            3.0,
            [[-f32::MAX, 0.0, 0.0], [f32::MAX, 0.0, 0.0], [0.0, 1.0, 0.0]],
            FLAT_UV,
            FLAT_NORMAL
        ),
        Err(Error::NumericalOverflow)
    );
    let mut uvs = FLAT_UV;
    uvs[0][0] = -f32::MAX;
    uvs[1][0] = f32::MAX;
    assert_eq!(
        path.at_triangle(3.0, FLAT_POSITIONS, uvs, FLAT_NORMAL),
        Err(Error::NumericalOverflow)
    );
    let family = Family {
        dd_ds: derivatives,
        ..flat_family()
    };
    assert_eq!(
        family
            .path()
            .at_triangle(3.0, FLAT_POSITIONS, FLAT_UV, FLAT_NORMAL),
        Err(Error::NumericalOverflow)
    );
}
