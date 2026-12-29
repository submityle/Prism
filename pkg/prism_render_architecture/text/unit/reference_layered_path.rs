use super::*;
use crate::reference_pt::sampler::{cosine_sample_hemisphere, Rng};

const N: Vec3 = Vec3::new(0.0, 0.0, 1.0);
fn diffuse(color: Vec3) -> ReflectiveSubstrate {
    ReflectiveSubstrate::new(Bsdf::Lambert { albedo: color }).unwrap()
}
fn layer(ior: f32, roughness: f32) -> PathLayer {
    PathLayer {
        ior,
        roughness,
        absorption: Vec3::ZERO,
        thickness: 0.05,
    }
}
fn stack(layers: Vec<PathLayer>, color: Vec3) -> LayeredPath {
    LayeredPath::new(1.0, layers, diffuse(color), LayeredPathBudget::default()).unwrap()
}

#[test]
fn empty_stack_is_the_original_diffuse_without_fake_density() {
    let color = Vec3::new(0.2, 0.5, 0.8);
    let stack = stack(alloc::vec![], color);
    let mut rng = Rng::seed(7);
    for _ in 0..64 {
        let sample = stack.sample(N, N, &mut rng).unwrap().unwrap();
        assert!(sample.weight.sub(color).length_squared() < 1e-12);
        assert!(!sample.delta);
        assert_eq!(sample.events, 1);
        assert!(N.dot(sample.direction) > 0.0);
        let value = stack.evaluate(N, sample.direction, N, &mut rng).unwrap();
        assert!(
            value
                .sub(color.scale(super::super::INV_PI))
                .length_squared()
                < 1e-12
        );
    }
}

#[test]
fn smooth_white_furnace_includes_internal_returns() {
    let material = stack(alloc::vec![layer(1.5, 0.0)], Vec3::ONE);
    let mut rng = Rng::seed(13);
    let mut sum = 0.0f64;
    let mut square = 0.0f64;
    let mut returns = 0;
    let samples = 60_000;
    for _ in 0..samples {
        let value = material.sample(N, N, &mut rng).unwrap();
        let weight = value.map_or(0.0, |s| {
            if s.events > 3 {
                returns += 1;
            }
            f64::from(s.weight.x)
        });
        sum += weight;
        square += weight * weight;
    }
    let mean = sum / f64::from(samples);
    let variance = (square / f64::from(samples) - mean * mean).max(0.0);
    assert!(
        (mean - 1.0).abs() <= 6.0 * (variance / f64::from(samples)).sqrt() + 0.003,
        "mean={mean} variance={variance}"
    );
    assert!(
        returns > 1000,
        "real interface/substrate returns must occur"
    );
}

#[test]
fn absorption_and_layer_order_change_real_path_weights() {
    let mut red = layer(1.3, 0.3);
    red.absorption = Vec3::new(20.0, 1.0, 0.2);
    let mut blue = layer(1.7, 0.5);
    blue.absorption = Vec3::new(0.2, 1.0, 20.0);
    let materials = [
        stack(alloc::vec![red, blue], Vec3::splat(0.7)),
        stack(alloc::vec![blue, red], Vec3::splat(0.7)),
        stack(
            alloc::vec![layer(1.3, 0.3), layer(1.7, 0.5)],
            Vec3::splat(0.7),
        ),
    ];
    let mut means = [Vec3::ZERO; 3];
    for (i, material) in materials.iter().enumerate() {
        let mut rng = Rng::seed(29);
        for _ in 0..30_000 {
            if let Some(sample) = material.sample(N, N, &mut rng).unwrap() {
                means[i] = means[i].add(sample.weight.scale(1.0 / 30_000.0));
            }
        }
    }
    assert!(means[0].distance_squared(means[1]) > 1e-4, "{means:?}");
    assert!(
        means[2].x > means[0].x && means[2].z > means[0].z,
        "{means:?}"
    );
}

#[test]
fn continuous_evaluation_matches_independent_direction_sampling() {
    for layers in [
        alloc::vec![layer(1.5, 0.5)],
        alloc::vec![layer(1.2, 0.0), layer(1.6, 0.5)],
        alloc::vec![layer(1.2, 0.0), layer(1.6, 0.0)],
    ] {
        let material = stack(layers, Vec3::splat(0.6));
        let mut sample_rng = Rng::seed(71);
        let mut eval_rng = Rng::seed(109);
        let mut direction_rng = Rng::seed(503);
        let count = 30_000;
        let mut s = 0.0f64;
        let mut s2 = 0.0f64;
        let mut e = 0.0f64;
        let mut e2 = 0.0f64;
        let mut delta = 0.0f64;
        for _ in 0..count {
            let sample = material.sample(N, N, &mut sample_rng).unwrap();
            let x = sample.map_or(0.0, |s| {
                if s.delta {
                    delta += f64::from(s.weight.x);
                    0.0
                } else {
                    f64::from(s.weight.x)
                }
            });
            s += x;
            s2 += x * x;
            let wi = cosine_sample_hemisphere(N, &mut direction_rng).direction;
            let y = f64::from(material.evaluate(N, wi, N, &mut eval_rng).unwrap().x)
                * core::f64::consts::PI;
            e += y;
            e2 += y * y;
        }
        let n = f64::from(count);
        let a = s / n;
        let b = e / n;
        let variance = ((s2 / n - a * a).max(0.0) + (e2 / n - b * b).max(0.0)) / n;
        assert!(
            (a - b).abs() < 6.0 * variance.sqrt() + 0.005,
            "sample={a} eval={b} delta={} layers={:?}",
            delta / n,
            material.layers()
        );
        assert!(a > 0.15 && b > 0.15);
    }
}

#[test]
fn unresolved_walks_and_bad_sources_are_errors() {
    struct Sequence {
        first: bool,
    }
    impl SampleSource for Sequence {
        fn next_f32(&mut self) -> f32 {
            if self.first {
                self.first = false;
                0.9
            } else {
                0.0
            }
        }
    }
    let substrate = ReflectiveSubstrate::new(Bsdf::Mirror {
        reflectance: Vec3::ONE,
    })
    .unwrap();
    let material = LayeredPath::new(
        1.0,
        alloc::vec![layer(1.5, 0.0)],
        substrate,
        LayeredPathBudget {
            max_events: 4,
            roulette_start: u32::MAX,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        material.sample(N, N, &mut Sequence { first: true }),
        Err(LayeredPathError::EventBudgetExceeded)
    );
    struct Constant(f32);
    impl SampleSource for Constant {
        fn next_f32(&mut self) -> f32 {
            self.0
        }
    }
    let material = LayeredPath::new(
        1.0,
        alloc::vec![],
        diffuse(Vec3::ONE),
        LayeredPathBudget {
            // A cosine-hemisphere draw consumes two uniforms, so the budget
            // must be below that to make the walk deterministically exhaust it.
            max_draws: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        material.sample(N, N, &mut Constant(0.9999)),
        Err(LayeredPathError::DrawBudgetExceeded)
    );
    assert_eq!(
        material.sample(N, N, &mut Constant(f32::NAN)),
        Err(LayeredPathError::InvalidRandomSource)
    );
    assert_eq!(
        material.sample(Vec3::ZERO, N, &mut Constant(0.5)),
        Err(LayeredPathError::InvalidDirection)
    );
}

#[test]
fn malformed_or_transmitting_substrates_never_become_defaults() {
    assert_eq!(
        ReflectiveSubstrate::new(Bsdf::Lambert {
            albedo: Vec3::splat(2.0)
        }),
        Err(LayeredPathError::InvalidParameters)
    );
    assert_eq!(
        ReflectiveSubstrate::new(Bsdf::Dielectric {
            ior: 1.5,
            reflectance: Vec3::ONE,
            transmittance: Vec3::ONE
        }),
        Err(LayeredPathError::UnsupportedSubstrate)
    );
    for mut l in [layer(1.5, 0.3); 4].into_iter().enumerate() {
        match l.0 {
            0 => l.1.ior = 0.0,
            1 => l.1.roughness = f32::NAN,
            2 => l.1.absorption.x = -1.0,
            _ => l.1.thickness = f32::INFINITY,
        }
        assert!(LayeredPath::new(
            1.0,
            alloc::vec![l.1],
            diffuse(Vec3::ONE),
            Default::default()
        )
        .is_err());
    }
}

#[test]
fn deterministic_beer_matches_f64_exponential() {
    for depth in [0.0f64, 1e-8, 0.1, 1.0, 10.0, 80.0, 103.0, 104.0] {
        let actual = prefix::attenuation(Vec3::ONE, depth).x;
        let expected = (-depth).exp() as f32;
        assert!(
            (actual - expected).abs() <= 1e-7 * expected.max(1e-35) + f32::from_bits(1),
            "{depth}: {actual} vs {expected}"
        );
    }
}
