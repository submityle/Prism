//! Accuracy tests against closed-form references.
//!
//! Each test pins one analytic identity and documents the tolerance it can
//! support. The solver is a fixed-step semi-implicit Euler integrator, so the
//! discrete solution differs from the continuous one by an amount we can state
//! exactly; tolerances are derived from that error term rather than chosen to
//! make the test pass.

use glam::Vec3;
use prism_physics_core::collider::ColliderShape;
use prism_physics_core::QueryFilter;
use prism_physics_geometry::Ray;
use prism_physics_core::snapshot::pose::BodyPose;
use prism_physics_core::snapshot::StateSnapshot;
use prism_physics_core::{BodyDesc, CpuBackend, Integrator, PhysicsBackend, PhysicsWorld};

const G: f32 = 9.81;

/// Semi-implicit (symplectic) Euler from rest has an exact discrete solution:
/// after `n` steps of size `h`, `v_n = -g·h·n` and
/// `y_n = y0 - g·h²·n(n+1)/2`. The continuous solution is `y0 - ½g·t²`, so the
/// discrete drop exceeds it by exactly `½g·h·t` — first order in the step size.
/// We assert the *discrete* identity (not the continuous one), which the
/// integrator must satisfy to within float32 accumulation error.
#[test]
fn integrator_matches_discrete_free_fall_solution() {
    let h = 1.0 / 240.0;
    let steps = 240u32;
    let y0 = 100.0_f32;
    let mut world = PhysicsWorld::with_gravity(Vec3::new(0.0, -G, 0.0));
    let body = world.spawn(BodyDesc::dynamic_at(Vec3::new(0.0, y0, 0.0)));

    for _ in 0..steps {
        Integrator::integrate(&mut world.bodies, Vec3::new(0.0, -G, 0.0), h);
    }

    let n = steps as f32;
    let expected = y0 - G * h * h * (n * (n + 1.0)) * 0.5;
    let actual = world.bodies.position(body).unwrap().y;

    // Exact recurrence: only float32 rounding over 240 accumulations, i.e. a
    // few ulp per step; 1e-3 of a 100-unit drop is far above the observed error
    // but far below any modelling mistake (the continuous solution differs by
    // ½g·h·t ≈ 0.02 here, and a wrong step count differs by ~1 unit).
    assert!(
        (actual - expected).abs() < 1e-3,
        "discrete free fall: expected {expected}, got {actual}"
    );
}

/// Backward-Euler damping is unconditionally stable and applied as
/// `v ← v / (1 + c·dt)`. With gravity disabled, one step must produce exactly
/// that factor, and the position must advance by the damped velocity.
#[test]
fn damping_matches_backward_euler_factor() {
    let dt = 0.1_f32;
    let damping = 2.0_f32;
    let v0 = 5.0_f32;
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let body = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO).with_damping(damping, 0.0));
    world.bodies.set_linear_velocity(body, Vec3::new(0.0, 0.0, v0));

    Integrator::integrate(&mut world.bodies, Vec3::ZERO, dt);

    let expected_v = v0 / (1.0 + damping * dt);
    let actual_v = world.bodies.linear_velocity(body).unwrap().z;
    assert!(
        (actual_v - expected_v).abs() < 1e-6,
        "damping factor: expected {expected_v}, got {actual_v}"
    );
    // One multiplication by `1/(1+c·dt)`: a single rounding, so 1e-6 absolute on
    // a value of 4.16 is ~5 ulp.
    let expected_z = expected_v * dt;
    let actual_z = world.bodies.position(body).unwrap().z;
    assert!(
        (actual_z - expected_z).abs() < 1e-6,
        "damped displacement: expected {expected_z}, got {actual_z}"
    );
}

/// A sphere whose lowest point touches the plane `y = 0` has its centre at
/// exactly `y = radius`. With no gravity and no penetration, stepping must not
/// move it, which is the discrete statement of "the support height is `r`".
#[test]
fn sphere_resting_on_plane_keeps_its_support_height() {
    let radius = 0.5_f32;
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let plane = world.shapes.insert(ColliderShape::Plane {
        normal: Vec3::Y,
        offset: 0.0,
    });
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_collider(plane));
    let sphere = world.shapes.insert(ColliderShape::Sphere { radius });
    let body = world.spawn(
        BodyDesc::dynamic_at(Vec3::new(0.0, radius, 0.0)).with_collider(sphere),
    );

    let mut backend = CpuBackend::with_defaults();
    for _ in 0..30 {
        backend.step(&mut world, 1.0 / 60.0);
    }

    let y = world.bodies.position(body).unwrap().y;
    // No gravity means no load, so the contact solver has nothing to push
    // against; the only motion can come from float noise in the solver. 1e-4 is
    // 0.02% of the radius and well below any real penetration artifact.
    assert!(
        (y - radius).abs() < 1e-4,
        "sphere support height: expected {radius}, got {y}"
    );
}

/// Point projection onto a sphere and a box has a closed form:
/// `distance = |p - c| - r` for a sphere, and the clamped-axis distance for a
/// box. These are exact geometry references independent of the solver.
#[test]
fn point_projection_matches_closed_form() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let radius = 0.5_f32;
    let sphere = world.shapes.insert(ColliderShape::Sphere { radius });
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_collider(sphere));

    let point = Vec3::new(0.0, 2.0, 0.0);
    let projection = world
        .project_point(point, &QueryFilter::ALL)
        .expect("point must project onto the sphere");
    let expected_distance = point.length() - radius;
    assert!(
        (projection.distance - expected_distance).abs() < 1e-5,
        "sphere projection distance: expected {expected_distance}, got {}",
        projection.distance
    );
    assert!((projection.point - Vec3::new(0.0, radius, 0.0)).length() < 1e-5);
    assert!((projection.normal - Vec3::Y).length() < 1e-5);
    assert!(!projection.is_inside);

    // Box: half extents (1, 1, 1), query (2, 0, 0) => distance 1 along +X.
    let mut boxed = PhysicsWorld::with_gravity(Vec3::ZERO);
    let cuboid = boxed.shapes.insert(ColliderShape::Cuboid {
        half_extents: Vec3::splat(1.0),
    });
    boxed.spawn(BodyDesc::static_at(Vec3::ZERO).with_collider(cuboid));
    let projection = boxed
        .project_point(Vec3::new(2.0, 0.0, 0.0), &QueryFilter::ALL)
        .expect("point must project onto the box");
    assert!((projection.distance - 1.0).abs() < 1e-5);
    assert!((projection.point - Vec3::X).length() < 1e-5);
}

/// Ray-vs-box time of impact is the exact slab entry distance: a unit cube at
/// the origin is entered at `t = 4` by a ray from `(0, 0, -5)` along `+Z`.
#[test]
fn world_raycast_returns_exact_time_of_impact() {
    let mut world = PhysicsWorld::with_gravity(Vec3::ZERO);
    let cuboid = world.shapes.insert(ColliderShape::Cuboid {
        half_extents: Vec3::splat(1.0),
    });
    world.spawn(BodyDesc::static_at(Vec3::ZERO).with_collider(cuboid));

    let ray = Ray::with_tmax(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, 100.0);
    let hit = world
        .raycast(&ray, &QueryFilter::ALL)
        .expect("ray must hit the cube");
    // One subtraction plus a division by a unit component: exact to 1 ulp.
    assert!((hit.time_of_impact - 4.0).abs() < 1e-5);
    assert!((hit.point - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);
    assert!(hit.normal.dot(Vec3::NEG_Z) > 0.999);

    // A degenerate ray reports no hit rather than an arbitrary body.
    let nan_ray = Ray::with_tmax(Vec3::new(0.0, 0.0, -5.0), Vec3::new(f32::NAN, 0.0, 0.0), 100.0);
    assert!(world.raycast(&nan_ray, &QueryFilter::ALL).is_none());
    let zero_ray = Ray::with_tmax(Vec3::ZERO, Vec3::ZERO, 100.0);
    assert!(world.raycast(&zero_ray, &QueryFilter::ALL).is_none());
}

/// A box collider's broad-phase footprint is its half extents, and its
/// convex-mesh volume is `8·hx·hy·hz`; both have exact closed forms.
#[test]
fn box_footprint_and_volume_match_closed_form() {
    use prism_physics_core::collider::convex_mesh::ConvexMeshData;

    let h = Vec3::new(1.0, 2.0, 3.0);
    let hull = ConvexMeshData::from_box(h);
    let (min, max) = hull.local_aabb();
    assert!((min + h).length() < 1e-6, "box min {min:?} != {}", -h);
    assert!((max - h).length() < 1e-6, "box max {max:?} != {h:?}");

    let expected = 8.0 * h.x * h.y * h.z;
    // Divergence-theorem volume over 12 triangles: exact up to float32 summation.
    assert!(
        (hull.volume() - expected).abs() < 1e-3,
        "box volume: expected {expected}, got {}",
        hull.volume()
    );
}

/// A captured snapshot must be a pure function of world state: capturing twice
/// without stepping yields identical hashes, and the pose it reports equals the
/// body's authoritative position.
#[test]
fn snapshot_capture_is_a_pure_function_of_state() {
    let mut world = PhysicsWorld::with_gravity(Vec3::new(0.0, -G, 0.0));
    let body = world.spawn(BodyDesc::dynamic_at(Vec3::new(1.0, 2.0, 3.0)));
    let first = StateSnapshot::capture(&world);
    let second = StateSnapshot::capture(&world);
    assert_eq!(first, second);
    assert_eq!(first.pose(body), Some(BodyPose::new(Vec3::new(1.0, 2.0, 3.0), world.bodies.orientation(body).unwrap())));
}
