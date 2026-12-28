//! Adversarial hardening: collider constructors fed authored (untrusted) data
//! must never panic, and a rejected mesh must report the defect instead of
//! silently indexing out of bounds.
//!
//! The fuzzers below are fully deterministic: a 30-line `xorshift64*` generator
//! with a fixed per-test seed produces the same cases on every run and every
//! machine, so a failure is always reproducible.

use glam::Vec3;
use prism_physics_core::collider::convex_mesh::{ConvexMeshData, ConvexMeshError};
use prism_physics_core::collider::heightfield::{HeightField, MAX_SAMPLES};
use prism_physics_core::collider::tri_mesh::TriMeshData;

/// Minimal deterministic pseudo-random generator (`xorshift64*`).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform value in `0..bound` (`bound > 0`).
    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }

    /// Uniform `f32` in `[lo, hi)`.
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * unit
    }

    /// A value from the adversarial pool: ordinary, huge, signed zero, NaN, or
    /// an infinity. Roughly 1 in 4 draws is non-finite.
    fn nasty(&mut self) -> f32 {
        match self.below(8) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 3.0e38,
            4 => -3.0e38,
            5 => 0.0,
            _ => self.range(-4.0, 4.0),
        }
    }

    fn vec(&mut self, nasty: bool) -> Vec3 {
        if nasty {
            Vec3::new(self.nasty(), self.nasty(), self.nasty())
        } else {
            Vec3::new(self.range(-2.0, 2.0), self.range(-2.0, 2.0), self.range(-2.0, 2.0))
        }
    }
}

/// Builds a random surface whose triangle indices may exceed the vertex buffer
/// and whose vertices may be non-finite.
fn random_surface(rng: &mut Rng, vertex_count: usize, triangle_count: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let vertices: Vec<Vec3> = (0..vertex_count)
        .map(|_| {
            let nasty = rng.below(4) == 0;
            rng.vec(nasty)
        })
        .collect();
    // Index range deliberately overshoots so out-of-range indices are common.
    let index_bound = vertex_count as u64 + 3;
    let triangles: Vec<[u32; 3]> = (0..triangle_count)
        .map(|_| {
            [
                rng.below(index_bound) as u32,
                rng.below(index_bound) as u32,
                rng.below(index_bound) as u32,
            ]
        })
        .collect();
    (vertices, triangles)
}

/// Exercises every query path of a hull built from arbitrary data.
fn exercise_hull(rng: &mut Rng, hull: &ConvexMeshData) {
    let nasty = rng.below(4) == 0;
    let dir = rng.vec(nasty);
    let _ = hull.support_point(dir);
    let nasty = rng.below(4) == 0;
    let _ = hull.project_point(rng.vec(nasty));
    let _ = hull.ray_cast(Vec3::ZERO, dir, rng.range(0.0, 10.0));
    let _ = hull.ray_cast(rng.vec(true), dir, f32::NAN);
    let (min, max) = hull.local_aabb();
    let _ = hull.volume();
    let _ = hull.inscribed_radius();
    let _ = hull.bounding_radius();
    let _ = hull.face_half_spaces();
    let _ = hull.mass_properties(rng.range(0.5, 2.0));

    // Broad-phase box must never be NaN as long as any vertex was usable.
    if hull.vertices().iter().any(|v| v.is_finite()) {
        assert!(min.is_finite() && max.is_finite(), "aabb {min:?}..{max:?} is non-finite");
    }
    // The stored triangle set must always be self-consistent: it is what every
    // downstream consumer iterates.
    for tri in hull.triangles() {
        for &index in tri {
            let vertex = hull
                .vertices()
                .get(index as usize)
                .unwrap_or_else(|| panic!("stored triangle indexes out of bounds: {index}"));
            assert!(vertex.is_finite(), "stored triangle references a non-finite vertex");
        }
    }
}

#[test]
fn fuzz_convex_surface_never_panics() {
    let mut rng = Rng::new(0xC0FF_EE12);
    for case in 0..3000 {
        let vertex_count = rng.below(25) as usize;
        let triangle_count = rng.below(30) as usize;
        let (vertices, triangles) = random_surface(&mut rng, vertex_count, triangle_count);

        let hull = ConvexMeshData::from_surface(vertices.clone(), triangles.clone());
        exercise_hull(&mut rng, &hull);

        // The strict constructor rejects exactly the data the lenient one had to
        // repair: a non-finite vertex or an out-of-range index. Note the lenient
        // constructor can still produce a usable hull from such input (it drops
        // only the triangles that touch the bad data), so the two are compared
        // through their outputs, not through acceptance alone.
        let unusable = vertices.iter().any(|v| !v.is_finite())
            || triangles
                .iter()
                .any(|t| t.iter().any(|&i| i as usize >= vertices.len()));
        match ConvexMeshData::try_from_surface(vertices, triangles) {
            Ok(strict) => {
                assert_eq!(strict.triangles().len(), hull.triangles().len());
                assert_eq!(strict.local_aabb(), hull.local_aabb());
                assert_eq!(strict.volume(), hull.volume());
                assert!(!strict.volume().is_nan() && !hull.volume().is_nan());
            }
            Err(_) => assert!(
                unusable,
                "case {case}: strict constructor rejected data with no defect"
            ),
        }
    }
}

#[test]
fn fuzz_convex_surface_degenerate_shapes() {
    let mut rng = Rng::new(0xDEAD_5EED);
    // Empty vertex buffer, empty triangle list, and single-point clouds are the
    // boundary shapes that used to index `vertices[0]` unconditionally.
    for &vertex_count in &[0usize, 1, 2, 3] {
        for &triangle_count in &[0usize, 1, 4] {
            let (vertices, triangles) = random_surface(&mut rng, vertex_count, triangle_count);
            let hull = ConvexMeshData::from_surface(vertices, triangles);
            exercise_hull(&mut rng, &hull);
            let volume = hull.volume();
            assert!(volume.is_finite(), "degenerate hull reported non-finite volume");
        }
    }
}

#[test]
fn try_from_surface_reports_the_offending_element() {
    let square = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];

    // Out-of-range index: reported with the triangle position and the bad index.
    let err = ConvexMeshData::try_from_surface(
        square.clone(),
        vec![[0, 1, 2], [0, 1, 7]],
    )
    .expect_err("index 7 is outside a 3-vertex buffer");
    assert_eq!(
        err,
        ConvexMeshError::IndexOutOfRange {
            triangle: 1,
            index: 7
        }
    );

    // Non-finite vertex: reported with the vertex position.
    let mut poisoned = square.clone();
    poisoned[2] = Vec3::new(f32::NAN, 0.0, 0.0);
    let err = ConvexMeshData::try_from_surface(poisoned, vec![[0, 1, 2]])
        .expect_err("NaN vertex must be rejected");
    assert_eq!(err, ConvexMeshError::NonFiniteVertex { vertex: 2 });

    // The lenient path repairs rather than failing, and never stores a broken
    // triangle.
    let hull = ConvexMeshData::from_surface(square.clone(), vec![[0, 1, 2], [0, 1, 7]]);
    assert_eq!(hull.triangles(), &[[0, 1, 2]]);
    assert!(hull.local_aabb().0.is_finite());
}

#[test]
fn fuzz_heightfield_dimension_boundaries() {
    // Every product that could overflow `usize`, plus the exact cap boundary.
    let dims = [
        (0usize, 0usize),
        (1, 1),
        (1, 5),
        (2, 2),
        (2, 3),
        (3, 2),
        (MAX_SAMPLES, 2),
        (2, MAX_SAMPLES),
        (usize::MAX, usize::MAX),
        (usize::MAX, 2),
        (2, usize::MAX),
        (u32::MAX as usize, u32::MAX as usize),
        (1 << 32, 1 << 32),
    ];
    let scale = Vec3::new(1.0, 1.0, 1.0);
    for &(rows, cols) in &dims {
        let product = rows.checked_mul(cols);
        for &height_count in &[0usize, 1, 2, 4, 6, 16] {
            let heights = vec![0.5_f32; height_count];
            let field = HeightField::new(rows, cols, scale, heights);
            // Construction may accept or reject, but must never panic and must
            // only accept a grid whose sample count actually matches.
            if let Some(field) = field {
                let (r, c) = field.dimensions();
                assert!(r >= 2 && c >= 2);
                let expected = r.checked_mul(c).expect("accepted grid must not overflow");
                assert!(expected <= MAX_SAMPLES);
                assert_eq!(expected, height_count / expected * expected);
            } else if rows >= 2 && cols >= 2 {
                // A rejection above the cap, with a mismatched sample count, or
                // from an overflowing product is correct; a rejection of an
                // in-range, matching grid is not.
                if let Some(product) = product {
                    assert!(
                        product > MAX_SAMPLES || height_count != product,
                        "{rows}x{cols} with {height_count} heights was rejected"
                    );
                }
            }
        }
    }
}

#[test]
fn fuzz_heightfield_queries_reject_non_finite_input() {
    let heights: Vec<f32> = (0..12).map(|i| i as f32 * 0.1).collect();
    let field = HeightField::new(3, 4, Vec3::new(0.5, 1.0, 0.5), heights)
        .expect("valid 3x4 grid must be accepted");

    let mut rng = Rng::new(0x5A11_7E57);
    for _ in 0..500 {
        let x = rng.nasty();
        let z = rng.nasty();
        let sampled = field.sample_height(x, z);
        if let Some(height) = sampled {
            assert!(height.is_finite(), "sample_height({x}, {z}) = {height}");
        }
        let hit = field.ray_cast(Vec3::new(x, 10.0, z), Vec3::NEG_Y, 100.0);
        if let Some(hit) = hit {
            assert!(hit.time.is_finite() && hit.point.is_finite() && hit.normal.is_finite());
        }
        let hit = field.ray_cast(Vec3::ZERO, Vec3::new(x, z, 0.0), 100.0);
        if let Some(hit) = hit {
            assert!(hit.time.is_finite() && hit.point.is_finite() && hit.normal.is_finite());
        }
    }

    // Out-of-range slot queries are `None`, never a panic.
    assert!(field.raw_sample(3, 0).is_none());
    assert!(field.raw_sample(0, 4).is_none());
    assert!(field.raw_sample(usize::MAX, usize::MAX).is_none());
    assert!(field.vertex(3, 0).is_none());
    assert!(field.cell_triangles(3, 0).is_none());
}

#[test]
fn fuzz_trimesh_skips_unusable_triangles() {
    let mut rng = Rng::new(0xB0A7_1234);
    for _ in 0..2000 {
        let vertex_count = rng.below(20) as usize;
        let triangle_count = rng.below(24) as usize;
        let (vertices, indices) = random_surface(&mut rng, vertex_count, triangle_count);
        // Coordinates in the `±3e38` range are representable but their squared
        // lengths and triangle areas overflow `f32`, so a query against them may
        // legitimately round to `±inf`. Only well-scaled geometry gets the
        // finiteness assertion; both classes must be panic-free.
        let bounded = vertices
            .iter()
            .all(|v| v.is_finite() && v.abs().max_element() < 1.0e6);
        let mesh = TriMeshData::new(vertices, indices);

        let (min, max) = mesh.local_aabb();
        assert!(
            min.is_finite() && max.is_finite(),
            "tri mesh aabb is non-finite for {:?}",
            mesh.mesh().triangle_count()
        );
        assert!(mesh.unit_density_mass().is_finite(), "tri mesh mass is non-finite");
        assert!(
            mesh.unit_density_inertia().is_finite(),
            "tri mesh inertia is non-finite"
        );

        // Queries through the BVH must not panic. A finite query point must
        // yield finite results; a non-finite one may yield anything, but must
        // not panic (the geometry layer has no input validation by design; the
        // world-level entry points are the validating boundary).
        if bounded {
            let finite_dir = Vec3::new(0.3, -0.7, 0.2).normalize();
            let ray =
                prism_physics_geometry::Ray::with_tmax(Vec3::new(0.5, 0.5, 0.5), finite_dir, 20.0);
            if let Some(hit) = mesh.mesh().ray_cast(&ray) {
                assert!(hit.t.is_finite() && hit.point.is_finite());
            }
            if let Some(hit) = mesh.mesh().closest_point(Vec3::new(0.5, 0.5, 0.5)) {
                assert!(
                    hit.point.is_finite() && hit.distance.is_finite(),
                    "closest_point returned {hit:?} for a bounded mesh"
                );
            }
            let _ = mesh.mesh().ray_cast(&ray);
        }

        // Hostile inputs: only panic-freedom is required.
        let nasty = rng.below(4) == 0;
        let dir = rng.vec(nasty);
        let ray = prism_physics_geometry::Ray::with_tmax(rng.vec(true), dir, rng.range(0.0, 20.0));
        let _ = mesh.mesh().ray_cast(&ray);
        let _ = mesh.mesh().closest_point(rng.vec(true));
        let _ = mesh.mesh().overlap_sphere(rng.vec(true), rng.range(-1.0, 2.0));
        let _ = mesh.unit_density_mass();
        let _ = mesh.unit_density_inertia();
    }
}
