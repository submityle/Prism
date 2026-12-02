//! Independent f64 projection/unprojection and ordinary plane re-tracing.
//!
//! The oracle inverts the full camera, unprojects two depths, re-intersects
//! the world plane and interpolates normals using signed subtriangle areas.
//! Two central-difference step sizes supply every reference derivative; it
//! never uses the implementation's screen Jacobian or barycentric solve.

use super::{
    projected_receiver_differential, ReceiverDerivativeField as Field,
    ReceiverProjectionError as Error,
};

type V3 = [f64; 3];
type M4 = [[f32; 4]; 4];

const IDENTITY: M4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const FLAT_NORMALS: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
const FLAT_TRIANGLE: [[f32; 3]; 3] = [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]];
const VARYING_NORMALS: [[f32; 3]; 3] = [[0.25, -0.5, 1.0], [0.75, 0.25, 1.25], [-0.25, 0.75, 1.5]];

fn plus(a: V3, b: V3) -> V3 {
    core::array::from_fn(|i| a[i] + b[i])
}

fn minus(a: V3, b: V3) -> V3 {
    core::array::from_fn(|i| a[i] - b[i])
}

fn times(a: V3, s: f64) -> V3 {
    a.map(|v| v * s)
}

fn inner(a: V3, b: V3) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn outer(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: V3) -> f64 {
    inner(a, a).sqrt()
}

fn unit(a: V3) -> V3 {
    times(a, length(a).recip())
}

fn max_component(a: V3) -> f64 {
    a.into_iter().map(f64::abs).fold(0.0_f64, f64::max)
}

fn inverse(matrix: M4) -> [[f64; 4]; 4] {
    // Ordinary pivoted Gauss-Jordan in row-major scratch, unrelated to the
    // implementation's analytic two-edge camera quotient Jacobian.
    let mut rows = [[0.0; 8]; 4];
    for row in 0..4 {
        for column in 0..4 {
            rows[row][column] = f64::from(matrix[column][row]);
        }
        rows[row][row + 4] = 1.0;
    }
    for column in 0..4 {
        let pivot = (column..4)
            .max_by(|a, b| rows[*a][column].abs().total_cmp(&rows[*b][column].abs()))
            .unwrap();
        assert_ne!(rows[pivot][column], 0.0, "invertible oracle fixture");
        rows.swap(column, pivot);
        let divisor = rows[column][column];
        for value in &mut rows[column] {
            *value /= divisor;
        }
        let pivot_row = rows[column];
        for (row_index, row) in rows.iter_mut().enumerate() {
            if row_index != column {
                let factor = row[column];
                for cell in 0..8 {
                    row[cell] -= factor * pivot_row[cell];
                }
            }
        }
    }
    core::array::from_fn(|row| core::array::from_fn(|column| rows[row][column + 4]))
}

#[derive(Clone, Copy)]
struct Fixture {
    camera: M4,
    extent: [u32; 2],
    position: [f32; 3],
    receiver_normal: [f32; 3],
    vertices: [[f32; 3]; 3],
    normals: [[f32; 3]; 3],
}

impl Fixture {
    fn on_triangle(camera: M4, vertices: [[f32; 3]; 3]) -> Self {
        let weights = [0.375_f64, 0.25, 0.375];
        let interpolate = |values: [[f32; 3]; 3]| {
            core::array::from_fn(|component| {
                (0..3)
                    .map(|vertex| weights[vertex] * f64::from(values[vertex][component]))
                    .sum::<f64>() as f32
            })
        };
        Self {
            camera,
            extent: [907, 613],
            position: interpolate(vertices),
            receiver_normal: interpolate(VARYING_NORMALS),
            vertices,
            normals: VARYING_NORMALS,
        }
    }

    fn flat() -> Self {
        Self {
            camera: IDENTITY,
            extent: [640, 320],
            position: [-0.125, -0.125, 0.5],
            receiver_normal: [0.0, 0.0, 1.0],
            vertices: FLAT_TRIANGLE,
            normals: FLAT_NORMALS,
        }
    }

    fn perspective() -> Self {
        Self::on_triangle(
            [
                [1.5, 0.0, 0.0, 0.0],
                [0.0, 1.75, 0.0, 0.0],
                [0.0, 0.0, 1.0625, 1.0],
                [0.0, 0.0, -0.25, 0.0],
            ],
            [[-1.0, -0.75, 2.0], [1.25, -0.5, 2.5], [-0.25, 1.25, 2.25]],
        )
    }

    fn orthographic() -> Self {
        Self::on_triangle(
            IDENTITY,
            [[-0.75, -0.5, 0.25], [0.75, -0.25, 0.5], [-0.25, 0.75, 0.75]],
        )
    }

    fn evaluate(self) -> Result<super::SurfaceRayGenDifferential, Error> {
        projected_receiver_differential(
            self.camera,
            self.extent,
            self.position,
            self.receiver_normal,
            self.vertices,
            self.normals,
        )
    }

    fn screen(self) -> [f64; 2] {
        let p = self.position.map(f64::from);
        let clip: [f64; 4] = core::array::from_fn(|row| {
            f64::from(self.camera[3][row])
                + (0..3)
                    .map(|column| f64::from(self.camera[column][row]) * p[column])
                    .sum::<f64>()
        });
        [
            (clip[0] / clip[3] + 1.0) * f64::from(self.extent[0]) * 0.5,
            (1.0 - clip[1] / clip[3]) * f64::from(self.extent[1]) * 0.5,
        ]
    }

    fn trace(self, screen: [f64; 2], inverse: [[f64; 4]; 4]) -> (V3, V3) {
        let unproject = |depth| {
            let film = [
                2.0 * screen[0] / f64::from(self.extent[0]) - 1.0,
                1.0 - 2.0 * screen[1] / f64::from(self.extent[1]),
                depth,
                1.0,
            ];
            let h: [f64; 4] = core::array::from_fn(|row| {
                (0..4)
                    .map(|column| inverse[row][column] * film[column])
                    .sum()
            });
            assert_ne!(h[3], 0.0, "finite oracle unprojection");
            [h[0] / h[3], h[1] / h[3], h[2] / h[3]]
        };
        let near = unproject(0.0);
        let far = unproject(1.0);
        let direction = minus(far, near);
        let v = self.vertices.map(|p| p.map(f64::from));
        let plane = outer(minus(v[1], v[0]), minus(v[2], v[0]));
        let t = inner(minus(v[0], near), plane) / inner(direction, plane);
        assert!(t.is_finite(), "finite ordinary plane trace");
        let hit = plus(near, times(direction, t));
        let area_squared = inner(plane, plane);
        let weights: [f64; 3] = core::array::from_fn(|i| {
            inner(
                outer(minus(v[(i + 1) % 3], hit), minus(v[(i + 2) % 3], hit)),
                plane,
            ) / area_squared
        });
        let normal = core::array::from_fn(|component| {
            (0..3)
                .map(|i| weights[i] * f64::from(self.normals[i][component]))
                .sum::<f64>()
        });
        (hit, unit(normal))
    }

    fn check_against_retracing(self) {
        let actual = self.evaluate().expect("valid camera-projected receiver");
        let camera_inverse = inverse(self.camera);
        let center = self.screen();
        let receiver = self.receiver_normal.map(f64::from);
        let receiver_unit = unit(receiver);
        let mut previous = None;
        for step in [0.02_f64, 0.01] {
            let mut oracle = [[[0.0; 3]; 2]; 2];
            for axis in 0..2 {
                let mut lo = center;
                let mut hi = center;
                lo[axis] -= step;
                hi[axis] += step;
                let (p_lo, n_lo) = self.trace(lo, camera_inverse);
                let (p_hi, n_hi) = self.trace(hi, camera_inverse);
                let dp = times(minus(p_hi, p_lo), 0.5 / step);
                let dn = times(minus(n_hi, n_lo), 0.5 / step);
                // Apply the existing raygen normalization to the returned
                // input-normal derivative before comparing the unit normal.
                let input_dn = actual.normal_derivatives[axis].map(f64::from);
                let normalized_dn = times(
                    minus(
                        input_dn,
                        times(receiver_unit, inner(receiver_unit, input_dn)),
                    ),
                    length(receiver).recip(),
                );
                assert_vector_close(actual.position_derivatives[axis].map(f64::from), dp, 3.0e-5);
                assert_vector_close(normalized_dn, dn, 3.0e-5);
                oracle[0][axis] = dp;
                oracle[1][axis] = dn;
            }
            if let Some(coarse) = previous {
                let coarse: [[[f64; 3]; 2]; 2] = coarse;
                for field in 0..2 {
                    for axis in 0..2 {
                        assert_vector_close(oracle[field][axis], coarse[field][axis], 1.0e-5);
                    }
                }
            }
            previous = Some(oracle);
        }
    }
}

fn assert_vector_close(actual: V3, expected: V3, relative: f64) {
    let scale = max_component(expected).max(max_component(actual));
    let error = max_component(minus(actual, expected));
    assert!(
        error <= relative * scale,
        "actual={actual:?}, expected={expected:?}, error={error:e}, scale={scale:e}"
    );
}

#[test]
fn perspective_tilted_triangle_matches_two_step_retracing() {
    Fixture::perspective().check_against_retracing();
}

#[test]
fn orthographic_tilted_triangle_matches_two_step_retracing() {
    Fixture::orthographic().check_against_retracing();
}

#[test]
fn perspective_offaxis_shear_and_projective_w_match_retracing() {
    let mut fixture = Fixture::perspective();
    fixture.camera[0][1] = 0.1875;
    fixture.camera[1][0] = -0.3125;
    fixture.camera[2][0] = 0.25;
    fixture.camera[2][1] = -0.125;
    fixture.camera[0][3] = 0.125;
    fixture.camera[1][3] = -0.0625;
    fixture.camera[3][0] = -0.0625;
    fixture.camera[3][1] = 0.03125;
    fixture.check_against_retracing();
}

#[test]
fn orthographic_offaxis_shear_matches_retracing() {
    let mut fixture = Fixture::orthographic();
    fixture.camera = [
        [1.125, 0.125, 0.0, 0.0],
        [0.25, 0.875, 0.0, 0.0],
        [0.125, -0.0625, 1.0, 0.0],
        [0.0625, -0.03125, 0.0, 1.0],
    ];
    fixture.check_against_retracing();
}

#[test]
fn receiver_length_is_rescaled_before_raygen_normalization() {
    for scale in [0.125, 1.0, 7.0, 1024.0] {
        let mut fixture = Fixture::perspective();
        fixture.receiver_normal = fixture.receiver_normal.map(|v| v * scale);
        fixture.check_against_retracing();
    }
}

#[test]
fn nonunit_vertex_normals_are_interpolated_before_normalizing() {
    let mut fixture = Fixture::orthographic();
    fixture.normals = [[1.0, 0.0, 2.0], [0.0, 3.0, 1.0], [-2.0, 0.5, 4.0]];
    fixture.receiver_normal = [
        0.375 * 1.0 - 0.375 * 2.0,
        0.25 * 3.0 + 0.375 * 0.5,
        0.375 * 2.0 + 0.25 * 1.0 + 0.375 * 4.0,
    ];
    fixture.check_against_retracing();
}

#[test]
fn scales_and_negative_world_coordinates_have_no_world_unit_cutoff() {
    for scale in [1.0e-30_f32, 1.0e-15, 1.0, 1.0e15, 1.0e30, -1.0, -1.0e20] {
        let mut fixture = Fixture::perspective();
        fixture.vertices = fixture.vertices.map(|p| p.map(|v| v * scale));
        fixture.position = fixture.position.map(|v| v * scale);
        for column in &mut fixture.camera[..3] {
            for value in column {
                *value /= scale;
            }
        }
        fixture.check_against_retracing();
    }
}

#[test]
fn homogeneous_camera_scaling_preserves_the_pixel_footprint() {
    let fixture = Fixture::perspective();
    let base = fixture.evaluate().unwrap();
    for scale in [1.0e-30_f32, 1.0e30] {
        let scaled = Fixture {
            camera: fixture.camera.map(|column| column.map(|v| v * scale)),
            ..fixture
        };
        scaled.check_against_retracing();
        let result = scaled.evaluate().unwrap();
        for axis in 0..2 {
            assert_vector_close(
                result.position_derivatives[axis].map(f64::from),
                base.position_derivatives[axis].map(f64::from),
                1.0e-6,
            );
            assert_vector_close(
                result.normal_derivatives[axis].map(f64::from),
                base.normal_derivatives[axis].map(f64::from),
                1.0e-6,
            );
        }
    }
}

#[test]
fn skinny_world_triangle_remains_valid_when_its_projection_has_rank_two() {
    let mut fixture = Fixture {
        vertices: [[-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [-0.5, 1.0e-25, 0.5]],
        position: [-0.25, 0.25e-25, 0.5],
        ..Fixture::flat()
    };
    fixture.camera[1][1] = 1.0e25;
    fixture.check_against_retracing();
    let result = fixture.evaluate().unwrap();
    assert_vector_close(
        result.position_derivatives[1].map(f64::from),
        [0.0, -2.0 / (320.0 * f64::from(1.0e25_f32)), 0.0],
        1.0e-6,
    );
}

#[test]
fn negative_camera_axis_and_reversed_triangle_winding_match_retracing() {
    let mut fixture = Fixture::perspective();
    for column in &mut fixture.camera {
        column[0] = -column[0];
    }
    fixture.vertices.swap(1, 2);
    fixture.normals.swap(1, 2);
    fixture.check_against_retracing();
}

#[test]
fn flat_orthographic_footprint_has_exact_pixel_signs_and_known_zero_normal() {
    let d = Fixture::flat().evaluate().unwrap();
    assert_eq!(
        d.position_derivatives,
        [[2.0 / 640.0, 0.0, 0.0], [0.0, -2.0 / 320.0, 0.0]]
    );
    assert_eq!(d.normal_derivatives, [[0.0; 3]; 2]);
}

#[test]
fn viewport_scaling_changes_each_derivative_only_by_its_pixel_size() {
    let fixture = Fixture::perspective();
    let base = fixture.evaluate().unwrap();
    let enlarged = Fixture {
        extent: [fixture.extent[0] * 2, fixture.extent[1] * 4],
        ..fixture
    }
    .evaluate()
    .unwrap();
    for (axis, ratio) in [2.0_f32, 4.0].into_iter().enumerate() {
        for component in 0..3 {
            assert_eq!(
                base.position_derivatives[axis][component],
                enlarged.position_derivatives[axis][component] * ratio
            );
            assert_eq!(
                base.normal_derivatives[axis][component],
                enlarged.normal_derivatives[axis][component] * ratio
            );
        }
    }
    assert!(Fixture {
        extent: [u32::MAX, u32::MAX],
        ..fixture
    }
    .evaluate()
    .is_ok());
}

#[test]
fn nonfinite_inputs_are_separately_classified() {
    let fixture = Fixture::flat();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for component in 0..3 {
            let mut f = fixture;
            f.position[component] = bad;
            assert_eq!(f.evaluate(), Err(Error::NonFinitePosition));
            let mut f = fixture;
            f.receiver_normal[component] = bad;
            assert_eq!(f.evaluate(), Err(Error::NonFiniteReceiverNormal));
            for vertex in 0..3 {
                let mut f = fixture;
                f.vertices[vertex][component] = bad;
                assert_eq!(f.evaluate(), Err(Error::NonFiniteGeometry));
                let mut f = fixture;
                f.normals[vertex][component] = bad;
                assert_eq!(f.evaluate(), Err(Error::NonFiniteVertexNormal));
            }
        }
        for row in 0..4 {
            for column in 0..4 {
                let mut f = fixture;
                f.camera[column][row] = bad;
                assert_eq!(f.evaluate(), Err(Error::NonFiniteMatrix));
            }
        }
    }
}

#[test]
fn zero_viewport_dimensions_are_rejected() {
    for extent in [[0, 1], [1, 0], [0, 0]] {
        assert_eq!(
            Fixture {
                extent,
                ..Fixture::flat()
            }
            .evaluate(),
            Err(Error::ZeroExtent)
        );
    }
}

#[test]
fn degenerate_world_triangles_are_rejected() {
    for vertices in [
        [[0.0, 0.0, 0.5]; 3],
        [[0.0, 0.0, 0.5], [0.25, 0.0, 0.5], [0.5, 0.0, 0.5]],
    ] {
        assert_eq!(
            Fixture {
                vertices,
                ..Fixture::flat()
            }
            .evaluate(),
            Err(Error::DegenerateTriangle)
        );
    }
}

#[test]
fn offplane_and_outside_triangle_are_distinct_errors_at_every_scale() {
    for scale in [1.0e-30_f32, 1.0, 1.0e30] {
        let mut fixture = Fixture::flat();
        fixture.vertices = fixture.vertices.map(|p| p.map(|v| v * scale));
        fixture.position = [-0.125 * scale, -0.125 * scale, 0.625 * scale];
        assert_eq!(fixture.evaluate(), Err(Error::PointOutsidePlane));
        fixture.position = [0.4 * scale, 0.4 * scale, 0.5 * scale];
        assert_eq!(fixture.evaluate(), Err(Error::PointOutsideTriangle));
    }
}

#[test]
fn receiver_normal_direction_must_match_including_orientation() {
    for receiver_normal in [[0.0, 0.0, -1.0], [0.01, 0.0, 1.0], [1.0, 0.0, 0.0]] {
        assert_eq!(
            Fixture {
                receiver_normal,
                ..Fixture::flat()
            }
            .evaluate(),
            Err(Error::ReceiverNormalMismatch)
        );
    }
    let mut flipped = Fixture::perspective();
    flipped.receiver_normal = flipped.receiver_normal.map(|v| -v);
    flipped.normals = flipped.normals.map(|n| n.map(|v| -v));
    flipped.check_against_retracing();
}

#[test]
fn zero_receiver_and_cancelled_interpolated_normals_are_rejected() {
    assert_eq!(
        Fixture {
            receiver_normal: [0.0; 3],
            ..Fixture::flat()
        }
        .evaluate(),
        Err(Error::DegenerateReceiverNormal)
    );
    assert_eq!(
        Fixture {
            position: [0.0, 0.0, 0.5],
            normals: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            ..Fixture::flat()
        }
        .evaluate(),
        Err(Error::DegenerateInterpolatedNormal)
    );
}

fn flat_at(position: [f32; 3]) -> Fixture {
    Fixture {
        position,
        vertices: [
            [position[0] - 0.25, position[1] - 0.25, position[2]],
            [position[0] + 0.5, position[1] - 0.25, position[2]],
            [position[0] - 0.25, position[1] + 0.5, position[2]],
        ],
        ..Fixture::flat()
    }
}

#[test]
fn closed_webgpu_clip_boundaries_are_accepted_without_clipping_the_triangle() {
    for position in [
        [-1.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [0.0, -1.0, 0.5],
        [0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ] {
        assert!(
            flat_at(position).evaluate().is_ok(),
            "boundary={position:?}"
        );
    }
}

#[test]
fn points_immediately_outside_webgpu_clip_are_rejected() {
    let beyond_one = f32::from_bits(1.0_f32.to_bits() + 1);
    for position in [
        [-beyond_one, 0.0, 0.5],
        [beyond_one, 0.0, 0.5],
        [0.0, -beyond_one, 0.5],
        [0.0, beyond_one, 0.5],
        [0.0, 0.0, -f32::from_bits(1)],
        [0.0, 0.0, beyond_one],
    ] {
        assert_eq!(flat_at(position).evaluate(), Err(Error::OutsideClipVolume));
    }
}

#[test]
fn nonpositive_homogeneous_w_is_rejected() {
    for w in [0.0, -0.0, -1.0] {
        let mut fixture = Fixture::flat();
        fixture.camera[3][3] = w;
        assert_eq!(fixture.evaluate(), Err(Error::NonPositiveClipW));
    }
}

#[test]
fn collapsed_screen_axes_and_edgeon_triangle_are_singular() {
    for axis in 0..2 {
        let mut fixture = Fixture::flat();
        for column in &mut fixture.camera {
            column[axis] = 0.0;
        }
        assert_eq!(fixture.evaluate(), Err(Error::SingularProjection));
    }
    let fixture = Fixture {
        vertices: [[0.0, -0.5, 0.25], [0.0, 0.5, 0.25], [0.0, 0.0, 0.75]],
        position: [0.0, 0.0, 0.5],
        ..Fixture::flat()
    };
    assert_eq!(fixture.evaluate(), Err(Error::SingularProjection));
}

#[test]
fn finite_near_singular_projection_is_not_clamped_to_zero() {
    let mut fixture = Fixture::flat();
    fixture.camera[0][0] = 1.0e-30;
    let result = fixture.evaluate().unwrap();
    assert_vector_close(
        result.position_derivatives[0].map(f64::from),
        [2.0 / (640.0 * f64::from(1.0e-30_f32)), 0.0, 0.0],
        1.0e-6,
    );
    assert!(result.position_derivatives[0][0] > 1.0e27);
}

#[test]
fn finite_f64_position_derivative_overflow_is_structured() {
    let mut fixture = Fixture::flat();
    fixture.camera[0][0] = f32::from_bits(1);
    fixture.extent = [1, 1];
    assert_eq!(
        fixture.evaluate(),
        Err(Error::UnrepresentableDerivative {
            field: Field::Position,
            axis: 0,
            component: 0,
        })
    );
}

#[test]
fn finite_f64_normal_derivative_overflow_is_structured() {
    let fixture = Fixture {
        position: [0.0, 0.0, 0.5],
        receiver_normal: [0.0, 0.0, 10.0],
        normals: [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, f32::MIN_POSITIVE],
            [-1.0, 0.0, f32::MIN_POSITIVE],
        ],
        extent: [1, 1],
        ..Fixture::flat()
    };
    assert_eq!(
        fixture.evaluate(),
        Err(Error::UnrepresentableDerivative {
            field: Field::Normal,
            axis: 0,
            component: 0,
        })
    );
}

#[test]
fn nonzero_output_underflow_is_reported_instead_of_becoming_zero() {
    let scale = f32::MIN_POSITIVE;
    let mut fixture = Fixture {
        vertices: [
            [-scale, -scale, 0.5],
            [scale, -scale, 0.5],
            [-scale, scale, 0.5],
        ],
        position: [0.0, 0.0, 0.5],
        extent: [u32::MAX, u32::MAX],
        ..Fixture::flat()
    };
    fixture.camera[0][0] = 1.0e38;
    fixture.camera[1][1] = 1.0e38;
    assert_eq!(
        fixture.evaluate(),
        Err(Error::UnrepresentableDerivative {
            field: Field::Position,
            axis: 0,
            component: 0,
        })
    );
    fixture.extent = [4, 4];
    let result = fixture.evaluate().unwrap();
    assert!(result.position_derivatives[0][0].is_subnormal());
}

#[test]
fn f32_edge_subtraction_overflow_does_not_reject_finite_output() {
    let mut fixture = Fixture {
        vertices: [
            [-f32::MAX, -f32::MAX, 0.5],
            [f32::MAX, -f32::MAX, 0.5],
            [-f32::MAX, f32::MAX, 0.5],
        ],
        position: [0.0, 0.0, 0.5],
        extent: [4, 4],
        ..Fixture::flat()
    };
    fixture.camera[0][0] = 1.0e-38;
    fixture.camera[1][1] = 1.0e-38;
    let result = fixture.evaluate().unwrap();
    assert_vector_close(
        result.position_derivatives[0].map(f64::from),
        [0.5 / f64::from(1.0e-38_f32), 0.0, 0.0],
        1.0e-6,
    );
}

#[test]
fn nonzero_normal_lengths_have_no_world_scale_floor_or_f32_length_overflow() {
    for n in [f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX] {
        let result = Fixture {
            receiver_normal: [0.0, 0.0, n],
            normals: [[0.0, 0.0, n]; 3],
            ..Fixture::flat()
        }
        .evaluate()
        .unwrap();
        assert_eq!(result.normal_derivatives, [[0.0; 3]; 2]);
    }
}
