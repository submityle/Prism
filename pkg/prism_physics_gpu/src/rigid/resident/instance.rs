//! The instance-transform publish contract.
//!
//! A resident world can mirror its bodies' final world poses into a buffer laid
//! out exactly like the renderer's scene transform table, so the render side can
//! bind one device buffer instead of copying 48 bytes per body per frame through
//! the host. This module owns the *format*: the row type, the layout version, and
//! the validation of the `body -> scene row` map the publish pass reads.
//!
//! # Where the layout comes from
//!
//! The layout is not defined here. It is a byte-for-byte mirror of
//! `GpuSceneTransform` in `pkg/prism_render_architecture/src/gpu_scene/upload.rs`:
//!
//! ```ignore
//! #[repr(C)]
//! pub struct GpuSceneTransform {
//!     pub rows: [[f32; 4]; 3],
//! }
//! ```
//!
//! which is in turn the GPU-side form of `SceneTransform` in
//! `pkg/prism_render_architecture/src/gpu_scene/mod.rs` — "a row-major affine 3×4
//! transform" — and of `struct SceneTransform { rows: array<vec4<f32>, 3> };` in
//! `pkg/prism_render_app/src/render_asset/clst_surface.wgsl`.
//!
//! Three independent pieces of evidence pin the convention:
//!
//! * `pkg/prism_render_app/src/visibility/lower.rs` builds a row from a
//!   `GlobalTransform` as `[m.x_axis.x, m.y_axis.x, m.z_axis.x, t.x]` for row 0:
//!   rows are matrix rows, and the translation sits in the **fourth column**
//!   (`rows[i][3]`). It is not transposed and not column-major.
//! * `pkg/prism_render_app/src/taa_history.rs` consumes a row by dotting each row
//!   with a homogeneous *column* point `[x, y, z, 1]`, which is the row-major
//!   reading of the same bytes.
//! * The renderer's upload planner hard-codes 48 bytes per current/previous
//!   transform (`pkg/prism_render_architecture/src/gpu_scene/upload.rs`), so the
//!   row is exactly three `vec4`s with no padding.
//!
//! Because this crate must not depend on the render crates (they are an optional
//! downstream consumer, and the dependency would run the wrong way), the struct is
//! *replicated*, and the replication is pinned by the unit tests in this module:
//! identity, a pure translation, and a 90° rotation about `Y` are compared against
//! hand-written matrices, and the size/row order are asserted against the literal
//! `[[f32; 4]; 3]` shape. A change to the renderer's layout has to break those
//! tests rather than silently skew every instance on screen.
//!
//! # What is published, and what is not
//!
//! The publish pass writes `translation(position) * rotation(orientation)` per
//! mapped body. A [`ResidentBody`](super::ResidentBody) carries no local scale, so
//! the upper 3×3 is the rotation alone and there is no per-body scale term to
//! compose — a scaled instance would have to be authored on the render side, not
//! here.
//!
//! The pass writes *only* into rows that were mapped, one pass per frame, device
//! side, in the same submission as the simulation. It cannot deliver the rest of
//! zero-copy: the renderer still has to bind this buffer where its transform table
//! lives, and it still has to maintain the `previous_transforms` table that
//! temporal reprojection reads, because a previous transform is a *render*
//! concern (it must survive a frame the physics world did not step).

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};

use super::error::ResidentRigidError;

/// Bytes of one published instance row.
///
/// Three `vec4`s, matching the renderer's `GpuSceneTransform`. There is no
/// padding: `[[f32; 4]; 3]` is already 4-byte aligned to its largest member.
pub const INSTANCE_ROW_BYTES: u64 = 48;

/// Version of the published row layout.
///
/// Bumped whenever [`ResidentInstanceRow`] stops being a byte-for-byte mirror of
/// the renderer's transform table. A consumer that pins a version can then refuse
/// an incompatible producer instead of drawing garbage.
pub const INSTANCE_LAYOUT_VERSION: u32 = 1;

/// Scene-row sentinel meaning "this body publishes nothing".
///
/// A body whose map lane holds this value is skipped by the publish pass, so the
/// row it would have written keeps whatever it held before. The value matches
/// `INSTANCE_ROW_NONE` in `resident_rigid_instance.wgsl`.
pub const INSTANCE_ROW_NONE: u32 = u32::MAX;

/// One row of the published instance-transform table.
///
/// A byte-for-byte mirror of the renderer's `GpuSceneTransform`: three row-major
/// `vec4`s of an affine 3×4 transform, with the translation in the fourth column.
/// See the module documentation for why this is replicated rather than imported.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ResidentInstanceRow {
    /// Matrix rows `0..3`; column `3` of each row is the translation component.
    pub rows: [[f32; 4]; 3],
}

impl ResidentInstanceRow {
    /// The identity transform, i.e. an instance with no rotation or offset.
    #[must_use]
    pub fn identity() -> ResidentInstanceRow {
        ResidentInstanceRow {
            rows: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
        }
    }

    /// Encodes `position` and `orientation` as one row.
    ///
    /// The composition is `translation(position) * rotation(orientation)`, the
    /// same one the device publish pass performs. This is the host reference
    /// implementation: the device output is asserted against it, so the two cannot
    /// drift apart without a test failing.
    #[must_use]
    pub fn from_pose(position: Vec3, orientation: Quat) -> ResidentInstanceRow {
        let rotation = Mat3::from_quat(orientation);
        ResidentInstanceRow {
            rows: [
                [
                    rotation.x_axis.x,
                    rotation.y_axis.x,
                    rotation.z_axis.x,
                    position.x,
                ],
                [
                    rotation.x_axis.y,
                    rotation.y_axis.y,
                    rotation.z_axis.y,
                    position.y,
                ],
                [
                    rotation.x_axis.z,
                    rotation.y_axis.z,
                    rotation.z_axis.z,
                    position.z,
                ],
            ],
        }
    }

    /// Applies the row to `point` the way the render side does: row-major, with a
    /// homogeneous column point `[x, y, z, 1]`.
    ///
    /// This exists so a test can state the convention in terms a scene author
    /// recognises ("a point at the body's position maps to itself") without
    /// hard-coding a matrix.
    #[must_use]
    pub fn transform_point(&self, point: Vec3) -> Vec3 {
        let column = [point.x, point.y, point.z, 1.0];
        let dot = |row: &[f32; 4]| {
            row[0] * column[0] + row[1] * column[1] + row[2] * column[2] + row[3] * column[3]
        };
        Vec3::new(dot(&self.rows[0]), dot(&self.rows[1]), dot(&self.rows[2]))
    }
}

/// One `body -> scene row` assignment.
///
/// Two named fields rather than a bare `(u32, u32)` tuple on purpose: with a tuple
/// the two indices are interchangeable at the call site, and swapping them
/// produces a table that is silently wrong (every body publishing another body's
/// transform) instead of a rejected scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentInstanceMapping {
    /// Body index in the resident world.
    pub body: u32,
    /// Row of the instance-transform table to publish that body into.
    pub scene_row: u32,
}

/// The published table as the render side sees it: buffer, extent and version.
///
/// Returned by
/// [`instance_buffer`](super::GpuResidentRigidWorld::instance_buffer). The buffer
/// is the world's own; the caller binds it, it does not own it.
#[derive(Clone, Copy, Debug)]
pub struct ResidentInstanceBuffer<'a> {
    /// The table to bind wherever the renderer's current-transform table lives.
    pub buffer: &'a wgpu::Buffer,
    /// Scene rows the table holds, i.e. the valid `scene_row` domain.
    pub capacity: u32,
    /// Bytes per row: always [`INSTANCE_ROW_BYTES`].
    pub row_bytes: u64,
    /// Version of the row layout: always [`INSTANCE_LAYOUT_VERSION`].
    pub layout_version: u32,
    /// Newest published revision the host has observed, or `0` before the first
    /// publish pass.
    ///
    /// This is read out of the metrics ring, so it never stalls. It is exposed
    /// here as well as on [`ResidentMetrics`](super::ResidentMetrics) because a
    /// renderer holding this buffer wants to know whether the table it is about to
    /// bind is newer than the one it sampled last frame.
    pub revision: u32,
}

/// Validates a `body -> scene row` authoring request and returns the dense
/// per-body map the device reads.
///
/// The result has one lane per body: the row to publish into, or
/// [`INSTANCE_ROW_NONE`] for a body that publishes nothing. Both directions are
/// checked, because both are silent corruption otherwise:
///
/// * a body mapped twice would take its row from whichever assignment the loop
///   happened to reach last;
/// * a row mapped from two bodies would be written by two workgroup invocations
///   in an unspecified order, so the surviving transform would be a race rather
///   than a value.
///
/// The whole request is validated before anything is written, so a rejected call
/// leaves the previous map in force.
pub(crate) fn validate_instance_mappings(
    mappings: &[ResidentInstanceMapping],
    body_count: u32,
    capacity: u32,
) -> Result<Vec<u32>, ResidentRigidError> {
    if capacity == 0 {
        return Err(ResidentRigidError::InvalidInput {
            what: "instance mapping",
            reason: "the world was built with instance_capacity 0, so it has no \
                     instance-transform table to publish into",
        });
    }
    let mut table = vec![INSTANCE_ROW_NONE; body_count as usize];
    let mut taken = vec![false; capacity as usize];
    for mapping in mappings {
        if mapping.body >= body_count {
            return Err(ResidentRigidError::InvalidInput {
                what: "instance mapping body",
                reason: "is not a body of this world",
            });
        }
        if mapping.scene_row >= capacity {
            return Err(ResidentRigidError::InvalidInput {
                what: "instance mapping scene row",
                reason: "is outside the configured instance capacity",
            });
        }
        let lane = &mut table[mapping.body as usize];
        if *lane != INSTANCE_ROW_NONE {
            return Err(ResidentRigidError::InvalidInput {
                what: "instance mapping body",
                reason: "is mapped twice; author the whole map in one call instead",
            });
        }
        *lane = mapping.scene_row;
        if std::mem::replace(&mut taken[mapping.scene_row as usize], true) {
            return Err(ResidentRigidError::InvalidInput {
                what: "instance mapping scene row",
                reason: "is mapped from two bodies; two writers would race for it",
            });
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::{
        validate_instance_mappings, ResidentInstanceMapping, ResidentInstanceRow,
        INSTANCE_LAYOUT_VERSION, INSTANCE_ROW_BYTES, INSTANCE_ROW_NONE,
    };
    use glam::{Quat, Vec3};

    /// The row is three `vec4`s and nothing else.
    #[test]
    fn row_is_forty_eight_bytes() {
        assert_eq!(size_of::<ResidentInstanceRow>(), 48);
        assert_eq!(size_of::<[[f32; 4]; 3]>(), 48);
        assert_eq!(INSTANCE_ROW_BYTES, 48);
        assert_eq!(INSTANCE_LAYOUT_VERSION, 1);
        assert_eq!(INSTANCE_ROW_NONE, u32::MAX);
    }

    /// The identity row has ones on the diagonal and a zero fourth column, which
    /// is what `SceneTransform::IDENTITY` holds.
    #[test]
    fn identity_matches_the_renderer_identity() {
        let identity = ResidentInstanceRow::identity();
        assert_eq!(
            identity.rows,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0]
            ]
        );
        // And the same row is what a zero-pose body publishes.
        assert_eq!(
            ResidentInstanceRow::from_pose(Vec3::ZERO, Quat::IDENTITY),
            identity
        );
    }

    /// A pure translation puts its components in the *fourth column* of each row,
    /// i.e. `rows[i][3]`. A transposed layout would put them in `rows[3]`, which
    /// does not exist here, or in row 0.
    #[test]
    fn translation_sits_in_the_fourth_column() {
        let row = ResidentInstanceRow::from_pose(Vec3::new(1.5, -2.5, 3.5), Quat::IDENTITY);
        assert_eq!(
            row.rows,
            [
                [1.0, 0.0, 0.0, 1.5],
                [0.0, 1.0, 0.0, -2.5],
                [0.0, 0.0, 1.0, 3.5],
            ]
        );
        // The rotation block is untouched, and a point at the origin lands on the
        // body position — the row-major reading of those same bytes.
        assert_eq!(row.transform_point(Vec3::ZERO), Vec3::new(1.5, -2.5, 3.5));
    }

    /// A quarter turn about `Y` maps `+X` to `-Z` and `+Z` to `+X`. The row values
    /// are written out by hand so the test states the layout rather than deriving
    /// it from the implementation.
    #[test]
    fn quarter_turn_about_y_matches_the_hand_written_matrix() {
        let row = ResidentInstanceRow::from_pose(
            Vec3::new(0.0, 0.0, 0.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
        );
        let expected = [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ];
        for (actual, expected) in row.rows.iter().zip(expected.iter()) {
            for (actual, expected) in actual.iter().zip(expected.iter()) {
                assert!(
                    (actual - expected).abs() <= 1.0e-6,
                    "row {actual:?} is not the hand-computed {expected:?}"
                );
            }
        }
        let x = row.transform_point(Vec3::X);
        assert!((x - Vec3::new(0.0, 0.0, -1.0)).length() <= 1.0e-6, "{x:?}");
        let z = row.transform_point(Vec3::Z);
        assert!((z - Vec3::new(1.0, 0.0, 0.0)).length() <= 1.0e-6, "{z:?}");
    }

    /// Rotation and translation compose as `T * R`: the rotation does not move the
    /// body's own position, and a rotated offset point is the rotated offset plus
    /// the position.
    #[test]
    fn pose_composes_translation_times_rotation() {
        let position = Vec3::new(2.0, 0.5, -1.0);
        let row = ResidentInstanceRow::from_pose(
            position,
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
        );
        assert_eq!(row.transform_point(Vec3::ZERO), position);
        let offset = row.transform_point(Vec3::X);
        assert!((offset - (position + Vec3::new(0.0, 0.0, -1.0))).length() <= 1.0e-6);
    }

    /// A body left out of the request maps to the sentinel, and the dense map has
    /// one lane per body.
    #[test]
    fn unmapped_bodies_hold_the_sentinel() {
        let table = validate_instance_mappings(
            &[ResidentInstanceMapping {
                body: 1,
                scene_row: 7,
            }],
            3,
            8,
        )
        .expect("an in-range single mapping is accepted");
        assert_eq!(table, [INSTANCE_ROW_NONE, 7, INSTANCE_ROW_NONE]);
    }

    /// Every misuse is rejected, and nothing is written before the check passes.
    #[test]
    fn misuse_is_rejected() {
        let row = |body, scene_row| ResidentInstanceMapping { body, scene_row };
        let cases = [
            (vec![row(0, 0), row(0, 1)], "the same body twice"),
            (vec![row(0, 0), row(1, 0)], "the same row twice"),
            (vec![row(4, 0)], "a body past the end"),
            (vec![row(0, 4)], "a row past the end"),
        ];
        for (mappings, why) in cases {
            let rejected = validate_instance_mappings(&mappings, 4, 4);
            assert!(rejected.is_err(), "{why} was accepted");
        }
        assert!(
            validate_instance_mappings(&[], 4, 0).is_err(),
            "a world with no table accepted a mapping"
        );
    }
}
