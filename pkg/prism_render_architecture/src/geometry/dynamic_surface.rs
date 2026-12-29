//! Renderer-independent consumer for versioned reconstructed surface meshes.
//!
//! The consumer owns the temporal pair needed by motion-vector producers, but
//! does not choose a vertex format, allocate a GPU resource, or depend on a
//! renderer backend. Accepted meshes are moved into the consumer so publishing
//! a large surface does not copy its vertex or index arrays.
//!
//! Reconstruction alone does not establish temporal vertex identity. History
//! requires an explicit producer guarantee through
//! [`DynamicSurfaceVertexCorrespondenceToken`] on both publications.

use std::fmt;

use prism_physics_core::reconstruct::SurfaceMesh;

/// Version of the dynamic surface mesh consumer contract.
pub const DYNAMIC_SURFACE_MESH_CONTRACT_VERSION: u32 = 2;

/// Producer-owned identity of a stable, index-aligned vertex correspondence.
///
/// Within one consumer, reusing a token asserts that vertex `i` represents the
/// same surface point in every mesh carrying that token. Positions and normals
/// may change. Equal vertex counts or equal index arrays alone do not establish
/// this guarantee for reconstructed meshes.
///
/// The producer must change the identity whenever vertex identities or their
/// ordering change, or continuity is otherwise lost (for example, a reset or
/// teleport). Do not derive it from just vertex counts or topology. Token values
/// are scoped to one consumer; the consumer cannot verify the producer's claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DynamicSurfaceVertexCorrespondenceToken(u64);

impl DynamicSurfaceVertexCorrespondenceToken {
    /// Declares a producer-managed correspondence identity. All values,
    /// including zero, are valid; equality is the only operation on identities.
    #[must_use]
    pub const fn new(identity: u64) -> Self {
        Self(identity)
    }
}

/// Validation failures for a reconstructed surface mesh or its revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DynamicSurfaceMeshError {
    /// Revision zero is reserved for an uninitialized consumer.
    InvalidRevision,
    /// The incoming revision is not newer than the accepted revision.
    NonMonotonicRevision { previous: u64, incoming: u64 },
    /// Every position needs one corresponding normal.
    PositionNormalCountMismatch { positions: usize, normals: usize },
    /// A position contains a NaN or infinity.
    NonFinitePosition { index: usize },
    /// A normal contains a NaN or infinity.
    NonFiniteNormal { index: usize },
    /// A normal with no direction cannot shade a surface.
    ZeroLengthNormal { index: usize },
    /// Triangle indices must be grouped in triples.
    IndexCountNotMultipleOfThree { count: usize },
    /// An index does not refer to a supplied vertex.
    IndexOutOfBounds { index: usize, vertex_count: usize },
}

impl fmt::Display for DynamicSurfaceMeshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRevision => {
                formatter.write_str("dynamic surface revision must be non-zero")
            }
            Self::NonMonotonicRevision { previous, incoming } => write!(
                formatter,
                "dynamic surface revision {incoming} is not newer than {previous}"
            ),
            Self::PositionNormalCountMismatch { positions, normals } => write!(
                formatter,
                "surface mesh has {positions} positions but {normals} normals"
            ),
            Self::NonFinitePosition { index } => {
                write!(formatter, "surface mesh position {index} is not finite")
            }
            Self::NonFiniteNormal { index } => {
                write!(formatter, "surface mesh normal {index} is not finite")
            }
            Self::ZeroLengthNormal { index } => {
                write!(formatter, "surface mesh normal {index} has zero length")
            }
            Self::IndexCountNotMultipleOfThree { count } => write!(
                formatter,
                "surface mesh has {count} indices, which is not a multiple of three"
            ),
            Self::IndexOutOfBounds {
                index,
                vertex_count,
            } => write!(
                formatter,
                "surface mesh index {index} is outside {vertex_count} vertices"
            ),
        }
    }
}

impl std::error::Error for DynamicSurfaceMeshError {}

/// A read-only temporal view of one accepted dynamic surface mesh state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicSurfaceMeshView<'a> {
    /// The newest accepted revision, or `None` before the first publication.
    pub revision: Option<u64>,
    /// The current mesh. `None` means the latest publication cleared it.
    pub current: Option<&'a SurfaceMesh>,
    /// The mesh accepted immediately before the current publication, when one
    /// exists. It may remain available while `current` is cleared.
    pub previous: Option<&'a SurfaceMesh>,
    /// Whether both meshes have explicit matching correspondence tokens,
    /// consecutive revisions, equal vertex counts, and identical index arrays.
    /// Both meshes must contain triangles. Availability alone is not validity.
    pub history_valid: bool,
}

/// Owns the current and previous reconstructed surface meshes for one object.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DynamicSurfaceMeshConsumer {
    revision: Option<u64>,
    previous: Option<SurfaceMesh>,
    current: Option<SurfaceMesh>,
    correspondence: Option<DynamicSurfaceVertexCorrespondenceToken>,
    history_valid: bool,
}

impl DynamicSurfaceMeshConsumer {
    /// Creates an empty consumer with no accepted revision.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            revision: None,
            previous: None,
            current: None,
            correspondence: None,
            history_valid: false,
        }
    }

    /// Publishes a validated mesh at a strictly newer revision.
    ///
    /// The input is moved into the consumer after validation. A publication
    /// with no triangles clears `current`; the prior current mesh is retained
    /// as `previous`.
    ///
    /// This method always invalidates history and forgets any correspondence
    /// token, even if the mesh is identical to the previous mesh. Use
    /// [`Self::publish_with_correspondence`] only when the producer can guarantee
    /// stable vertex identities. Rejected publications leave all state intact.
    pub fn publish(
        &mut self,
        revision: u64,
        mesh: SurfaceMesh,
    ) -> Result<(), DynamicSurfaceMeshError> {
        self.publish_inner(revision, mesh, None)
    }

    /// Publishes with an explicit stable vertex correspondence guarantee.
    ///
    /// History is valid only when the immediately preceding accepted publication
    /// also supplied the same token, both meshes contain triangles, revisions
    /// are consecutive, vertex counts match, and index arrays match exactly
    /// (including triangle order and winding). A mismatch accepts the mesh but
    /// invalidates history; it does not reject an otherwise valid publication.
    ///
    /// The first nonempty publication with a token establishes a new baseline.
    /// A revision gap also starts a new baseline. Empty meshes clear the token;
    /// rejected publications change neither the baseline nor the temporal pair.
    pub fn publish_with_correspondence(
        &mut self,
        revision: u64,
        mesh: SurfaceMesh,
        correspondence: DynamicSurfaceVertexCorrespondenceToken,
    ) -> Result<(), DynamicSurfaceMeshError> {
        self.publish_inner(revision, mesh, Some(correspondence))
    }

    fn publish_inner(
        &mut self,
        revision: u64,
        mesh: SurfaceMesh,
        correspondence: Option<DynamicSurfaceVertexCorrespondenceToken>,
    ) -> Result<(), DynamicSurfaceMeshError> {
        if revision == 0 {
            return Err(DynamicSurfaceMeshError::InvalidRevision);
        }
        if let Some(previous) = self.revision
            && revision <= previous
        {
            return Err(DynamicSurfaceMeshError::NonMonotonicRevision {
                previous,
                incoming: revision,
            });
        }
        validate_surface_mesh(&mesh)?;

        let history_valid = correspondence.is_some()
            && correspondence == self.correspondence
            && self.revision.and_then(|previous| previous.checked_add(1)) == Some(revision)
            && !mesh.indices.is_empty()
            && self.current.as_ref().is_some_and(|previous| {
                previous.positions.len() == mesh.positions.len() && previous.indices == mesh.indices
            });

        let next_current = (!mesh.indices.is_empty()).then_some(mesh);
        self.previous = self.current.take();
        self.correspondence = next_current.as_ref().and(correspondence);
        self.history_valid = history_valid;
        self.current = next_current;
        self.revision = Some(revision);
        Ok(())
    }

    /// Returns the newest accepted revision.
    #[must_use]
    pub const fn revision(&self) -> Option<u64> {
        self.revision
    }

    /// Returns the current mesh, or `None` when the latest publication cleared it.
    #[must_use]
    pub fn current(&self) -> Option<&SurfaceMesh> {
        self.current.as_ref()
    }

    /// Returns the mesh from the immediately preceding accepted publication.
    #[must_use]
    pub fn previous(&self) -> Option<&SurfaceMesh> {
        self.previous.as_ref()
    }

    /// Returns whether current and previous form a continuous motion-vector pair.
    #[must_use]
    pub const fn history_valid(&self) -> bool {
        self.history_valid
    }

    /// Returns an immutable view without copying either mesh.
    #[must_use]
    pub fn view(&self) -> DynamicSurfaceMeshView<'_> {
        DynamicSurfaceMeshView {
            revision: self.revision,
            current: self.current(),
            previous: self.previous(),
            history_valid: self.history_valid,
        }
    }
}

fn validate_surface_mesh(mesh: &SurfaceMesh) -> Result<(), DynamicSurfaceMeshError> {
    if mesh.positions.len() != mesh.normals.len() {
        return Err(DynamicSurfaceMeshError::PositionNormalCountMismatch {
            positions: mesh.positions.len(),
            normals: mesh.normals.len(),
        });
    }
    for (index, position) in mesh.positions.iter().enumerate() {
        if !position.is_finite() {
            return Err(DynamicSurfaceMeshError::NonFinitePosition { index });
        }
    }
    for (index, normal) in mesh.normals.iter().enumerate() {
        if !normal.is_finite() {
            return Err(DynamicSurfaceMeshError::NonFiniteNormal { index });
        }
        if normal.length_squared() <= f32::EPSILON {
            return Err(DynamicSurfaceMeshError::ZeroLengthNormal { index });
        }
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(DynamicSurfaceMeshError::IndexCountNotMultipleOfThree {
            count: mesh.indices.len(),
        });
    }
    let vertex_count = mesh.positions.len();
    for &index in &mesh.indices {
        let index = index as usize;
        if index >= vertex_count {
            return Err(DynamicSurfaceMeshError::IndexOutOfBounds {
                index,
                vertex_count,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use prism_physics_core::reconstruct::SurfaceMesh;

    use super::*;

    fn triangle(offset: f32) -> SurfaceMesh {
        SurfaceMesh {
            positions: vec![
                Vec3::new(offset, 0.0, 0.0),
                Vec3::new(offset + 1.0, 0.0, 0.0),
                Vec3::new(offset, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            indices: vec![0, 1, 2],
        }
    }

    fn quad(offset: f32) -> SurfaceMesh {
        let mut mesh = triangle(offset);
        mesh.positions.push(Vec3::new(offset + 1.0, 1.0, 0.0));
        mesh.normals.push(Vec3::Z);
        mesh.indices = vec![0, 1, 2, 1, 3, 2];
        mesh
    }

    fn token(identity: u64) -> DynamicSurfaceVertexCorrespondenceToken {
        DynamicSurfaceVertexCorrespondenceToken::new(identity)
    }

    fn consumer_with_valid_history() -> DynamicSurfaceMeshConsumer {
        let mut consumer = DynamicSurfaceMeshConsumer::new();
        consumer
            .publish_with_correspondence(1, triangle(0.0), token(7))
            .unwrap();
        consumer
            .publish_with_correspondence(2, triangle(1.0), token(7))
            .unwrap();
        assert!(consumer.history_valid());
        consumer
    }

    #[test]
    fn new_and_default_have_no_revision_meshes_or_history() {
        let consumer = DynamicSurfaceMeshConsumer::new();
        assert_eq!(consumer, DynamicSurfaceMeshConsumer::default());
        assert_eq!(consumer.correspondence, None);
        assert_eq!(
            consumer.view(),
            DynamicSurfaceMeshView {
                revision: None,
                current: None,
                previous: None,
                history_valid: false,
            }
        );
    }

    #[test]
    fn default_publish_moves_meshes_but_never_infers_history() {
        let mut consumer = DynamicSurfaceMeshConsumer::new();
        let first = triangle(0.0);
        let positions = first.positions.as_ptr();
        let normals = first.normals.as_ptr();
        let indices = first.indices.as_ptr();
        consumer.publish(1, first).unwrap();
        assert_eq!(consumer.revision(), Some(1));
        assert!(consumer.previous().is_none());
        assert!(!consumer.history_valid());
        assert_eq!(consumer.current().unwrap().positions.as_ptr(), positions);
        assert_eq!(consumer.current().unwrap().normals.as_ptr(), normals);
        assert_eq!(consumer.current().unwrap().indices.as_ptr(), indices);

        consumer.publish(2, triangle(2.0)).unwrap();
        assert_eq!(consumer.current().unwrap().positions[0].x, 2.0);
        assert_eq!(consumer.previous().unwrap().positions[0].x, 0.0);
        assert_eq!(consumer.previous().unwrap().positions.as_ptr(), positions);
        assert_eq!(consumer.previous().unwrap().normals.as_ptr(), normals);
        assert_eq!(consumer.previous().unwrap().indices.as_ptr(), indices);
        assert!(!consumer.history_valid());

        // Even byte-identical geometry does not imply stable surface identity.
        consumer.publish(3, triangle(2.0)).unwrap();
        assert!(!consumer.history_valid());
        assert_eq!(consumer.correspondence, None);
        assert_eq!(
            consumer.view(),
            DynamicSurfaceMeshView {
                revision: Some(3),
                current: consumer.current(),
                previous: consumer.previous(),
                history_valid: false,
            }
        );
    }

    #[test]
    fn matching_tokens_allow_deformation_on_consecutive_revisions() {
        // Zero is an explicit identity, not an absent token.
        let correspondence = token(0);
        assert_eq!(correspondence, token(0));
        assert_ne!(correspondence, token(1));
        let mut consumer = DynamicSurfaceMeshConsumer::new();
        consumer
            .publish_with_correspondence(40, triangle(0.0), correspondence)
            .unwrap();
        assert!(!consumer.history_valid());
        assert!(consumer.previous().is_none());

        let mut deformed = triangle(2.0);
        deformed.positions[2].z = 1.0;
        deformed.normals.fill(Vec3::Y);
        let positions = deformed.positions.as_ptr();
        let normals = deformed.normals.as_ptr();
        let indices = deformed.indices.as_ptr();
        consumer
            .publish_with_correspondence(41, deformed, correspondence)
            .unwrap();
        assert!(consumer.history_valid());
        assert_eq!(consumer.current().unwrap().positions.as_ptr(), positions);
        assert_eq!(consumer.current().unwrap().normals.as_ptr(), normals);
        assert_eq!(consumer.current().unwrap().indices.as_ptr(), indices);
        assert_eq!(consumer.previous().unwrap(), &triangle(0.0));
        assert_eq!(
            consumer.view(),
            DynamicSurfaceMeshView {
                revision: Some(41),
                current: consumer.current(),
                previous: consumer.previous(),
                history_valid: true,
            }
        );

        consumer
            .publish_with_correspondence(42, triangle(3.0), correspondence)
            .unwrap();
        assert!(consumer.history_valid());
        assert_eq!(consumer.previous().unwrap().positions.as_ptr(), positions);
    }

    #[test]
    fn changed_vertex_identity_requires_a_new_baseline_even_with_equal_indices() {
        let mut consumer = consumer_with_valid_history();
        let mut reordered = triangle(2.0);
        reordered.positions.swap(0, 1);
        // Reconstruction reused slots for different vertices, despite equal
        // counts and indices. Only the producer can detect this token change.
        consumer
            .publish_with_correspondence(3, reordered.clone(), token(8))
            .unwrap();
        assert!(!consumer.history_valid());
        assert_eq!(consumer.current(), Some(&reordered));
        assert_eq!(consumer.previous(), Some(&triangle(1.0)));

        consumer
            .publish_with_correspondence(4, reordered, token(8))
            .unwrap();
        assert!(consumer.history_valid());
    }

    #[test]
    fn returning_to_an_older_token_does_not_skip_the_immediately_previous_mesh() {
        let mut consumer = consumer_with_valid_history();
        consumer
            .publish_with_correspondence(3, triangle(2.0), token(8))
            .unwrap();
        assert!(!consumer.history_valid());
        consumer
            .publish_with_correspondence(4, triangle(3.0), token(7))
            .unwrap();
        assert!(!consumer.history_valid());
        assert_eq!(consumer.previous(), Some(&triangle(2.0)));
        consumer
            .publish_with_correspondence(5, triangle(4.0), token(7))
            .unwrap();
        assert!(consumer.history_valid());
    }

    #[test]
    fn default_publish_breaks_an_existing_token_chain() {
        let mut consumer = consumer_with_valid_history();
        consumer.publish(3, triangle(2.0)).unwrap();
        assert!(!consumer.history_valid());
        assert_eq!(consumer.correspondence, None);

        consumer
            .publish_with_correspondence(4, triangle(3.0), token(7))
            .unwrap();
        assert!(!consumer.history_valid());
        consumer
            .publish_with_correspondence(5, triangle(4.0), token(7))
            .unwrap();
        assert!(consumer.history_valid());
    }

    #[test]
    fn default_baseline_cannot_be_retroactively_given_correspondence() {
        let mut consumer = DynamicSurfaceMeshConsumer::new();
        consumer.publish(1, triangle(0.0)).unwrap();
        consumer
            .publish_with_correspondence(2, triangle(1.0), token(7))
            .unwrap();
        assert!(!consumer.history_valid());
        consumer
            .publish_with_correspondence(3, triangle(2.0), token(7))
            .unwrap();
        assert!(consumer.history_valid());
    }

    #[test]
    fn revision_gap_invalidates_only_the_discontinuous_pair() {
        let mut consumer = consumer_with_valid_history();
        consumer
            .publish_with_correspondence(4, triangle(3.0), token(7))
            .unwrap();
        assert_eq!(consumer.revision(), Some(4));
        assert_eq!(consumer.previous(), Some(&triangle(1.0)));
        assert!(!consumer.history_valid());

        consumer
            .publish_with_correspondence(5, triangle(4.0), token(7))
            .unwrap();
        assert!(consumer.history_valid());
        assert_eq!(consumer.previous(), Some(&triangle(3.0)));
    }

    #[test]
    fn vertex_count_changes_invalidate_history_even_for_unreferenced_vertices() {
        for (previous, incoming) in [(3, 4), (4, 3)] {
            let make_mesh = |count| {
                let mut mesh = triangle(0.0);
                if count == 4 {
                    mesh.positions.push(Vec3::ONE);
                    mesh.normals.push(Vec3::Z);
                }
                mesh
            };
            let mut consumer = DynamicSurfaceMeshConsumer::new();
            consumer
                .publish_with_correspondence(1, make_mesh(previous), token(7))
                .unwrap();
            consumer
                .publish_with_correspondence(2, make_mesh(incoming), token(7))
                .unwrap();
            assert!(!consumer.history_valid());
            assert_eq!(consumer.current().unwrap().positions.len(), incoming);
            assert_eq!(consumer.previous().unwrap().positions.len(), previous);

            consumer
                .publish_with_correspondence(3, make_mesh(incoming), token(7))
                .unwrap();
            assert!(consumer.history_valid());
        }
    }

    #[test]
    fn exact_triangle_indices_order_winding_and_count_must_match() {
        let changed_indices = [
            vec![0, 1, 2, 0, 3, 2],          // Same counts, different connectivity.
            vec![1, 3, 2, 0, 1, 2],          // Same triangles, different triangle order.
            vec![1, 2, 0, 1, 3, 2],          // Same triangle and winding, rotated indices.
            vec![0, 2, 1, 1, 3, 2],          // Reversed winding.
            vec![0, 1, 2],                   // Fewer triangles, same vertex count.
            vec![0, 1, 2, 1, 3, 2, 0, 1, 2], // More triangles.
        ];
        for indices in changed_indices {
            let mut consumer = DynamicSurfaceMeshConsumer::new();
            consumer
                .publish_with_correspondence(1, quad(0.0), token(7))
                .unwrap();
            let mut changed = quad(1.0);
            changed.indices = indices;
            consumer
                .publish_with_correspondence(2, changed.clone(), token(7))
                .unwrap();
            assert!(!consumer.history_valid());
            assert_eq!(consumer.current(), Some(&changed));
            assert_eq!(consumer.previous(), Some(&quad(0.0)));

            consumer
                .publish_with_correspondence(3, changed, token(7))
                .unwrap();
            assert!(consumer.history_valid());
        }
    }

    #[test]
    fn empty_publications_clear_correspondence_and_preserve_only_last_current() {
        let mut vertices_without_triangles = triangle(2.0);
        vertices_without_triangles.indices.clear();
        for empty in [SurfaceMesh::new(), vertices_without_triangles] {
            for explicit in [false, true] {
                let mut consumer = consumer_with_valid_history();
                if explicit {
                    consumer
                        .publish_with_correspondence(3, empty.clone(), token(7))
                        .unwrap();
                } else {
                    consumer.publish(3, empty.clone()).unwrap();
                }
                assert_eq!(consumer.revision(), Some(3));
                assert!(consumer.current().is_none());
                assert_eq!(consumer.previous(), Some(&triangle(1.0)));
                assert_eq!(consumer.correspondence, None);
                assert!(!consumer.history_valid());
                assert!(!consumer.view().history_valid);

                consumer
                    .publish_with_correspondence(4, triangle(3.0), token(7))
                    .unwrap();
                assert_eq!(consumer.current(), Some(&triangle(3.0)));
                assert!(consumer.previous().is_none());
                assert!(!consumer.history_valid());

                consumer
                    .publish_with_correspondence(5, triangle(4.0), token(7))
                    .unwrap();
                assert!(consumer.history_valid());
            }
        }
    }

    #[test]
    fn repeated_empty_publications_do_not_resurrect_previous_history() {
        let mut consumer = consumer_with_valid_history();
        for revision in [3, 4] {
            consumer
                .publish_with_correspondence(revision, SurfaceMesh::new(), token(7))
                .unwrap();
            assert!(consumer.current().is_none());
            assert!(!consumer.history_valid());
            assert_eq!(consumer.correspondence, None);
        }
        assert!(consumer.previous().is_none());
        consumer
            .publish_with_correspondence(5, triangle(4.0), token(7))
            .unwrap();
        assert!(consumer.previous().is_none());
        assert!(!consumer.history_valid());
    }

    fn invalid_meshes() -> Vec<(SurfaceMesh, DynamicSurfaceMeshError)> {
        let mut cases = Vec::new();
        let mut mismatch = triangle(2.0);
        mismatch.normals.pop();
        cases.push((
            mismatch,
            DynamicSurfaceMeshError::PositionNormalCountMismatch {
                positions: 3,
                normals: 2,
            },
        ));
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut position = triangle(2.0);
            position.positions[1].x = value;
            cases.push((
                position,
                DynamicSurfaceMeshError::NonFinitePosition { index: 1 },
            ));
            let mut normal = triangle(2.0);
            normal.normals[0].y = value;
            cases.push((
                normal,
                DynamicSurfaceMeshError::NonFiniteNormal { index: 0 },
            ));
        }
        for normal in [Vec3::ZERO, Vec3::splat(f32::EPSILON)] {
            let mut mesh = triangle(2.0);
            mesh.normals[2] = normal;
            cases.push((mesh, DynamicSurfaceMeshError::ZeroLengthNormal { index: 2 }));
        }
        let mut malformed_indices = triangle(2.0);
        malformed_indices.indices.pop();
        cases.push((
            malformed_indices,
            DynamicSurfaceMeshError::IndexCountNotMultipleOfThree { count: 2 },
        ));
        for index in [3, 7, u32::MAX] {
            let mut mesh = triangle(2.0);
            mesh.indices[2] = index;
            cases.push((
                mesh,
                DynamicSurfaceMeshError::IndexOutOfBounds {
                    index: index as usize,
                    vertex_count: 3,
                },
            ));
        }
        // Empty publications must still validate their supplied vertex data.
        let mut malformed_empty = triangle(2.0);
        malformed_empty.indices.clear();
        malformed_empty.normals.clear();
        cases.push((
            malformed_empty,
            DynamicSurfaceMeshError::PositionNormalCountMismatch {
                positions: 3,
                normals: 0,
            },
        ));
        cases
    }

    #[test]
    fn every_mesh_validation_failure_is_atomic_for_both_publish_apis() {
        for explicit in [false, true] {
            let mut consumer = consumer_with_valid_history();
            let accepted = consumer.clone();
            let current_positions = consumer.current().unwrap().positions.as_ptr();
            let previous_positions = consumer.previous().unwrap().positions.as_ptr();
            for (mesh, error) in invalid_meshes() {
                let result = if explicit {
                    // A rejected token change must not replace the baseline.
                    consumer.publish_with_correspondence(3, mesh, token(8))
                } else {
                    consumer.publish(3, mesh)
                };
                assert_eq!(result, Err(error));
                assert_eq!(consumer, accepted);
                assert_eq!(consumer.view(), accepted.view());
                assert_eq!(
                    consumer.current().unwrap().positions.as_ptr(),
                    current_positions
                );
                assert_eq!(
                    consumer.previous().unwrap().positions.as_ptr(),
                    previous_positions
                );
            }

            consumer
                .publish_with_correspondence(3, triangle(2.0), token(7))
                .unwrap();
            assert!(consumer.history_valid());
        }
    }

    #[test]
    fn rejects_invalid_first_publications_without_establishing_a_baseline() {
        for explicit in [false, true] {
            let mut consumer = DynamicSurfaceMeshConsumer::new();
            for (mesh, error) in invalid_meshes() {
                let result = if explicit {
                    consumer.publish_with_correspondence(1, mesh, token(7))
                } else {
                    consumer.publish(1, mesh)
                };
                assert_eq!(result, Err(error));
                assert_eq!(consumer, DynamicSurfaceMeshConsumer::new());
            }
            consumer
                .publish_with_correspondence(1, triangle(0.0), token(7))
                .unwrap();
            assert!(!consumer.history_valid());
        }
    }

    #[test]
    fn rejects_zero_and_non_monotonic_revisions_atomically_for_both_apis() {
        for explicit in [false, true] {
            let mut consumer = consumer_with_valid_history();
            let accepted = consumer.clone();
            for (revision, error) in [
                (0, DynamicSurfaceMeshError::InvalidRevision),
                (
                    2,
                    DynamicSurfaceMeshError::NonMonotonicRevision {
                        previous: 2,
                        incoming: 2,
                    },
                ),
                (
                    1,
                    DynamicSurfaceMeshError::NonMonotonicRevision {
                        previous: 2,
                        incoming: 1,
                    },
                ),
            ] {
                let result = if explicit {
                    consumer.publish_with_correspondence(revision, triangle(2.0), token(8))
                } else {
                    consumer.publish(revision, triangle(2.0))
                };
                assert_eq!(result, Err(error));
                assert_eq!(consumer, accepted);
            }
            consumer
                .publish_with_correspondence(3, triangle(2.0), token(7))
                .unwrap();
            assert!(consumer.history_valid());
        }
    }

    #[test]
    fn revision_validation_precedes_mesh_validation() {
        for explicit in [false, true] {
            let mut consumer = DynamicSurfaceMeshConsumer::new();
            for (mesh, _) in invalid_meshes() {
                let result = if explicit {
                    consumer.publish_with_correspondence(0, mesh, token(7))
                } else {
                    consumer.publish(0, mesh)
                };
                assert_eq!(result, Err(DynamicSurfaceMeshError::InvalidRevision));
                assert_eq!(consumer, DynamicSurfaceMeshConsumer::new());
            }
            consumer = consumer_with_valid_history();
            let accepted = consumer.clone();
            for revision in [1, 2] {
                for (mesh, _) in invalid_meshes() {
                    let result = if explicit {
                        consumer.publish_with_correspondence(revision, mesh, token(8))
                    } else {
                        consumer.publish(revision, mesh)
                    };
                    assert_eq!(
                        result,
                        Err(DynamicSurfaceMeshError::NonMonotonicRevision {
                            previous: 2,
                            incoming: revision,
                        })
                    );
                    assert_eq!(consumer, accepted);
                }
            }
        }
    }

    #[test]
    fn rejected_publication_after_clear_does_not_create_correspondence() {
        let mut consumer = consumer_with_valid_history();
        consumer
            .publish_with_correspondence(3, SurfaceMesh::new(), token(7))
            .unwrap();
        let cleared = consumer.clone();
        for (mesh, error) in invalid_meshes() {
            assert_eq!(
                consumer.publish_with_correspondence(4, mesh, token(7)),
                Err(error)
            );
            assert_eq!(consumer, cleared);
        }
        consumer
            .publish_with_correspondence(4, triangle(3.0), token(7))
            .unwrap();
        assert!(consumer.previous().is_none());
        assert!(!consumer.history_valid());
    }

    #[test]
    fn maximum_revision_supports_a_consecutive_pair_without_wrapping() {
        let mut consumer = DynamicSurfaceMeshConsumer::new();
        consumer
            .publish_with_correspondence(u64::MAX - 1, triangle(0.0), token(7))
            .unwrap();
        consumer
            .publish_with_correspondence(u64::MAX, triangle(1.0), token(7))
            .unwrap();
        assert!(consumer.history_valid());
        let accepted = consumer.clone();
        assert_eq!(
            consumer.publish_with_correspondence(0, triangle(2.0), token(7)),
            Err(DynamicSurfaceMeshError::InvalidRevision)
        );
        assert_eq!(
            consumer.publish_with_correspondence(1, triangle(2.0), token(7)),
            Err(DynamicSurfaceMeshError::NonMonotonicRevision {
                previous: u64::MAX,
                incoming: 1,
            })
        );
        assert_eq!(consumer, accepted);
    }
}
