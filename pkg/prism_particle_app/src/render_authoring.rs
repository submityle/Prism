//! Main-world surface renderer authoring, independent of the GPU backend.
//!
//! Mesh vertices carry local XYZ positions and UVs for indexed 3D geometry;
//! this authoring contract is not a complete mesh asset or shading system.
//! Values are frozen into the simulation lifecycle; editing a component does
//! not discard a resident particle pool or implicitly start a new lifecycle.

use alloc::sync::Arc;
use alloc::vec::Vec;
use prism_ecs::prelude::Component;
use prism_render_architecture::particle::{
    indirect_draw::RendererGeometry, renderers::RendererKind, SortStrategy,
};

/// One vertex of an indexed 3D particle mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleMeshVertex {
    /// Local XYZ position; every component must be finite.
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

/// Surface geometry and explicit strip identity authored for one emitter.
#[derive(Clone, Debug, PartialEq)]
pub enum ParticleSurfaceRenderer {
    Sprite,
    Mesh {
        vertices: Arc<[ParticleMeshVertex]>,
        indices: Arc<[u32]>,
    },
    Ribbon {
        ribbon_id: u32,
    },
    Beam {
        ribbon_id: u32,
    },
}

impl ParticleSurfaceRenderer {
    #[must_use]
    pub const fn kind(&self) -> RendererKind {
        match self {
            Self::Sprite => RendererKind::Sprite,
            Self::Mesh { .. } => RendererKind::Mesh,
            Self::Ribbon { .. } => RendererKind::Ribbon,
            Self::Beam { .. } => RendererKind::Beam,
        }
    }

    /// Capacity envelope only; the GPU route table supplies actual live counts.
    /// Call [`ParticleRendererConfig::validate`] before consuming geometry.
    #[must_use]
    pub fn geometry(&self, capacity: u32, first_instance: u32) -> RendererGeometry {
        match self {
            Self::Sprite => RendererGeometry::Sprite {
                alive_count: capacity,
                first_instance,
            },
            Self::Mesh { indices, .. } => RendererGeometry::Mesh {
                alive_count: capacity,
                index_count: u32::try_from(indices.len()).unwrap_or(u32::MAX),
                first_instance,
            },
            Self::Ribbon { .. } => RendererGeometry::Ribbon {
                chain_count: capacity,
                segments_per_chain: 1,
                first_instance,
            },
            Self::Beam { .. } => RendererGeometry::Beam {
                chain_count: capacity,
                segments_per_chain: 1,
                first_instance,
            },
        }
    }

    #[must_use]
    pub const fn ribbon_id(&self) -> Option<u32> {
        match self {
            Self::Ribbon { ribbon_id } | Self::Beam { ribbon_id } => Some(*ribbon_id),
            Self::Sprite | Self::Mesh { .. } => None,
        }
    }
}

/// Backend-neutral, opt-in Ribbon/Beam curve subdivision policy.
///
/// Allocation reserves the maximum for every source edge of each consumer and
/// camera, even when the camera selects fewer subdivisions. Pixel targets use
/// projected quarter-point samples: they are not strict error bounds. There is
/// no temporal hysteresis; changes in camera or viewport can change subdivision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleStripTessellationConfig {
    /// Maximum generated subedges per source edge, in 1..=64.
    pub max_subdivisions: u32,
    /// Finite, strictly positive projected segment-length target.
    pub target_segment_pixels: f32,
    /// Finite, strictly positive sampled projected curve-error target.
    pub target_curve_error_pixels: f32,
}

impl Default for ParticleStripTessellationConfig {
    fn default() -> Self {
        Self {
            max_subdivisions: 16,
            target_segment_pixels: 16.0,
            target_curve_error_pixels: 0.5,
        }
    }
}

impl ParticleStripTessellationConfig {
    #[must_use]
    pub fn validate(self) -> bool {
        (1..=64).contains(&self.max_subdivisions)
            && self.target_segment_pixels.is_finite()
            && self.target_segment_pixels > 0.0
            && self.target_curve_error_pixels.is_finite()
            && self.target_curve_error_pixels > 0.0
    }
}

/// Narrow surface style and strip geometry policy, independent of the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleMaterialStyle {
    pub scale: [f32; 2],
    pub softness: f32,
    /// Scene-depth intersection fade distance in the surface's linear depth
    /// units. Zero disables fading; this is independent of UV edge softness.
    pub depth_fade_distance: f32,
    /// Finite HDR RGB and alpha in [0, 1]; RGB is not clamped to [0, 1].
    pub tint: [f32; 4],
    pub ribbon_width: f32,
    /// Ribbon/Beam longitudinal UV units per XYZ world-space unit. This does
    /// not itself install a texture sampler in the surface material.
    pub strip_uv_units_per_world_unit: f32,
    /// Inclusive adjacent XYZ distance limit. None disables it; Some(0) breaks
    /// every nonzero edge. Degenerate and invalid edges always break.
    pub strip_max_segment_length: Option<f32>,
    /// Inclusive immutable u64 birth-sequence difference, not particle age or
    /// slot index. None disables this limit; Some(0) breaks every birth edge.
    pub strip_max_birth_gap: Option<u64>,
    /// None retains straight source edges. Some enables bounded GPU curve
    /// subdivision for Ribbon/Beam only; Sprite/Mesh reject this option.
    pub strip_tessellation: Option<ParticleStripTessellationConfig>,
}

impl Default for ParticleMaterialStyle {
    fn default() -> Self {
        Self {
            scale: [1.0; 2],
            softness: 1.0,
            depth_fade_distance: 0.0,
            tint: [1.0; 4],
            ribbon_width: 0.08,
            strip_uv_units_per_world_unit: 1.0,
            strip_max_segment_length: None,
            strip_max_birth_gap: None,
            strip_tessellation: None,
        }
    }
}

/// One surface consumer of an emitter's shared particle pool and GPU route.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleRendererConfig {
    pub renderer: ParticleSurfaceRenderer,
    pub sort: SortStrategy,
    pub material: ParticleMaterialStyle,
}

impl Default for ParticleRendererConfig {
    fn default() -> Self {
        Self {
            renderer: ParticleSurfaceRenderer::Sprite,
            sort: SortStrategy::ViewDepthBitonic,
            material: ParticleMaterialStyle::default(),
        }
    }
}

/// Ordered surface consumers, frozen together into the simulation lifecycle.
///
/// The list must be nonempty. All strip consumers share one RibbonId because
/// topology belongs to the simulation pool, not to individual draw stages.
#[derive(Clone, Debug, PartialEq, Component)]
pub struct ParticleRendererComponent {
    pub renderers: Vec<ParticleRendererConfig>,
}

impl Default for ParticleRendererComponent {
    fn default() -> Self {
        ParticleRendererConfig::default().into()
    }
}

impl From<ParticleRendererConfig> for ParticleRendererComponent {
    fn from(renderer: ParticleRendererConfig) -> Self {
        Self {
            renderers: alloc::vec![renderer],
        }
    }
}

/// Authoring validation errors contain no floats so extraction errors remain Eq.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleRendererAuthoringError {
    EmptyRenderers,
    ConflictingRibbonId {
        renderer_index: usize,
        expected: u32,
        actual: u32,
    },
    InvalidMaterialStyle,
    InvalidStripTessellation,
    InvalidMeshLengths {
        vertex_count: usize,
        index_count: usize,
    },
    NonFiniteMeshVertex {
        vertex: usize,
    },
    MeshIndexOutOfBounds {
        index: usize,
        vertex: u32,
        vertex_count: usize,
    },
}

impl ParticleRendererConfig {
    #[must_use]
    pub const fn kind(&self) -> RendererKind {
        self.renderer.kind()
    }

    #[must_use]
    pub fn geometry(&self, capacity: u32, first_instance: u32) -> RendererGeometry {
        self.renderer.geometry(capacity, first_instance)
    }

    #[must_use]
    pub const fn ribbon_id(&self) -> Option<u32> {
        self.renderer.ribbon_id()
    }

    /// Validates before any GPU allocation/upload. Style ranges mirror the GPU
    /// surface material; indexed triangles must fit its index-sized vertex pool.
    pub fn validate(&self) -> Result<(), ParticleRendererAuthoringError> {
        let style = self.material;
        if !style
            .scale
            .iter()
            .chain(style.tint.iter())
            .chain(
                [
                    style.softness,
                    style.ribbon_width,
                    style.depth_fade_distance,
                ]
                .iter(),
            )
            .all(|value| value.is_finite())
            || style.scale.iter().any(|value| *value < 0.0)
            || !(0.0..=1.0).contains(&style.softness)
            || !(0.0..=1.0).contains(&style.tint[3])
            || style.ribbon_width < 0.0
            || style.depth_fade_distance < 0.0
            || !style.strip_uv_units_per_world_unit.is_finite()
            || style.strip_uv_units_per_world_unit < 0.0
            || style
                .strip_max_segment_length
                .is_some_and(|limit| !limit.is_finite() || limit < 0.0)
        {
            return Err(ParticleRendererAuthoringError::InvalidMaterialStyle);
        }
        if style
            .strip_tessellation
            .is_some_and(|settings| !settings.validate() || self.ribbon_id().is_none())
        {
            return Err(ParticleRendererAuthoringError::InvalidStripTessellation);
        }
        if let ParticleSurfaceRenderer::Mesh { vertices, indices } = &self.renderer {
            if vertices.len() < 3
                || indices.len() < 3
                || indices.len() % 3 != 0
                || vertices.len() > indices.len()
                || u32::try_from(indices.len()).is_err()
                || u32::try_from(vertices.len()).is_err()
            {
                return Err(ParticleRendererAuthoringError::InvalidMeshLengths {
                    vertex_count: vertices.len(),
                    index_count: indices.len(),
                });
            }
            for (vertex, value) in vertices.iter().enumerate() {
                if !value
                    .position
                    .iter()
                    .chain(value.uv.iter())
                    .all(|v| v.is_finite())
                {
                    return Err(ParticleRendererAuthoringError::NonFiniteMeshVertex { vertex });
                }
            }
            for (index, &vertex) in indices.iter().enumerate() {
                if u64::from(vertex) >= vertices.len() as u64 {
                    return Err(ParticleRendererAuthoringError::MeshIndexOutOfBounds {
                        index,
                        vertex,
                        vertex_count: vertices.len(),
                    });
                }
            }
        }
        Ok(())
    }
}

impl ParticleRendererComponent {
    #[must_use]
    pub fn iter(&self) -> core::slice::Iter<'_, ParticleRendererConfig> {
        self.renderers.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.renderers.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.renderers.is_empty()
    }

    /// Shared simulation topology, if any consumer is a Ribbon or Beam.
    /// Call `validate` first: conflicting strip identities are rejected there.
    #[must_use]
    pub fn ribbon_id(&self) -> Option<u32> {
        self.iter().find_map(ParticleRendererConfig::ribbon_id)
    }

    pub fn validate(&self) -> Result<(), ParticleRendererAuthoringError> {
        if self.is_empty() {
            return Err(ParticleRendererAuthoringError::EmptyRenderers);
        }
        let mut ribbon_id = None;
        for (renderer_index, config) in self.iter().enumerate() {
            config.validate()?;
            if let Some(actual) = config.ribbon_id() {
                if let Some(expected) = ribbon_id {
                    if actual != expected {
                        return Err(ParticleRendererAuthoringError::ConflictingRibbonId {
                            renderer_index,
                            expected,
                            actual,
                        });
                    }
                }
                ribbon_id = Some(actual);
            }
        }
        Ok(())
    }
}

impl<'a> IntoIterator for &'a ParticleRendererComponent {
    type Item = &'a ParticleRendererConfig;
    type IntoIter = core::slice::Iter<'a, ParticleRendererConfig>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> ParticleRendererConfig {
        ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Mesh {
                vertices: Arc::from([
                    ParticleMeshVertex {
                        position: [-1.0, -1.0, 0.0],
                        uv: [0.0, 0.0],
                    },
                    ParticleMeshVertex {
                        position: [1.0, -1.0, 0.0],
                        uv: [1.0, 0.0],
                    },
                    ParticleMeshVertex {
                        position: [0.0, 1.0, 0.0],
                        uv: [0.5, 1.0],
                    },
                ]),
                indices: Arc::from([0, 1, 2]),
            },
            ..ParticleRendererConfig::default()
        }
    }

    #[test]
    fn strip_policy_preserves_u64_gaps_and_rejects_invalid_world_limits() {
        let mut author = ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Ribbon { ribbon_id: 37 },
            ..Default::default()
        };
        assert_eq!(author.material.strip_uv_units_per_world_unit, 1.0);
        assert_eq!(author.material.strip_max_segment_length, None);
        assert_eq!(author.material.strip_max_birth_gap, None);
        for gap in [0, 1, 1u64 << 32, u64::MAX] {
            author.material.strip_max_birth_gap = Some(gap);
            assert_eq!(author.validate(), Ok(()));
            assert_eq!(author.material.strip_max_birth_gap, Some(gap));
        }
        author.material.strip_uv_units_per_world_unit = 0.0;
        author.material.strip_max_segment_length = Some(0.0);
        assert_eq!(author.validate(), Ok(()));
        for invalid in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            author.material.strip_uv_units_per_world_unit = invalid;
            assert_eq!(
                author.validate(),
                Err(ParticleRendererAuthoringError::InvalidMaterialStyle)
            );
            author.material.strip_uv_units_per_world_unit = 1.0;
            author.material.strip_max_segment_length = Some(invalid);
            assert_eq!(
                author.validate(),
                Err(ParticleRendererAuthoringError::InvalidMaterialStyle)
            );
            author.material.strip_max_segment_length = None;
        }
    }

    #[test]
    fn default_authoring_matches_gpu_style_and_sprite_geometry() {
        let component = ParticleRendererComponent::default();
        assert_eq!(component.len(), 1);
        assert!(!component.is_empty());
        assert_eq!(component.validate(), Ok(()));
        assert_eq!(component.ribbon_id(), None);
        assert_eq!(component.iter().count(), 1);
        assert_eq!((&component).into_iter().count(), 1);
        let renderer = &component.renderers[0];
        assert_eq!(renderer.renderer, ParticleSurfaceRenderer::Sprite);
        assert_eq!(renderer.sort, SortStrategy::ViewDepthBitonic);
        assert_eq!(renderer.material.scale, [1.0; 2]);
        assert_eq!(renderer.material.softness, 1.0);
        assert_eq!(renderer.material.tint, [1.0; 4]);
        assert_eq!(renderer.material.ribbon_width, 0.08);
        assert_eq!(renderer.kind(), RendererKind::Sprite);
        assert_eq!(renderer.ribbon_id(), None);
        assert_eq!(
            renderer.geometry(17, 9),
            RendererGeometry::Sprite {
                alive_count: 17,
                first_instance: 9,
            }
        );
        assert_eq!(renderer.validate(), Ok(()));
    }

    #[test]
    fn mesh_and_strip_helpers_preserve_authored_geometry() {
        let mesh = triangle();
        assert_eq!(mesh.validate(), Ok(()));
        assert_eq!(mesh.kind(), RendererKind::Mesh);
        assert_eq!(mesh.ribbon_id(), None);
        assert_eq!(
            mesh.geometry(12, 4),
            RendererGeometry::Mesh {
                alive_count: 12,
                index_count: 3,
                first_instance: 4,
            }
        );
        for (surface, kind, geometry) in [
            (
                ParticleSurfaceRenderer::Ribbon { ribbon_id: 37 },
                RendererKind::Ribbon,
                RendererGeometry::Ribbon {
                    chain_count: 12,
                    segments_per_chain: 1,
                    first_instance: 4,
                },
            ),
            (
                ParticleSurfaceRenderer::Beam { ribbon_id: 37 },
                RendererKind::Beam,
                RendererGeometry::Beam {
                    chain_count: 12,
                    segments_per_chain: 1,
                    first_instance: 4,
                },
            ),
        ] {
            let renderer = ParticleRendererConfig {
                renderer: surface,
                ..mesh.clone()
            };
            assert_eq!(renderer.kind(), kind);
            assert_eq!(renderer.geometry(12, 4), geometry);
            assert_eq!(renderer.ribbon_id(), Some(37));
            assert_eq!(renderer.validate(), Ok(()));
        }
    }

    #[test]
    fn style_validation_rejects_invalid_ranges_and_nonfinite_values() {
        let base = ParticleMaterialStyle::default();
        let mut invalid = alloc::vec![
            ParticleMaterialStyle {
                depth_fade_distance: -0.1,
                ..base
            },
            ParticleMaterialStyle {
                scale: [-0.1, 1.0],
                ..base
            },
            ParticleMaterialStyle {
                softness: -0.1,
                ..base
            },
            ParticleMaterialStyle {
                softness: 1.1,
                ..base
            },
            ParticleMaterialStyle {
                tint: [1.0, 1.0, 1.0, -0.1],
                ..base
            },
            ParticleMaterialStyle {
                tint: [1.0, 1.0, 1.0, 1.1],
                ..base
            },
            ParticleMaterialStyle {
                ribbon_width: -0.1,
                ..base
            },
        ];
        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for axis in 0..2 {
                let mut style = base;
                style.scale[axis] = nonfinite;
                invalid.push(style);
            }
            for channel in 0..4 {
                let mut style = base;
                style.tint[channel] = nonfinite;
                invalid.push(style);
            }
            invalid.push(ParticleMaterialStyle {
                softness: nonfinite,
                ..base
            });
            invalid.push(ParticleMaterialStyle {
                depth_fade_distance: nonfinite,
                ..base
            });
            invalid.push(ParticleMaterialStyle {
                ribbon_width: nonfinite,
                ..base
            });
        }
        for material in invalid {
            assert_eq!(
                ParticleRendererConfig {
                    material,
                    ..Default::default()
                }
                .validate(),
                Err(ParticleRendererAuthoringError::InvalidMaterialStyle)
            );
        }
        // Zero scale/width and HDR RGB are valid under the GPU surface contract.
        assert_eq!(
            ParticleRendererConfig {
                material: ParticleMaterialStyle {
                    scale: [0.0, 2.0],
                    softness: 0.0,
                    depth_fade_distance: 0.5,
                    tint: [4.0, -0.25, 2.0, 0.0],
                    ribbon_width: 0.0,
                },
                ..Default::default()
            }
            .validate(),
            Ok(())
        );
    }

    #[test]
    fn mesh_validation_rejects_lengths_indices_and_nonfinite_vertices() {
        let mesh = triangle();
        let ParticleSurfaceRenderer::Mesh { vertices, .. } = &mesh.renderer else {
            unreachable!("triangle fixture is a mesh");
        };
        for (vertex_count, index_count) in [(0, 0), (2, 3), (3, 2), (3, 4), (4, 3)] {
            let renderer = ParticleRendererConfig {
                renderer: ParticleSurfaceRenderer::Mesh {
                    vertices: alloc::vec![vertices[0]; vertex_count].into(),
                    indices: alloc::vec![0; index_count].into(),
                },
                ..mesh.clone()
            };
            assert_eq!(
                renderer.validate(),
                Err(ParticleRendererAuthoringError::InvalidMeshLengths {
                    vertex_count,
                    index_count,
                })
            );
        }
        for (indices, index, vertex) in [
            ([0, 3, 2], 1, 3),
            ([0, 1, 3], 2, 3),
            ([u32::MAX, 1, 2], 0, u32::MAX),
        ] {
            let invalid_index = ParticleRendererConfig {
                renderer: ParticleSurfaceRenderer::Mesh {
                    vertices: vertices.clone(),
                    indices: Arc::from(indices),
                },
                ..mesh.clone()
            };
            assert_eq!(
                invalid_index.validate(),
                Err(ParticleRendererAuthoringError::MeshIndexOutOfBounds {
                    index,
                    vertex,
                    vertex_count: 3,
                })
            );
        }
        for uv in [false, true] {
            let mut bad_vertices = vertices.to_vec();
            if uv {
                bad_vertices[1].uv[0] = f32::NAN;
            } else {
                bad_vertices[1].position[1] = f32::INFINITY;
            }
            let renderer = ParticleRendererConfig {
                renderer: ParticleSurfaceRenderer::Mesh {
                    vertices: bad_vertices.into(),
                    indices: Arc::from([0, 1, 2]),
                },
                ..mesh.clone()
            };
            assert_eq!(
                renderer.validate(),
                Err(ParticleRendererAuthoringError::NonFiniteMeshVertex { vertex: 1 })
            );
        }
    }

    #[test]
    fn mesh_validation_accepts_finite_z_and_rejects_nonfinite_z() {
        let mut mesh = triangle();
        let ParticleSurfaceRenderer::Mesh { vertices, .. } = &mut mesh.renderer else {
            unreachable!("triangle fixture is a mesh");
        };
        for (vertex, z) in Arc::make_mut(vertices).iter_mut().zip([-0.5, 0.25, 1.0]) {
            vertex.position[2] = z;
        }
        assert_eq!(mesh.validate(), Ok(()));
        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut invalid = mesh.clone();
            let ParticleSurfaceRenderer::Mesh { vertices, .. } = &mut invalid.renderer else {
                unreachable!("triangle fixture is a mesh");
            };
            Arc::make_mut(vertices)[1].position[2] = nonfinite;
            assert_eq!(
                invalid.validate(),
                Err(ParticleRendererAuthoringError::NonFiniteMeshVertex { vertex: 1 }),
                "z={nonfinite:?}"
            );
        }
    }

    #[test]
    fn every_nonfinite_mesh_coordinate_is_rejected_in_later_consumers() {
        let mesh = triangle();
        let ParticleSurfaceRenderer::Mesh { vertices, indices } = &mesh.renderer else {
            unreachable!("triangle fixture is a mesh");
        };
        for vertex in 0..vertices.len() {
            for uv in [false, true] {
                let dimensions = if uv { 2 } else { 3 };
                for axis in 0..dimensions {
                    for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                        let mut bad_vertices = vertices.to_vec();
                        if uv {
                            bad_vertices[vertex].uv[axis] = nonfinite;
                        } else {
                            bad_vertices[vertex].position[axis] = nonfinite;
                        }
                        let renderer = ParticleRendererConfig {
                            renderer: ParticleSurfaceRenderer::Mesh {
                                vertices: bad_vertices.into(),
                                indices: indices.clone(),
                            },
                            ..mesh.clone()
                        };
                        let expected =
                            Err(ParticleRendererAuthoringError::NonFiniteMeshVertex { vertex });
                        assert_eq!(
                            renderer.validate(),
                            expected,
                            "vertex={vertex}, uv={uv}, axis={axis}, value={nonfinite:?}"
                        );
                        let component = ParticleRendererComponent {
                            renderers: alloc::vec![ParticleRendererConfig::default(), renderer],
                        };
                        assert_eq!(
                            component.validate(),
                            expected,
                            "later consumer: vertex={vertex}, uv={uv}, axis={axis}, value={nonfinite:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn multiple_consumers_share_one_strip_identity_and_keep_independent_styles() {
        let mesh = triangle();
        for strip in [
            ParticleSurfaceRenderer::Ribbon { ribbon_id: 37 },
            ParticleSurfaceRenderer::Beam { ribbon_id: 37 },
        ] {
            let component = ParticleRendererComponent {
                renderers: alloc::vec![
                    mesh.clone(),
                    ParticleRendererConfig {
                        renderer: strip,
                        sort: SortStrategy::None,
                        material: ParticleMaterialStyle {
                            tint: [3.0, 0.0, 0.0, 1.0],
                            ..Default::default()
                        },
                    },
                    ParticleRendererConfig {
                        renderer: ParticleSurfaceRenderer::Beam { ribbon_id: 37 },
                        ..Default::default()
                    },
                ],
            };
            assert_eq!(component.validate(), Ok(()));
            assert_eq!(component.len(), 3);
            assert_eq!(component.ribbon_id(), Some(37));
            assert_eq!(component.renderers[0], mesh);
            assert_ne!(
                component.renderers[0].material,
                component.renderers[1].material
            );
        }
    }

    #[test]
    fn lists_reject_empty_conflicting_topology_and_invalid_later_consumers() {
        assert_eq!(
            ParticleRendererComponent {
                renderers: Vec::new()
            }
            .validate(),
            Err(ParticleRendererAuthoringError::EmptyRenderers)
        );
        for surface in [
            ParticleSurfaceRenderer::Ribbon { ribbon_id: 0 },
            ParticleSurfaceRenderer::Beam { ribbon_id: 0 },
        ] {
            let component = ParticleRendererComponent {
                renderers: alloc::vec![
                    ParticleRendererConfig::default(),
                    ParticleRendererConfig {
                        renderer: surface,
                        ..Default::default()
                    },
                    ParticleRendererConfig {
                        renderer: ParticleSurfaceRenderer::Ribbon { ribbon_id: 1 },
                        ..Default::default()
                    },
                ],
            };
            assert_eq!(component.ribbon_id(), Some(0));
            assert_eq!(
                component.validate(),
                Err(ParticleRendererAuthoringError::ConflictingRibbonId {
                    renderer_index: 2,
                    expected: 0,
                    actual: 1,
                })
            );
        }
        let mut component = ParticleRendererComponent {
            renderers: alloc::vec![ParticleRendererConfig::default(), triangle()],
        };
        component.renderers[1].material.softness = f32::NAN;
        assert_eq!(
            component.validate(),
            Err(ParticleRendererAuthoringError::InvalidMaterialStyle)
        );
        component.renderers[1] = ParticleRendererConfig {
            renderer: ParticleSurfaceRenderer::Mesh {
                vertices: Arc::from([]),
                indices: Arc::from([]),
            },
            ..Default::default()
        };
        assert_eq!(
            component.validate(),
            Err(ParticleRendererAuthoringError::InvalidMeshLengths {
                vertex_count: 0,
                index_count: 0
            })
        );
    }
}
