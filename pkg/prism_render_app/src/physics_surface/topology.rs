//! Render-owned deformation of accepted topology, independent of tear revisions.

use std::sync::Arc;

use prism_mesh::{Indices, Mesh, VertexAttributeValues};
use prism_physics_ecs::core::soft::body::SoftBody;
use prism_physics_ecs::Vec3 as PhysicsVec3;

use crate::m15_topology_surface::PreparedTopologyMesh;

/// The immutable accepted topology is never overwritten by live deformation.
/// A render sequence also distinguishes re-registration at the same tear version.
pub(super) struct TopologySurfaceFrame {
    base: Arc<Mesh>,
    pub mesh: Arc<Mesh>,
    pub sequence: u64,
}

impl TopologySurfaceFrame {
    pub fn new(prepared: &PreparedTopologyMesh, body: &SoftBody) -> Option<Self> {
        Some(Self {
            base: Arc::clone(&prepared.mesh),
            mesh: current_mesh(prepared, body, &prepared.mesh)?,
            sequence: 0,
        })
    }

    pub fn refresh(&mut self, prepared: &PreparedTopologyMesh, body: &SoftBody) -> Option<()> {
        let replaced = !Arc::ptr_eq(&self.base, &prepared.mesh);
        let source = if replaced { &prepared.mesh } else { &self.mesh };
        let mesh = current_mesh(prepared, body, source)?;
        if replaced || !Arc::ptr_eq(&mesh, &self.mesh) {
            let next = self.sequence.checked_add(1)?;
            self.base = Arc::clone(&prepared.mesh);
            self.mesh = mesh;
            self.sequence = next;
        }
        Some(())
    }
}

fn current_mesh(
    prepared: &PreparedTopologyMesh,
    body: &SoftBody,
    source: &Arc<Mesh>,
) -> Option<Arc<Mesh>> {
    // A pending/rejected tear can have different indices and particle slots.
    // Continue displaying only the last accepted complete revision in that case.
    if body.topology_version() != Some(prepared.revision) {
        return Some(Arc::clone(source));
    }
    let positions = body.particles.positions();
    let (_, VertexAttributeValues::Float32x3(previous)) = source.attribute(0)? else {
        return None;
    };
    if positions.len() != previous.len() || positions.iter().any(|point| !point.is_finite()) {
        return None;
    }
    // Stable/paused frames do not allocate mesh arrays, emit asset events or
    // trigger GPU buffer preparation. Comparing live columns is O(vertices).
    if positions
        .iter()
        .zip(previous)
        .all(|(a, b)| a.to_array() == *b)
    {
        return Some(Arc::clone(source));
    }
    Some(Arc::new(deformed_mesh(source, positions)?))
}

fn deformed_mesh(source: &Mesh, positions: &[PhysicsVec3]) -> Option<Mesh> {
    let Indices::Uint32(indices) = source.indices()? else {
        return None;
    };
    if indices.len() % 3 != 0 {
        return None;
    }
    let (_, VertexAttributeValues::Float32x3(previous_normals)) = source.attribute(1)? else {
        return None;
    };
    if previous_normals.len() != positions.len() {
        return None;
    }
    // f64 intermediates keep finite f32 positions from overflowing cross
    // products, including nearly degenerate or extremely stretched triangles.
    let mut sums = vec![[0.0_f64; 3]; positions.len()];
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let pa = positions.get(a)?.to_array().map(f64::from);
        let pb = positions.get(b)?.to_array().map(f64::from);
        let pc = positions.get(c)?.to_array().map(f64::from);
        let ab = std::array::from_fn::<_, 3, _>(|i| pb[i] - pa[i]);
        let ac = std::array::from_fn::<_, 3, _>(|i| pc[i] - pa[i]);
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        for vertex in [a, b, c] {
            for (sum, value) in sums[vertex].iter_mut().zip(normal) {
                *sum += value;
            }
        }
    }
    let normals: Vec<_> = sums
        .into_iter()
        .zip(previous_normals)
        .map(|(normal, previous)| {
            let squared = normal.iter().map(|value| value * value).sum::<f64>();
            if squared > 0.0 && squared.is_finite() {
                let inverse = squared.sqrt().recip();
                normal.map(|value| (value * inverse) as f32)
            } else {
                // Collapsed fans have no geometric normal. Retain their last
                // valid normal instead of publishing NaNs or a zero vector.
                *previous
            }
        })
        .collect();
    let mut normals = Some(normals);
    let mut mesh = Mesh::new(source.primitive_topology());
    for (attribute, values) in source.attributes() {
        let values = match attribute.shader_location {
            0 => VertexAttributeValues::Float32x3(positions.iter().map(|p| p.to_array()).collect()),
            1 => VertexAttributeValues::Float32x3(normals.take()?),
            _ => values.clone(),
        };
        mesh.insert_attribute(attribute.clone(), values).ok()?;
    }
    mesh.with_indices(Indices::Uint32(indices.clone()));
    mesh.with_submeshes(source.submeshes().to_vec());
    super::native_mesh_bounds(&mesh)?;
    Some(mesh)
}

#[cfg(test)]
mod tests;
