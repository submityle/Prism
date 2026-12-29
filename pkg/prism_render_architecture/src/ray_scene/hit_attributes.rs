//! Material-facing attributes carried by a ray-scene triangle hit.
//!
//! A triangle index is only a geometry lookup. Secondary shading additionally
//! needs a generation-safe material identity, the verified execution binding,
//! and the same interpolants used by the raster path. The record below keeps
//! those facts in one storage-buffer ABI without importing the material crate.

use bytemuck::{Pod, Zeroable};

/// Reserved value used for an absent identity or proof field.
pub const INVALID_HIT_ID: u32 = u32::MAX;

/// The immutable material snapshot identity required to evaluate a secondary
/// hit.  The response value itself is owned by the material snapshot table;
/// this value proves which record and execution package produced that value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RayHitMaterialSnapshot {
    /// Dense material slot in the published material snapshot.
    pub material_index: u32,
    /// Generation paired with the dense material slot.
    pub material_generation: u32,
    /// Published material-record revision.
    pub material_revision: u32,
    /// Registry/material snapshot epoch.
    pub material_epoch: u64,
    /// Verified plan/program/package/permutation words.
    pub execution_binding: [u32; 5],
}

impl RayHitMaterialSnapshot {
    /// Returns true only when every snapshot and execution word is present.
    #[must_use]
    pub const fn is_complete(self) -> bool {
        self.material_index != INVALID_HIT_ID
            && self.material_generation != INVALID_HIT_ID
            && self.material_revision != INVALID_HIT_ID
            && self.material_epoch != u64::MAX
            && self.execution_binding[0] != INVALID_HIT_ID
            && self.execution_binding[1] != INVALID_HIT_ID
            && self.execution_binding[2] != INVALID_HIT_ID
            && self.execution_binding[3] != INVALID_HIT_ID
            && self.execution_binding[4] != INVALID_HIT_ID
    }
}

/// Stable identity and execution proof required before a secondary hit may be
/// shaded. The execution words are the exact canonical MaterialExecutionBinding
/// words; their relationship is checked on the CPU against MaterialExecutionTables.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RayHitIdentity {
    /// Stable instance identity in the current scene snapshot.
    pub instance_id: u32,
    /// Stable geometry identity in the current scene snapshot.
    pub geometry_id: u32,
    /// Dense canonical material slot.
    pub material_index: u32,
    /// Generation paired with `material_index`.
    pub material_generation: u32,
    /// Published material-record revision.
    pub material_revision: u32,
    /// Registry/material snapshot epoch.
    pub material_epoch: u64,
    /// Verified plan/program/package/permutation words.
    pub execution_binding: [u32; 5],
}

impl RayHitIdentity {
    /// Creates a legacy geometry-only identity. It remains useful for geometry
    /// tests, but `validate_secondary` deliberately rejects it as unproven.
    #[must_use]
    pub const fn new(instance_id: u32, geometry_id: u32, material_generation: u32) -> Self {
        Self {
            instance_id,
            geometry_id,
            material_index: INVALID_HIT_ID,
            material_generation,
            material_revision: INVALID_HIT_ID,
            material_epoch: u64::MAX,
            execution_binding: [INVALID_HIT_ID; 5],
        }
    }

    /// Adds the canonical material identity and verified execution proof.
    #[must_use]
    pub const fn with_material_proof(
        self,
        material_index: u32,
        material_revision: u32,
        material_epoch: u64,
        execution_binding: [u32; 5],
    ) -> Self {
        Self {
            material_index,
            material_revision,
            material_epoch,
            execution_binding,
            ..self
        }
    }

    /// Returns true when geometry identity is present.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.instance_id != INVALID_HIT_ID
            && self.geometry_id != INVALID_HIT_ID
            && self.material_generation != INVALID_HIT_ID
    }

    /// Returns true only when the complete canonical material proof is present.
    #[must_use]
    pub const fn has_material_proof(self) -> bool {
        self.material_snapshot().is_complete()
    }

    /// Returns the material snapshot identity carried by this hit identity.
    #[must_use]
    pub const fn material_snapshot(self) -> RayHitMaterialSnapshot {
        RayHitMaterialSnapshot {
            material_index: self.material_index,
            material_generation: self.material_generation,
            material_revision: self.material_revision,
            material_epoch: self.material_epoch,
            execution_binding: self.execution_binding,
        }
    }
}

/// Validation failure for a packed hit-attribute record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RayHitAttributeError {
    /// One or more geometry identity fields were not supplied.
    MissingIdentity,
    /// The material identity or verified execution proof is absent.
    MissingMaterialProof,
    /// A UV component was NaN or infinite.
    NonFiniteUv,
    /// A vertex normal was non-finite or degenerate.
    InvalidNormal,
    /// A vertex tangent was non-finite or degenerate.
    InvalidTangent,
}

/// Per-triangle attributes used to reconstruct a secondary surface sample.
///
/// The record is `repr(C)` and padded to forty 32-bit words. The layout is:
/// 12 identity/proof words, 6 UV words, 9 normal words, and 12 tangent words.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RayHitAttributeRecord {
    /// Stable instance identity.
    pub instance_id: u32,
    /// Stable geometry identity.
    pub geometry_id: u32,
    /// Dense canonical material slot.
    pub material_index: u32,
    /// Generation paired with `material_index`.
    pub material_generation: u32,
    /// Published material-record revision.
    pub material_revision: u32,
    /// Low word of the material snapshot epoch.
    pub material_epoch_low: u32,
    /// High word of the material snapshot epoch.
    pub material_epoch_high: u32,
    /// Verified plan index.
    pub execution_plan_index: u32,
    /// Verified response-program index.
    pub execution_program_index: u32,
    /// Verified package index.
    pub execution_package_index: u32,
    /// Low word of the verified permutation index.
    pub execution_permutation_low: u32,
    /// High word of the verified permutation index.
    pub execution_permutation_high: u32,
    /// Per-vertex texture coordinates, in triangle order.
    pub uv0: [f32; 2],
    /// Per-vertex texture coordinates, in triangle order.
    pub uv1: [f32; 2],
    /// Per-vertex texture coordinates, in triangle order.
    pub uv2: [f32; 2],
    /// Per-vertex shading normals, in triangle order.
    pub normal0: [f32; 3],
    /// Per-vertex shading normals, in triangle order.
    pub normal1: [f32; 3],
    /// Per-vertex shading normals, in triangle order.
    pub normal2: [f32; 3],
    /// Per-vertex tangent frame vectors; `w` is the handedness sign.
    pub tangent0: [f32; 4],
    /// Per-vertex tangent frame vectors; `w` is the handedness sign.
    pub tangent1: [f32; 4],
    /// Per-vertex tangent frame vectors; `w` is the handedness sign.
    pub tangent2: [f32; 4],
    /// Keeps the record at a 16-byte boundary.
    pub _padding: [u32; 1],
}

impl RayHitAttributeRecord {
    /// Number of 32-bit words in the storage-buffer record.
    pub const WORDS: usize = 40;

    /// Creates a geometry-only record with an explicit default tangent frame.
    /// Secondary shading still requires `with_material_proof`.
    #[must_use]
    pub const fn new(identity: RayHitIdentity, uvs: [[f32; 2]; 3], normals: [[f32; 3]; 3]) -> Self {
        Self::new_with_tangents(identity, uvs, normals, [[1.0, 0.0, 0.0, 1.0]; 3])
    }

    /// Creates a record with explicit UV, normal, and tangent context.
    #[must_use]
    pub const fn new_with_tangents(
        identity: RayHitIdentity,
        uvs: [[f32; 2]; 3],
        normals: [[f32; 3]; 3],
        tangents: [[f32; 4]; 3],
    ) -> Self {
        let [execution_plan_index, execution_program_index, execution_package_index, execution_permutation_low, execution_permutation_high] =
            identity.execution_binding;
        Self {
            instance_id: identity.instance_id,
            geometry_id: identity.geometry_id,
            material_index: identity.material_index,
            material_generation: identity.material_generation,
            material_revision: identity.material_revision,
            material_epoch_low: identity.material_epoch as u32,
            material_epoch_high: (identity.material_epoch >> 32) as u32,
            execution_plan_index,
            execution_program_index,
            execution_package_index,
            execution_permutation_low,
            execution_permutation_high,
            uv0: uvs[0],
            uv1: uvs[1],
            uv2: uvs[2],
            normal0: normals[0],
            normal1: normals[1],
            normal2: normals[2],
            tangent0: tangents[0],
            tangent1: tangents[1],
            tangent2: tangents[2],
            _padding: [0],
        }
    }

    /// Decodes the stable identity and execution proof carried by this record.
    #[must_use]
    pub const fn hit_identity(self) -> RayHitIdentity {
        RayHitIdentity {
            instance_id: self.instance_id,
            geometry_id: self.geometry_id,
            material_index: self.material_index,
            material_generation: self.material_generation,
            material_revision: self.material_revision,
            material_epoch: (self.material_epoch_low as u64)
                | ((self.material_epoch_high as u64) << 32),
            execution_binding: [
                self.execution_plan_index,
                self.execution_program_index,
                self.execution_package_index,
                self.execution_permutation_low,
                self.execution_permutation_high,
            ],
        }
    }

    /// Validates geometry and interpolant data. This intentionally does not
    /// require material proof so geometry-only fixtures remain constructible.
    pub fn validate(&self) -> Result<(), RayHitAttributeError> {
        if !self.hit_identity().is_valid() {
            return Err(RayHitAttributeError::MissingIdentity);
        }
        if !self
            .uv0
            .into_iter()
            .chain(self.uv1)
            .chain(self.uv2)
            .all(f32::is_finite)
        {
            return Err(RayHitAttributeError::NonFiniteUv);
        }
        for normal in [self.normal0, self.normal1, self.normal2] {
            if !normal.into_iter().all(f32::is_finite) || length_squared(normal) <= 1.0e-20 {
                return Err(RayHitAttributeError::InvalidNormal);
            }
        }
        for tangent in [self.tangent0, self.tangent1, self.tangent2] {
            if !tangent.into_iter().all(f32::is_finite)
                || length_squared([tangent[0], tangent[1], tangent[2]]) <= 1.0e-20
                || (tangent[3].abs() - 1.0) > 1.0e-3
            {
                return Err(RayHitAttributeError::InvalidTangent);
            }
        }
        Ok(())
    }

    /// Validates the complete material-facing payload required by GI.
    pub fn validate_secondary(&self) -> Result<(), RayHitAttributeError> {
        self.validate()?;
        if !self.hit_identity().has_material_proof() {
            return Err(RayHitAttributeError::MissingMaterialProof);
        }
        Ok(())
    }

    /// Interpolates UV, shading normal, and tangent at barycentric coordinates.
    pub fn interpolate(&self, u: f32, v: f32) -> Result<RayHitAttributes, RayHitAttributeError> {
        self.validate()?;
        if !u.is_finite() || !v.is_finite() || u < 0.0 || v < 0.0 || u + v > 1.0 + 1.0e-5 {
            return Err(RayHitAttributeError::InvalidNormal);
        }
        let w = 1.0 - u - v;
        let uv = [
            w * self.uv0[0] + u * self.uv1[0] + v * self.uv2[0],
            w * self.uv0[1] + u * self.uv1[1] + v * self.uv2[1],
        ];
        let blended = [
            w * self.normal0[0] + u * self.normal1[0] + v * self.normal2[0],
            w * self.normal0[1] + u * self.normal1[1] + v * self.normal2[1],
            w * self.normal0[2] + u * self.normal1[2] + v * self.normal2[2],
        ];
        let tangent = [
            w * self.tangent0[0] + u * self.tangent1[0] + v * self.tangent2[0],
            w * self.tangent0[1] + u * self.tangent1[1] + v * self.tangent2[1],
            w * self.tangent0[2] + u * self.tangent1[2] + v * self.tangent2[2],
            w * self.tangent0[3] + u * self.tangent1[3] + v * self.tangent2[3],
        ];
        let normal_length_squared = length_squared(blended);
        let tangent_length_squared = length_squared([tangent[0], tangent[1], tangent[2]]);
        if !uv.into_iter().all(f32::is_finite)
            || !normal_length_squared.is_finite()
            || normal_length_squared <= 1.0e-20
            || !tangent.into_iter().all(f32::is_finite)
            || !tangent_length_squared.is_finite()
            || tangent_length_squared <= 1.0e-20
            || (tangent[3].abs() - 1.0) > 1.0e-3
        {
            return Err(RayHitAttributeError::InvalidTangent);
        }
        let normal_inv_length = normal_length_squared.sqrt().recip();
        let tangent_inv_length = tangent_length_squared.sqrt().recip();
        let normalized_normal = [
            blended[0] * normal_inv_length,
            blended[1] * normal_inv_length,
            blended[2] * normal_inv_length,
        ];
        let raw_tangent = [
            tangent[0] * tangent_inv_length,
            tangent[1] * tangent_inv_length,
            tangent[2] * tangent_inv_length,
        ];
        // Interpolation can make a vertex tangent slightly non-orthogonal to
        // the smooth normal. Projecting it here gives CPU and GPU secondary
        // evaluators one canonical tangent frame before any texture lookup.
        let tangent_dot_normal = dot3(raw_tangent, normalized_normal);
        let projected_tangent = [
            raw_tangent[0] - normalized_normal[0] * tangent_dot_normal,
            raw_tangent[1] - normalized_normal[1] * tangent_dot_normal,
            raw_tangent[2] - normalized_normal[2] * tangent_dot_normal,
        ];
        let projected_length_squared = length_squared(projected_tangent);
        if !projected_length_squared.is_finite() || projected_length_squared <= 1.0e-20 {
            return Err(RayHitAttributeError::InvalidTangent);
        }
        let projected_inv_length = projected_length_squared.sqrt().recip();
        Ok(RayHitAttributes {
            identity: self.hit_identity(),
            uv,
            shading_normal: normalized_normal,
            tangent: [
                projected_tangent[0] * projected_inv_length,
                projected_tangent[1] * projected_inv_length,
                projected_tangent[2] * projected_inv_length,
                tangent[3],
            ],
        })
    }
}

/// Interpolated attributes attached to one committed ray hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHitAttributes {
    /// Stable identity for the hit surface.
    pub identity: RayHitIdentity,
    /// Interpolated texture coordinates.
    pub uv: [f32; 2],
    /// Unit shading normal.
    pub shading_normal: [f32; 3],
    /// Unit tangent plus handedness sign.
    pub tangent: [f32; 4],
}

impl RayHitAttributes {
    /// Returns the orthonormal tangent frame consumed by material evaluation.
    #[must_use]
    pub fn tangent_frame(self) -> [[f32; 3]; 3] {
        let tangent = [self.tangent[0], self.tangent[1], self.tangent[2]];
        let bitangent = cross3(self.shading_normal, tangent);
        [
            self.shading_normal,
            tangent,
            [
                bitangent[0] * self.tangent[3],
                bitangent[1] * self.tangent[3],
                bitangent[2] * self.tangent[3],
            ],
        ]
    }
}

fn length_squared(v: [f32; 3]) -> f32 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> RayHitAttributeRecord {
        RayHitAttributeRecord::new(
            RayHitIdentity::new(7, 11, 13),
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0, 1.0]; 3],
        )
    }

    fn proven_record() -> RayHitAttributeRecord {
        RayHitAttributeRecord::new_with_tangents(
            RayHitIdentity::new(7, 11, 13).with_material_proof(5, 17, 23, [1, 2, 3, 4, 5]),
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0, 1.0]; 3],
            [[1.0, 0.0, 0.0, 1.0]; 3],
        )
    }

    #[test]
    fn identity_and_interpolated_attributes_are_explicit() {
        let attributes = proven_record()
            .interpolate(0.25, 0.5)
            .expect("valid payload");
        assert_eq!(attributes.identity.material_index, 5);
        assert_eq!(attributes.identity.material_revision, 17);
        assert_eq!(attributes.identity.execution_binding, [1, 2, 3, 4, 5]);
        assert_eq!(attributes.uv, [0.25, 0.5]);
        assert_eq!(attributes.shading_normal, [0.0, 0.0, 1.0]);
        assert_eq!(attributes.tangent, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            attributes.identity.material_snapshot(),
            RayHitMaterialSnapshot {
                material_index: 5,
                material_generation: 13,
                material_revision: 17,
                material_epoch: 23,
                execution_binding: [1, 2, 3, 4, 5],
            }
        );
        assert_eq!(attributes.tangent_frame()[2], [0.0, 1.0, 0.0]);
    }

    #[test]
    fn missing_proof_and_invalid_attributes_fail_closed() {
        assert_eq!(
            record().validate_secondary(),
            Err(RayHitAttributeError::MissingMaterialProof)
        );

        let mut bad_uv = proven_record();
        bad_uv.uv1[0] = f32::NAN;
        assert_eq!(bad_uv.validate(), Err(RayHitAttributeError::NonFiniteUv));

        let mut bad_normal = proven_record();
        bad_normal.normal2 = [0.0; 3];
        assert_eq!(
            bad_normal.validate(),
            Err(RayHitAttributeError::InvalidNormal)
        );

        let mut bad_tangent = proven_record();
        bad_tangent.tangent2 = [0.0; 4];
        assert_eq!(
            bad_tangent.validate(),
            Err(RayHitAttributeError::InvalidTangent)
        );
    }

    #[test]
    fn record_is_a_forty_word_storage_payload() {
        assert_eq!(core::mem::size_of::<RayHitAttributeRecord>(), 160);
        assert_eq!(RayHitAttributeRecord::WORDS * 4, 160);
    }
}
