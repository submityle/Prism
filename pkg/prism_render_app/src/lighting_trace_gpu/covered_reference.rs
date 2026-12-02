//! CPU material-aware closest-hit oracle for Native GPU coverage traversal.
//! This verifies visibility semantics independently of the GPU traversal, but
//! is not an independent layered BSDF/path-traced image reference.

use super::{
    trace_one_classified, unit_vector, validate_rays, validate_secondary_attributes,
    BorrowedPackedTraceScene, PackedTraceScene, TraceGpuError, TraceHit, TraceRay,
};

/// Classification from an immutable, identity-checked material publication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TraceMaterialCoverage {
    /// The candidate supplies a surface boundary.
    Covered,
    /// Valid material data proves there is no surface at this intersection.
    Hole,
    /// Material, texture or execution proof is unavailable or invalid.
    /// This must not expose a surface farther behind the uncertainty.
    Invalid,
}

/// Visibility and material rejection are distinct observable outcomes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoveredTraceHit {
    /// Closest covered hit, with complete original geometry and material proof.
    Hit(TraceHit),
    /// No covered boundary within the original closed ray interval.
    Miss,
    /// Closest occluding uncertainty. The hit is diagnostic, never shadeable.
    InvalidMaterial(TraceHit),
}

/// Finds the closest covered boundary in one packed-BVH walk per ray.
///
/// A rejected alpha/dissolve intersection never shortens the ray interval.
/// There is no epsilon origin step, distance accumulation or transparent-layer
/// count cap, so coplanar and one-ULP-separated boundaries remain observable.
/// `coverage` must validate the candidate's exact publication before sampling;
/// the traversal itself validates all triangle identity/interpolant payloads.
///
/// The callback can run in BVH order, including at a farther candidate that a
/// later closer hit supersedes. Invalid data participates as a blocking bound;
/// it is not allowed to terminate traversal before checking nearer geometry.
pub fn trace_covered_reference(
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    mut coverage: impl FnMut(&TraceRay, &TraceHit) -> TraceMaterialCoverage,
) -> Result<Vec<CoveredTraceHit>, TraceGpuError> {
    scene.validate()?;
    validate_secondary_attributes(scene)?;
    validate_rays(rays)?;
    let borrowed = BorrowedPackedTraceScene::from(scene);
    let mut checked_coverage = |ray: &TraceRay, hit: &TraceHit| {
        // Valid vertex records can still cancel to a degenerate interpolant.
        // Interpolation then leaves the candidate's proof unset. Do not let a
        // material callback turn that failure into a hole or a white fallback.
        if hit.instance_id == u32::MAX
            || hit.geometry_id == u32::MAX
            || !hit.material_snapshot().is_complete()
        {
            TraceMaterialCoverage::Invalid
        } else {
            coverage(ray, hit)
        }
    };
    rays.iter()
        .enumerate()
        .map(|(index, ray)| {
            let (hit, invalid) = trace_one_classified(&borrowed, *ray, &mut checked_coverage);
            if hit.hit
                && (!hit.position.iter().all(|v| v.is_finite())
                    || !unit_vector(hit.geometry_normal))
            {
                return Err(TraceGpuError::InvalidHitGeometry(index));
            }
            Ok(if !hit.hit {
                CoveredTraceHit::Miss
            } else if invalid {
                CoveredTraceHit::InvalidMaterial(hit)
            } else {
                CoveredTraceHit::Hit(hit)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };

    fn fixture(planes: &[(u32, f32)]) -> PackedTraceScene {
        let triangles: Vec<_> = planes
            .iter()
            .map(|&(id, z)| Triangle::new([-1.0, -1.0, z], [1.0, -1.0, z], [0.0, 1.0, z], id))
            .collect();
        let mut packed = GpuBvhBuffers::from_bvh(&Bvh::build(&triangles));
        let attrs = packed
            .triangles
            .chunks_exact(super::super::TRIANGLE_WORDS)
            .map(|triangle| {
                let id = triangle[9];
                RayHitAttributeRecord::new(
                    RayHitIdentity::new(id + 1, id + 11, 7).with_material_proof(
                        id + 21,
                        17,
                        23,
                        [1, 2, 3, 4, 5],
                    ),
                    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                    [[0.0, 0.0, 1.0]; 3],
                )
            })
            .collect();
        packed = packed.with_hit_attributes(attrs).unwrap();
        PackedTraceScene::from(&packed)
    }
    fn ray() -> TraceRay {
        TraceRay {
            origin: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
            t_min: 0.0,
            t_max: 100.0,
            direction_pdf: 0.25,
            selection_u01: 0.5,
            differentials: None,
        }
    }
    fn trace(
        scene: &PackedTraceScene,
        ray: TraceRay,
        coverage: impl FnMut(&TraceRay, &TraceHit) -> TraceMaterialCoverage,
    ) -> CoveredTraceHit {
        trace_covered_reference(scene, &[ray], coverage).unwrap()[0]
    }

    #[test]
    fn covered_reference_keeps_full_identity_and_geometry_after_multiple_holes() {
        let scene = fixture(&[(1, 1.0), (2, 2.0), (3, 3.0)]);
        let result = trace(&scene, ray(), |_, hit| {
            if hit.primitive < 3 {
                TraceMaterialCoverage::Hole
            } else {
                TraceMaterialCoverage::Covered
            }
        });
        let CoveredTraceHit::Hit(hit) = result else {
            panic!("expected the covered third surface")
        };
        assert_eq!(hit.primitive, 3);
        assert_eq!(hit.t, 3.0);
        assert_eq!(hit.position, [0.0, 0.0, 3.0]);
        assert_eq!(hit.uv, [0.25, 0.5]);
        assert_eq!(hit.geometry_normal, [0.0, 0.0, 1.0]);
        assert_eq!(
            (
                hit.instance_id,
                hit.geometry_id,
                hit.material_index,
                hit.material_generation,
                hit.material_revision,
                hit.material_epoch
            ),
            (4, 14, 24, 7, 17, 23)
        );
        assert_eq!(hit.execution_binding, [1, 2, 3, 4, 5]);
        assert_eq!(
            super::super::trace_reference(&scene, &[ray()]).unwrap()[0].primitive,
            1,
            "geometry-only queries retain their separate meaning"
        );
    }

    #[test]
    fn covered_reference_all_holes_are_a_miss_and_preserve_the_original_interval() {
        let scene = fixture(&[(1, 1.0), (2, 2.0)]);
        assert_eq!(
            trace(&scene, ray(), |_, _| TraceMaterialCoverage::Hole),
            CoveredTraceHit::Miss
        );
        let bounded = TraceRay {
            t_max: 1.0,
            ..ray()
        };
        assert_eq!(
            trace(&scene, bounded, |_, hit| if hit.primitive == 1 {
                TraceMaterialCoverage::Hole
            } else {
                panic!("the callback must not see geometry beyond the original t_max")
            }),
            CoveredTraceHit::Miss
        );
    }

    #[test]
    fn covered_reference_invalid_material_blocks_a_valid_surface_behind_a_hole() {
        let scene = fixture(&[(1, 1.0), (2, 2.0), (3, 3.0)]);
        let result = trace(&scene, ray(), |_, hit| match hit.primitive {
            1 => TraceMaterialCoverage::Hole,
            2 => TraceMaterialCoverage::Invalid,
            _ => TraceMaterialCoverage::Covered,
        });
        assert!(matches!(result,CoveredTraceHit::InvalidMaterial(hit) if hit.primitive==2));
    }

    #[test]
    fn covered_reference_nearer_opaque_geometry_supersedes_far_invalid_material() {
        for planes in [&[(2, 2.0), (1, 1.0)][..], &[(1, 1.0), (2, 2.0)][..]] {
            let scene = fixture(planes);
            assert!(
                matches!(trace(&scene,ray(),|_,hit| if hit.primitive==2 { TraceMaterialCoverage::Invalid }
                else {TraceMaterialCoverage::Covered}),CoveredTraceHit::Hit(hit) if hit.primitive==1)
            );
        }
    }

    #[test]
    fn covered_reference_coplanar_hole_never_steps_past_the_covered_boundary() {
        for planes in [&[(1, 1.0), (2, 1.0)][..], &[(2, 1.0), (1, 1.0)][..]] {
            let scene = fixture(planes);
            assert!(
                matches!(trace(&scene,ray(),|_,hit| if hit.primitive==1 {TraceMaterialCoverage::Hole}
                else {TraceMaterialCoverage::Covered}),CoveredTraceHit::Hit(hit) if hit.primitive==2 && hit.t==1.0)
            );
        }
    }

    #[test]
    fn covered_reference_coplanar_invalid_material_remains_blocking_in_both_orders() {
        for planes in [&[(1, 1.0), (2, 1.0)][..], &[(2, 1.0), (1, 1.0)][..]] {
            let scene = fixture(planes);
            assert!(
                matches!(trace(&scene,ray(),|_,hit| if hit.primitive==1 {TraceMaterialCoverage::Invalid}
                else {TraceMaterialCoverage::Covered}),CoveredTraceHit::InvalidMaterial(hit) if hit.primitive==1)
            );
        }
    }

    #[test]
    fn covered_reference_keeps_a_boundary_one_ulp_behind_a_hole() {
        let next = f32::from_bits(1.0_f32.to_bits() + 1);
        let scene = fixture(&[(1, 1.0), (2, next)]);
        assert!(
            matches!(trace(&scene,ray(),|_,hit| if hit.primitive==1 {TraceMaterialCoverage::Hole}
            else {TraceMaterialCoverage::Covered}),CoveredTraceHit::Hit(hit) if hit.primitive==2 && hit.t==next)
        );
    }

    #[test]
    fn covered_reference_has_no_small_transparent_layer_count_cap() {
        let planes: Vec<_> = (1..=80).map(|i| (i, i as f32)).collect();
        let scene = fixture(&planes);
        assert!(
            matches!(trace(&scene,ray(),|_,hit| if hit.primitive<80 {TraceMaterialCoverage::Hole}
            else {TraceMaterialCoverage::Covered}),CoveredTraceHit::Hit(hit) if hit.primitive==80)
        );
    }

    #[test]
    fn covered_reference_rejects_missing_secondary_proof_before_sampling() {
        let mut scene = fixture(&[(1, 1.0)]);
        scene.hit_attributes = None;
        assert!(trace_covered_reference(&scene, &[ray()], |_, _| panic!(
            "unproven hit must not reach material sampling"
        ))
        .is_err());
    }

    #[test]
    fn covered_reference_degenerate_interpolants_block_without_material_sampling() {
        let mut scene = fixture(&[(1, 1.0), (2, 2.0)]);
        let front = scene
            .triangles
            .chunks_exact(super::super::TRIANGLE_WORDS)
            .position(|triangle| triangle[9] == 1)
            .unwrap();
        let attributes = scene.hit_attributes.as_mut().unwrap();
        // At the center ray the barycentrics are (1/4,1/4,1/2).
        // All authored normals are individually nonzero and finite.
        attributes[front].normal0 = [0.0, 0.0, 1.0];
        attributes[front].normal1 = [0.0, 0.0, 1.0];
        attributes[front].normal2 = [0.0, 0.0, -1.0];
        let mut sampled_front = false;
        let result = trace(&scene, ray(), |_, hit| {
            if hit.primitive == 1 {
                sampled_front = true;
            }
            TraceMaterialCoverage::Covered
        });
        assert!(!sampled_front);
        assert!(matches!(result,CoveredTraceHit::InvalidMaterial(hit) if hit.primitive==1));
    }

    #[test]
    fn covered_reference_consumes_shared_mask_dissolve_and_optical_hole_decisions() {
        use prism_render_material::MaterialRenderClass::{Masked, Opaque};
        use prism_render_shading::evaluate_material_coverage;
        let scene = fixture(&[(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)]);
        let result = trace(&scene, ray(), |_, hit| {
            let (class, alpha, optical, dissolve) = match hit.primitive {
                1 => (Masked, 0.2, 1.0, 0.0),
                2 => (Opaque, 1.0, 0.0, 0.0),
                3 => (Opaque, 1.0, 1.0, 1.0),
                _ => (Opaque, 1.0, 1.0, 0.0),
            };
            match evaluate_material_coverage(class, alpha, 1.0, optical, 0.5, dissolve, hit.uv) {
                None => TraceMaterialCoverage::Invalid,
                Some(coverage) if coverage.coverage == 0.0 => TraceMaterialCoverage::Hole,
                Some(_) => TraceMaterialCoverage::Covered,
            }
        });
        assert!(matches!(result,CoveredTraceHit::Hit(hit) if hit.primitive==4));
        let invalid = trace(&scene, ray(), |_, hit| {
            if hit.primitive != 1 {
                return TraceMaterialCoverage::Covered;
            }
            match evaluate_material_coverage(Masked, f32::NAN, 1.0, 1.0, 0.5, 0.0, hit.uv) {
                None => TraceMaterialCoverage::Invalid,
                Some(_) => panic!("invalid opacity must not authorize visibility"),
            }
        });
        assert!(matches!(invalid,CoveredTraceHit::InvalidMaterial(hit) if hit.primitive==1));
    }
}
