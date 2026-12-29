//! Camera-projected footprints for the host's existing world-space GI receivers.
//!
//! This derives a triangle differential, not primary visibility or a raster
//! receiver list. Strong scene/publication owners prevent pointer-key ABA.

use std::sync::Arc;

use prism_ecs::prelude::Entity;
use prism_render_architecture::lighting::{
    raygen::SurfaceRayGenDifferential,
    receiver_projection::{projected_receiver_differential, ReceiverProjectionError},
};
use prism_render_architecture::ray_scene::{GpuBvhBuffers, NODE_WORDS, TRIANGLE_WORDS};

use super::{TracePreparationError, MAX_STACK};
use crate::{LightingReceiverFootprints, LightingSurfaceInput, LightingTraceSceneInput};

/// Actual reconciled camera-local render target and its world-to-clip matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightingReceiverView {
    /// Exact ECS camera identity, including its generation.
    pub camera: Entity,
    /// Column-major matrix already expressed in the native render world.
    pub clip_from_world: [[f32; 4]; 4],
    /// Actual GBuffer width/height, after resolution scaling and reconciliation.
    pub extent: [u32; 2],
    /// Frame whose successfully reconciled targets supplied this view.
    pub frame_index: u64,
    /// Creating runtime's device generation.
    pub device_generation: u64,
}

impl LightingReceiverView {
    /// Whether this view can shade a receiver at `position`.
    ///
    /// The host publishes one receiver list for the whole frame, so each view
    /// has to keep only the receivers its own pixels can reach: tracing another
    /// view's receivers would lend this view indirect light from geometry it
    /// cannot see. The test is deliberately conservative — a receiver is
    /// rejected only when it is clearly behind or outside the clip volume, and
    /// a non-finite receiver is kept so an unknown producer input keeps the
    /// existing conservative ray footprint instead of disappearing.
    #[must_use]
    pub fn selects_receiver(&self, position: [f32; 3]) -> bool {
        if !position.iter().all(|value| value.is_finite()) {
            return true;
        }
        // NDC margin: receivers bleeding across the frustum edge still shade
        // frontier pixels through halfspace/blur, so keep them.
        const MARGIN: f32 = 0.5;
        let [x, y, z] = position;
        let m = &self.clip_from_world;
        let clip_w = m[0][3] * x + m[1][3] * y + m[2][3] * z + m[3][3];
        if !(clip_w > f32::EPSILON) {
            return false;
        }
        let clip_x = (m[0][0] * x + m[1][0] * y + m[2][0] * z + m[3][0]) / clip_w;
        let clip_y = (m[0][1] * x + m[1][1] * y + m[2][1] * z + m[3][1]) / clip_w;
        let depth = (m[0][2] * x + m[1][2] * y + m[2][2] * z + m[3][2]) / clip_w;
        clip_x.abs() <= 1.0 + MARGIN
            && clip_y.abs() <= 1.0 + MARGIN
            && depth >= -MARGIN
            && depth <= 1.0 + MARGIN
    }
}

/// Why the native frame cannot authenticate an automatic receiver view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReceiverViewRejection {
    /// No successfully routed target belongs to this frame.
    NoEligibleView,
    /// The requested exact camera identity was not routed.
    MissingCamera(Entity),
    /// Multiple cameras require an explicit reference camera.
    AmbiguousCameras,
    /// One camera has conflicting target extents or matrices.
    AmbiguousTargets(Entity),
    /// The reconciled target is unavailable on the current runtime.
    TargetUnavailable(Entity),
    /// Zero extent, nonfinite matrix, or camera identity mismatch.
    InvalidView,
    /// Automatic projection was requested without frame-local view context.
    MissingContext,
    /// View context belongs to another frame or device generation.
    StaleView,
}

/// Frame-local source proof passed by the native render schedule.
///
/// Copied per view: one frame may carry a receiver context for each lighting
/// camera, and each view borrows the same material-slot slice.
#[derive(Clone, Copy, Debug)]
pub struct LightingReceiverContext<'a> {
    /// Result of selecting the actual reconciled reference camera target.
    pub view: Result<LightingReceiverView, ReceiverViewRejection>,
    /// Canonical material slots in the receiver sample order.
    pub material_indices: &'a [u32],
}

/// An individual receiver remains explicitly unknown for one of these reasons.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReceiverFootprintUnavailable {
    /// The explicit producer supplied an unknown footprint.
    ExplicitUnknown,
    /// No attributed triangle of this material contains the receiver point.
    NoMatchingTriangle,
    /// Geometric or projection evidence failed the checked analytic producer.
    Projection(ReceiverProjectionError),
    /// Multiple matching triangles yield different local differentials.
    AmbiguousGeometry,
}

/// Availability for the latest footprint preparation and cumulative query work.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReceiverFootprintReport {
    /// Known footprints supplied explicitly by the host.
    pub explicit: usize,
    /// Known footprints derived from the actual native view and triangle.
    pub projected: usize,
    /// Receivers with unavailable footprints, never replaced with known zero.
    pub unknown: usize,
    /// First unavailable stable receiver and the reason, in input order.
    pub first_unavailable: Option<(u64, ReceiverFootprintUnavailable)>,
    /// Cumulative BVH point queries; unchanged across identical warm frames.
    pub geometry_queries: u64,
    /// Cumulative checked triangle projection calls, excluding pruned nodes.
    pub triangle_projections: u64,
}

#[derive(Clone, Copy, PartialEq)]
struct ReceiverKey {
    id: u64,
    position: [f32; 3],
    normal: [f32; 3],
    material: u32,
}

struct ReceiverEntry {
    key: ReceiverKey,
    result: Result<SurfaceRayGenDifferential, ReceiverFootprintUnavailable>,
}

#[derive(Default)]
pub(super) struct ReceiverFootprintCache {
    scene: Option<Arc<GpuBvhBuffers>>,
    view: Option<LightingReceiverView>,
    explicit: Option<Arc<[Option<SurfaceRayGenDifferential>]>>,
    entries: Vec<ReceiverEntry>,
    report: ReceiverFootprintReport,
}

impl ReceiverFootprintCache {
    pub fn report(&self) -> ReceiverFootprintReport {
        self.report
    }

    pub fn get(&self, index: usize) -> Option<SurfaceRayGenDifferential> {
        match &self.explicit {
            Some(values) => values[index],
            None => self.entries[index].result.ok(),
        }
    }

    // The caller validates the immutable packed scene before entering this
    // method. Point queries only visit containing BVH leaves, never all tris.
    pub fn prepare(
        &mut self,
        input: &LightingTraceSceneInput,
        surfaces: &[LightingSurfaceInput],
        frame_index: u64,
        device_generation: u64,
        context: Option<LightingReceiverContext<'_>>,
    ) -> Result<(), TracePreparationError> {
        self.report.explicit = 0;
        self.report.projected = 0;
        self.report.unknown = 0;
        self.report.first_unavailable = None;
        match &input.receiver_footprints {
            LightingReceiverFootprints::Explicit(values) => {
                if values.len() != surfaces.len() {
                    return Err(TracePreparationError::SurfaceDifferentialCountMismatch {
                        surfaces: surfaces.len(),
                        differentials: values.len(),
                    });
                }
                for (index, value) in values.iter().enumerate() {
                    match value {
                        Some(d) => {
                            if d.position_derivatives
                                .iter()
                                .chain(&d.normal_derivatives)
                                .flatten()
                                .any(|v| !v.is_finite())
                            {
                                return Err(TracePreparationError::RayGeneration(
                                    prism_render_architecture::lighting::raygen::RayGenError::NonFiniteDifferential,
                                ));
                            }
                            self.report.explicit += 1;
                        }
                        None => self.unavailable(
                            input.surface_ids[index],
                            ReceiverFootprintUnavailable::ExplicitUnknown,
                        ),
                    }
                }
                if self
                    .explicit
                    .as_ref()
                    .is_none_or(|old| !Arc::ptr_eq(old, values))
                {
                    self.explicit = Some(Arc::clone(values));
                }
                self.scene = None;
                self.view = None;
                self.entries.clear();
            }
            LightingReceiverFootprints::NativeView { reference_camera } => {
                let context = context.ok_or(TracePreparationError::ReceiverView(
                    ReceiverViewRejection::MissingContext,
                ))?;
                let view = context.view.map_err(TracePreparationError::ReceiverView)?;
                if view.frame_index != frame_index || view.device_generation != device_generation {
                    return Err(TracePreparationError::ReceiverView(
                        ReceiverViewRejection::StaleView,
                    ));
                }
                if reference_camera.is_some_and(|camera| camera != view.camera)
                    || view.extent.contains(&0)
                    || view
                        .clip_from_world
                        .iter()
                        .flatten()
                        .any(|v| !v.is_finite())
                {
                    return Err(TracePreparationError::ReceiverView(
                        ReceiverViewRejection::InvalidView,
                    ));
                }
                if context.material_indices.len() != surfaces.len() {
                    return Err(TracePreparationError::SurfaceMaterialCountMismatch {
                        surfaces: surfaces.len(),
                        materials: context.material_indices.len(),
                    });
                }
                let scene_changed = self
                    .scene
                    .as_ref()
                    .is_none_or(|s| !Arc::ptr_eq(s, &input.bvh));
                let view_changed = self.view.is_none_or(|old| {
                    old.camera != view.camera
                        || old.extent != view.extent
                        || old.clip_from_world != view.clip_from_world
                        || old.device_generation != view.device_generation
                });
                if self.entries.capacity() < surfaces.len() {
                    self.entries
                        .try_reserve_exact(surfaces.len() - self.entries.len())
                        .map_err(|_| TracePreparationError::RayCapacity)?;
                }
                self.explicit = None;
                self.entries.truncate(surfaces.len());
                for (index, surface) in surfaces.iter().enumerate() {
                    let key = ReceiverKey {
                        id: input.surface_ids[index],
                        position: surface.position,
                        normal: surface.normal,
                        material: context.material_indices[index],
                    };
                    if scene_changed
                        || view_changed
                        || self.entries.get(index).is_none_or(|entry| entry.key != key)
                    {
                        self.report.geometry_queries =
                            self.report.geometry_queries.saturating_add(1);
                        let result = project_receiver(
                            &input.bvh,
                            view,
                            key,
                            &mut self.report.triangle_projections,
                        );
                        let entry = ReceiverEntry { key, result };
                        if index == self.entries.len() {
                            self.entries.push(entry);
                        } else {
                            self.entries[index] = entry;
                        }
                    }
                    match self.entries[index].result {
                        Ok(_) => self.report.projected += 1,
                        Err(reason) => self.unavailable(key.id, reason),
                    }
                }
                if scene_changed {
                    self.scene = Some(Arc::clone(&input.bvh));
                }
                self.view = Some(view);
            }
        }
        Ok(())
    }

    fn unavailable(&mut self, id: u64, reason: ReceiverFootprintUnavailable) {
        self.report.unknown += 1;
        self.report.first_unavailable.get_or_insert((id, reason));
    }
}

fn project_receiver(
    scene: &GpuBvhBuffers,
    view: LightingReceiverView,
    receiver: ReceiverKey,
    projections: &mut u64,
) -> Result<SurfaceRayGenDifferential, ReceiverFootprintUnavailable> {
    use ReceiverFootprintUnavailable as Error;
    let Some(attributes) = &scene.hit_attributes else {
        return Err(Error::NoMatchingTriangle);
    };
    let mut result = None;
    let mut rejection = Error::NoMatchingTriangle;
    let mut stack = [0usize; MAX_STACK + 1];
    let mut pending = 1;
    while pending != 0 {
        pending -= 1;
        let node = stack[pending];
        let base = node * NODE_WORDS;
        let contains = (0..3).all(|axis| {
            let lo = f64::from(f32::from_bits(scene.nodes[base + axis]));
            let hi = f64::from(f32::from_bits(scene.nodes[base + 3 + axis]));
            let tolerance = (hi - lo) * (64.0 * f64::from(f32::EPSILON));
            let p = f64::from(receiver.position[axis]);
            p.is_finite() && p >= lo - tolerance && p <= hi + tolerance
        });
        if !contains {
            continue;
        }
        let count = scene.nodes[base + 8] as usize;
        if count == 0 {
            // Packed-tree validation proves bounds and the maximum DFS depth.
            stack[pending] = scene.nodes[base + 7] as usize;
            stack[pending + 1] = node + 1;
            pending += 2;
            continue;
        }
        let start = scene.nodes[base + 6] as usize;
        for triangle in start..start + count {
            let Some(attribute) = attributes.get(triangle) else {
                continue;
            };
            if attribute.material_index != receiver.material {
                continue;
            }
            let base = triangle * TRIANGLE_WORDS;
            let positions = core::array::from_fn(|vertex| {
                core::array::from_fn(|axis| {
                    f32::from_bits(scene.triangles[base + vertex * 3 + axis])
                })
            });
            *projections = projections.saturating_add(1);
            match projected_receiver_differential(
                view.clip_from_world,
                view.extent,
                receiver.position,
                receiver.normal,
                positions,
                [attribute.normal0, attribute.normal1, attribute.normal2],
            ) {
                Ok(differential) => {
                    if result.is_some_and(|old| !equivalent(old, differential)) {
                        return Err(Error::AmbiguousGeometry);
                    }
                    result = Some(differential);
                }
                Err(
                    ReceiverProjectionError::PointOutsidePlane
                    | ReceiverProjectionError::PointOutsideTriangle,
                ) => {}
                Err(error) => rejection = Error::Projection(error),
            }
        }
    }
    result.ok_or(rejection)
}

fn equivalent(a: SurfaceRayGenDifferential, b: SurfaceRayGenDifferential) -> bool {
    // Relative to each vector's magnitude: no world-space floor admits a
    // materially different differential at very small geometry scales.
    a.position_derivatives
        .iter()
        .zip(b.position_derivatives)
        .chain(a.normal_derivatives.iter().zip(b.normal_derivatives))
        .all(|(a, b)| {
            let scale = a
                .iter()
                .chain(&b)
                .fold(0.0_f64, |s, v| s.max(f64::from(*v).abs()));
            a.iter().zip(b).all(|(a, b)| {
                (f64::from(*a) - f64::from(b)).abs() <= scale * (16.0 * f64::from(f32::EPSILON))
            })
        })
}

#[cfg(test)]
#[path = "../../text/unit/lighting_receiver_footprint.rs"]
mod tests;
