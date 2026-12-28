//! Explicit aero aggregation for welded (rigidly connected) assembly proxies.
//!
//! The aero evaluator in this crate is body-level: one [`AeroBodyConfig`] per
//! rigid body, evaluated in that body's centre-of-mass frame. A merged
//! assembly is one rigid body, so the member configurations have to be reduced
//! to a single configuration expressed at the assembly proxy's centre of mass
//! and in the proxy's orientation frame. This module performs that reduction
//! and names, with typed errors, any member that cannot take part in it.
//!
//! # Reduction rules
//!
//! Reference areas and displaced-fluid volumes add linearly because they
//! integrate the same quantity over disjoint member volumes, and added-mass
//! coefficients plus the reference radius are weighted by that volume.
//! Thrusters, buoyancy volumes and slipstream jets are rigidly re-expressed in
//! the proxy frame ([`AeroAssemblyMember::position`] and
//! [`AeroAssemblyMember::orientation`] describe the member pose), so their
//! contributions keep the member pose through the reduction. The aggregate is
//! evaluated by the same surface/thruster/buoyancy code path as an unmerged
//! body: no second aerodynamics implementation exists.
//!
//! # Explicit approximation
//!
//! Per-member surfaces are assumed to share one orientation: the assembly
//! orientation. Their reference areas are summed, every coefficient is
//! weighted by reference area (`Σ area_i · c_i / Σ area_i`), and the resulting
//! surface is placed at the proxy centre of mass with the proxy frame basis
//! (`+Y` normal, `+X` chord, `+Z` span, so a positive lift coefficient lifts
//! along the proxy's up axis). Control-surface deflections are area weighted as
//! well; maximum deflection and effectiveness are area weighted over the
//! control-bearing area only.
//!
//! The approximation is valid for welded members only, and it does **not**
//! model:
//!
//! - member-to-member aerodynamic interference (wake shadowing, gap flow,
//!   mutual downwash): each member's area is treated as if exposed to the free
//!   stream,
//! - per-member local frames: a member whose wing is rotated relative to the
//!   proxy loses its local incidence, so the reduced surface sees the assembly
//!   frame instead,
//! - per-member local Reynolds/velocity differences: the estimator samples the
//!   flow at the proxy centre and re-uses one point velocity for the whole
//!   reduced surface,
//! - per-member ground/water immersion: the reduced surface uses one immersion
//!   probe at the proxy centre of mass,
//! - oriented buoyancy boxes: [`BuoyancyVolume`] carries an axis-aligned box
//!   and no rotation, so a member's box is translated into the proxy frame and
//!   its candidate volume keeps the proxy axes; a box rotated relative to the
//!   proxy loses that rotation.
//!
//! For a fan-out of many wings on one welded body this is the standard
//! "equivalent flat-plate" reduction: exact total area and lift slope, but one
//! shared incidence. Splitting the assembly restores the per-member models
//! exactly, because the merge keeps the member configurations.
//!
//! # Invariants
//!
//! - Members are consumed in caller order; a caller passing sorted handles gets
//!   a deterministic reduction, and the first rejection is reported in that
//!   order.
//! - At most one reduced surface per [`FluidKind`] is emitted, placed at the
//!   proxy origin in the proxy frame, and tagged with that fluid.
//! - Member configurations are never mutated and never averaged across a
//!   parameter that cannot be reconciled; the merge keeps them for an exact
//!   split.
//! - Every rejection carries the offending member handle and the named field.
//!
//! # Failure model
//!
//! Aggregation is total on authored data: it either produces one configuration
//! or returns [`AeroAggregationError`] identifying the offending member and
//! field. The merge path runs it before allocating or mutating anything, so a
//! rejected merge leaves every input untouched. World-medium parameters that
//! cannot be reconciled per member (fluid densities, gravity, water plane,
//! Magnus parameters) and added-mass fluid disagreements are rejected rather
//! than averaged, because averaging them would invent physics.

use glam::{Quat, Vec3};

use super::{
    apply::AeroModel,
    fluid::{AddedMass, BuoyancyVolume},
    surface::{AeroSurface, ControlSurface, FluidKind, LiftCurve, Thruster},
    AeroBodyConfig, FlowJet, Real,
};
use crate::state::handle::BodyHandle;

/// One merged member seen by the aggregation.
#[derive(Clone, Copy, Debug)]
pub struct AeroAssemblyMember<'a> {
    /// Member body handle; used only to attribute typed errors.
    pub handle: BodyHandle,
    /// Member centre of mass in world space at merge time.
    pub position: Vec3,
    /// Member world orientation at merge time.
    pub orientation: Quat,
    /// Member aero configuration, still independent.
    pub config: &'a AeroBodyConfig,
}

impl AeroAssemblyMember<'_> {
    fn pose_is_valid(&self) -> bool {
        self.position.is_finite() && self.orientation.is_finite()
    }
}

/// Named aero quantity, so an aggregation rejection says exactly what is wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AeroField {
    /// Assembly centre of mass or proxy orientation.
    AssemblyFrame,
    /// Reference area of one aero surface.
    Area,
    /// Chord length of one aero surface.
    ChordLength,
    /// Immersion probe depth of one aero surface.
    ImmersionDepth,
    /// Surface normal drag coefficient.
    DragNormal,
    /// Surface chord drag coefficient.
    DragChord,
    /// Surface span drag coefficient.
    DragSpan,
    /// Lift curve slope.
    LiftSlope,
    /// Lift curve stall angle.
    StallAngle,
    /// Lift curve stall blend width.
    StallBlend,
    /// Lift curve post-stall slope.
    PostStallSlope,
    /// Lift curve maximum lift coefficient.
    MaximumLift,
    /// Control-surface authored deflection.
    ControlDeflection,
    /// Control-surface maximum deflection.
    ControlMaximumDeflection,
    /// Control-surface effectiveness.
    ControlEffectiveness,
    /// One aero surface's local basis vectors.
    SurfaceFrame,
    /// Thruster local position.
    ThrusterPosition,
    /// Thruster local direction.
    ThrusterDirection,
    /// Thruster magnitude.
    ThrusterThrust,
    /// Thruster reaction-torque coefficient.
    ThrusterReaction,
    /// Thruster spin direction.
    ThrusterSpin,
    /// Slipstream jet origin.
    SlipstreamOrigin,
    /// Slipstream jet direction.
    SlipstreamDirection,
    /// Slipstream jet radius.
    SlipstreamRadius,
    /// Slipstream jet length.
    SlipstreamLength,
    /// Slipstream jet speed.
    SlipstreamSpeed,
    /// Slipstream jet edge exponent.
    SlipstreamEdgeExponent,
    /// Buoyancy-volume local centre.
    BuoyancyCenter,
    /// Buoyancy-volume half extents.
    BuoyancyExtents,
    /// Buoyancy-volume displaced volume.
    BuoyancyVolume,
    /// Added-mass displaced volume.
    AddedMassVolume,
    /// Added-mass linear coefficients.
    AddedMassLinearCoefficients,
    /// Added-mass angular coefficients.
    AddedMassAngularCoefficients,
    /// Added-mass reference radius.
    ReferenceRadius,
    /// Fluid kind shared by one aggregated quantity.
    Fluid,
    /// Air density of the aero model.
    AirDensity,
    /// Water density of the aero model.
    WaterDensity,
    /// Gravity override of the aero model.
    Gravity,
    /// Water plane of the aero model.
    WaterPlane,
    /// Magnus parameters of the aero model.
    Magnus,
}

/// A member aero configuration that cannot be welded into one assembly model.
///
/// Every variant carries the member handle(s) so callers can surface a precise
/// diagnostic; the whole merge is rejected atomically on the first error in
/// deterministic member order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AeroAggregationError {
    /// A value is NaN or infinite.
    NonFinite {
        /// Member that authored the value.
        member: BodyHandle,
        /// Offending quantity.
        field: AeroField,
    },
    /// A quantity that must be non-negative is negative.
    NegativeValue {
        /// Member that authored the value.
        member: BodyHandle,
        /// Offending quantity.
        field: AeroField,
    },
    /// Two members' added mass uses different fluids.
    MixedFluid {
        /// First member, in deterministic merge order.
        first: BodyHandle,
        /// Conflicting member.
        second: BodyHandle,
        /// Offending quantity.
        field: AeroField,
    },
    /// Two members' world-medium model parameters disagree.
    ModelConflict {
        /// First member, in deterministic merge order.
        first: BodyHandle,
        /// Conflicting member.
        second: BodyHandle,
        /// Offending quantity.
        field: AeroField,
    },
}

/// Area-weighted aero surface accumulator. `f64` sums keep the reduction
/// order-independent enough for a 4096-leaf bound and avoid f32 drift.
#[derive(Default)]
struct SurfaceTotal {
    area: f64,
    chord_length: f64,
    immersion_depth: f64,
    drag_normal: f64,
    drag_chord: f64,
    drag_span: f64,
    lift_slope: f64,
    stall_angle: f64,
    stall_blend: f64,
    post_stall_slope: f64,
    maximum_lift: f64,
    control_area: f64,
    control_deflection: f64,
    control_maximum_deflection: f64,
    control_effectiveness: f64,
}

impl SurfaceTotal {
    fn add(&mut self, surface: &AeroSurface) {
        let area = f64::from(surface.area);
        let chord = f64::from(surface.chord_length);
        self.area += area;
        self.chord_length += area * chord;
        self.immersion_depth += area * f64::from(surface.immersion_depth);
        self.drag_normal += area * f64::from(surface.drag_normal);
        self.drag_chord += area * f64::from(surface.drag_chord);
        self.drag_span += area * f64::from(surface.drag_span);
        self.lift_slope += area * f64::from(surface.lift_curve.lift_slope);
        self.stall_angle += area * f64::from(surface.lift_curve.stall_angle);
        self.stall_blend += area * f64::from(surface.lift_curve.stall_blend);
        self.post_stall_slope += area * f64::from(surface.lift_curve.post_stall_slope);
        self.maximum_lift += area * f64::from(surface.lift_curve.maximum_lift);
        if let Some(control) = surface.control {
            self.control_area += area;
            self.control_deflection += area * f64::from(control.deflection);
            self.control_maximum_deflection += area * f64::from(control.maximum_deflection);
            self.control_effectiveness += area * f64::from(control.effectiveness);
        }
    }

    /// Builds the reduced surface for one fluid group. `member` attributes a
    /// narrowing failure back to the first contributor of the group.
    fn finish(
        self,
        fluid: FluidKind,
        member: BodyHandle,
    ) -> Result<Option<AeroSurface>, AeroAggregationError> {
        if self.area <= 0.0 {
            return Ok(None);
        }
        let mut surface = AeroSurface::new(Vec3::ZERO, Vec3::Y, Vec3::X, 0.0);
        surface.area = narrow(self.area, member, AeroField::Area)?;
        surface.chord_length =
            weighted(self.chord_length, self.area, member, AeroField::ChordLength)?;
        surface.immersion_depth = weighted(
            self.immersion_depth,
            self.area,
            member,
            AeroField::ImmersionDepth,
        )?;
        surface.drag_normal = weighted(self.drag_normal, self.area, member, AeroField::DragNormal)?;
        surface.drag_chord = weighted(self.drag_chord, self.area, member, AeroField::DragChord)?;
        surface.drag_span = weighted(self.drag_span, self.area, member, AeroField::DragSpan)?;
        surface.lift_curve = LiftCurve {
            lift_slope: weighted(self.lift_slope, self.area, member, AeroField::LiftSlope)?,
            stall_angle: weighted(self.stall_angle, self.area, member, AeroField::StallAngle)?,
            stall_blend: weighted(self.stall_blend, self.area, member, AeroField::StallBlend)?,
            post_stall_slope: weighted(
                self.post_stall_slope,
                self.area,
                member,
                AeroField::PostStallSlope,
            )?,
            maximum_lift: weighted(self.maximum_lift, self.area, member, AeroField::MaximumLift)?,
        };
        if self.control_area > 0.0 {
            surface.control = Some(ControlSurface {
                deflection: weighted(
                    self.control_deflection,
                    self.control_area,
                    member,
                    AeroField::ControlDeflection,
                )?,
                maximum_deflection: weighted(
                    self.control_maximum_deflection,
                    self.control_area,
                    member,
                    AeroField::ControlMaximumDeflection,
                )?,
                effectiveness: weighted(
                    self.control_effectiveness,
                    self.control_area,
                    member,
                    AeroField::ControlEffectiveness,
                )?,
            });
        }
        surface.fluid = fluid;
        Ok(Some(surface))
    }
}

/// Reduces member aero configurations to one configuration at the assembly
/// centre of mass, expressed in the assembly orientation frame.
///
/// Returns `Ok(None)` when no member carries an aero effect, and a typed
/// [`AeroAggregationError`] when any member is invalid or two members disagree
/// on a world-medium parameter. See the module documentation for the exact
/// reduction and its explicit approximation.
pub fn aggregate_assembly_aero(
    center_of_mass: Vec3,
    assembly_orientation: Quat,
    members: &[AeroAssemblyMember<'_>],
) -> Result<Option<AeroBodyConfig>, AeroAggregationError> {
    let Some(first) = members.first() else {
        return Ok(None);
    };
    if !center_of_mass.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member: first.handle,
            field: AeroField::AssemblyFrame,
        });
    }
    let inverse_frame = unit_orientation(assembly_orientation, first.handle)?;

    let mut model = validate_model(first.handle, &first.config.model)?;
    let mut air = SurfaceTotal::default();
    let mut water = SurfaceTotal::default();
    let mut air_member = first.handle;
    let mut water_member = first.handle;
    let mut thrusters = Vec::new();
    let mut buoyancy = Vec::new();
    let mut added: Option<(BodyHandle, AddedMass)> = None;

    for member in members {
        validate_model(member.handle, &member.config.model)?;
        if !member.pose_is_valid() {
            return Err(AeroAggregationError::NonFinite {
                member: member.handle,
                field: AeroField::AssemblyFrame,
            });
        }
        if member.handle != first.handle {
            compare_models(first.handle, &model, member.handle, &member.config.model)?;
        }
        let member_orientation = unit_orientation(member.orientation, member.handle)?;
        let offset = inverse_frame * (member.position - center_of_mass);
        for surface in &member.config.surfaces {
            validate_surface(member.handle, surface)?;
            let total = match surface.fluid {
                FluidKind::Air => {
                    if air.area == 0.0 {
                        air_member = member.handle;
                    }
                    &mut air
                }
                FluidKind::Water => {
                    if water.area == 0.0 {
                        water_member = member.handle;
                    }
                    &mut water
                }
            };
            total.add(surface);
        }
        for thruster in &member.config.thrusters {
            let converted = transform_thruster(
                member.handle,
                thruster,
                &inverse_frame,
                &member_orientation,
                offset,
            )?;
            thrusters.push(converted);
        }
        for volume in &member.config.buoyancy {
            let converted = transform_buoyancy(member.handle, volume, &member_orientation, offset)?;
            buoyancy.push(converted);
        }
        if let Some(added_mass) = member.config.model.added_mass {
            validate_added_mass(member.handle, &added_mass)?;
            match &mut added {
                None => added = Some((member.handle, added_mass)),
                Some((first_handle, total)) => {
                    if total.fluid != added_mass.fluid {
                        return Err(AeroAggregationError::MixedFluid {
                            first: *first_handle,
                            second: member.handle,
                            field: AeroField::Fluid,
                        });
                    }
                    if !total.volume.is_finite() || total.volume < 0.0 {
                        return Err(AeroAggregationError::NegativeValue {
                            member: *first_handle,
                            field: AeroField::AddedMassVolume,
                        });
                    }
                    merge_added_mass(total, &added_mass);
                }
            }
        }
    }

    if let Some((_, total)) = added {
        model.added_mass = Some(total);
    }
    let surfaces = finish_surfaces([
        (FluidKind::Air, air, air_member),
        (FluidKind::Water, water, water_member),
    ])?;
    if surfaces.is_empty()
        && thrusters.is_empty()
        && buoyancy.is_empty()
        && model.added_mass.is_none()
        && model.magnus.is_none()
    {
        return Ok(None);
    }
    Ok(Some(AeroBodyConfig {
        surfaces,
        thrusters,
        buoyancy,
        model,
    }))
}

fn finish_surfaces(
    groups: [(FluidKind, SurfaceTotal, BodyHandle); 2],
) -> Result<Vec<AeroSurface>, AeroAggregationError> {
    let mut surfaces = Vec::with_capacity(2);
    for (fluid, total, member) in groups {
        if let Some(surface) = total.finish(fluid, member)? {
            surfaces.push(surface);
        }
    }
    Ok(surfaces)
}

/// Validates and normalizes one member model, returning a copy.
fn validate_model(
    member: BodyHandle,
    model: &AeroModel,
) -> Result<AeroModel, AeroAggregationError> {
    finite_positive(member, model.air_density, AeroField::AirDensity, false)?;
    finite_positive(member, model.water_density, AeroField::WaterDensity, false)?;
    if !model.gravity.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::Gravity,
        });
    }
    if let Some(plane) = model.water_plane {
        if !plane.point.is_finite()
            || !plane.normal.is_finite()
            || plane.normal.length_squared() <= 1.0e-12
        {
            return Err(AeroAggregationError::NonFinite {
                member,
                field: AeroField::WaterPlane,
            });
        }
        finite_positive(member, plane.density, AeroField::WaterPlane, false)?;
    }
    if let Some(magnus) = model.magnus {
        if !magnus.coefficient.is_finite()
            || !magnus.reference_area.is_finite()
            || !magnus.effective_radius.is_finite()
        {
            return Err(AeroAggregationError::NonFinite {
                member,
                field: AeroField::Magnus,
            });
        }
        if magnus.reference_area < 0.0 || magnus.effective_radius < 0.0 {
            return Err(AeroAggregationError::NegativeValue {
                member,
                field: AeroField::Magnus,
            });
        }
    }
    validate_added_mass_optional(member, model.added_mass)?;
    Ok(model.clone())
}

fn validate_added_mass_optional(
    member: BodyHandle,
    added_mass: Option<AddedMass>,
) -> Result<(), AeroAggregationError> {
    if let Some(added_mass) = added_mass {
        validate_added_mass(member, &added_mass)?;
    }
    Ok(())
}

fn validate_added_mass(
    member: BodyHandle,
    added_mass: &AddedMass,
) -> Result<(), AeroAggregationError> {
    finite_positive(member, added_mass.volume, AeroField::AddedMassVolume, false)?;
    for (value, field) in [
        (
            added_mass.linear_coefficients.x,
            AeroField::AddedMassLinearCoefficients,
        ),
        (
            added_mass.linear_coefficients.y,
            AeroField::AddedMassLinearCoefficients,
        ),
        (
            added_mass.linear_coefficients.z,
            AeroField::AddedMassLinearCoefficients,
        ),
        (
            added_mass.angular_coefficients.x,
            AeroField::AddedMassAngularCoefficients,
        ),
        (
            added_mass.angular_coefficients.y,
            AeroField::AddedMassAngularCoefficients,
        ),
        (
            added_mass.angular_coefficients.z,
            AeroField::AddedMassAngularCoefficients,
        ),
        (added_mass.reference_radius, AeroField::ReferenceRadius),
    ] {
        finite_positive(member, value, field, false)?;
    }
    Ok(())
}

fn compare_models(
    first: BodyHandle,
    first_model: &AeroModel,
    second: BodyHandle,
    second_model: &AeroModel,
) -> Result<(), AeroAggregationError> {
    for (a, b, field) in [
        (
            first_model.air_density,
            second_model.air_density,
            AeroField::AirDensity,
        ),
        (
            first_model.water_density,
            second_model.water_density,
            AeroField::WaterDensity,
        ),
    ] {
        if a != b {
            return Err(AeroAggregationError::ModelConflict {
                first,
                second,
                field,
            });
        }
    }
    if first_model.gravity != second_model.gravity {
        return Err(AeroAggregationError::ModelConflict {
            first,
            second,
            field: AeroField::Gravity,
        });
    }
    if first_model.water_plane != second_model.water_plane {
        return Err(AeroAggregationError::ModelConflict {
            first,
            second,
            field: AeroField::WaterPlane,
        });
    }
    if first_model.magnus != second_model.magnus {
        return Err(AeroAggregationError::ModelConflict {
            first,
            second,
            field: AeroField::Magnus,
        });
    }
    Ok(())
}

fn validate_surface(member: BodyHandle, surface: &AeroSurface) -> Result<(), AeroAggregationError> {
    finite_positive(member, surface.area, AeroField::Area, false)?;
    finite_positive(member, surface.chord_length, AeroField::ChordLength, true)?;
    finite_positive(
        member,
        surface.immersion_depth,
        AeroField::ImmersionDepth,
        true,
    )?;
    finite_positive(member, surface.drag_normal, AeroField::DragNormal, true)?;
    finite_positive(member, surface.drag_chord, AeroField::DragChord, true)?;
    finite_positive(member, surface.drag_span, AeroField::DragSpan, true)?;
    finite_positive(
        member,
        surface.lift_curve.lift_slope,
        AeroField::LiftSlope,
        false,
    )?;
    finite_positive(
        member,
        surface.lift_curve.stall_angle,
        AeroField::StallAngle,
        false,
    )?;
    finite_positive(
        member,
        surface.lift_curve.stall_blend,
        AeroField::StallBlend,
        false,
    )?;
    // Post-stall slope is legitimately negative; only finiteness is required.
    if !surface.lift_curve.post_stall_slope.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::PostStallSlope,
        });
    }
    finite_positive(
        member,
        surface.lift_curve.maximum_lift,
        AeroField::MaximumLift,
        false,
    )?;
    if !surface.local_position.is_finite()
        || !surface.local_normal.is_finite()
        || !surface.local_chord.is_finite()
        || !surface.local_span.is_finite()
        || surface.local_normal.length_squared() <= 1.0e-12
    {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::SurfaceFrame,
        });
    }
    if let Some(control) = surface.control {
        if !control.deflection.is_finite()
            || !control.maximum_deflection.is_finite()
            || !control.effectiveness.is_finite()
        {
            return Err(AeroAggregationError::NonFinite {
                member,
                field: AeroField::ControlDeflection,
            });
        }
        finite_positive(
            member,
            control.maximum_deflection,
            AeroField::ControlMaximumDeflection,
            true,
        )?;
        finite_positive(
            member,
            control.effectiveness,
            AeroField::ControlEffectiveness,
            false,
        )?;
    }
    Ok(())
}

fn transform_thruster(
    member: BodyHandle,
    thruster: &Thruster,
    inverse_frame: &Quat,
    member_orientation: &Quat,
    offset: Vec3,
) -> Result<Thruster, AeroAggregationError> {
    if !thruster.local_position.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::ThrusterPosition,
        });
    }
    if !thruster.local_direction.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::ThrusterDirection,
        });
    }
    if !thruster.thrust.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::ThrusterThrust,
        });
    }
    if !thruster.reaction_torque_coefficient.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::ThrusterReaction,
        });
    }
    let mut converted = *thruster;
    converted.local_position = offset + *member_orientation * thruster.local_position;
    converted.local_direction = *inverse_frame * (*member_orientation * thruster.local_direction);
    if let Some(jet) = thruster.slipstream {
        converted.slipstream = Some(transform_jet(
            member,
            jet,
            inverse_frame,
            member_orientation,
            offset,
        )?);
    }
    Ok(converted)
}

fn transform_jet(
    member: BodyHandle,
    jet: FlowJet,
    inverse_frame: &Quat,
    member_orientation: &Quat,
    offset: Vec3,
) -> Result<FlowJet, AeroAggregationError> {
    if !jet.origin.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::SlipstreamOrigin,
        });
    }
    if !jet.direction.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::SlipstreamDirection,
        });
    }
    for (value, field) in [
        (jet.radius, AeroField::SlipstreamRadius),
        (jet.length, AeroField::SlipstreamLength),
        (jet.speed, AeroField::SlipstreamSpeed),
        (jet.edge_exponent, AeroField::SlipstreamEdgeExponent),
    ] {
        finite_positive(member, value, field, false)?;
    }
    let mut converted = jet;
    converted.origin = offset + *member_orientation * jet.origin;
    converted.direction = *inverse_frame * (*member_orientation * jet.direction);
    Ok(converted)
}

fn transform_buoyancy(
    member: BodyHandle,
    volume: &BuoyancyVolume,
    member_orientation: &Quat,
    offset: Vec3,
) -> Result<BuoyancyVolume, AeroAggregationError> {
    if !volume.local_center.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::BuoyancyCenter,
        });
    }
    if !volume.local_half_extents.is_finite() {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::BuoyancyExtents,
        });
    }
    if volume.local_half_extents.min_element() < 0.0 {
        return Err(AeroAggregationError::NegativeValue {
            member,
            field: AeroField::BuoyancyExtents,
        });
    }
    finite_positive(member, volume.volume, AeroField::BuoyancyVolume, false)?;
    let mut converted = *volume;
    converted.local_center = offset + *member_orientation * volume.local_center;
    Ok(converted)
}

fn merge_added_mass(total: &mut AddedMass, member: &AddedMass) {
    let total_volume = f64::from(total.volume);
    let member_volume = f64::from(member.volume);
    let sum = total_volume + member_volume;
    if sum <= 0.0 {
        return;
    }
    let weight = total_volume / sum;
    let other = member_volume / sum;
    total.volume = sum as Real;
    total.linear_coefficients = blend(
        total.linear_coefficients,
        member.linear_coefficients,
        weight,
        other,
    );
    total.angular_coefficients = blend(
        total.angular_coefficients,
        member.angular_coefficients,
        weight,
        other,
    );
    total.reference_radius =
        total.reference_radius * weight as Real + member.reference_radius * other as Real;
}

fn blend(a: Vec3, b: Vec3, weight_a: f64, weight_b: f64) -> Vec3 {
    Vec3::new(
        (f64::from(a.x) * weight_a + f64::from(b.x) * weight_b) as Real,
        (f64::from(a.y) * weight_a + f64::from(b.y) * weight_b) as Real,
        (f64::from(a.z) * weight_a + f64::from(b.z) * weight_b) as Real,
    )
}

/// Validates one scalar, optionally requiring strict positivity.
fn finite_positive(
    member: BodyHandle,
    value: Real,
    field: AeroField,
    strictly_positive: bool,
) -> Result<(), AeroAggregationError> {
    if !value.is_finite() {
        return Err(AeroAggregationError::NonFinite { member, field });
    }
    if value < 0.0 || (strictly_positive && value == 0.0) {
        return Err(AeroAggregationError::NegativeValue { member, field });
    }
    Ok(())
}

/// Narrows a finite `f64` accumulation back to the model's `f32` scalar.
fn narrow(value: f64, member: BodyHandle, field: AeroField) -> Result<Real, AeroAggregationError> {
    let narrowed = value as Real;
    if narrowed.is_finite() {
        Ok(narrowed)
    } else {
        Err(AeroAggregationError::NonFinite { member, field })
    }
}

/// Area-weighted mean of an `f64` accumulator, narrowed to `f32`.
fn weighted(
    accumulator: f64,
    divisor: f64,
    member: BodyHandle,
    field: AeroField,
) -> Result<Real, AeroAggregationError> {
    narrow(accumulator / divisor, member, field)
}

/// Normalizes an orientation, rejecting degenerate or non-finite frames.
fn unit_orientation(orientation: Quat, member: BodyHandle) -> Result<Quat, AeroAggregationError> {
    if !orientation.is_finite() || orientation.length_squared() <= 1.0e-12 {
        return Err(AeroAggregationError::NonFinite {
            member,
            field: AeroField::AssemblyFrame,
        });
    }
    Ok(orientation.normalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handle(index: u32) -> BodyHandle {
        BodyHandle::new(index, 0)
    }

    fn surface(area: Real, drag: Real) -> AeroSurface {
        let mut surface = AeroSurface::new(Vec3::ZERO, Vec3::Y, Vec3::X, area);
        surface.drag_normal = drag;
        surface
    }

    fn member<'a>(
        handle: BodyHandle,
        position: Vec3,
        orientation: Quat,
        config: &'a AeroBodyConfig,
    ) -> AeroAssemblyMember<'a> {
        AeroAssemblyMember {
            handle,
            position,
            orientation,
            config,
        }
    }

    #[test]
    fn empty_members_have_no_assembly_aero() {
        assert_eq!(
            aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &[]),
            Ok(None)
        );
    }

    #[test]
    fn inert_members_have_no_assembly_aero() {
        let config = AeroBodyConfig::default();
        let members = [member(handle(0), Vec3::ZERO, Quat::IDENTITY, &config)];
        assert_eq!(
            aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &members),
            Ok(None)
        );
    }

    #[test]
    fn areas_add_and_coefficients_are_area_weighted() {
        let first = AeroBodyConfig::default().with_surface(surface(2.0, 1.0));
        let second = AeroBodyConfig::default().with_surface(surface(2.0, 3.0));
        let members = [
            member(handle(0), Vec3::new(-1.0, 0.0, 0.0), Quat::IDENTITY, &first),
            member(handle(1), Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, &second),
        ];
        let aggregated = aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &members)
            .expect("aggregation")
            .expect("non-inert");
        assert_eq!(aggregated.surfaces.len(), 1);
        assert!((aggregated.surfaces[0].area - 4.0).abs() < 1.0e-6);
        assert!((aggregated.surfaces[0].drag_normal - 2.0).abs() < 1.0e-6);
    }

    #[test]
    fn thruster_pose_is_rebased_into_the_assembly_frame() {
        let config = AeroBodyConfig::default().with_thruster(Thruster::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::X,
            5.0,
        ));
        let members = [member(
            handle(0),
            Vec3::new(0.0, 0.0, 0.0),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            &config,
        )];
        let aggregated = aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &members)
            .expect("aggregation")
            .expect("non-inert");
        let thruster = aggregated.thrusters[0];
        assert!(thruster.local_position.distance(Vec3::new(-1.0, 0.0, 0.0)) < 1.0e-6);
        assert!(thruster.local_direction.distance(Vec3::Y) < 1.0e-6);
    }

    #[test]
    fn contradictory_world_medium_is_rejected() {
        let mut conflicting = AeroBodyConfig::default();
        conflicting.model.air_density = 2.0;
        conflicting.surfaces.push(surface(1.0, 1.0));
        let mut agreeing = AeroBodyConfig::default();
        agreeing.model.air_density = 2.0;
        agreeing.surfaces.push(surface(1.0, 1.0));
        let base = AeroBodyConfig::default().with_surface(surface(1.0, 1.0));
        assert_eq!(
            aggregate_assembly_aero(
                Vec3::ZERO,
                Quat::IDENTITY,
                &[
                    member(handle(0), Vec3::ZERO, Quat::IDENTITY, &base),
                    member(handle(1), Vec3::ZERO, Quat::IDENTITY, &conflicting),
                ],
            ),
            Err(AeroAggregationError::ModelConflict {
                first: handle(0),
                second: handle(1),
                field: AeroField::AirDensity,
            })
        );
        assert!(aggregate_assembly_aero(
            Vec3::ZERO,
            Quat::IDENTITY,
            &[
                member(handle(0), Vec3::ZERO, Quat::IDENTITY, &agreeing),
                member(handle(1), Vec3::ZERO, Quat::IDENTITY, &agreeing),
            ],
        )
        .is_ok());
    }

    #[test]
    fn non_finite_member_surface_is_named() {
        let mut config = AeroBodyConfig::default();
        config.surfaces.push(surface(Real::NAN, 1.0));
        let members = [member(handle(7), Vec3::ZERO, Quat::IDENTITY, &config)];
        assert_eq!(
            aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &members),
            Err(AeroAggregationError::NonFinite {
                member: handle(7),
                field: AeroField::Area,
            })
        );
    }

    #[test]
    fn added_mass_fluid_disagreement_is_rejected() {
        let mut first = AeroBodyConfig::default();
        first.model.added_mass = Some(AddedMass {
            fluid: FluidKind::Water,
            volume: 1.0,
            ..AddedMass::default()
        });
        let mut second = AeroBodyConfig::default();
        second.model.added_mass = Some(AddedMass {
            fluid: FluidKind::Air,
            volume: 1.0,
            ..AddedMass::default()
        });
        let members = [
            member(handle(0), Vec3::ZERO, Quat::IDENTITY, &first),
            member(handle(1), Vec3::ZERO, Quat::IDENTITY, &second),
        ];
        assert_eq!(
            aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &members),
            Err(AeroAggregationError::MixedFluid {
                first: handle(0),
                second: handle(1),
                field: AeroField::Fluid,
            })
        );
    }

    #[test]
    fn added_mass_sums_volumes_and_weights_coefficients() {
        let mut first = AeroBodyConfig::default();
        first.model.added_mass = Some(AddedMass {
            fluid: FluidKind::Water,
            volume: 1.0,
            linear_coefficients: Vec3::ONE,
            angular_coefficients: Vec3::ONE,
            reference_radius: 0.5,
        });
        let mut second = AeroBodyConfig::default();
        second.model.added_mass = Some(AddedMass {
            fluid: FluidKind::Water,
            volume: 3.0,
            linear_coefficients: Vec3::splat(3.0),
            angular_coefficients: Vec3::splat(3.0),
            reference_radius: 1.5,
        });
        let members = [
            member(handle(0), Vec3::ZERO, Quat::IDENTITY, &first),
            member(handle(1), Vec3::ZERO, Quat::IDENTITY, &second),
        ];
        let aggregated = aggregate_assembly_aero(Vec3::ZERO, Quat::IDENTITY, &members)
            .expect("aggregation")
            .expect("non-inert");
        let added = aggregated.model.added_mass.expect("added mass");
        assert!((added.volume - 4.0).abs() < 1.0e-6);
        assert!(added.linear_coefficients.distance(Vec3::splat(2.5)) < 1.0e-6);
        assert!((added.reference_radius - 1.25).abs() < 1.0e-6);
    }
}
