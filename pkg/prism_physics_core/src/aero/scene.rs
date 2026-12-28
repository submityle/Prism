//! One typed, validated aerodynamic scene.
//!
//! # Invariants
//!
//! - [`AeroScene::validate`] is total and side-effect free: every rejectable
//!   authoring mistake is reported as a typed [`AeroSceneError`] before any
//!   world mutation.
//! - [`AeroScene::install`] validates first, then mutates the world inside one
//!   transaction. Any error leaves the registered aero bodies, the shared wind
//!   field, the aero clock, and the world gravity exactly as they were, so
//!   `core::snapshot::world_hash::hash_world` is unchanged by a refused install.
//! - Compilation is deterministic: a scene always compiles to the same
//!   [`WindField`] and the same per-body [`AeroBodyConfig`] values. Media are
//!   resolved from authored data only, never from live body poses, so the
//!   compiled scene is reproducible across runs and machines.
//! - The scene owns the complete aero description: media, wind, turbulence,
//!   ground effect, wake emitters, and every per-body panel/thruster/buoyancy
//!   model. Installing it replaces the world's aero registration set instead of
//!   merging with a second parallel configuration.
//!
//! # Media
//!
//! A scene has one atmosphere and zero or more water bodies. A body selects the
//! medium it lives in ([`MediumChoice`]); the selection compiles into that
//! body's [`AeroModel`](super::AeroModel) (air density, water density, water
//! plane). Media are therefore body-level: the reference design (section 25.9)
//! lists no stratified medium source, so there is deliberately no per-panel
//! density profile. Water bodies that overlap must agree on density; conflicting
//! overlap is rejected.
//!
//! # Wakes
//!
//! Two emitter kinds exist. [`WakeSource::Fixed`] is a world-anchored jet
//! compiled straight into the flow field, so the scalar CPU path sees it too.
//! [`WakeSource::Trailing`] derives a jet from a body's live velocity every
//! fixed step and is published by [`AeroScene::step`](AeroScene::step). Thruster
//! slipstreams are already published automatically from every registered
//! thruster, so a scene never restates them.

use alloc::vec::Vec;

use glam::Vec3;

use super::field::{FlowJet, GroundEffect, Gust, Real, Slipstream, Turbulence, WindField, WindShear};
use super::fluid::FluidPlane;
use super::registry::AeroBodyConfig;
use crate::world::PhysicsWorld;
use crate::BodyHandle;

/// Largest gust amplitude, in m/s, an authored scene may declare.
pub const MAX_GUST_AMPLITUDE: Real = 250.0;
/// Largest steady shear gradient, in 1/s, an authored scene may declare.
pub const MAX_SHEAR_GRADIENT: Real = 20.0;
/// Largest jet speed, in m/s, a wake emitter may declare.
pub const MAX_WAKE_SPEED: Real = 500.0;
/// Largest number of discrete gust sources per scene.
pub const MAX_GUSTS: usize = 64;
/// Largest number of wake emitters per scene.
pub const MAX_WAKES: usize = 64;
/// Largest number of authored scene bodies.
pub const MAX_SCENE_BODIES: usize = 4096;

/// Density and kinematic viscosity of one medium.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidProperties {
    /// Mass density in kg/m^3; strictly positive and finite.
    pub density: Real,
    /// Kinematic viscosity in m^2/s; non-negative and finite.
    pub kinematic_viscosity: Real,
}

impl FluidProperties {
    /// ISA sea-level air.
    pub const AIR_SEA_LEVEL: Self = Self {
        density: 1.225,
        kinematic_viscosity: 1.5e-5,
    };

    /// Fresh water at 20 degrees Celsius.
    pub const WATER_FRESH: Self = Self {
        density: 998.2,
        kinematic_viscosity: 1.004e-6,
    };

    #[must_use]
    pub fn new(density: Real, kinematic_viscosity: Real) -> Self {
        Self {
            density,
            kinematic_viscosity,
        }
    }
}

/// A water region: a horizontal slab from `surface_height - depth` to
/// `surface_height`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterBody {
    /// Height of the free surface.
    pub surface_height: Real,
    /// Slab thickness below the surface; strictly positive.
    pub depth: Real,
    /// Water density and viscosity.
    pub fluid: FluidProperties,
}

impl WaterBody {
    #[must_use]
    pub fn new(surface_height: Real, depth: Real, fluid: FluidProperties) -> Self {
        Self {
            surface_height,
            depth,
            fluid,
        }
    }

    /// The fluid plane a body in this region samples: surface height plus the
    /// region's density.
    #[must_use]
    pub fn plane(&self) -> FluidPlane {
        FluidPlane::horizontal(self.surface_height, self.fluid.density)
    }

    /// Lower bound of the slab.
    #[must_use]
    pub fn floor(&self) -> Real {
        self.surface_height - self.depth
    }

    /// Whether `height` lies inside the slab.
    #[must_use]
    pub fn covers(&self, height: Real) -> bool {
        (self.floor()..=self.surface_height).contains(&height)
    }
}

/// Steady wind composition: a uniform base, a linear shear layer, discrete
/// gusts, and value-noise turbulence.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpatialWind {
    /// Uniform wind velocity in m/s.
    pub base_velocity: Vec3,
    /// Steady linear shear layer.
    pub shear: WindShear,
    /// Discrete deterministic gusts.
    pub gusts: Vec<Gust>,
    /// Deterministic value-noise turbulence.
    pub turbulence: Turbulence,
}

impl SpatialWind {
    #[must_use]
    pub fn new(base_velocity: Vec3) -> Self {
        Self {
            base_velocity,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_shear(mut self, shear: WindShear) -> Self {
        self.shear = shear;
        self
    }

    #[must_use]
    pub fn with_gust(mut self, gust: Gust) -> Self {
        self.gusts.push(gust);
        self
    }

    #[must_use]
    pub fn with_turbulence(mut self, turbulence: Turbulence) -> Self {
        self.turbulence = turbulence;
        self
    }

    /// Compiles the authored steady wind into the composed flow field.
    #[must_use]
    pub fn flow(&self) -> WindField {
        let mut field = WindField::new(self.base_velocity)
            .with_shear(self.shear)
            .with_turbulence(self.turbulence);
        for gust in &self.gusts {
            field = field.with_gust(*gust);
        }
        field
    }
}

/// A wake emitter driven by a body's live velocity every fixed step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WakeEmitter {
    /// Body whose motion drives the wake.
    pub body: BodyHandle,
    /// Jet radius in metres.
    pub radius: Real,
    /// Jet length at (or above) `speed_scale`, in metres.
    pub length: Real,
    /// Speed at which the jet reaches its full authored length, in m/s.
    pub speed_scale: Real,
    /// Wake is suppressed below this speed, in m/s.
    pub minimum_speed: Real,
}

impl WakeEmitter {
    /// A wake that reaches full length at 10 m/s and appears above 0.5 m/s.
    #[must_use]
    pub fn new(body: BodyHandle, radius: Real, length: Real) -> Self {
        Self {
            body,
            radius,
            length,
            speed_scale: 10.0,
            minimum_speed: 0.5,
        }
    }

    #[must_use]
    pub fn with_speed_scale(mut self, speed_scale: Real, minimum_speed: Real) -> Self {
        self.speed_scale = speed_scale;
        self.minimum_speed = minimum_speed;
        self
    }

    /// The jet this emitter publishes for one body pose, or `None` when the
    /// body is slower than `minimum_speed` or the authored emitter is
    /// degenerate.
    #[must_use]
    pub fn jet(&self, position: Vec3, velocity: Vec3) -> Option<Slipstream> {
        let speed = velocity.length();
        if !speed.is_finite() || speed <= self.minimum_speed.max(1.0e-6) {
            return None;
        }
        let direction = -velocity / speed;
        let reach = (speed / self.speed_scale.max(1.0e-6)).clamp(0.0, 1.0);
        let length = self.length * reach;
        if !length.is_finite() || length <= 1.0e-6 || self.radius <= 1.0e-6 {
            return None;
        }
        Some(Slipstream(FlowJet::new(
            position, direction, self.radius, length, speed,
        )))
    }
}

/// A wake contribution authored by the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WakeSource {
    /// World-anchored jet compiled into the flow field at install time.
    Fixed(FlowJet),
    /// Jet derived from one body's live motion every fixed step.
    Trailing(WakeEmitter),
}

/// The medium a body lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediumChoice {
    /// The scene atmosphere, no water plane.
    Air,
    /// Index into [`AeroScene::water`].
    Water(usize),
}

/// One body's authored aero model plus its medium choice.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneBody {
    /// Live body to register.
    pub body: BodyHandle,
    /// Panels, thrusters, buoyancy volumes and fluid constants.
    pub config: AeroBodyConfig,
    /// Authored medium; `None` keeps the config's own fluid constants.
    pub medium: Option<MediumChoice>,
}

impl SceneBody {
    #[must_use]
    pub fn new(body: BodyHandle, config: AeroBodyConfig) -> Self {
        Self {
            body,
            config,
            medium: Some(MediumChoice::Air),
        }
    }

    #[must_use]
    pub fn with_medium(mut self, medium: MediumChoice) -> Self {
        self.medium = Some(medium);
        self
    }
}

/// Missing or invalid medium properties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediumSlot {
    /// The scene atmosphere.
    Air,
    /// The water region at this index.
    Water(usize),
}

/// A medium property that failed validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediumProperty {
    /// Mass density.
    Density,
    /// Kinematic viscosity.
    Viscosity,
    /// Slab depth.
    Depth,
}

/// Every rejectable authoring mistake, reported before any world mutation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AeroSceneError {
    /// A scalar or vector field is not finite.
    NonFiniteField {
        /// Name of the offending field.
        field: &'static str,
    },
    /// A medium is missing a usable property.
    MissingMediumProperty {
        /// Which medium.
        medium: MediumSlot,
        /// Which property.
        property: MediumProperty,
    },
    /// Two water regions overlap while disagreeing on density.
    ConflictingMedia {
        /// Lower-indexed region.
        first: usize,
        /// Higher-indexed region.
        second: usize,
        /// Density of `first`.
        density_first: Real,
        /// Density of `second`.
        density_second: Real,
    },
    /// A gust exceeds the authored amplitude bound.
    UnboundedGustAmplitude {
        /// Gust index.
        index: usize,
        /// Authored magnitude.
        amplitude: Real,
        /// Accepted maximum.
        maximum: Real,
    },
    /// A shear gradient exceeds the authored bound.
    UnboundedShear {
        /// Authored gradient magnitude.
        gradient: Real,
        /// Accepted maximum.
        maximum: Real,
    },
    /// A wake emitter has a zero-length or otherwise degenerate axis.
    ZeroLengthWakeAxis {
        /// Wake source index.
        source: usize,
    },
    /// A wake emitter cannot produce a bounded jet.
    DegenerateWake {
        /// Wake source index.
        source: usize,
        /// Short description of the violated constraint.
        reason: &'static str,
    },
    /// A body references a water region that does not exist.
    UnknownWaterBody {
        /// Body index.
        body: usize,
        /// Requested water region.
        water: usize,
    },
    /// A scene body is not present in the destination world.
    MissingBody {
        /// Body index.
        body: usize,
    },
    /// The same body handle appears twice in one scene.
    DuplicateBody {
        /// Body index of the duplicate.
        body: usize,
    },
    /// Too many sources of one kind for a bounded scene.
    TooManySources {
        /// Source kind.
        kind: &'static str,
        /// Authored count.
        count: usize,
        /// Accepted maximum.
        maximum: usize,
    },
    /// A per-body aero parameter is not finite.
    NonFiniteConfig {
        /// Body index.
        body: usize,
        /// Name of the offending parameter.
        field: &'static str,
    },
}

/// A validated scene compiled into a world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AeroInstallReport {
    /// Registered bodies.
    pub bodies: usize,
    /// Registered panels.
    pub panels: usize,
    /// Registered thrusters.
    pub thrusters: usize,
    /// Registered buoyancy volumes.
    pub buoyancy: usize,
    /// Water regions available to media selection.
    pub water_regions: usize,
    /// Compiled world-anchored wakes.
    pub fixed_wakes: usize,
    /// Per-step trailing wake emitters.
    pub trailing_wakes: usize,
}

/// The complete aerodynamic description of a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct AeroScene {
    /// Gravity used by buoyancy, added-mass and the aero models.
    pub gravity: Vec3,
    /// Atmosphere.
    pub air: FluidProperties,
    /// Water regions, in authored order.
    pub water: Vec<WaterBody>,
    /// Steady wind composition.
    pub wind: SpatialWind,
    /// Ground-effect plane.
    pub ground_effect: GroundEffect,
    /// Wake emitters.
    pub wakes: Vec<WakeSource>,
    /// Authored bodies.
    pub bodies: Vec<SceneBody>,
}

impl AeroScene {
    /// An empty sea-level scene with no water and no wind.
    #[must_use]
    pub fn new(gravity: Vec3) -> Self {
        Self {
            gravity,
            air: FluidProperties::AIR_SEA_LEVEL,
            water: Vec::new(),
            wind: SpatialWind::default(),
            ground_effect: GroundEffect::default(),
            wakes: Vec::new(),
            bodies: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_air(mut self, air: FluidProperties) -> Self {
        self.air = air;
        self
    }

    #[must_use]
    pub fn with_water(mut self, water: WaterBody) -> Self {
        self.water.push(water);
        self
    }

    #[must_use]
    pub fn with_wind(mut self, wind: SpatialWind) -> Self {
        self.wind = wind;
        self
    }

    #[must_use]
    pub fn with_ground_effect(mut self, ground_effect: GroundEffect) -> Self {
        self.ground_effect = ground_effect;
        self
    }

    #[must_use]
    pub fn with_wake(mut self, wake: WakeSource) -> Self {
        self.wakes.push(wake);
        self
    }

    #[must_use]
    pub fn with_body(mut self, body: SceneBody) -> Self {
        self.bodies.push(body);
        self
    }

    /// Appends one body authored directly from its config in the atmosphere.
    #[must_use]
    pub fn with_config(self, body: BodyHandle, config: AeroBodyConfig) -> Self {
        self.with_body(SceneBody::new(body, config))
    }

    /// Validates every authored field. Never mutates and never inspects the
    /// destination world, so it can run before any world exists.
    ///
    /// # Errors
    ///
    /// Returns the first [`AeroSceneError`] in deterministic validation order:
    /// atmosphere, water regions and overlap, wind composition, ground effect,
    /// wakes, then bodies.
    pub fn validate(&self) -> Result<(), AeroSceneError> {
        validate_finite(self.gravity, "gravity")?;
        validate_fluid(MediumSlot::Air, self.air)?;
        for (index, water) in self.water.iter().enumerate() {
            let slot = MediumSlot::Water(index);
            validate_scalar(water.fluid.density, "water density")?;
            validate_fluid(slot, water.fluid)?;
            if !water.surface_height.is_finite() {
                return Err(AeroSceneError::NonFiniteField {
                    field: "water surface height",
                });
            }
            if !water.depth.is_finite() || water.depth <= 0.0 {
                return Err(AeroSceneError::MissingMediumProperty {
                    medium: slot,
                    property: MediumProperty::Depth,
                });
            }
        }
        for second in 1..self.water.len() {
            for first in 0..second {
                let a = &self.water[first];
                let b = &self.water[second];
                let overlap = a.floor() < b.surface_height && b.floor() < a.surface_height;
                if overlap && a.fluid.density != b.fluid.density {
                    return Err(AeroSceneError::ConflictingMedia {
                        first,
                        second,
                        density_first: a.fluid.density,
                        density_second: b.fluid.density,
                    });
                }
            }
        }

        validate_finite(self.wind.base_velocity, "base wind velocity")?;
        validate_scalar(self.wind.shear.reference_height, "shear reference height")?;
        validate_finite(self.wind.shear.gradient, "shear gradient")?;
        let gradient = self.wind.shear.gradient.length();
        if gradient > MAX_SHEAR_GRADIENT {
            return Err(AeroSceneError::UnboundedShear {
                gradient,
                maximum: MAX_SHEAR_GRADIENT,
            });
        }
        if self.wind.gusts.len() > MAX_GUSTS {
            return Err(AeroSceneError::TooManySources {
                kind: "gust",
                count: self.wind.gusts.len(),
                maximum: MAX_GUSTS,
            });
        }
        for (index, gust) in self.wind.gusts.iter().enumerate() {
            validate_finite(gust.center, "gust center")?;
            validate_finite(gust.direction, "gust direction")?;
            for (value, field) in [
                (gust.amplitude, "gust amplitude"),
                (gust.radius, "gust radius"),
                (gust.start_time, "gust start time"),
                (gust.ramp_time, "gust ramp time"),
                (gust.frequency, "gust frequency"),
                (gust.phase, "gust phase"),
            ] {
                validate_scalar(value, field)?;
            }
            if !gust.end_time.is_finite() && gust.end_time != Real::INFINITY {
                return Err(AeroSceneError::NonFiniteField {
                    field: "gust end time",
                });
            }
            if gust.amplitude.abs() > MAX_GUST_AMPLITUDE {
                return Err(AeroSceneError::UnboundedGustAmplitude {
                    index,
                    amplitude: gust.amplitude,
                    maximum: MAX_GUST_AMPLITUDE,
                });
            }
        }
        validate_finite(self.wind.turbulence.amplitude, "turbulence amplitude")?;
        for (value, field) in [
            (self.wind.turbulence.cell_size, "turbulence cell size"),
            (
                self.wind.turbulence.temporal_frequency,
                "turbulence temporal frequency",
            ),
            (self.ground_effect.influence_height, "ground effect height"),
            (self.ground_effect.lift_gain, "ground effect lift gain"),
            (self.ground_effect.drag_gain, "ground effect drag gain"),
        ] {
            validate_scalar(value, field)?;
        }
        validate_finite(self.ground_effect.plane_point, "ground effect plane point")?;
        validate_finite(self.ground_effect.plane_normal, "ground effect plane normal")?;

        if self.wakes.len() > MAX_WAKES {
            return Err(AeroSceneError::TooManySources {
                kind: "wake",
                count: self.wakes.len(),
                maximum: MAX_WAKES,
            });
        }
        for (source, wake) in self.wakes.iter().enumerate() {
            match wake {
                WakeSource::Fixed(jet) => {
                    validate_jet(*jet, source)?;
                }
                WakeSource::Trailing(emitter) => {
                    if !emitter.radius.is_finite()
                        || !emitter.length.is_finite()
                        || !emitter.speed_scale.is_finite()
                        || !emitter.minimum_speed.is_finite()
                    {
                        return Err(AeroSceneError::NonFiniteField {
                            field: "wake emitter",
                        });
                    }
                    if emitter.radius <= 0.0 || emitter.length <= 0.0 {
                        return Err(AeroSceneError::DegenerateWake {
                            source,
                            reason: "radius and length must be positive",
                        });
                    }
                    if emitter.speed_scale <= 0.0 || emitter.minimum_speed < 0.0 {
                        return Err(AeroSceneError::DegenerateWake {
                            source,
                            reason: "speed scale must be positive and minimum speed non-negative",
                        });
                    }
                }
            }
        }

        if self.bodies.len() > MAX_SCENE_BODIES {
            return Err(AeroSceneError::TooManySources {
                kind: "body",
                count: self.bodies.len(),
                maximum: MAX_SCENE_BODIES,
            });
        }
        for (index, entry) in self.bodies.iter().enumerate() {
            if let Some(MediumChoice::Water(water)) = entry.medium {
                if water >= self.water.len() {
                    return Err(AeroSceneError::UnknownWaterBody { body: index, water });
                }
            }
            if self.bodies[..index]
                .iter()
                .any(|previous| previous.body == entry.body)
            {
                return Err(AeroSceneError::DuplicateBody { body: index });
            }
            validate_config(index, &entry.config)?;
        }
        Ok(())
    }

    /// Compiles the steady composition into one [`WindField`]. Trailing wakes
    /// are not part of it; they depend on live motion and are published per
    /// fixed step by [`Self::step`](AeroScene::step).
    #[must_use]
    pub fn flow(&self) -> WindField {
        let mut field = self.wind.flow().with_ground_effect(self.ground_effect);
        for wake in &self.wakes {
            if let WakeSource::Fixed(jet) = wake {
                field = field.with_slipstream(Slipstream(*jet));
            }
        }
        field
    }

    /// Resolves the medium choice of body `index` into its compiled config
    /// without touching a world.
    ///
    /// # Panics
    ///
    /// Panics when `index` is out of range; callers iterate [`Self::bodies`].
    #[must_use]
    pub fn config_for(&self, index: usize) -> AeroBodyConfig {
        let entry = &self.bodies[index];
        let mut config = entry.config.clone();
        config.model.gravity = self.gravity;
        config.model.air_density = self.air.density;
        match entry.medium {
            None => {}
            Some(MediumChoice::Air) => {
                config.model.water_plane = None;
            }
            Some(MediumChoice::Water(water)) => {
                if let Some(region) = self.water.get(water) {
                    config.model.water_plane = Some(region.plane());
                    config.model.water_density = region.fluid.density;
                }
            }
        }
        config
    }

    /// Validates, then replaces the world's aero registration set, shared flow
    /// field, and gravity with this scene.
    ///
    /// # Errors
    ///
    /// Returns a typed [`AeroSceneError`] before mutating anything. A body that
    /// is missing from `world` is refused with [`AeroSceneError::MissingBody`];
    /// the previous registration set and field are restored if registration
    /// fails for any reason.
    pub fn install(&self, world: &mut PhysicsWorld) -> Result<AeroInstallReport, AeroSceneError> {
        self.validate()?;
        let flow = self.flow();
        let mut compiled = Vec::with_capacity(self.bodies.len());
        for (index, entry) in self.bodies.iter().enumerate() {
            if !world.bodies.contains(entry.body) {
                return Err(AeroSceneError::MissingBody { body: index });
            }
            compiled.push((entry.body, self.config_for(index)));
        }
        let previous_bodies = world.aero_bodies.clone();
        let previous_field = world.aero_field().clone();
        let previous_gravity = world.config.gravity;
        world.config.gravity = self.gravity;
        world.set_aero_field(flow);
        for entry in &previous_bodies {
            world.unregister_aero_body(entry.body);
        }
        for (index, (body, config)) in compiled.into_iter().enumerate() {
            if world.register_aero_body(body, config).is_err() {
                world.aero_bodies = previous_bodies;
                world.set_aero_field(previous_field);
                world.config.gravity = previous_gravity;
                return Err(AeroSceneError::MissingBody { body: index });
            }
        }
        Ok(self.report())
    }

    /// Describes what [`Self::install`] registered without touching a world.
    #[must_use]
    pub fn report(&self) -> AeroInstallReport {
        let mut report = AeroInstallReport {
            bodies: self.bodies.len(),
            water_regions: self.water.len(),
            ..AeroInstallReport::default()
        };
        for index in 0..self.bodies.len() {
            let config = &self.bodies[index].config;
            report.panels += config.surfaces.len();
            report.thrusters += config.thrusters.len();
            report.buoyancy += config.buoyancy.len();
        }
        for wake in &self.wakes {
            match wake {
                WakeSource::Fixed(_) => report.fixed_wakes += 1,
                WakeSource::Trailing(_) => report.trailing_wakes += 1,
            }
        }
        report
    }

    /// Publishes every trailing emitter for the current world poses.
    #[must_use]
    pub fn trailing_wakes(&self, world: &PhysicsWorld) -> Vec<Slipstream> {
        let mut wakes = Vec::new();
        for wake in &self.wakes {
            let WakeSource::Trailing(emitter) = wake else {
                continue;
            };
            let (Some(position), Some(velocity)) = (
                world.bodies.position(emitter.body),
                world.bodies.linear_velocity(emitter.body),
            ) else {
                continue;
            };
            if let Some(jet) = emitter.jet(position, velocity) {
                wakes.push(jet);
            }
        }
        wakes
    }
}

fn validate_finite(value: Vec3, field: &'static str) -> Result<(), AeroSceneError> {
    validate_scalar(value.x, field)?;
    validate_scalar(value.y, field)?;
    validate_scalar(value.z, field)
}

fn validate_scalar(value: Real, field: &'static str) -> Result<(), AeroSceneError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(AeroSceneError::NonFiniteField { field })
    }
}

fn validate_fluid(slot: MediumSlot, fluid: FluidProperties) -> Result<(), AeroSceneError> {
    if !fluid.density.is_finite() || fluid.density <= 0.0 {
        return Err(AeroSceneError::MissingMediumProperty {
            medium: slot,
            property: MediumProperty::Density,
        });
    }
    if !fluid.kinematic_viscosity.is_finite() || fluid.kinematic_viscosity <= 0.0 {
        return Err(AeroSceneError::MissingMediumProperty {
            medium: slot,
            property: MediumProperty::Viscosity,
        });
    }
    Ok(())
}

fn validate_jet(jet: FlowJet, source: usize) -> Result<(), AeroSceneError> {
    for (value, field) in [
        (jet.radius, "wake radius"),
        (jet.length, "wake length"),
        (jet.speed, "wake speed"),
        (jet.edge_exponent, "wake edge exponent"),
    ] {
        validate_scalar(value, field)?;
    }
    validate_finite(jet.origin, "wake origin")?;
    validate_finite(jet.direction, "wake direction")?;
    if jet.direction.length() <= 1.0e-6 {
        return Err(AeroSceneError::ZeroLengthWakeAxis { source });
    }
    if jet.length <= 1.0e-6 {
        return Err(AeroSceneError::ZeroLengthWakeAxis { source });
    }
    if jet.radius <= 0.0 {
        return Err(AeroSceneError::DegenerateWake {
            source,
            reason: "wake radius must be positive",
        });
    }
    if jet.speed.abs() > MAX_WAKE_SPEED {
        return Err(AeroSceneError::DegenerateWake {
            source,
            reason: "wake speed exceeds the authored bound",
        });
    }
    Ok(())
}

fn validate_config(index: usize, config: &AeroBodyConfig) -> Result<(), AeroSceneError> {
    let reject = |field| AeroSceneError::NonFiniteConfig { body: index, field };
    let model = &config.model;
    for (value, field) in [
        (model.air_density, "air density"),
        (model.water_density, "water density"),
        (model.gravity.x, "gravity"),
        (model.gravity.y, "gravity"),
        (model.gravity.z, "gravity"),
    ] {
        if !value.is_finite() {
            return Err(reject(field));
        }
    }
    if let Some(plane) = model.water_plane {
        if !plane.point.is_finite() {
            return Err(reject("water plane point"));
        }
        if !plane.normal.is_finite() {
            return Err(reject("water plane normal"));
        }
        if !plane.density.is_finite() {
            return Err(reject("water plane density"));
        }
    }
    if let Some(added) = model.added_mass {
        if !added.volume.is_finite()
            || !added.linear_coefficients.is_finite()
            || !added.angular_coefficients.is_finite()
            || !added.reference_radius.is_finite()
        {
            return Err(reject("added mass"));
        }
    }
    if let Some(magnus) = model.magnus {
        if !magnus.coefficient.is_finite()
            || !magnus.reference_area.is_finite()
            || !magnus.effective_radius.is_finite()
        {
            return Err(reject("magnus"));
        }
    }
    for surface in &config.surfaces {
        if !surface.local_position.is_finite()
            || !surface.local_normal.is_finite()
            || !surface.local_chord.is_finite()
            || !surface.local_span.is_finite()
        {
            return Err(reject("surface pose"));
        }
        if !surface.area.is_finite()
            || !surface.chord_length.is_finite()
            || !surface.immersion_depth.is_finite()
            || !surface.drag_normal.is_finite()
            || !surface.drag_chord.is_finite()
            || !surface.drag_span.is_finite()
        {
            return Err(reject("surface coefficients"));
        }
        let curve = &surface.lift_curve;
        if !curve.lift_slope.is_finite()
            || !curve.stall_angle.is_finite()
            || !curve.stall_blend.is_finite()
            || !curve.post_stall_slope.is_finite()
            || !curve.maximum_lift.is_finite()
        {
            return Err(reject("lift curve"));
        }
        if let Some(control) = surface.control {
            if !control.deflection.is_finite()
                || !control.maximum_deflection.is_finite()
                || !control.effectiveness.is_finite()
            {
                return Err(reject("control surface"));
            }
        }
    }
    for thruster in &config.thrusters {
        if !thruster.local_position.is_finite()
            || !thruster.local_direction.is_finite()
            || !thruster.thrust.is_finite()
            || !thruster.reaction_torque_coefficient.is_finite()
            || !thruster.spin_direction.is_finite()
        {
            return Err(reject("thruster"));
        }
        if let Some(jet) = thruster.slipstream {
            if !jet.origin.is_finite()
                || !jet.direction.is_finite()
                || !jet.radius.is_finite()
                || !jet.length.is_finite()
                || !jet.speed.is_finite()
            {
                return Err(reject("thruster slipstream"));
            }
        }
    }
    for volume in &config.buoyancy {
        if !volume.local_center.is_finite()
            || !volume.local_half_extents.is_finite()
            || !volume.volume.is_finite()
        {
            return Err(reject("buoyancy volume"));
        }
    }
    Ok(())
}
