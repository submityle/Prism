//! `Module` / `Force` / `DataInterface` plugin system (design §8).
//!
//! An authored particle system is assembled from small, composable plugins.
//! Following production stacks (Unreal `Niagara`, Unity `VFX Graph`,
//! `PopcornFX`), Ember splits those plugins into two contracts:
//!
//! * an [`EmberModule`] contributes a step of per-particle behaviour to one
//!   simulation [`StageKind`] (spawn, initialise, force, collide, constrain,
//!   age, or emit an event), declaring which attribute channels it needs and
//!   which `GPU` resources it binds; and
//! * a [`DataInterface`] exposes an external data source (a mesh, a texture, a
//!   `SDF`/`VDB` volume, the depth buffer, an audio spectrum, ...) as a set of
//!   `sample_*` functions the modules can call from generated shader code.
//!
//! This module owns the plugin contracts, built-in registries, and the
//! deterministic source assembly context used by the graph compiler. Generated
//! function bodies are kept separate from entry-point fragments so helpers and
//! kernels can be emitted once even when a module is reused by several stages.
//!
//! The [`StageKind`] defined here is the *plugin-level* categorisation from
//! design §8; it is a coarser, authoring-facing grouping than the compiled
//! iteration domains in [`super::stages`] and the compiled stage graph in
//! [`super::graph`], and [`StageKind::default_domain`] maps each plugin stage to
//! the [`IterationDomain`] its kernels dispatch under.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::attributes::{AttributeAccess, AttributeFormat, AttributeSemantic, AttributeUsage};
use super::events::{EventKind, EventPayload};
use super::raytrace::{RayCollisionQuery, RayHit};
use super::{IterationDomain, Vec3, EPS_LEN_SQ};

/// Structured validation failure for the event and ray-trace module inputs.
///
/// The module registry is intentionally independent from a particular GPU
/// backend, so malformed scene results and event records are rejected at the
/// contract boundary instead of being turned into a guessed zero or a fake
/// collision.  The WGSL ABI below carries the same fields in structure-of-
/// arrays form for coalesced particle access.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModuleContractError {
    /// The selected module does not consume an event input record.
    NotAnEventModule,
    /// The event payload kind does not match the selected event module.
    EventKindMismatch {
        expected: EventKind,
        actual: EventKind,
    },
    /// A required collision result was not supplied.
    MissingCollisionHit,
    /// A collision result was supplied to an event that cannot consume it.
    UnexpectedCollisionHit,
    /// The collision distance is not finite or is negative.
    InvalidCollisionDistance,
    /// The collision normal is non-finite or degenerate.
    InvalidCollisionNormal,
    /// A required condition record was not supplied.
    MissingConditionInput,
    /// A condition record was supplied to an event that cannot consume it.
    UnexpectedConditionInput,
    /// A condition scalar is non-finite.
    InvalidConditionScalar,
    /// An event position or velocity contains a non-finite component.
    InvalidEventVector,
    /// An event age is non-finite or negative.
    InvalidEventAge,
    /// A hit was returned for a query that cannot run.
    HitForInactiveRayQuery,
    /// A hit lies outside the ray query's declared range.
    HitOutsideRayQueryRange,
    /// A ray query contains a non-finite scalar or vector.
    InvalidRayQuery,
}

/// The explicit collision result consumed by event modules.
///
/// `Miss` is a first-class result.  A hit always carries its distance and
/// geometric normal; there is no implicit zero-distance or zero-normal
/// fallback.  The layout used by generated WGSL is exposed by the
/// `event_input_collision_*` resources below.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParticleCollisionInput {
    /// The query completed without a surface hit.
    Miss,
    /// The query hit a surface and returned its complete collision payload.
    Hit {
        /// Distance along the normalized query ray.
        distance: f32,
        /// Geometric surface normal at the hit point.
        normal: Vec3,
        /// Material slot selected by the scene query.
        material_slot: u32,
        /// Whether the query exited geometry through a back face.
        back_face: bool,
    },
}

impl ParticleCollisionInput {
    /// Converts the shared ray-trace hit type into the module input contract.
    #[must_use]
    pub const fn from_ray_hit(hit: RayHit) -> Self {
        Self::Hit {
            distance: hit.distance,
            normal: hit.normal,
            material_slot: hit.material_slot,
            back_face: hit.back_face,
        }
    }

    /// Whether this record represents a surface hit.
    #[must_use]
    pub const fn is_hit(self) -> bool {
        matches!(self, Self::Hit { .. })
    }

    /// Validates all fields that are meaningful for the selected result.
    pub fn validate(self) -> Result<(), ModuleContractError> {
        let Self::Hit {
            distance, normal, ..
        } = self
        else {
            return Ok(());
        };
        if !distance.is_finite() || distance < 0.0 {
            return Err(ModuleContractError::InvalidCollisionDistance);
        }
        if !vec3_is_finite(normal) || normal.length_squared() <= EPS_LEN_SQ {
            return Err(ModuleContractError::InvalidCollisionNormal);
        }
        Ok(())
    }

    /// Returns the shared hit value when this record is a hit.
    #[must_use]
    pub const fn as_ray_hit(self) -> Option<RayHit> {
        match self {
            Self::Miss => None,
            Self::Hit {
                distance,
                normal,
                material_slot,
                back_face,
            } => Some(RayHit {
                distance,
                normal,
                material_slot,
                back_face,
            }),
        }
    }
}

/// A condition sample supplied to [`BuiltinModule::EmitOnCondition`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleConditionInput {
    /// Result of the authored predicate after its data-interface evaluation.
    pub passed: bool,
    /// The scalar value used by the predicate.
    pub value: f32,
    /// The authored comparison threshold.
    pub threshold: f32,
}

impl ParticleConditionInput {
    /// Validates the scalar portion of the condition contract.
    pub fn validate(self) -> Result<(), ModuleContractError> {
        if self.value.is_finite() && self.threshold.is_finite() {
            Ok(())
        } else {
            Err(ModuleContractError::InvalidConditionScalar)
        }
    }
}

/// Complete input record for one event module invocation.
///
/// The event payload is kept separate from collision and condition inputs so a
/// consumer can select only the data it needs while retaining an explicit
/// presence/absence state.  `payload.kind` is the authoritative event kind;
/// the selected built-in module validates that kind before code generation or
/// CPU reference evaluation consumes the record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleEventInput {
    /// Originator attributes inherited by the spawned child.
    pub payload: EventPayload,
    /// Collision result associated with this event, or [`Miss`](ParticleCollisionInput::Miss).
    pub collision: ParticleCollisionInput,
    /// Condition data for a condition event, or `None` for other event kinds.
    pub condition: Option<ParticleConditionInput>,
}

impl ParticleEventInput {
    /// Validates the common payload fields without selecting a module.
    pub fn validate(&self) -> Result<(), ModuleContractError> {
        if !vec3_is_finite(self.payload.position) || !vec3_is_finite(self.payload.velocity) {
            return Err(ModuleContractError::InvalidEventVector);
        }
        if !self.payload.age.is_finite() || self.payload.age < 0.0 {
            return Err(ModuleContractError::InvalidEventAge);
        }
        self.collision.validate()?;
        if let Some(condition) = self.condition {
            condition.validate()?;
        }
        Ok(())
    }
}

/// The ray query and its resolved result as handed to `CollisionRaytrace`.
///
/// The query is retained alongside the result so a CPU reference or a scene
/// provider can prove that a hit belongs to the requested motion segment.  A
/// backend must not manufacture a hit for an inactive query or report a hit
/// beyond `max_distance`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleRaytraceInput {
    /// Motion ray submitted to the scene query service.
    pub query: RayCollisionQuery,
    /// Explicit hit/miss result returned by that service.
    pub result: ParticleCollisionInput,
}

impl ParticleRaytraceInput {
    /// Validates query and result consistency.
    pub fn validate(&self) -> Result<(), ModuleContractError> {
        if !vec3_is_finite(self.query.origin)
            || !vec3_is_finite(self.query.direction)
            || !self.query.max_distance.is_finite()
            || !self.query.radius.is_finite()
            || self.query.max_distance < 0.0
            || self.query.radius < 0.0
        {
            return Err(ModuleContractError::InvalidRayQuery);
        }
        self.result.validate()?;
        if let ParticleCollisionInput::Hit { distance, .. } = self.result {
            if !self.query.is_active() {
                return Err(ModuleContractError::HitForInactiveRayQuery);
            }
            if distance > self.query.max_distance {
                return Err(ModuleContractError::HitOutsideRayQueryRange);
            }
        }
        Ok(())
    }
}

#[inline]
fn vec3_is_finite(value: Vec3) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite()
}

/// The plugin-level simulation stage a [`EmberModule`] contributes to
/// (design §8.1).
///
/// This is the authoring-facing grouping that decides *when* in the per-frame
/// pipeline a module runs. It is intentionally coarser than the compiled
/// iteration domains in [`super::stages`]; use [`StageKind::default_domain`] to
/// recover the [`IterationDomain`] a stage dispatches under.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum StageKind {
    /// Spawns new particles into free pool slots (rate / burst / distribution).
    Emit,
    /// Initialises freshly spawned particles (set / random-range / inherit).
    Init,
    /// A generic per-particle update step (integration and bookkeeping).
    Update,
    /// Accumulates a force into velocity (gravity, drag, attractors, ...).
    Force,
    /// Resolves collisions against planes, depth, `SDF` volumes, or rays.
    Collision,
    /// Solves a position constraint batch (`XPBD` distance / bend / volume).
    Constraint,
    /// Ages particles and applies over-life curves; kills the expired.
    Lifecycle,
    /// Emits events that can spawn into other emitters (death / collision /
    /// spawn / condition).
    Event,
}

impl StageKind {
    /// Every stage kind in stable declaration order.
    pub const ALL: [StageKind; 8] = [
        StageKind::Emit,
        StageKind::Init,
        StageKind::Update,
        StageKind::Force,
        StageKind::Collision,
        StageKind::Constraint,
        StageKind::Lifecycle,
        StageKind::Event,
    ];

    /// The stable ordinal used for serialisation and registry indexing.
    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self as u32
    }

    /// Reconstructs a stage kind from its [`StageKind::ordinal`]; returns `None`
    /// for an out-of-range value so the mapping round-trips exactly.
    #[must_use]
    pub const fn from_ordinal(value: u32) -> Option<StageKind> {
        let index = value as usize;
        if index < Self::ALL.len() {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    /// The [`IterationDomain`] this plugin stage dispatches under (design §7).
    ///
    /// Emission, initialisation, forces, collisions, and lifecycle all run one
    /// invocation per live particle. Constraint solving runs per constraint
    /// batch, and event stages run per buffered event.
    #[must_use]
    pub const fn default_domain(self) -> IterationDomain {
        match self {
            StageKind::Emit
            | StageKind::Init
            | StageKind::Update
            | StageKind::Force
            | StageKind::Collision
            | StageKind::Lifecycle => IterationDomain::PerParticle,
            StageKind::Constraint => IterationDomain::PerConstraint,
            StageKind::Event => IterationDomain::PerEvent,
        }
    }
}

/// The kind of `GPU` resource a plugin declares (design §8.1).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ResourceKind {
    /// A small constant block of parameters (a `WGSL` `uniform`).
    Uniform,
    /// A one-dimensional look-up table sampled by normalised age (`LUT`).
    Curve,
    /// A two-dimensional texture (depth buffer, scene normals, 2D fields).
    Texture2d,
    /// A two-dimensional depth texture sampled as a scalar depth value.
    DepthTexture2d,
    /// A three-dimensional texture (vector fields, density, `SDF` volumes).
    Texture3d,
    /// A shader storage buffer (meshes, point caches, acceleration structures).
    StorageBuffer,
}

/// Whether a plugin binds a resource read-only or read-write (design §8.1).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ResourceAccess {
    /// The resource is only read by generated code.
    ReadOnly,
    /// The resource is both read and written by generated code.
    ReadWrite,
}

/// A single `GPU` resource declaration: a named binding slot, its kind, its
/// access, the element/texel format its samples produce, and the
/// `group`/`binding` slot it occupies (design §8.1).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ResourceDecl {
    /// The `WGSL` identifier the binding is exposed under.
    pub name: &'static str,
    /// The resource kind (uniform / curve / texture / buffer).
    pub kind: ResourceKind,
    /// Whether generated code writes the resource.
    pub access: ResourceAccess,
    /// The element or texel format a sample of the resource yields.
    pub format: AttributeFormat,
    /// The `WGSL` bind-group index.
    pub group: u32,
    /// The `WGSL` binding index within the group.
    pub binding: u32,
}

impl ResourceDecl {
    /// A fully specified resource declaration.
    #[must_use]
    pub const fn new(
        name: &'static str,
        kind: ResourceKind,
        access: ResourceAccess,
        format: AttributeFormat,
        group: u32,
        binding: u32,
    ) -> Self {
        Self {
            name,
            kind,
            access,
            format,
            group,
            binding,
        }
    }

    /// A read-only uniform parameter block, sampled as a four-lane vector.
    #[must_use]
    pub const fn uniform(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::Uniform,
            ResourceAccess::ReadOnly,
            AttributeFormat::Vec4,
            group,
            binding,
        )
    }

    /// A read-only over-life curve look-up table, sampled as a four-lane vector.
    #[must_use]
    pub const fn curve(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::Curve,
            ResourceAccess::ReadOnly,
            AttributeFormat::Vec4,
            group,
            binding,
        )
    }

    /// A read-only two-dimensional texture, sampled as a four-lane vector.
    #[must_use]
    pub const fn texture2d(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::Texture2d,
            ResourceAccess::ReadOnly,
            AttributeFormat::Vec4,
            group,
            binding,
        )
    }

    /// A read-only two-dimensional depth texture sampled as a scalar value.
    #[must_use]
    pub const fn depth_texture2d(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::DepthTexture2d,
            ResourceAccess::ReadOnly,
            AttributeFormat::F32,
            group,
            binding,
        )
    }

    /// A read-only three-dimensional texture, sampled as a four-lane vector.
    #[must_use]
    pub const fn texture3d(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::Texture3d,
            ResourceAccess::ReadOnly,
            AttributeFormat::Vec4,
            group,
            binding,
        )
    }

    /// A read-only shader storage buffer, addressed as raw 32-bit words.
    #[must_use]
    pub const fn buffer(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::StorageBuffer,
            ResourceAccess::ReadOnly,
            AttributeFormat::U32,
            group,
            binding,
        )
    }

    /// A read-write shader storage buffer, addressed as raw 32-bit words.
    #[must_use]
    pub const fn storage_rw(name: &'static str, group: u32, binding: u32) -> Self {
        Self::new(
            name,
            ResourceKind::StorageBuffer,
            ResourceAccess::ReadWrite,
            AttributeFormat::U32,
            group,
            binding,
        )
    }

    /// Whether generated code writes this resource.
    #[must_use]
    pub const fn is_writable(self) -> bool {
        matches!(self.access, ResourceAccess::ReadWrite)
    }
}

/// Host-side value type used by the typed particle parameter ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterType {
    /// IEEE-754 32-bit floating-point scalar.
    F32,
    /// Unsigned 32-bit integer scalar.
    U32,
    /// Signed 32-bit integer scalar.
    I32,
    /// Two-lane floating-point vector.
    Vec2,
    /// Three-lane floating-point vector (16-byte uniform alignment).
    Vec3,
    /// Four-lane floating-point vector.
    Vec4,
}

impl ParameterType {
    /// WGSL spelling for this parameter type.
    #[must_use]
    pub const fn wgsl(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::Vec2 => "vec2<f32>",
            Self::Vec3 => "vec3<f32>",
            Self::Vec4 => "vec4<f32>",
        }
    }

    /// Required WGSL uniform alignment.
    #[must_use]
    pub const fn alignment(self) -> u32 {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::Vec2 => 8,
            Self::Vec3 | Self::Vec4 => 16,
        }
    }

    /// Payload byte count, excluding padding before the next field.
    #[must_use]
    pub const fn size(self) -> u32 {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::Vec2 => 8,
            Self::Vec3 => 12,
            Self::Vec4 => 16,
        }
    }
}

/// Typed parameter default. Integer and float lanes are kept distinct so an
/// authored `u32` cannot silently be reinterpreted as a float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParameterValue {
    /// One floating-point value.
    F32(f32),
    /// One unsigned integer value.
    U32(u32),
    /// One signed integer value.
    I32(i32),
    /// Two floating-point values.
    Vec2([f32; 2]),
    /// Three floating-point values.
    Vec3([f32; 3]),
    /// Four floating-point values.
    Vec4([f32; 4]),
}

impl ParameterValue {
    /// Type carried by this value.
    #[must_use]
    pub const fn parameter_type(self) -> ParameterType {
        match self {
            Self::F32(_) => ParameterType::F32,
            Self::U32(_) => ParameterType::U32,
            Self::I32(_) => ParameterType::I32,
            Self::Vec2(_) => ParameterType::Vec2,
            Self::Vec3(_) => ParameterType::Vec3,
            Self::Vec4(_) => ParameterType::Vec4,
        }
    }
}

/// One named field in a module or data-interface parameter block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterField {
    /// Stable WGSL member identifier.
    pub name: &'static str,
    /// Exact host/WGSL value type.
    pub ty: ParameterType,
    /// Default value used for a newly created parameter asset.
    pub default: ParameterValue,
}

impl ParameterField {
    /// Declares a field and its default. The compiler rejects mismatched types.
    #[must_use]
    pub const fn new(name: &'static str, ty: ParameterType, default: ParameterValue) -> Self {
        Self { name, ty, default }
    }
}

/// Typed schema attached to one uniform resource binding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParameterBlockDecl {
    /// Resource name used by the WGSL binding and runtime binding table.
    pub resource: &'static str,
    /// Ordered fields; order is ABI-significant.
    pub fields: &'static [ParameterField],
}

impl ParameterBlockDecl {
    /// Creates a typed schema for one uniform binding.
    #[must_use]
    pub const fn new(resource: &'static str, fields: &'static [ParameterField]) -> Self {
        Self { resource, fields }
    }
}

/// The minimal `WESL` code-generation context a plugin emits into (design §8.1).
///
/// It is deliberately not a shader compiler: it only accumulates inline source
/// fragments in emission order and records the set of resource bindings the
/// assembled kernel needs, de-duplicating repeated declarations by name. The
/// backend consumes the fragments and bindings to build the final `WESL`
/// module; tests assert on the accumulated strings without touching a `GPU`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CodegenCtx {
    fragments: Vec<String>,
    functions: Vec<(String, String)>,
    bindings: Vec<ResourceDecl>,
}

impl CodegenCtx {
    /// An empty context with no fragments and no bindings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether nothing has been emitted yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fragments.is_empty() && self.functions.is_empty() && self.bindings.is_empty()
    }

    /// Appends an inline source fragment in emission order.
    pub fn push_fragment(&mut self, code: impl Into<String>) {
        self.fragments.push(code.into());
    }

    /// Adds one named function definition, de-duplicating repeated emissions.
    ///
    /// A repeated name with different source is rejected by returning `false`;
    /// callers must not silently assemble two incompatible definitions.
    pub fn push_function(&mut self, name: impl Into<String>, code: impl Into<String>) -> bool {
        let name = name.into();
        let code = code.into();
        if let Some((_, existing)) = self
            .functions
            .iter()
            .find(|(existing_name, _)| existing_name == &name)
        {
            return existing == &code;
        }
        self.functions.push((name, code));
        true
    }

    /// Records a resource binding, de-duplicating by [`ResourceDecl::name`].
    ///
    /// Returns `true` if the binding was newly added, or `false` if a binding
    /// with the same name was already declared (so plugins that share a data
    /// source declare it only once in the assembled kernel).
    pub fn declare_binding(&mut self, decl: ResourceDecl) -> bool {
        if self
            .bindings
            .iter()
            .any(|existing| existing.name == decl.name)
        {
            return false;
        }
        self.bindings.push(decl);
        true
    }

    /// The accumulated source fragments in emission order.
    #[must_use]
    pub fn fragments(&self) -> &[String] {
        &self.fragments
    }

    /// The de-duplicated resource bindings the assembled kernel needs.
    #[must_use]
    pub fn bindings(&self) -> &[ResourceDecl] {
        &self.bindings
    }

    /// The named function definitions in emission order.
    #[must_use]
    pub fn functions(&self) -> impl Iterator<Item = &str> {
        self.functions.iter().map(|(_, source)| source.as_str())
    }

    /// The number of accumulated fragments.
    #[must_use]
    pub fn fragment_count(&self) -> usize {
        self.fragments.len()
    }

    /// The number of distinct bindings.
    #[must_use]
    pub fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    /// The fragments joined into a single newline-separated source string.
    #[must_use]
    pub fn assembled_source(&self) -> String {
        let mut out = String::new();
        for source in self.functions() {
            out.push_str(source);
            out.push('\n');
        }
        for (index, fragment) in self.fragments.iter().enumerate() {
            if index > 0 || !out.is_empty() {
                out.push('\n');
            }
            out.push_str(fragment);
        }
        out
    }
}

/// The unified plugin contract every module implements (design §8.1).
///
/// A module reports the stage it runs in, the attribute channels it touches
/// (so the layout planner in [`super::attributes`] allocates them on demand),
/// the `GPU` resources it binds, and a hook that emits its inline `WESL` into a
/// [`CodegenCtx`].
pub trait EmberModule {
    /// The simulation stage this module contributes to.
    fn stage(&self) -> StageKind;
    /// The attribute channels this module reads or writes (allocated on demand).
    fn required_attributes(&self) -> &[AttributeSemantic];
    /// Returns the exact read/previous-read/write contract for this module.
    /// Custom modules may override this when their generated source uses a
    /// channel in a more specific way than the legacy required-attribute list.
    fn attribute_accesses(&self) -> Vec<AttributeUsage> {
        self.required_attributes()
            .iter()
            .copied()
            .map(|semantic| {
                AttributeUsage::new(
                    semantic,
                    semantic.default_format().unwrap_or(AttributeFormat::F32),
                    AttributeAccess::WRITE,
                )
            })
            .collect()
    }
    /// The `GPU` resources this module binds.
    fn resources(&self) -> &[ResourceDecl];
    /// Typed schemas for every uniform in [`EmberModule::resources`].
    fn parameter_blocks(&self) -> &[ParameterBlockDecl] {
        &[]
    }
    /// Emits this module's inline `WESL` fragment and binding declarations.
    fn emit_wesl(&self, ctx: &mut CodegenCtx);

    /// Emits reusable helper and kernel function definitions.
    fn emit_wesl_functions(&self, _ctx: &mut CodegenCtx) {}
}

/// A data source exposed to modules as callable `sample_*` functions
/// (design §8.1, §8.3).
pub trait DataInterface {
    /// The `GPU` resources this interface binds.
    fn bindings(&self) -> &[ResourceDecl];
    /// Typed schemas for uniform bindings exposed by this interface.
    fn parameter_blocks(&self) -> &[ParameterBlockDecl] {
        &[]
    }
    /// Emits the `sample_*` function declarations and binding declarations this
    /// interface provides into a [`CodegenCtx`].
    fn emit_wesl_functions(&self, ctx: &mut CodegenCtx);
}

// --- Built-in module metadata tables (design §8.2) -------------------------

/// The immutable metadata backing one [`BuiltinModule`].
struct ModuleMeta {
    stage: StageKind,
    attributes: &'static [AttributeSemantic],
    resources: &'static [ResourceDecl],
    kernel: &'static str,
}

const A_SPAWN_BASE: &[AttributeSemantic] = &[
    AttributeSemantic::Alive,
    AttributeSemantic::ParticleId,
    AttributeSemantic::Age,
    AttributeSemantic::Lifetime,
];
const A_SPAWN_SHAPED: &[AttributeSemantic] = &[
    AttributeSemantic::Position,
    AttributeSemantic::Alive,
    AttributeSemantic::ParticleId,
    AttributeSemantic::Age,
    AttributeSemantic::Lifetime,
];
const A_POSITION: &[AttributeSemantic] = &[AttributeSemantic::Position];
const A_VELOCITY: &[AttributeSemantic] = &[AttributeSemantic::Velocity];
const A_POS_VEL: &[AttributeSemantic] = &[AttributeSemantic::Position, AttributeSemantic::Velocity];
const A_COLOR: &[AttributeSemantic] = &[AttributeSemantic::Color];
const A_SIZE: &[AttributeSemantic] = &[AttributeSemantic::Size];
const A_ROTATION: &[AttributeSemantic] = &[AttributeSemantic::Rotation];
const A_LIFETIME_AGE: &[AttributeSemantic] = &[AttributeSemantic::Lifetime, AttributeSemantic::Age];
const A_AGEKILL: &[AttributeSemantic] = &[
    AttributeSemantic::Age,
    AttributeSemantic::Lifetime,
    AttributeSemantic::Alive,
];
const A_COLOR_LIFE: &[AttributeSemantic] = &[
    AttributeSemantic::Age,
    AttributeSemantic::Lifetime,
    AttributeSemantic::Color,
];
const A_SIZE_LIFE: &[AttributeSemantic] = &[
    AttributeSemantic::Age,
    AttributeSemantic::Lifetime,
    AttributeSemantic::Size,
];
const A_VEL_LIFE: &[AttributeSemantic] = &[
    AttributeSemantic::Age,
    AttributeSemantic::Lifetime,
    AttributeSemantic::Velocity,
];
const A_EVENT_INPUT: &[AttributeSemantic] = &[];

const R_EMPTY: &[ResourceDecl] = &[];
const R_GRAVITY: &[ResourceDecl] = &[ResourceDecl::uniform("gravity", 2, 0)];
const R_DRAG: &[ResourceDecl] = &[ResourceDecl::uniform("drag", 2, 0)];
const R_VORTEX: &[ResourceDecl] = &[ResourceDecl::uniform("vortex", 2, 0)];
const R_POINT_ATTRACTOR: &[ResourceDecl] = &[ResourceDecl::uniform("point_attractor", 2, 0)];
const R_LINE_ATTRACTOR: &[ResourceDecl] = &[ResourceDecl::uniform("line_attractor", 2, 0)];
const R_CURL_NOISE: &[ResourceDecl] = &[ResourceDecl::uniform("curl_noise", 2, 0)];
const R_WIND: &[ResourceDecl] = &[ResourceDecl::uniform("wind", 2, 0)];
const R_VECTOR_FIELD: &[ResourceDecl] = &[
    ResourceDecl::texture3d("vector_field", 2, 0),
    ResourceDecl::uniform("vector_field_params", 2, 1),
];
const R_COLLISION_PLANE: &[ResourceDecl] = &[ResourceDecl::uniform("collision_plane", 2, 0)];
const R_DEPTH: &[ResourceDecl] = &[
    ResourceDecl::depth_texture2d("depth_buffer", 2, 0),
    ResourceDecl::uniform("depth_params", 2, 1),
];
const R_COLLISION_SDF: &[ResourceDecl] = &[
    ResourceDecl::texture3d("collision_sdf", 2, 0),
    ResourceDecl::uniform("collision_sdf_origin", 2, 1),
    ResourceDecl::uniform("collision_sdf_extent", 2, 2),
];
const R_RAYTRACE: &[ResourceDecl] = &[
    ResourceDecl::buffer("collision_raytrace_hit", 2, 0),
    ResourceDecl::new(
        "collision_raytrace_distance",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::F32,
        2,
        1,
    ),
    ResourceDecl::new(
        "collision_raytrace_normal",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        2,
        2,
    ),
    ResourceDecl::buffer("collision_raytrace_material", 2, 3),
    ResourceDecl::buffer("collision_raytrace_back_face", 2, 4),
];
const R_BOUNCE: &[ResourceDecl] = &[ResourceDecl::uniform("bounce_params", 2, 0)];
const R_COLOR_CURVE: &[ResourceDecl] = &[ResourceDecl::curve("color_over_life", 2, 0)];
const R_SIZE_CURVE: &[ResourceDecl] = &[ResourceDecl::curve("size_over_life", 2, 0)];
const R_VEL_CURVE: &[ResourceDecl] = &[ResourceDecl::curve("velocity_over_life", 2, 0)];
const R_RANDOM_RANGE: &[ResourceDecl] = &[ResourceDecl::uniform("random_range", 2, 0)];
const R_SPAWN_RATE: &[ResourceDecl] = &[ResourceDecl::uniform("spawn_rate", 2, 0)];
const R_SPAWN_BURST: &[ResourceDecl] = &[ResourceDecl::uniform("spawn_burst", 2, 0)];
const R_SPAWN_SHAPE: &[ResourceDecl] = &[ResourceDecl::uniform("spawn_shape", 2, 0)];
const R_SPAWN_MESH: &[ResourceDecl] = &[
    ResourceDecl::new(
        "spawn_mesh_vertices",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        2,
        0,
    ),
    ResourceDecl::buffer("spawn_mesh_indices", 2, 1),
    ResourceDecl::uniform("spawn_mesh_params", 2, 2),
];
const R_SPAWN_SKELETON: &[ResourceDecl] = &[
    ResourceDecl::new(
        "spawn_skeleton_vertices",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        2,
        0,
    ),
    ResourceDecl::buffer("spawn_skeleton_indices", 2, 1),
    ResourceDecl::uniform("spawn_skeleton_params", 2, 2),
];
const R_SPAWN_SDF: &[ResourceDecl] = &[
    ResourceDecl::texture3d("spawn_sdf", 2, 0),
    ResourceDecl::uniform("spawn_sdf_origin", 2, 1),
    ResourceDecl::uniform("spawn_sdf_extent", 2, 2),
];
const R_SET_POSITION: &[ResourceDecl] = &[ResourceDecl::uniform("set_position", 2, 0)];
const R_SET_VELOCITY: &[ResourceDecl] = &[ResourceDecl::uniform("set_velocity", 2, 0)];
const R_SET_COLOR: &[ResourceDecl] = &[ResourceDecl::uniform("set_color", 2, 0)];
const R_SET_SIZE: &[ResourceDecl] = &[ResourceDecl::uniform("set_size", 2, 0)];
const R_SET_ROTATION: &[ResourceDecl] = &[ResourceDecl::uniform("set_rotation", 2, 0)];
const R_EMITTER_VELOCITY: &[ResourceDecl] = &[ResourceDecl::uniform("emitter_velocity", 2, 0)];
const R_LIFETIME_PARAMS: &[ResourceDecl] = &[ResourceDecl::uniform("lifetime_params", 2, 0)];
const R_CONSTRAINT_PARAMS: &[ResourceDecl] = &[ResourceDecl::uniform("constraint_params", 2, 0)];
const R_EVENT_OUTPUT: &[ResourceDecl] = &[
    ResourceDecl::buffer("event_input_kind", 2, 0),
    ResourceDecl::buffer("event_input_origin", 2, 1),
    ResourceDecl::new(
        "event_input_position",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        2,
        2,
    ),
    ResourceDecl::new(
        "event_input_velocity",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        2,
        3,
    ),
    ResourceDecl::new(
        "event_input_age",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::F32,
        2,
        4,
    ),
    ResourceDecl::buffer("event_input_collision_hit", 2, 5),
    ResourceDecl::new(
        "event_input_collision_distance",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::F32,
        2,
        6,
    ),
    ResourceDecl::new(
        "event_input_collision_normal",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        2,
        7,
    ),
    ResourceDecl::buffer("event_input_collision_material", 2, 8),
    ResourceDecl::buffer("event_input_collision_back_face", 2, 9),
    ResourceDecl::buffer("event_input_condition_passed", 2, 10),
    ResourceDecl::new(
        "event_input_condition_value",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::F32,
        2,
        11,
    ),
    ResourceDecl::new(
        "event_input_condition_threshold",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::F32,
        2,
        12,
    ),
    ResourceDecl::storage_rw("event_output", 2, 13),
    ResourceDecl::storage_rw("event_output_kind", 2, 14),
    ResourceDecl::storage_rw("event_output_origin", 2, 15),
    ResourceDecl::new(
        "event_output_position",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::Vec4,
        2,
        16,
    ),
    ResourceDecl::new(
        "event_output_velocity",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::Vec4,
        2,
        17,
    ),
    ResourceDecl::new(
        "event_output_age",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::F32,
        2,
        18,
    ),
    ResourceDecl::storage_rw("event_output_collision_hit", 2, 19),
    ResourceDecl::new(
        "event_output_collision_distance",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::F32,
        2,
        20,
    ),
    ResourceDecl::new(
        "event_output_collision_normal",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::Vec4,
        2,
        21,
    ),
    ResourceDecl::storage_rw("event_output_collision_material", 2, 22),
    ResourceDecl::storage_rw("event_output_collision_back_face", 2, 23),
    ResourceDecl::new(
        "event_output_condition_value",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::F32,
        2,
        24,
    ),
    ResourceDecl::new(
        "event_output_condition_threshold",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadWrite,
        AttributeFormat::F32,
        2,
        25,
    ),
];

const PARAM_VEC4: &[ParameterField] = &[ParameterField::new(
    "value",
    ParameterType::Vec4,
    ParameterValue::Vec4([0.0; 4]),
)];
macro_rules! parameter_schema {
    ($symbol:ident, $resource:literal) => {
        const $symbol: &[ParameterBlockDecl] = &[ParameterBlockDecl::new($resource, PARAM_VEC4)];
    };
}
parameter_schema!(P_GRAVITY, "gravity");
parameter_schema!(P_DRAG, "drag");
parameter_schema!(P_VORTEX, "vortex");
parameter_schema!(P_POINT_ATTRACTOR, "point_attractor");
parameter_schema!(P_LINE_ATTRACTOR, "line_attractor");
parameter_schema!(P_CURL_NOISE, "curl_noise");
parameter_schema!(P_WIND, "wind");
parameter_schema!(P_COLLISION_PLANE, "collision_plane");
parameter_schema!(P_BOUNCE, "bounce_params");
parameter_schema!(P_RANDOM_RANGE, "random_range");
parameter_schema!(P_SPAWN_RATE, "spawn_rate");
parameter_schema!(P_SPAWN_BURST, "spawn_burst");
parameter_schema!(P_SPAWN_SHAPE, "spawn_shape");
parameter_schema!(P_SPAWN_MESH, "spawn_mesh_params");
parameter_schema!(P_SPAWN_SKELETON, "spawn_skeleton_params");
parameter_schema!(P_SPAWN_SDF_ORIGIN, "spawn_sdf_origin");
parameter_schema!(P_SPAWN_SDF_EXTENT, "spawn_sdf_extent");
const P_SPAWN_SDF: &[ParameterBlockDecl] = &[P_SPAWN_SDF_ORIGIN[0], P_SPAWN_SDF_EXTENT[0]];
parameter_schema!(P_SET_POSITION, "set_position");
parameter_schema!(P_SET_VELOCITY, "set_velocity");
parameter_schema!(P_SET_COLOR, "set_color");
parameter_schema!(P_SET_SIZE, "set_size");
parameter_schema!(P_SET_ROTATION, "set_rotation");
const P_VECTOR_FIELD_FIELDS: &[ParameterField] = &[
    ParameterField::new(
        "origin",
        ParameterType::Vec4,
        ParameterValue::Vec4([0.0; 4]),
    ),
    ParameterField::new(
        "extent",
        ParameterType::Vec4,
        ParameterValue::Vec4([1.0; 4]),
    ),
];
const P_VECTOR_FIELD: &[ParameterBlockDecl] = &[ParameterBlockDecl::new(
    "vector_field_params",
    P_VECTOR_FIELD_FIELDS,
)];
parameter_schema!(P_DEPTH, "depth_params");
parameter_schema!(P_COLLISION_SDF_ORIGIN, "collision_sdf_origin");
parameter_schema!(P_COLLISION_SDF_EXTENT, "collision_sdf_extent");
const P_COLLISION_SDF: &[ParameterBlockDecl] =
    &[P_COLLISION_SDF_ORIGIN[0], P_COLLISION_SDF_EXTENT[0]];
parameter_schema!(P_EMITTER_VELOCITY, "emitter_velocity");
parameter_schema!(P_LIFETIME, "lifetime_params");
parameter_schema!(P_CONSTRAINT, "constraint_params");

/// The first-ship built-in module library (design §8.2).
///
/// Every variant maps deterministically to a [`StageKind`], the set of
/// attribute semantics it reads or writes, the `GPU` resources it binds, and a
/// stable `WESL` kernel identifier. The enum is fieldless: authored parameter
/// values live in the graph's authoring data, while this registry provides the
/// static compile-time contract.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BuiltinModule {
    /// Spawn a steady number of particles per second.
    SpawnRate,
    /// Spawn a fixed count at one instant.
    SpawnBurst,
    /// Spawn distributed at a point.
    SpawnPoint,
    /// Spawn distributed over a sphere.
    SpawnSphere,
    /// Spawn distributed inside a box.
    SpawnBox,
    /// Spawn distributed inside a cone.
    SpawnCone,
    /// Spawn distributed over a mesh surface.
    SpawnMeshSurface,
    /// Spawn distributed over a skeletal mesh.
    SpawnSkeleton,
    /// Spawn distributed over a `SDF` surface.
    SpawnSdfSurface,
    /// Initialise position.
    SetPosition,
    /// Initialise velocity.
    SetVelocity,
    /// Initialise colour.
    SetColor,
    /// Initialise size.
    SetSize,
    /// Initialise lifetime (and reset age).
    SetLifetime,
    /// Initialise rotation.
    SetRotation,
    /// Assign a uniformly random size inside an authored range.
    RandomRange,
    /// Inherit the emitter's velocity at spawn.
    InheritVelocity,
    /// Constant gravitational acceleration.
    Gravity,
    /// Velocity-proportional drag.
    Drag,
    /// Swirling vortex force about an axis.
    Vortex,
    /// Attraction toward a point.
    PointAttractor,
    /// Attraction toward a line.
    LineAttractor,
    /// Divergence-free curl-noise turbulence.
    CurlNoise,
    /// Directional wind force.
    Wind,
    /// A force sampled from a 3D vector-field texture.
    VectorField,
    /// Collision against an infinite plane.
    CollisionPlane,
    /// Collision against the scene depth buffer.
    CollisionDepth,
    /// Collision against a `SDF` volume.
    CollisionSdf,
    /// Collision resolved by tracing rays against the scene.
    CollisionRaytrace,
    /// Bounce and friction response after a collision.
    CollisionBounce,
    /// `XPBD` distance constraint.
    DistanceConstraint,
    /// `XPBD` bend constraint.
    BendConstraint,
    /// `XPBD` volume-preservation constraint.
    VolumeConstraint,
    /// Kill particles whose age has reached their lifetime.
    AgeKill,
    /// Drive colour from an over-life curve.
    ColorOverLife,
    /// Drive size from an over-life curve.
    SizeOverLife,
    /// Drive velocity from an over-life curve.
    VelocityOverLife,
    /// Emit an event when a particle dies.
    EmitOnDeath,
    /// Emit an event when a particle collides.
    EmitOnCollision,
    /// Emit an event when a particle spawns.
    EmitOnSpawn,
    /// Emit an event when an authored condition passes.
    EmitOnCondition,
}

impl BuiltinModule {
    /// Every built-in module in stable declaration order.
    pub const ALL: [BuiltinModule; 41] = [
        BuiltinModule::SpawnRate,
        BuiltinModule::SpawnBurst,
        BuiltinModule::SpawnPoint,
        BuiltinModule::SpawnSphere,
        BuiltinModule::SpawnBox,
        BuiltinModule::SpawnCone,
        BuiltinModule::SpawnMeshSurface,
        BuiltinModule::SpawnSkeleton,
        BuiltinModule::SpawnSdfSurface,
        BuiltinModule::SetPosition,
        BuiltinModule::SetVelocity,
        BuiltinModule::SetColor,
        BuiltinModule::SetSize,
        BuiltinModule::SetLifetime,
        BuiltinModule::SetRotation,
        BuiltinModule::RandomRange,
        BuiltinModule::InheritVelocity,
        BuiltinModule::Gravity,
        BuiltinModule::Drag,
        BuiltinModule::Vortex,
        BuiltinModule::PointAttractor,
        BuiltinModule::LineAttractor,
        BuiltinModule::CurlNoise,
        BuiltinModule::Wind,
        BuiltinModule::VectorField,
        BuiltinModule::CollisionPlane,
        BuiltinModule::CollisionDepth,
        BuiltinModule::CollisionSdf,
        BuiltinModule::CollisionRaytrace,
        BuiltinModule::CollisionBounce,
        BuiltinModule::DistanceConstraint,
        BuiltinModule::BendConstraint,
        BuiltinModule::VolumeConstraint,
        BuiltinModule::AgeKill,
        BuiltinModule::ColorOverLife,
        BuiltinModule::SizeOverLife,
        BuiltinModule::VelocityOverLife,
        BuiltinModule::EmitOnDeath,
        BuiltinModule::EmitOnCollision,
        BuiltinModule::EmitOnSpawn,
        BuiltinModule::EmitOnCondition,
    ];

    /// The static metadata backing this module.
    const fn meta(self) -> ModuleMeta {
        match self {
            BuiltinModule::SpawnRate => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_BASE,
                resources: R_SPAWN_RATE,
                kernel: "spawn_rate",
            },
            BuiltinModule::SpawnBurst => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_BASE,
                resources: R_SPAWN_BURST,
                kernel: "spawn_burst",
            },
            BuiltinModule::SpawnPoint => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_SHAPE,
                kernel: "spawn_point",
            },
            BuiltinModule::SpawnSphere => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_SHAPE,
                kernel: "spawn_sphere",
            },
            BuiltinModule::SpawnBox => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_SHAPE,
                kernel: "spawn_box",
            },
            BuiltinModule::SpawnCone => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_SHAPE,
                kernel: "spawn_cone",
            },
            BuiltinModule::SpawnMeshSurface => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_MESH,
                kernel: "spawn_mesh_surface",
            },
            BuiltinModule::SpawnSkeleton => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_SKELETON,
                kernel: "spawn_skeleton",
            },
            BuiltinModule::SpawnSdfSurface => ModuleMeta {
                stage: StageKind::Emit,
                attributes: A_SPAWN_SHAPED,
                resources: R_SPAWN_SDF,
                kernel: "spawn_sdf_surface",
            },
            BuiltinModule::SetPosition => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_POSITION,
                resources: R_SET_POSITION,
                kernel: "set_position",
            },
            BuiltinModule::SetVelocity => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_VELOCITY,
                resources: R_SET_VELOCITY,
                kernel: "set_velocity",
            },
            BuiltinModule::SetColor => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_COLOR,
                resources: R_SET_COLOR,
                kernel: "set_color",
            },
            BuiltinModule::SetSize => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_SIZE,
                resources: R_SET_SIZE,
                kernel: "set_size",
            },
            BuiltinModule::SetLifetime => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_LIFETIME_AGE,
                resources: R_LIFETIME_PARAMS,
                kernel: "set_lifetime",
            },
            BuiltinModule::SetRotation => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_ROTATION,
                resources: R_SET_ROTATION,
                kernel: "set_rotation",
            },
            BuiltinModule::RandomRange => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_SIZE,
                resources: R_RANDOM_RANGE,
                kernel: "random_range",
            },
            BuiltinModule::InheritVelocity => ModuleMeta {
                stage: StageKind::Init,
                attributes: A_VELOCITY,
                resources: R_EMITTER_VELOCITY,
                kernel: "inherit_velocity",
            },
            BuiltinModule::Gravity => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_VELOCITY,
                resources: R_GRAVITY,
                kernel: "gravity",
            },
            BuiltinModule::Drag => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_VELOCITY,
                resources: R_DRAG,
                kernel: "drag",
            },
            BuiltinModule::Vortex => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_POS_VEL,
                resources: R_VORTEX,
                kernel: "vortex",
            },
            BuiltinModule::PointAttractor => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_POS_VEL,
                resources: R_POINT_ATTRACTOR,
                kernel: "point_attractor",
            },
            BuiltinModule::LineAttractor => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_POS_VEL,
                resources: R_LINE_ATTRACTOR,
                kernel: "line_attractor",
            },
            BuiltinModule::CurlNoise => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_POS_VEL,
                resources: R_CURL_NOISE,
                kernel: "curl_noise",
            },
            BuiltinModule::Wind => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_VELOCITY,
                resources: R_WIND,
                kernel: "wind",
            },
            BuiltinModule::VectorField => ModuleMeta {
                stage: StageKind::Force,
                attributes: A_POS_VEL,
                resources: R_VECTOR_FIELD,
                kernel: "vector_field",
            },
            BuiltinModule::CollisionPlane => ModuleMeta {
                stage: StageKind::Collision,
                attributes: A_POS_VEL,
                resources: R_COLLISION_PLANE,
                kernel: "collision_plane",
            },
            BuiltinModule::CollisionDepth => ModuleMeta {
                stage: StageKind::Collision,
                attributes: A_POS_VEL,
                resources: R_DEPTH,
                kernel: "collision_depth",
            },
            BuiltinModule::CollisionSdf => ModuleMeta {
                stage: StageKind::Collision,
                attributes: A_POS_VEL,
                resources: R_COLLISION_SDF,
                kernel: "collision_sdf",
            },
            BuiltinModule::CollisionRaytrace => ModuleMeta {
                stage: StageKind::Collision,
                attributes: A_POS_VEL,
                resources: R_RAYTRACE,
                kernel: "collision_raytrace",
            },
            BuiltinModule::CollisionBounce => ModuleMeta {
                stage: StageKind::Collision,
                attributes: A_POS_VEL,
                resources: R_BOUNCE,
                kernel: "collision_bounce",
            },
            BuiltinModule::DistanceConstraint => ModuleMeta {
                stage: StageKind::Constraint,
                attributes: A_POSITION,
                resources: R_CONSTRAINT_PARAMS,
                kernel: "distance_constraint",
            },
            BuiltinModule::BendConstraint => ModuleMeta {
                stage: StageKind::Constraint,
                attributes: A_POSITION,
                resources: R_CONSTRAINT_PARAMS,
                kernel: "bend_constraint",
            },
            BuiltinModule::VolumeConstraint => ModuleMeta {
                stage: StageKind::Constraint,
                attributes: A_POSITION,
                resources: R_CONSTRAINT_PARAMS,
                kernel: "volume_constraint",
            },
            BuiltinModule::AgeKill => ModuleMeta {
                stage: StageKind::Lifecycle,
                attributes: A_AGEKILL,
                resources: R_EMPTY,
                kernel: "age_kill",
            },
            BuiltinModule::ColorOverLife => ModuleMeta {
                stage: StageKind::Lifecycle,
                attributes: A_COLOR_LIFE,
                resources: R_COLOR_CURVE,
                kernel: "color_over_life",
            },
            BuiltinModule::SizeOverLife => ModuleMeta {
                stage: StageKind::Lifecycle,
                attributes: A_SIZE_LIFE,
                resources: R_SIZE_CURVE,
                kernel: "size_over_life",
            },
            BuiltinModule::VelocityOverLife => ModuleMeta {
                stage: StageKind::Lifecycle,
                attributes: A_VEL_LIFE,
                resources: R_VEL_CURVE,
                kernel: "velocity_over_life",
            },
            BuiltinModule::EmitOnDeath => ModuleMeta {
                stage: StageKind::Event,
                attributes: A_EVENT_INPUT,
                resources: R_EVENT_OUTPUT,
                kernel: "emit_on_death",
            },
            BuiltinModule::EmitOnCollision => ModuleMeta {
                stage: StageKind::Event,
                attributes: A_EVENT_INPUT,
                resources: R_EVENT_OUTPUT,
                kernel: "emit_on_collision",
            },
            BuiltinModule::EmitOnSpawn => ModuleMeta {
                stage: StageKind::Event,
                attributes: A_EVENT_INPUT,
                resources: R_EVENT_OUTPUT,
                kernel: "emit_on_spawn",
            },
            BuiltinModule::EmitOnCondition => ModuleMeta {
                stage: StageKind::Event,
                attributes: A_EVENT_INPUT,
                resources: R_EVENT_OUTPUT,
                kernel: "emit_on_condition",
            },
        }
    }

    /// The simulation stage this module runs in.
    #[must_use]
    pub const fn stage(self) -> StageKind {
        self.meta().stage
    }

    /// The attribute channels this module reads or writes.
    #[must_use]
    pub const fn required_attributes(self) -> &'static [AttributeSemantic] {
        self.meta().attributes
    }

    /// Returns the exact attribute access contract implemented by the kernel.
    ///
    /// The compact `required_attributes()` list is useful for registry and
    /// authoring queries. Compilation additionally needs to know whether a
    /// channel is read from the current frame, read from the previous frame,
    /// or written, otherwise a graph can select the wrong side of a ping-pong
    /// allocation.
    #[must_use]
    pub fn attribute_accesses(self) -> Vec<AttributeUsage> {
        let read = AttributeAccess::READ;
        let read_prev = AttributeAccess::READ_PREV;
        let write = AttributeAccess::WRITE;
        let read_write = read.union(write);
        let usage = |semantic, access| {
            AttributeUsage::new(
                semantic,
                semantic.default_format().unwrap_or(AttributeFormat::F32),
                access,
            )
        };
        match self {
            Self::SpawnRate | Self::SpawnBurst => alloc::vec![
                usage(AttributeSemantic::Alive, write),
                usage(AttributeSemantic::ParticleId, write),
                usage(AttributeSemantic::Age, write),
                usage(AttributeSemantic::Lifetime, write),
            ],
            Self::SpawnPoint
            | Self::SpawnSphere
            | Self::SpawnBox
            | Self::SpawnCone
            | Self::SpawnMeshSurface
            | Self::SpawnSkeleton
            | Self::SpawnSdfSurface => alloc::vec![
                usage(AttributeSemantic::Position, write),
                usage(AttributeSemantic::Alive, write),
                usage(AttributeSemantic::ParticleId, write),
                usage(AttributeSemantic::Age, write),
                usage(AttributeSemantic::Lifetime, write),
            ],
            Self::SetPosition => alloc::vec![usage(AttributeSemantic::Position, write)],
            Self::SetVelocity => alloc::vec![usage(AttributeSemantic::Velocity, write)],
            Self::SetColor => alloc::vec![usage(AttributeSemantic::Color, write)],
            Self::SetSize | Self::RandomRange => alloc::vec![usage(AttributeSemantic::Size, write)],
            Self::SetLifetime => alloc::vec![
                usage(AttributeSemantic::Lifetime, write),
                usage(AttributeSemantic::Age, write),
            ],
            Self::SetRotation => alloc::vec![usage(AttributeSemantic::Rotation, write)],
            Self::InheritVelocity => {
                alloc::vec![usage(AttributeSemantic::Velocity, read_prev.union(write))]
            }
            Self::Gravity | Self::Drag | Self::Wind => {
                alloc::vec![usage(AttributeSemantic::Velocity, read_write)]
            }
            Self::Vortex | Self::PointAttractor | Self::LineAttractor | Self::CurlNoise => {
                alloc::vec![
                    usage(AttributeSemantic::Position, read),
                    usage(AttributeSemantic::Velocity, read_write),
                ]
            }
            Self::VectorField => alloc::vec![
                usage(AttributeSemantic::Position, read),
                usage(AttributeSemantic::Velocity, read_write),
            ],
            Self::CollisionPlane
            | Self::CollisionDepth
            | Self::CollisionSdf
            | Self::CollisionRaytrace
            | Self::CollisionBounce => alloc::vec![
                usage(AttributeSemantic::Position, read_write),
                usage(AttributeSemantic::Velocity, read_write),
            ],
            Self::DistanceConstraint | Self::BendConstraint | Self::VolumeConstraint => {
                alloc::vec![usage(AttributeSemantic::Position, read_write)]
            }
            Self::AgeKill => alloc::vec![
                usage(AttributeSemantic::Age, read),
                usage(AttributeSemantic::Lifetime, read),
                usage(AttributeSemantic::Alive, write),
            ],
            Self::ColorOverLife => alloc::vec![
                usage(AttributeSemantic::Age, read),
                usage(AttributeSemantic::Lifetime, read),
                usage(AttributeSemantic::Color, write),
            ],
            Self::SizeOverLife => alloc::vec![
                usage(AttributeSemantic::Age, read),
                usage(AttributeSemantic::Lifetime, read),
                usage(AttributeSemantic::Size, write),
            ],
            Self::VelocityOverLife => alloc::vec![
                usage(AttributeSemantic::Age, read),
                usage(AttributeSemantic::Lifetime, read),
                usage(AttributeSemantic::Velocity, read_write),
            ],
            Self::EmitOnDeath
            | Self::EmitOnCollision
            | Self::EmitOnSpawn
            | Self::EmitOnCondition => alloc::vec![],
        }
    }

    /// The `GPU` resources this module binds.
    #[must_use]
    pub const fn resources(self) -> &'static [ResourceDecl] {
        self.meta().resources
    }

    /// The stable logical kernel identifier used by graph metadata and diagnostics.
    #[must_use]
    pub const fn kernel_name(self) -> &'static str {
        self.meta().kernel
    }

    /// The WGSL function identifier emitted for this module's executable kernel.
    ///
    /// Resource bindings intentionally use their authored names (for example
    /// `spawn_rate`), so executable functions live in a separate namespace to
    /// avoid WGSL global-identifier collisions.
    #[must_use]
    pub fn kernel_function_name(self) -> String {
        format!("ember_kernel_{}", self.kernel_name())
    }

    /// The stable ordinal used for serialisation and registry indexing.
    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self as u32
    }

    /// Reconstructs a module from its [`BuiltinModule::ordinal`]; returns `None`
    /// for an out-of-range value so the mapping round-trips exactly.
    #[must_use]
    pub const fn from_ordinal(value: u32) -> Option<BuiltinModule> {
        let index = value as usize;
        if index < Self::ALL.len() {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    /// Validates the explicit event inputs consumed by an event module.
    ///
    /// Event modules do not infer their trigger from particle attributes.  The
    /// event kind, origin payload, collision result, and condition sample must
    /// arrive through [`ParticleEventInput`] and must agree with the selected
    /// module.  This is the CPU-side mirror of the generated `event_input_*`
    /// storage-buffer contract.
    pub fn validate_event_input(
        self,
        input: &ParticleEventInput,
    ) -> Result<(), ModuleContractError> {
        if !matches!(
            self,
            Self::EmitOnDeath | Self::EmitOnCollision | Self::EmitOnSpawn | Self::EmitOnCondition
        ) {
            return Err(ModuleContractError::NotAnEventModule);
        }
        input.validate()?;
        let (expected, needs_collision, needs_condition) = match self {
            Self::EmitOnDeath => (EventKind::OnDeath, false, false),
            Self::EmitOnCollision => (EventKind::OnCollision, true, false),
            Self::EmitOnSpawn => (EventKind::OnSpawn, false, false),
            Self::EmitOnCondition => (EventKind::OnCondition, false, true),
            _ => return Err(ModuleContractError::NotAnEventModule),
        };
        if input.payload.kind != expected {
            return Err(ModuleContractError::EventKindMismatch {
                expected,
                actual: input.payload.kind,
            });
        }
        if needs_collision != input.collision.is_hit() {
            return Err(if needs_collision {
                ModuleContractError::MissingCollisionHit
            } else {
                ModuleContractError::UnexpectedCollisionHit
            });
        }
        if needs_condition != input.condition.is_some() {
            return Err(if needs_condition {
                ModuleContractError::MissingConditionInput
            } else {
                ModuleContractError::UnexpectedConditionInput
            });
        }
        Ok(())
    }
}

impl EmberModule for BuiltinModule {
    fn stage(&self) -> StageKind {
        self.meta().stage
    }

    fn required_attributes(&self) -> &[AttributeSemantic] {
        self.meta().attributes
    }

    fn attribute_accesses(&self) -> Vec<AttributeUsage> {
        BuiltinModule::attribute_accesses(*self)
    }

    fn resources(&self) -> &[ResourceDecl] {
        self.meta().resources
    }

    fn parameter_blocks(&self) -> &[ParameterBlockDecl] {
        match self {
            Self::SpawnRate => P_SPAWN_RATE,
            Self::SpawnBurst => P_SPAWN_BURST,
            Self::SpawnPoint | Self::SpawnSphere | Self::SpawnBox | Self::SpawnCone => {
                P_SPAWN_SHAPE
            }
            Self::SpawnMeshSurface => P_SPAWN_MESH,
            Self::SpawnSkeleton => P_SPAWN_SKELETON,
            Self::SpawnSdfSurface => P_SPAWN_SDF,
            Self::SetPosition => P_SET_POSITION,
            Self::SetVelocity => P_SET_VELOCITY,
            Self::SetColor => P_SET_COLOR,
            Self::SetSize => P_SET_SIZE,
            Self::SetRotation => P_SET_ROTATION,
            Self::SetLifetime => P_LIFETIME,
            Self::RandomRange => P_RANDOM_RANGE,
            Self::InheritVelocity => P_EMITTER_VELOCITY,
            Self::Gravity => P_GRAVITY,
            Self::Drag => P_DRAG,
            Self::Vortex => P_VORTEX,
            Self::PointAttractor => P_POINT_ATTRACTOR,
            Self::LineAttractor => P_LINE_ATTRACTOR,
            Self::CurlNoise => P_CURL_NOISE,
            Self::Wind => P_WIND,
            Self::VectorField => P_VECTOR_FIELD,
            Self::CollisionPlane => P_COLLISION_PLANE,
            Self::CollisionDepth => P_DEPTH,
            Self::CollisionSdf => P_COLLISION_SDF,
            Self::CollisionBounce => P_BOUNCE,
            Self::DistanceConstraint | Self::BendConstraint | Self::VolumeConstraint => {
                P_CONSTRAINT
            }
            _ => &[],
        }
    }

    fn emit_wesl(&self, ctx: &mut CodegenCtx) {
        let meta = self.meta();
        for &decl in meta.resources {
            let _ = ctx.declare_binding(decl);
        }
        let mut call = self.kernel_function_name();
        let index = match meta.stage.default_domain() {
            IterationDomain::PerParticle => "particle_index",
            IterationDomain::PerNeighborCell
            | IterationDomain::PerGridVoxel
            | IterationDomain::PerConstraint
            | IterationDomain::PerEvent
            | IterationDomain::Custom(_) => "invocation_index",
        };
        call.push('(');
        call.push_str(index);
        call.push_str(");");
        ctx.push_fragment(call);
    }

    fn emit_wesl_functions(&self, ctx: &mut CodegenCtx) {
        if matches!(
            self,
            BuiltinModule::RandomRange
                | BuiltinModule::SpawnPoint
                | BuiltinModule::SpawnSphere
                | BuiltinModule::SpawnBox
                | BuiltinModule::SpawnCone
                | BuiltinModule::SpawnMeshSurface
                | BuiltinModule::SpawnSkeleton
                | BuiltinModule::SpawnSdfSurface
                | BuiltinModule::CurlNoise
        ) {
            ctx.push_function(
                "ember_rand01",
                "fn ember_rand01(value: u32) -> f32 {\n    var x = value;\n    x = x ^ (x >> 16u);\n    x = x * 747796405u + 2891336453u;\n    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;\n    x = (x >> 22u) ^ x;\n    return f32(x) / 4294967295.0;\n}" ,
            );
        }
        if matches!(
            self,
            BuiltinModule::EmitOnDeath
                | BuiltinModule::EmitOnCollision
                | BuiltinModule::EmitOnSpawn
                | BuiltinModule::EmitOnCondition
        ) {
            let _ = ctx.push_function(
                "ember_copy_event_payload",
                "fn ember_copy_event_payload(index: u32) {\n    event_output_kind[index] = event_input_kind[index];\n    event_output_origin[index] = event_input_origin[index];\n    event_output_position[index] = event_input_position[index];\n    event_output_velocity[index] = event_input_velocity[index];\n    event_output_age[index] = event_input_age[index];\n    event_output_collision_hit[index] = event_input_collision_hit[index];\n    event_output_collision_distance[index] = event_input_collision_distance[index];\n    event_output_collision_normal[index] = event_input_collision_normal[index];\n    event_output_collision_material[index] = event_input_collision_material[index];\n    event_output_collision_back_face[index] = event_input_collision_back_face[index];\n    event_output_condition_value[index] = event_input_condition_value[index];\n    event_output_condition_threshold[index] = event_input_condition_threshold[index];\n}",
            );
        }
        ctx.push_function(self.kernel_function_name(), builtin_kernel_source(*self));
    }
}

fn builtin_kernel_source(module: BuiltinModule) -> String {
    let name = module.kernel_function_name();
    let body = match module {
        BuiltinModule::SpawnRate => {
            "    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_rate.y, 0.001);"
        }
        BuiltinModule::SpawnBurst => {
            "    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_burst.y, 0.001);"
        }
        BuiltinModule::SpawnPoint => {
            "    ember_attr_position[index] = spawn_shape.xyz;\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_shape.w, 0.001);"
        }
        BuiltinModule::SpawnSphere => {
            "    let u = ember_rand01(index * 747796405u);\n    let v = ember_rand01(index * 2891336453u);\n    let z = 1.0 - 2.0 * u;\n    let r = sqrt(max(0.0, 1.0 - z * z));\n    let phi = 6.28318530718 * v;\n    ember_attr_position[index] = spawn_shape.xyz + spawn_shape.w * vec3<f32>(r * cos(phi), r * sin(phi), z);\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_shape.w, 0.001);"
        }
        BuiltinModule::SpawnBox => {
            "    let x = ember_rand01(index * 747796405u) * 2.0 - 1.0;\n    let y = ember_rand01(index * 2891336453u) * 2.0 - 1.0;\n    let z = ember_rand01(index * 277803737u) * 2.0 - 1.0;\n    ember_attr_position[index] = spawn_shape.xyz + vec3<f32>(x, y, z) * spawn_shape.w;\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_shape.w, 0.001);"
        }
        BuiltinModule::SpawnCone => {
            "    let u = ember_rand01(index * 747796405u);\n    let v = ember_rand01(index * 2891336453u);\n    let radius = spawn_shape.w * sqrt(u);\n    let phi = 6.28318530718 * v;\n    ember_attr_position[index] = spawn_shape.xyz + vec3<f32>(radius * cos(phi), radius * sin(phi), spawn_shape.w * u);\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_shape.w, 0.001);"
        }
        BuiltinModule::SpawnMeshSurface => {
            "    let vertex_count = arrayLength(&spawn_mesh_vertices);\n    let index_count = arrayLength(&spawn_mesh_indices);\n    var position = vec3<f32>(0.0);\n    if (vertex_count > 0u && index_count >= 3u) {\n        let triangle_count = index_count / 3u;\n        let triangle = index % triangle_count;\n        let base = triangle * 3u;\n        let ia = min(spawn_mesh_indices[base], vertex_count - 1u);\n        let ib = min(spawn_mesh_indices[base + 1u], vertex_count - 1u);\n        let ic = min(spawn_mesh_indices[base + 2u], vertex_count - 1u);\n        let a = spawn_mesh_vertices[ia].xyz;\n        let b = spawn_mesh_vertices[ib].xyz;\n        let c = spawn_mesh_vertices[ic].xyz;\n        let u = sqrt(ember_rand01(index * 747796405u));\n        let v = ember_rand01(index * 2891336453u);\n        position = (a * (1.0 - u) + b * (u * (1.0 - v)) + c * (u * v)) * spawn_mesh_params.value.y;\n    }\n    ember_attr_position[index] = position;\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_mesh_params.value.x, 0.001);"
        }
        BuiltinModule::SpawnSkeleton => {
            "    let vertex_count = arrayLength(&spawn_skeleton_vertices);\n    let index_count = arrayLength(&spawn_skeleton_indices);\n    var position = vec3<f32>(0.0);\n    if (vertex_count > 0u) {\n        var source = index % vertex_count;\n        if (index_count > 0u) {\n            source = min(spawn_skeleton_indices[index % index_count], vertex_count - 1u);\n        }\n        position = spawn_skeleton_vertices[source].xyz * spawn_skeleton_params.value.y;\n    }\n    ember_attr_position[index] = position;\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_skeleton_params.value.x, 0.001);"
        }
        BuiltinModule::SpawnSdfSurface => {
            "    let dims = textureDimensions(spawn_sdf, 0u);\n    var position = spawn_sdf_origin.value.xyz;\n    if (dims.x > 0u && dims.y > 0u && dims.z > 0u) {\n        let u = ember_rand01(index * 747796405u);\n        let v = ember_rand01(index * 2891336453u);\n        let x = min(u32(u * f32(dims.x)), dims.x - 1u);\n        let y = min(u32(v * f32(dims.y)), dims.y - 1u);\n        var previous = textureLoad(spawn_sdf, vec3<i32>(i32(x), i32(y), 0), 0).x;\n        var surface_z = 0u;\n        let steps = min(dims.z, 64u);\n        for (var step = 1u; step < steps; step++) {\n            let value = textureLoad(spawn_sdf, vec3<i32>(i32(x), i32(y), i32(step)), 0).x;\n            if ((previous <= 0.0 && value >= 0.0) || (previous >= 0.0 && value <= 0.0)) {\n                surface_z = step;\n                break;\n            }\n            previous = value;\n        }\n        let denom = max(f32(dims.z - 1u), 1.0);\n        position = spawn_sdf_origin.value.xyz + spawn_sdf_extent.value.xyz * vec3<f32>(f32(x) / max(f32(dims.x - 1u), 1.0), f32(y) / max(f32(dims.y - 1u), 1.0), f32(surface_z) / denom);\n    }\n    ember_attr_position[index] = position;\n    ember_attr_alive[index] = 1u;\n    ember_attr_particle_id[index] = index;\n    ember_attr_age[index] = 0.0;\n    ember_attr_lifetime[index] = max(spawn_sdf_extent.value.w, 0.001);"
        }
        BuiltinModule::SetPosition => "    ember_attr_position[index] = set_position.value.xyz;",
        BuiltinModule::SetVelocity => "    ember_attr_velocity[index] = set_velocity.value.xyz;",
        BuiltinModule::SetColor => "    ember_attr_color[index] = set_color.value;",
        BuiltinModule::SetSize => "    ember_attr_size[index] = max(set_size.value.x, 0.0);",
        BuiltinModule::SetLifetime => {
            "    ember_attr_lifetime[index] = max(lifetime_params.x, 0.001);\n    ember_attr_age[index] = 0.0;"
        }
        BuiltinModule::SetRotation => "    ember_attr_rotation[index] = set_rotation.value.x;",
        BuiltinModule::RandomRange => {
            "    let sampled = mix(random_range.x, random_range.y, ember_rand01(index));\n    ember_attr_size[index] = max(sampled, 0.0);"
        }
        BuiltinModule::InheritVelocity => {
            "    ember_attr_velocity_current[index] = emitter_velocity.xyz + ember_attr_velocity_previous[index];"
        }
        BuiltinModule::Gravity => "    ember_attr_velocity[index] += gravity.xyz;",
        BuiltinModule::Drag => "    ember_attr_velocity[index] *= max(0.0, 1.0 - drag.x);",
        BuiltinModule::Vortex => {
            "    let offset = ember_attr_position[index] - vortex.xyz;\n    ember_attr_velocity[index] += cross(vortex.xyz, offset) * vortex.w;"
        }
        BuiltinModule::PointAttractor => {
            "    let delta = point_attractor.xyz - ember_attr_position[index];\n    let distance_sq = max(dot(delta, delta), 0.0001);\n    ember_attr_velocity[index] += delta * (point_attractor.w / distance_sq);"
        }
        BuiltinModule::LineAttractor => {
            "    let delta = line_attractor.xyz - ember_attr_position[index];\n    ember_attr_velocity[index] += normalize(delta + vec3<f32>(0.00001)) * line_attractor.w;"
        }
        BuiltinModule::CurlNoise => {
            "    let phase = ember_rand01(index * 1664525u) * 6.28318530718;\n    ember_attr_velocity[index] += curl_noise.xyz * vec3<f32>(sin(phase), cos(phase), sin(phase * 0.5));"
        }
        BuiltinModule::Wind => "    ember_attr_velocity[index] += wind.xyz;",
        BuiltinModule::VectorField => {
            "    let dims = textureDimensions(vector_field, 0u);\n    if (dims.x > 0u && dims.y > 0u && dims.z > 0u) {\n        let extent = max(vector_field_params.extent.xyz, vec3<f32>(0.00001));\n        let uvw = clamp((ember_attr_position[index] - vector_field_params.origin.xyz) / extent, vec3<f32>(0.0), vec3<f32>(1.0));\n        let coord = vec3<i32>(i32(uvw.x * f32(dims.x - 1u)), i32(uvw.y * f32(dims.y - 1u)), i32(uvw.z * f32(dims.z - 1u)));\n        ember_attr_velocity[index] += textureLoad(vector_field, coord, 0).xyz;\n    }"
        }
        BuiltinModule::CollisionPlane => {
            "    let normal = normalize(collision_plane.xyz);\n    let distance = dot(ember_attr_position[index], normal) - collision_plane.w;\n    if (distance < 0.0) {\n        ember_attr_position[index] -= normal * distance;\n        ember_attr_velocity[index] = reflect(ember_attr_velocity[index], normal);\n    }"
        }
        BuiltinModule::CollisionDepth => {
            "    let dims = textureDimensions(depth_buffer, 0u);\n    if (dims.x > 0u && dims.y > 0u) {\n        let uv = clamp(ember_attr_position[index].xy * depth_params.value.zw + depth_params.value.xy, vec2<f32>(0.0), vec2<f32>(1.0));\n        let coord = vec2<i32>(i32(uv.x * f32(dims.x - 1u)), i32(uv.y * f32(dims.y - 1u)));\n        let scene = textureLoad(depth_buffer, coord, 0);\n        if (ember_attr_position[index].z > scene) { ember_attr_position[index].z = scene; }\n    }"
        }
        BuiltinModule::CollisionSdf => {
            "    let dims = textureDimensions(collision_sdf, 0u);\n    if (dims.x > 0u && dims.y > 0u && dims.z > 0u) {\n        let extent = max(collision_sdf_extent.value.xyz, vec3<f32>(0.00001));\n        let uvw = clamp((ember_attr_position[index] - collision_sdf_origin.value.xyz) / extent, vec3<f32>(0.0), vec3<f32>(1.0));\n        let coord = vec3<i32>(i32(uvw.x * f32(dims.x - 1u)), i32(uvw.y * f32(dims.y - 1u)), i32(uvw.z * f32(dims.z - 1u)));\n        let distance = textureLoad(collision_sdf, coord, 0).x;\n        if (distance < 0.0) {\n            let px = min(coord.x + 1, i32(dims.x - 1u));\n            let py = min(coord.y + 1, i32(dims.y - 1u));\n            let pz = min(coord.z + 1, i32(dims.z - 1u));\n            let gradient = vec3<f32>(textureLoad(collision_sdf, vec3<i32>(px, coord.y, coord.z), 0).x - distance, textureLoad(collision_sdf, vec3<i32>(coord.x, py, coord.z), 0).x - distance, textureLoad(collision_sdf, vec3<i32>(coord.x, coord.y, pz), 0).x - distance);\n            let normal = normalize(gradient + vec3<f32>(0.00001));\n            ember_attr_position[index] -= normal * distance;\n            ember_attr_velocity[index] = reflect(ember_attr_velocity[index], normal);\n        }\n    }"
        }
        BuiltinModule::CollisionRaytrace => {
            "    let hit = collision_raytrace_hit[index] != 0u;\n    let distance = collision_raytrace_distance[index];\n    let raw_normal = collision_raytrace_normal[index].xyz;\n    let normal = select(raw_normal, -raw_normal, collision_raytrace_back_face[index] != 0u);\n    let normal_sq = dot(normal, normal);\n    let velocity = ember_attr_velocity[index];\n    let velocity_sq = dot(velocity, velocity);\n    if (hit && distance >= 0.0 && normal_sq > 0.000000000001 && velocity_sq > 0.000000000001) {\n        let travel = velocity / sqrt(velocity_sq);\n        let unit_normal = normal / sqrt(normal_sq);\n        ember_attr_position[index] += travel * distance + unit_normal * 0.0001;\n        ember_attr_velocity[index] = reflect(velocity, unit_normal);\n    }"
        }
        BuiltinModule::CollisionBounce => {
            "    ember_attr_velocity[index] *= max(0.0, bounce_params.x);\n    ember_attr_velocity[index] = vec3<f32>(ember_attr_velocity[index].xy, -ember_attr_velocity[index].z);"
        }
        BuiltinModule::DistanceConstraint => {
            "    let radius = length(ember_attr_position[index]);\n    let target_radius = max(constraint_params.x, 0.0);\n    let correction = (radius - target_radius) * clamp(constraint_params.y, 0.0, 1.0);\n    if (radius > 0.00001) { ember_attr_position[index] -= normalize(ember_attr_position[index]) * correction; }"
        }
        BuiltinModule::BendConstraint => {
            "    let target_direction = normalize(constraint_params.xyz + vec3<f32>(0.00001));\n    let length_before = length(ember_attr_position[index]);\n    let blend = clamp(constraint_params.w, 0.0, 1.0);\n    ember_attr_position[index] = mix(ember_attr_position[index], target_direction * length_before, blend);"
        }
        BuiltinModule::VolumeConstraint => {
            "    let radius = max(length(ember_attr_position[index]), 0.00001);\n    let target_radius = max(constraint_params.x, 0.00001);\n    let scale = mix(1.0, target_radius / radius, clamp(constraint_params.y, 0.0, 1.0));\n    ember_attr_position[index] *= scale;"
        }
        BuiltinModule::AgeKill => {
            "    if (ember_attr_age[index] >= ember_attr_lifetime[index]) { ember_attr_alive[index] = 0u; }"
        }
        BuiltinModule::ColorOverLife => {
            "    let t = clamp(ember_attr_age[index] / max(ember_attr_lifetime[index], 0.001), 0.0, 1.0);\n    ember_attr_color[index] = ember_sample_color_over_life(t);"
        }
        BuiltinModule::SizeOverLife => {
            "    let t = clamp(ember_attr_age[index] / max(ember_attr_lifetime[index], 0.001), 0.0, 1.0);\n    ember_attr_size[index] = ember_sample_size_over_life(t).x;"
        }
        BuiltinModule::VelocityOverLife => {
            "    let t = clamp(ember_attr_age[index] / max(ember_attr_lifetime[index], 0.001), 0.0, 1.0);\n    ember_attr_velocity[index] *= ember_sample_velocity_over_life(t).xyz;"
        }
        BuiltinModule::EmitOnDeath => {
            "    ember_copy_event_payload(index);\n    event_output[index] = select(0u, 1u, event_input_kind[index] == 1u);"
        }
        BuiltinModule::EmitOnCollision => {
            "    ember_copy_event_payload(index);\n    let normal = event_input_collision_normal[index].xyz;\n    let normal_sq = dot(normal, normal);\n    let valid_hit = event_input_collision_hit[index] != 0u && event_input_collision_distance[index] >= 0.0 && normal_sq > 0.000000000001;\n    event_output[index] = select(0u, 1u, event_input_kind[index] == 2u && valid_hit);"
        }
        BuiltinModule::EmitOnSpawn => {
            "    ember_copy_event_payload(index);\n    event_output[index] = select(0u, 1u, event_input_kind[index] == 0u);"
        }
        BuiltinModule::EmitOnCondition => {
            "    ember_copy_event_payload(index);\n    event_output[index] = select(0u, 1u, event_input_kind[index] == 3u && event_input_condition_passed[index] != 0u);"
        }
    };
    format!("fn {name}(index: u32) {{\n{body}\n}}")
}

// --- Built-in data-interface catalog (design §8.3) -------------------------

/// The category a [`BuiltinDataInterface`] belongs to (design §8.3).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BindingClass {
    /// Geometry sources: meshes, skeletal meshes, splines.
    Geometry,
    /// Field sources: textures, `SDF`/`VDB` volumes, point caches.
    Field,
    /// Scene sources: camera, depth, normals, lights, ray-tracing, `GI` probes.
    Scene,
    /// Signal sources: audio spectra, curves, and global time/frame state.
    Signal,
    /// Interaction sources: user parameters and custom grids/neighbour lists.
    Interaction,
}

impl BindingClass {
    /// Every binding class in stable declaration order.
    pub const ALL: [BindingClass; 5] = [
        BindingClass::Geometry,
        BindingClass::Field,
        BindingClass::Scene,
        BindingClass::Signal,
        BindingClass::Interaction,
    ];

    /// The stable ordinal used for serialisation.
    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self as u32
    }

    /// Reconstructs a binding class from its ordinal; returns `None` when out of
    /// range so the mapping round-trips exactly.
    #[must_use]
    pub const fn from_ordinal(value: u32) -> Option<BindingClass> {
        let index = value as usize;
        if index < Self::ALL.len() {
            Some(Self::ALL[index])
        } else {
            None
        }
    }
}

/// The immutable metadata backing one [`BuiltinDataInterface`].
struct DataInterfaceMeta {
    class: BindingClass,
    bindings: &'static [ResourceDecl],
    functions: &'static [&'static str],
}

const B_MESH: &[ResourceDecl] = &[
    ResourceDecl::new(
        "mesh_vertices",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        3,
        0,
    ),
    ResourceDecl::new(
        "mesh_normals",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        3,
        1,
    ),
    ResourceDecl::buffer("mesh_indices", 3, 2),
];
const B_SKELETAL: &[ResourceDecl] = &[
    ResourceDecl::new(
        "skeletal_vertices",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        3,
        0,
    ),
    ResourceDecl::new(
        "skeletal_velocities",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        3,
        1,
    ),
    ResourceDecl::buffer("skeletal_bones", 3, 2),
];
const B_SPLINE: &[ResourceDecl] = &[ResourceDecl::new(
    "spline_control_points",
    ResourceKind::StorageBuffer,
    ResourceAccess::ReadOnly,
    AttributeFormat::Vec4,
    3,
    0,
)];
const B_TEX2D: &[ResourceDecl] = &[ResourceDecl::texture2d("field_texture_2d", 3, 0)];
const B_TEX3D: &[ResourceDecl] = &[ResourceDecl::texture3d("field_texture_3d", 3, 0)];
const B_SDF: &[ResourceDecl] = &[ResourceDecl::texture3d("sdf_volume", 3, 0)];
const B_VDB: &[ResourceDecl] = &[ResourceDecl::buffer("vdb_tree", 3, 0)];
const B_POINT_CACHE: &[ResourceDecl] = &[ResourceDecl::new(
    "point_cache",
    ResourceKind::StorageBuffer,
    ResourceAccess::ReadOnly,
    AttributeFormat::Vec4,
    3,
    0,
)];
const B_CAMERA: &[ResourceDecl] = &[ResourceDecl::uniform("camera", 3, 0)];
const B_DEPTH: &[ResourceDecl] = &[ResourceDecl::depth_texture2d("scene_depth", 3, 0)];
const B_NORMAL: &[ResourceDecl] = &[ResourceDecl::texture2d("scene_normal", 3, 0)];
const B_LIGHT: &[ResourceDecl] = &[ResourceDecl::buffer("clustered_lights", 3, 0)];
const B_RAYTRACE: &[ResourceDecl] = &[
    ResourceDecl::buffer("scene_raytrace_hit", 3, 0),
    ResourceDecl::new(
        "scene_raytrace_distance",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::F32,
        3,
        1,
    ),
    ResourceDecl::new(
        "scene_raytrace_normal",
        ResourceKind::StorageBuffer,
        ResourceAccess::ReadOnly,
        AttributeFormat::Vec4,
        3,
        2,
    ),
    ResourceDecl::buffer("scene_raytrace_material", 3, 3),
    ResourceDecl::buffer("scene_raytrace_back_face", 3, 4),
];
const B_GI: &[ResourceDecl] = &[ResourceDecl::texture3d("gi_irradiance", 3, 0)];
const B_AUDIO: &[ResourceDecl] = &[ResourceDecl::buffer("audio_spectrum", 3, 0)];
const B_CURVE: &[ResourceDecl] = &[ResourceDecl::curve("signal_curve", 3, 0)];
const B_GLOBAL: &[ResourceDecl] = &[ResourceDecl::uniform("globals", 3, 0)];
const B_USER_PARAM: &[ResourceDecl] = &[ResourceDecl::uniform("user_params", 3, 0)];
const B_GRID: &[ResourceDecl] = &[ResourceDecl::buffer("interaction_grid", 3, 0)];
const B_NEIGHBOR: &[ResourceDecl] = &[ResourceDecl::buffer("neighbor_list", 3, 0)];
parameter_schema!(P_CAMERA, "camera");
parameter_schema!(P_GLOBALS, "globals");
parameter_schema!(P_USER_PARAMS, "user_params");

const F_MESH: &[&str] = &[
    "sample_mesh_position",
    "sample_mesh_normal",
    "sample_mesh_barycentric",
];
const F_SKELETAL: &[&str] = &["sample_skeletal_position", "sample_skeletal_velocity"];
const F_SPLINE: &[&str] = &["sample_spline_point", "sample_spline_tangent"];
const F_TEX2D: &[&str] = &["sample_texture_2d"];
const F_TEX3D: &[&str] = &["sample_texture_3d"];
const F_SDF: &[&str] = &["sample_sdf_distance", "sample_sdf_gradient"];
const F_VDB: &[&str] = &["sample_vdb_density", "sample_vdb_gradient"];
const F_POINT_CACHE: &[&str] = &["sample_point_cache"];
const F_CAMERA: &[&str] = &["sample_camera_position", "sample_camera_view_projection"];
const F_DEPTH: &[&str] = &["sample_scene_depth"];
const F_NORMAL: &[&str] = &["sample_scene_normal"];
const F_LIGHT: &[&str] = &["sample_clustered_light"];
const F_RAYTRACE: &[&str] = &[
    "trace_ray_closest_hit",
    "trace_ray_closest_distance",
    "trace_ray_closest_normal",
    "trace_ray_closest_material",
    "trace_ray_closest_back_face",
    "trace_ray_any",
];
const F_GI: &[&str] = &["sample_gi_irradiance"];
const F_AUDIO: &[&str] = &["sample_audio_band"];
const F_CURVE: &[&str] = &["sample_curve"];
const F_GLOBAL: &[&str] = &[
    "global_time",
    "global_delta_time",
    "global_frame",
    "random_stream",
];
const F_USER_PARAM: &[&str] = &["user_param"];
const F_GRID: &[&str] = &["grid_lookup"];
const F_NEIGHBOR: &[&str] = &["neighbor_begin", "neighbor_next"];

/// The first-ship built-in `DataInterface` catalog (design §8.3).
///
/// Every variant declares its [`BindingClass`], the `GPU` resources it binds,
/// and the set of `sample_*` function names it exposes to modules. The enum is
/// fieldless: concrete resource handles are bound at runtime, while this
/// registry provides the static compile-time contract.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BuiltinDataInterface {
    /// Sample a static mesh surface (position / normal / barycentric).
    SampleMesh,
    /// Sample a skinned skeletal mesh (position / velocity).
    SampleSkeletalMesh,
    /// Sample a spline or curve (point / tangent).
    SampleSpline,
    /// Sample a 2D field texture.
    SampleTexture2d,
    /// Sample a 3D field texture.
    SampleTexture3d,
    /// Sample a `SDF` volume (distance / gradient normal).
    SampleSdf,
    /// Sample a `VDB` volume (density / gradient).
    SampleVdb,
    /// Sample a baked point-cache cloud.
    SamplePointCache,
    /// Query the camera (position / view-projection).
    SampleCamera,
    /// Sample the scene depth buffer.
    SampleDepth,
    /// Sample the scene normal buffer.
    SampleNormal,
    /// Query clustered scene lights.
    SampleLight,
    /// Trace rays against the scene acceleration structure (`TLAS`).
    SampleRayTraceScene,
    /// Sample the global-illumination irradiance probes (`GI`).
    SampleGiProbe,
    /// Sample an audio spectrum band.
    SampleAudioSpectrum,
    /// Sample a curve / gradient look-up table.
    SampleCurve,
    /// Read global state (time / delta-time / frame / random stream).
    SampleGlobal,
    /// Read an authored user parameter (Property Binder).
    SampleUserParam,
    /// Look up a custom acceleration grid.
    SampleGrid,
    /// Iterate a neighbour list.
    SampleNeighbor,
}

impl BuiltinDataInterface {
    /// Every built-in data interface in stable declaration order.
    pub const ALL: [BuiltinDataInterface; 20] = [
        BuiltinDataInterface::SampleMesh,
        BuiltinDataInterface::SampleSkeletalMesh,
        BuiltinDataInterface::SampleSpline,
        BuiltinDataInterface::SampleTexture2d,
        BuiltinDataInterface::SampleTexture3d,
        BuiltinDataInterface::SampleSdf,
        BuiltinDataInterface::SampleVdb,
        BuiltinDataInterface::SamplePointCache,
        BuiltinDataInterface::SampleCamera,
        BuiltinDataInterface::SampleDepth,
        BuiltinDataInterface::SampleNormal,
        BuiltinDataInterface::SampleLight,
        BuiltinDataInterface::SampleRayTraceScene,
        BuiltinDataInterface::SampleGiProbe,
        BuiltinDataInterface::SampleAudioSpectrum,
        BuiltinDataInterface::SampleCurve,
        BuiltinDataInterface::SampleGlobal,
        BuiltinDataInterface::SampleUserParam,
        BuiltinDataInterface::SampleGrid,
        BuiltinDataInterface::SampleNeighbor,
    ];

    /// The static metadata backing this interface.
    const fn meta(self) -> DataInterfaceMeta {
        match self {
            BuiltinDataInterface::SampleMesh => DataInterfaceMeta {
                class: BindingClass::Geometry,
                bindings: B_MESH,
                functions: F_MESH,
            },
            BuiltinDataInterface::SampleSkeletalMesh => DataInterfaceMeta {
                class: BindingClass::Geometry,
                bindings: B_SKELETAL,
                functions: F_SKELETAL,
            },
            BuiltinDataInterface::SampleSpline => DataInterfaceMeta {
                class: BindingClass::Geometry,
                bindings: B_SPLINE,
                functions: F_SPLINE,
            },
            BuiltinDataInterface::SampleTexture2d => DataInterfaceMeta {
                class: BindingClass::Field,
                bindings: B_TEX2D,
                functions: F_TEX2D,
            },
            BuiltinDataInterface::SampleTexture3d => DataInterfaceMeta {
                class: BindingClass::Field,
                bindings: B_TEX3D,
                functions: F_TEX3D,
            },
            BuiltinDataInterface::SampleSdf => DataInterfaceMeta {
                class: BindingClass::Field,
                bindings: B_SDF,
                functions: F_SDF,
            },
            BuiltinDataInterface::SampleVdb => DataInterfaceMeta {
                class: BindingClass::Field,
                bindings: B_VDB,
                functions: F_VDB,
            },
            BuiltinDataInterface::SamplePointCache => DataInterfaceMeta {
                class: BindingClass::Field,
                bindings: B_POINT_CACHE,
                functions: F_POINT_CACHE,
            },
            BuiltinDataInterface::SampleCamera => DataInterfaceMeta {
                class: BindingClass::Scene,
                bindings: B_CAMERA,
                functions: F_CAMERA,
            },
            BuiltinDataInterface::SampleDepth => DataInterfaceMeta {
                class: BindingClass::Scene,
                bindings: B_DEPTH,
                functions: F_DEPTH,
            },
            BuiltinDataInterface::SampleNormal => DataInterfaceMeta {
                class: BindingClass::Scene,
                bindings: B_NORMAL,
                functions: F_NORMAL,
            },
            BuiltinDataInterface::SampleLight => DataInterfaceMeta {
                class: BindingClass::Scene,
                bindings: B_LIGHT,
                functions: F_LIGHT,
            },
            BuiltinDataInterface::SampleRayTraceScene => DataInterfaceMeta {
                class: BindingClass::Scene,
                bindings: B_RAYTRACE,
                functions: F_RAYTRACE,
            },
            BuiltinDataInterface::SampleGiProbe => DataInterfaceMeta {
                class: BindingClass::Scene,
                bindings: B_GI,
                functions: F_GI,
            },
            BuiltinDataInterface::SampleAudioSpectrum => DataInterfaceMeta {
                class: BindingClass::Signal,
                bindings: B_AUDIO,
                functions: F_AUDIO,
            },
            BuiltinDataInterface::SampleCurve => DataInterfaceMeta {
                class: BindingClass::Signal,
                bindings: B_CURVE,
                functions: F_CURVE,
            },
            BuiltinDataInterface::SampleGlobal => DataInterfaceMeta {
                class: BindingClass::Signal,
                bindings: B_GLOBAL,
                functions: F_GLOBAL,
            },
            BuiltinDataInterface::SampleUserParam => DataInterfaceMeta {
                class: BindingClass::Interaction,
                bindings: B_USER_PARAM,
                functions: F_USER_PARAM,
            },
            BuiltinDataInterface::SampleGrid => DataInterfaceMeta {
                class: BindingClass::Interaction,
                bindings: B_GRID,
                functions: F_GRID,
            },
            BuiltinDataInterface::SampleNeighbor => DataInterfaceMeta {
                class: BindingClass::Interaction,
                bindings: B_NEIGHBOR,
                functions: F_NEIGHBOR,
            },
        }
    }

    /// The category this interface belongs to.
    #[must_use]
    pub const fn class(self) -> BindingClass {
        self.meta().class
    }

    /// The `GPU` resources this interface binds.
    #[must_use]
    pub const fn binding_decls(self) -> &'static [ResourceDecl] {
        self.meta().bindings
    }

    /// The `sample_*` function names this interface exposes to modules.
    #[must_use]
    pub const fn sample_functions(self) -> &'static [&'static str] {
        self.meta().functions
    }

    /// The stable ordinal used for serialisation and registry indexing.
    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self as u32
    }

    /// Reconstructs an interface from its [`BuiltinDataInterface::ordinal`];
    /// returns `None` for an out-of-range value so the mapping round-trips.
    #[must_use]
    pub const fn from_ordinal(value: u32) -> Option<BuiltinDataInterface> {
        let index = value as usize;
        if index < Self::ALL.len() {
            Some(Self::ALL[index])
        } else {
            None
        }
    }
}

impl DataInterface for BuiltinDataInterface {
    fn bindings(&self) -> &[ResourceDecl] {
        self.meta().bindings
    }

    fn parameter_blocks(&self) -> &[ParameterBlockDecl] {
        match self {
            Self::SampleCamera => P_CAMERA,
            Self::SampleGlobal => P_GLOBALS,
            Self::SampleUserParam => P_USER_PARAMS,
            _ => &[],
        }
    }

    fn emit_wesl_functions(&self, ctx: &mut CodegenCtx) {
        let meta = self.meta();
        for &decl in meta.bindings {
            let _ = ctx.declare_binding(decl);
        }
        for &name in meta.functions {
            ctx.push_function(name, data_interface_function_source(*self, name));
        }
    }
}

fn data_interface_function_source(interface: BuiltinDataInterface, name: &str) -> String {
    if interface == BuiltinDataInterface::SampleRayTraceScene {
        return match name {
            "trace_ray_closest_hit" => String::from(
                "fn trace_ray_closest_hit(id: u32) -> bool {\n    return scene_raytrace_hit[id] != 0u;\n}",
            ),
            "trace_ray_closest_distance" => String::from(
                "fn trace_ray_closest_distance(id: u32) -> f32 {\n    return scene_raytrace_distance[id];\n}",
            ),
            "trace_ray_closest_normal" => String::from(
                "fn trace_ray_closest_normal(id: u32) -> vec3<f32> {\n    return scene_raytrace_normal[id].xyz;\n}",
            ),
            "trace_ray_closest_material" => String::from(
                "fn trace_ray_closest_material(id: u32) -> u32 {\n    return scene_raytrace_material[id];\n}",
            ),
            "trace_ray_closest_back_face" => String::from(
                "fn trace_ray_closest_back_face(id: u32) -> bool {\n    return scene_raytrace_back_face[id] != 0u;\n}",
            ),
            "trace_ray_any" => String::from(
                "fn trace_ray_any(id: u32) -> bool {\n    return scene_raytrace_hit[id] != 0u;\n}",
            ),
            _ => unreachable!("ray-trace function is missing from its metadata"),
        };
    }
    let body = match (interface, name) {
        (BuiltinDataInterface::SampleMesh, "sample_mesh_position") => {
            "    return mesh_vertices[id];"
        }
        (BuiltinDataInterface::SampleMesh, "sample_mesh_normal") => {
            "    return mesh_normals[id];"
        }
        (BuiltinDataInterface::SampleMesh, "sample_mesh_barycentric") => {
            "    let u = fract(f32(mesh_indices[id]) * 0.7548776);\n    let v = fract(f32(mesh_indices[id]) * 0.5698403) * (1.0 - u);\n    return vec4<f32>(u, v, 1.0 - u - v, 1.0);"
        }
        (BuiltinDataInterface::SampleSkeletalMesh, "sample_skeletal_position") => {
            "    return skeletal_vertices[id];"
        }
        (BuiltinDataInterface::SampleSkeletalMesh, "sample_skeletal_velocity") => {
            "    return skeletal_velocities[id];"
        }
        (BuiltinDataInterface::SampleSpline, "sample_spline_point") => {
            "    return spline_control_points[id];"
        }
        (BuiltinDataInterface::SampleSpline, "sample_spline_tangent") => {
            "    return normalize(spline_control_points[id]);"
        }
        (BuiltinDataInterface::SampleTexture2d, _) => {
            "    return textureLoad(field_texture_2d, vec2<i32>(i32(id), 0), 0);"
        }
        (BuiltinDataInterface::SampleTexture3d, _) => {
            "    return textureLoad(field_texture_3d, vec3<i32>(i32(id), 0, 0), 0);"
        }
        (BuiltinDataInterface::SampleSdf, "sample_sdf_distance") => {
            "    return textureLoad(sdf_volume, vec3<i32>(i32(id), 0, 0), 0);"
        }
        (BuiltinDataInterface::SampleSdf, "sample_sdf_gradient") => {
            "    let center = textureLoad(sdf_volume, vec3<i32>(i32(id), 0, 0), 0).x;\n    let right = textureLoad(sdf_volume, vec3<i32>(i32(id) + 1, 0, 0), 0).x;\n    return vec4<f32>(right - center, 0.0, 0.0, 0.0);"
        }
        (BuiltinDataInterface::SampleVdb, _) => {
            "    return vec4<f32>(f32(vdb_tree[id]), 0.0, 0.0, 1.0);"
        }
        (BuiltinDataInterface::SamplePointCache, _) => {
            "    return point_cache[id];"
        }
        (BuiltinDataInterface::SampleCamera, _) => "    return camera;",
        (BuiltinDataInterface::SampleDepth, _) => {
            "    return textureLoad(scene_depth, vec2<i32>(i32(id), 0), 0);"
        }
        (BuiltinDataInterface::SampleNormal, _) => {
            "    return textureLoad(scene_normal, vec2<i32>(i32(id), 0), 0);"
        }
        (BuiltinDataInterface::SampleLight, _) => {
            "    return vec4<f32>(f32(clustered_lights[id]), 0.0, 0.0, 1.0);"
        }
        (BuiltinDataInterface::SampleGiProbe, _) => {
            "    return textureLoad(gi_irradiance, vec3<i32>(i32(id), 0, 0), 0);"
        }
        (BuiltinDataInterface::SampleAudioSpectrum, _) => {
            "    return vec4<f32>(f32(audio_spectrum[id]), 0.0, 0.0, 1.0);"
        }
        (BuiltinDataInterface::SampleCurve, _) => {
            "    let count = arrayLength(&signal_curve);\n    if (count == 0u) { return vec4<f32>(0.0); }\n    return signal_curve[min(id, count - 1u)];"
        }
        (BuiltinDataInterface::SampleGlobal, _) => "    return globals;",
        (BuiltinDataInterface::SampleUserParam, _) => "    return user_params;",
        (BuiltinDataInterface::SampleGrid, _) => {
            "    return vec4<f32>(f32(interaction_grid[id]), 0.0, 0.0, 1.0);"
        }
        (BuiltinDataInterface::SampleNeighbor, _) => {
            "    return vec4<f32>(f32(neighbor_list[id]), 0.0, 0.0, 1.0);"
        }
        _ => unreachable!("builtin data-interface function is missing from its metadata"),
    };
    // The return type follows the interface's declared value type instead of a
    // blanket `vec4<f32>` contract. `SampleDepth` is the single exception today:
    // `B_DEPTH` declares `scene_depth` via `ResourceDecl::depth_texture2d`, which
    // the compiler emits as `texture_depth_2d`, and `textureLoad` on a depth
    // texture yields a scalar `f32` depth. Emitting `-> vec4<f32>` for it makes
    // the generated WGSL fail naga validation with `InvalidReturnType`, so the
    // signature has to match the declaration rather than the majority of query
    // interfaces. `SampleRayTraceScene` above already returns bool/f32/vec3/u32
    // per entry point, so heterogeneous signatures are the established contract.
    let return_type = match interface {
        BuiltinDataInterface::SampleDepth => "f32",
        _ => "vec4<f32>",
    };
    format!("fn {name}(id: u32) -> {return_type} {{\n{body}\n}}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn stage_kind_ordinals_round_trip() {
        for (index, kind) in StageKind::ALL.iter().enumerate() {
            let ordinal = kind.ordinal();
            assert_eq!(ordinal as usize, index);
            assert_eq!(StageKind::from_ordinal(ordinal), Some(*kind));
        }
        assert_eq!(StageKind::from_ordinal(StageKind::ALL.len() as u32), None);
    }

    #[test]
    fn stage_kind_default_domains() {
        assert_eq!(
            StageKind::Force.default_domain(),
            IterationDomain::PerParticle
        );
        assert_eq!(
            StageKind::Constraint.default_domain(),
            IterationDomain::PerConstraint
        );
        assert_eq!(StageKind::Event.default_domain(), IterationDomain::PerEvent);
    }

    #[test]
    fn module_stage_mapping_is_correct() {
        assert_eq!(BuiltinModule::SpawnRate.stage(), StageKind::Emit);
        assert_eq!(BuiltinModule::SetPosition.stage(), StageKind::Init);
        assert_eq!(BuiltinModule::Gravity.stage(), StageKind::Force);
        assert_eq!(BuiltinModule::CollisionPlane.stage(), StageKind::Collision);
        assert_eq!(
            BuiltinModule::DistanceConstraint.stage(),
            StageKind::Constraint
        );
        assert_eq!(BuiltinModule::AgeKill.stage(), StageKind::Lifecycle);
        assert_eq!(BuiltinModule::EmitOnDeath.stage(), StageKind::Event);
    }

    #[test]
    fn module_required_attributes_are_correct() {
        assert_eq!(
            BuiltinModule::Gravity.required_attributes(),
            &[AttributeSemantic::Velocity]
        );
        assert_eq!(
            BuiltinModule::SetPosition.required_attributes(),
            &[AttributeSemantic::Position]
        );
        assert!(BuiltinModule::AgeKill
            .required_attributes()
            .contains(&AttributeSemantic::Alive));
        assert!(BuiltinModule::VectorField
            .required_attributes()
            .contains(&AttributeSemantic::Position));
    }

    #[test]
    fn random_range_writes_size_and_binds_range_uniform() {
        assert_eq!(
            BuiltinModule::RandomRange.required_attributes(),
            &[AttributeSemantic::Size]
        );
        // It still binds its range uniform, so it is not resource-free.
        assert_eq!(BuiltinModule::RandomRange.resources().len(), 1);
    }

    #[test]
    fn module_registry_is_fully_covered_and_stable() {
        assert_eq!(BuiltinModule::ALL.len(), 41);
        let mut kernels: Vec<&str> = Vec::new();
        for (index, module) in BuiltinModule::ALL.iter().enumerate() {
            assert_eq!(module.ordinal() as usize, index);
            assert_eq!(BuiltinModule::from_ordinal(module.ordinal()), Some(*module));
            assert!(!module.kernel_name().is_empty());
            assert!(
                !kernels.contains(&module.kernel_name()),
                "duplicate kernel name"
            );
            kernels.push(module.kernel_name());
        }
        assert_eq!(
            BuiltinModule::from_ordinal(BuiltinModule::ALL.len() as u32),
            None
        );
    }

    #[test]
    fn module_metadata_is_deterministic() {
        for module in BuiltinModule::ALL {
            assert_eq!(module.stage(), module.stage());
            assert_eq!(module.required_attributes(), module.required_attributes());
            assert_eq!(module.kernel_name(), module.kernel_name());
        }
    }

    #[test]
    fn data_interface_classification_is_correct() {
        assert_eq!(
            BuiltinDataInterface::SampleMesh.class(),
            BindingClass::Geometry
        );
        assert_eq!(BuiltinDataInterface::SampleSdf.class(), BindingClass::Field);
        assert_eq!(
            BuiltinDataInterface::SampleCamera.class(),
            BindingClass::Scene
        );
        assert_eq!(
            BuiltinDataInterface::SampleGlobal.class(),
            BindingClass::Signal
        );
        assert_eq!(
            BuiltinDataInterface::SampleGrid.class(),
            BindingClass::Interaction
        );
    }

    #[test]
    fn data_interface_registry_round_trips() {
        assert_eq!(BuiltinDataInterface::ALL.len(), 20);
        for (index, interface) in BuiltinDataInterface::ALL.iter().enumerate() {
            assert_eq!(interface.ordinal() as usize, index);
            assert_eq!(
                BuiltinDataInterface::from_ordinal(interface.ordinal()),
                Some(*interface)
            );
            assert!(!interface.sample_functions().is_empty());
            assert!(!interface.binding_decls().is_empty());
        }
        assert_eq!(
            BuiltinDataInterface::from_ordinal(BuiltinDataInterface::ALL.len() as u32),
            None
        );
    }

    #[test]
    fn binding_class_round_trips() {
        for (index, class) in BindingClass::ALL.iter().enumerate() {
            assert_eq!(class.ordinal() as usize, index);
            assert_eq!(BindingClass::from_ordinal(class.ordinal()), Some(*class));
        }
        assert_eq!(
            BindingClass::from_ordinal(BindingClass::ALL.len() as u32),
            None
        );
    }

    #[test]
    fn codegen_ctx_accumulates_fragments_and_bindings() {
        let mut ctx = CodegenCtx::new();
        assert!(ctx.is_empty());
        BuiltinModule::Gravity.emit_wesl(&mut ctx);
        BuiltinModule::Drag.emit_wesl(&mut ctx);
        assert_eq!(ctx.fragment_count(), 2);
        assert_eq!(ctx.binding_count(), 2);
        assert_eq!(ctx.fragments()[0], "ember_kernel_gravity(particle_index);");
        assert_eq!(ctx.bindings()[0].name, "gravity");
        let source = ctx.assembled_source();
        assert_eq!(
            source,
            "ember_kernel_gravity(particle_index);\nember_kernel_drag(particle_index);"
        );
    }

    #[test]
    fn codegen_ctx_dedups_shared_bindings() {
        let mut ctx = CodegenCtx::new();
        // Both spawn distributions share the `spawn_shape` uniform.
        BuiltinModule::SpawnPoint.emit_wesl(&mut ctx);
        BuiltinModule::SpawnSphere.emit_wesl(&mut ctx);
        assert_eq!(ctx.fragment_count(), 2);
        assert_eq!(ctx.binding_count(), 1);
        assert_eq!(ctx.bindings()[0].name, "spawn_shape");
    }

    #[test]
    fn declare_binding_reports_novelty() {
        let mut ctx = CodegenCtx::new();
        let decl = ResourceDecl::uniform("gravity", 2, 0);
        assert!(ctx.declare_binding(decl));
        assert!(!ctx.declare_binding(decl));
        assert_eq!(ctx.binding_count(), 1);
    }

    #[test]
    fn setter_module_declares_and_uses_parameter_uniform() {
        let mut ctx = CodegenCtx::new();
        BuiltinModule::SetPosition.emit_wesl(&mut ctx);
        assert_eq!(ctx.fragment_count(), 1);
        assert_eq!(ctx.binding_count(), 1);
        assert_eq!(ctx.bindings()[0].name, "set_position");
        assert_eq!(
            BuiltinModule::SetPosition.parameter_blocks()[0].resource,
            "set_position"
        );
        assert_eq!(
            ctx.fragments()[0],
            "ember_kernel_set_position(particle_index);"
        );

        let mut functions = CodegenCtx::new();
        BuiltinModule::SetPosition.emit_wesl_functions(&mut functions);
        assert!(functions
            .functions()
            .any(|source| source.contains("set_position.value.xyz")));
    }

    #[test]
    fn setter_kernels_are_parameter_driven() {
        let cases = [
            (BuiltinModule::SetPosition, "set_position.value.xyz"),
            (BuiltinModule::SetVelocity, "set_velocity.value.xyz"),
            (BuiltinModule::SetColor, "set_color.value"),
            (BuiltinModule::SetSize, "set_size.value.x"),
            (BuiltinModule::SetRotation, "set_rotation.value.x"),
        ];

        for (module, expected) in cases {
            assert_eq!(module.resources().len(), 1);
            assert_eq!(module.parameter_blocks().len(), 1);
            assert_eq!(
                module.parameter_blocks()[0].resource,
                module.resources()[0].name
            );

            let mut ctx = CodegenCtx::new();
            module.emit_wesl_functions(&mut ctx);
            let source = ctx
                .functions()
                .find(|source| source.contains(&format!("fn {}", module.kernel_function_name())))
                .expect("module kernel function should be emitted");
            assert!(source.contains(expected), "{source}");
        }
    }

    #[test]
    fn non_constant_spawn_and_field_kernels_use_declared_inputs() {
        let cases = [
            (
                BuiltinModule::SpawnMeshSurface,
                &[
                    "spawn_mesh_vertices",
                    "spawn_mesh_indices",
                    "spawn_mesh_params.value",
                ] as &[&str],
            ),
            (
                BuiltinModule::SpawnSkeleton,
                &[
                    "spawn_skeleton_vertices",
                    "spawn_skeleton_indices",
                    "spawn_skeleton_params.value",
                ],
            ),
            (
                BuiltinModule::SpawnSdfSurface,
                &[
                    "textureDimensions(spawn_sdf",
                    "textureLoad(spawn_sdf",
                    "spawn_sdf_origin.value",
                ],
            ),
            (
                BuiltinModule::VectorField,
                &[
                    "ember_attr_position[index]",
                    "vector_field_params.extent",
                    "textureLoad(vector_field",
                ],
            ),
            (
                BuiltinModule::CollisionDepth,
                &[
                    "depth_params.value",
                    "textureDimensions(depth_buffer",
                    "textureLoad(depth_buffer",
                ],
            ),
            (
                BuiltinModule::CollisionSdf,
                &[
                    "collision_sdf_origin.value",
                    "collision_sdf_extent.value",
                    "gradient",
                ],
            ),
        ];

        for (module, expected_fragments) in cases {
            for resource in module.resources() {
                assert!(
                    module
                        .parameter_blocks()
                        .iter()
                        .any(|block| block.resource == resource.name)
                        || !matches!(resource.kind, ResourceKind::Uniform),
                    "resource {} lacks a matching parameter schema",
                    resource.name
                );
            }

            let mut ctx = CodegenCtx::new();
            module.emit_wesl_functions(&mut ctx);
            let source = ctx
                .functions()
                .find(|source| source.contains(&format!("fn {}", module.kernel_function_name())))
                .expect("module kernel function should be emitted");
            for expected in expected_fragments {
                assert!(source.contains(expected), "missing {expected} in {source}");
            }
        }
    }

    #[test]
    fn constraint_and_event_modules_use_the_invocation_index() {
        for module in [
            BuiltinModule::DistanceConstraint,
            BuiltinModule::BendConstraint,
            BuiltinModule::VolumeConstraint,
            BuiltinModule::EmitOnDeath,
            BuiltinModule::EmitOnCollision,
            BuiltinModule::EmitOnSpawn,
            BuiltinModule::EmitOnCondition,
        ] {
            let mut context = CodegenCtx::new();
            module.emit_wesl(&mut context);
            assert_eq!(
                context.fragments()[0],
                alloc::format!("{}(invocation_index);", module.kernel_function_name())
            );
        }
    }

    #[test]
    fn data_interface_emits_functions_and_bindings() {
        let mut ctx = CodegenCtx::new();
        BuiltinDataInterface::SampleGlobal.emit_wesl_functions(&mut ctx);
        assert_eq!(ctx.binding_count(), 1);
        assert_eq!(ctx.bindings()[0].name, "globals");
        assert_eq!(ctx.functions().count(), 4);
        assert!(ctx
            .functions()
            .any(|source| source.contains("fn global_time(id: u32) -> vec4<f32>")));
        assert!(ctx
            .assembled_source()
            .contains("fn random_stream(id: u32) -> vec4<f32> {"));
    }

    #[test]
    fn traits_dispatch_dynamically() {
        let module: &dyn EmberModule = &BuiltinModule::Gravity;
        assert_eq!(module.stage(), StageKind::Force);
        assert_eq!(module.required_attributes(), &[AttributeSemantic::Velocity]);
        assert_eq!(module.resources().len(), 1);

        let interface: &dyn DataInterface = &BuiltinDataInterface::SampleMesh;
        assert_eq!(interface.bindings().len(), 3);
    }

    #[test]
    fn resource_access_is_reported() {
        assert!(!ResourceDecl::uniform("u", 0, 0).is_writable());
        assert!(!ResourceDecl::buffer("b", 0, 0).is_writable());
        assert!(ResourceDecl::storage_rw("s", 0, 0).is_writable());
    }

    #[test]
    fn empty_codegen_ctx_is_a_no_op() {
        let ctx = CodegenCtx::new();
        assert!(ctx.is_empty());
        assert_eq!(ctx.fragment_count(), 0);
        assert_eq!(ctx.binding_count(), 0);
        assert_eq!(ctx.assembled_source(), "");
    }

    #[test]
    fn raytrace_contract_accepts_complete_hit_and_preserves_payload() {
        let hit = ParticleCollisionInput::Hit {
            distance: 2.5,
            normal: Vec3::new(0.0, 1.0, 0.0),
            material_slot: 7,
            back_face: true,
        };
        let input = ParticleRaytraceInput {
            query: RayCollisionQuery {
                origin: Vec3::ZERO,
                direction: Vec3::new(0.0, -1.0, 0.0),
                max_distance: 3.0,
                radius: 0.25,
            },
            result: hit,
        };

        assert_eq!(input.validate(), Ok(()));
        assert_eq!(
            hit.as_ray_hit(),
            Some(RayHit {
                distance: 2.5,
                normal: Vec3::new(0.0, 1.0, 0.0),
                material_slot: 7,
                back_face: true,
            })
        );
    }

    #[test]
    fn raytrace_contract_rejects_invalid_hit_fields() {
        let query = RayCollisionQuery {
            origin: Vec3::ZERO,
            direction: Vec3::new(1.0, 0.0, 0.0),
            max_distance: 1.0,
            radius: 0.0,
        };

        assert_eq!(
            ParticleRaytraceInput {
                query,
                result: ParticleCollisionInput::Hit {
                    distance: -0.1,
                    normal: Vec3::new(0.0, 1.0, 0.0),
                    material_slot: 0,
                    back_face: false,
                },
            }
            .validate(),
            Err(ModuleContractError::InvalidCollisionDistance)
        );
        assert_eq!(
            ParticleRaytraceInput {
                query,
                result: ParticleCollisionInput::Hit {
                    distance: 0.1,
                    normal: Vec3::ZERO,
                    material_slot: 0,
                    back_face: false,
                },
            }
            .validate(),
            Err(ModuleContractError::InvalidCollisionNormal)
        );
        assert_eq!(
            ParticleRaytraceInput {
                query,
                result: ParticleCollisionInput::Hit {
                    distance: 1.1,
                    normal: Vec3::new(0.0, 1.0, 0.0),
                    material_slot: 0,
                    back_face: false,
                },
            }
            .validate(),
            Err(ModuleContractError::HitOutsideRayQueryRange)
        );
    }

    #[test]
    fn raytrace_contract_rejects_hit_for_inactive_query() {
        let input = ParticleRaytraceInput {
            query: RayCollisionQuery {
                origin: Vec3::ZERO,
                direction: Vec3::ZERO,
                max_distance: 1.0,
                radius: 0.0,
            },
            result: ParticleCollisionInput::Hit {
                distance: 0.0,
                normal: Vec3::new(0.0, 1.0, 0.0),
                material_slot: 0,
                back_face: false,
            },
        };

        assert_eq!(
            input.validate(),
            Err(ModuleContractError::HitForInactiveRayQuery)
        );
        assert_eq!(
            (ParticleRaytraceInput {
                result: ParticleCollisionInput::Miss,
                ..input
            })
            .validate(),
            Ok(())
        );
    }

    #[test]
    fn event_contract_requires_matching_kind_and_inputs() {
        let payload = |kind| EventPayload::new(kind, 12, Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0), 0.5);
        let collision = ParticleCollisionInput::Hit {
            distance: 0.25,
            normal: Vec3::new(0.0, 1.0, 0.0),
            material_slot: 4,
            back_face: false,
        };
        let condition = ParticleConditionInput {
            passed: true,
            value: 2.0,
            threshold: 1.0,
        };

        assert_eq!(
            BuiltinModule::EmitOnDeath.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnDeath),
                collision: ParticleCollisionInput::Miss,
                condition: None,
            }),
            Ok(())
        );
        assert_eq!(
            BuiltinModule::EmitOnCollision.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnCollision),
                collision,
                condition: None,
            }),
            Ok(())
        );
        assert_eq!(
            BuiltinModule::EmitOnSpawn.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnSpawn),
                collision: ParticleCollisionInput::Miss,
                condition: None,
            }),
            Ok(())
        );
        assert_eq!(
            BuiltinModule::EmitOnCondition.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnCondition),
                collision: ParticleCollisionInput::Miss,
                condition: Some(condition),
            }),
            Ok(())
        );

        let spawn_input = ParticleEventInput {
            payload: payload(EventKind::OnSpawn),
            collision: ParticleCollisionInput::Miss,
            condition: None,
        };
        assert_eq!(
            BuiltinModule::EmitOnDeath.validate_event_input(&spawn_input),
            Err(ModuleContractError::EventKindMismatch {
                expected: EventKind::OnDeath,
                actual: EventKind::OnSpawn,
            })
        );
        assert_eq!(
            BuiltinModule::EmitOnCollision.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnCollision),
                collision: ParticleCollisionInput::Miss,
                condition: None,
            }),
            Err(ModuleContractError::MissingCollisionHit)
        );
        assert_eq!(
            BuiltinModule::EmitOnSpawn.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnSpawn),
                collision,
                condition: None,
            }),
            Err(ModuleContractError::UnexpectedCollisionHit)
        );
        assert_eq!(
            BuiltinModule::EmitOnCondition.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnCondition),
                collision: ParticleCollisionInput::Miss,
                condition: None,
            }),
            Err(ModuleContractError::MissingConditionInput)
        );
        assert_eq!(
            BuiltinModule::EmitOnDeath.validate_event_input(&ParticleEventInput {
                payload: payload(EventKind::OnDeath),
                collision: ParticleCollisionInput::Miss,
                condition: Some(condition),
            }),
            Err(ModuleContractError::UnexpectedConditionInput)
        );
        assert_eq!(
            BuiltinModule::Gravity.validate_event_input(&spawn_input),
            Err(ModuleContractError::NotAnEventModule)
        );
    }

    #[test]
    fn event_contract_rejects_invalid_payload_and_condition_scalars() {
        let invalid_payload = ParticleEventInput {
            payload: EventPayload::new(
                EventKind::OnSpawn,
                0,
                Vec3::new(f32::NAN, 0.0, 0.0),
                Vec3::ZERO,
                0.0,
            ),
            collision: ParticleCollisionInput::Miss,
            condition: None,
        };
        assert_eq!(
            BuiltinModule::EmitOnSpawn.validate_event_input(&invalid_payload),
            Err(ModuleContractError::InvalidEventVector)
        );

        let invalid_condition = ParticleEventInput {
            payload: EventPayload::new(EventKind::OnCondition, 0, Vec3::ZERO, Vec3::ZERO, 0.0),
            collision: ParticleCollisionInput::Miss,
            condition: Some(ParticleConditionInput {
                passed: false,
                value: f32::INFINITY,
                threshold: 0.0,
            }),
        };
        assert_eq!(
            BuiltinModule::EmitOnCondition.validate_event_input(&invalid_condition),
            Err(ModuleContractError::InvalidConditionScalar)
        );
    }

    #[test]
    fn raytrace_and_event_codegen_expose_explicit_contract_fields() {
        let mut collision_ctx = CodegenCtx::new();
        BuiltinModule::CollisionRaytrace.emit_wesl(&mut collision_ctx);
        BuiltinModule::CollisionRaytrace.emit_wesl_functions(&mut collision_ctx);
        let collision_source = collision_ctx.assembled_source();
        for field in [
            "collision_raytrace_hit",
            "collision_raytrace_distance",
            "collision_raytrace_normal",
            "collision_raytrace_material",
            "collision_raytrace_back_face",
        ] {
            assert!(
                collision_ctx
                    .bindings()
                    .iter()
                    .any(|binding| binding.name == field),
                "missing binding {field}"
            );
        }
        for field in [
            "collision_raytrace_hit",
            "collision_raytrace_distance",
            "collision_raytrace_normal",
            "collision_raytrace_back_face",
        ] {
            assert!(
                collision_source.contains(field),
                "missing kernel field {field}"
            );
        }
        assert!(!collision_source.contains("raytrace_tlas"));
        assert!(!collision_source.contains("scene_word"));

        let mut event_ctx = CodegenCtx::new();
        BuiltinModule::EmitOnCondition.emit_wesl(&mut event_ctx);
        BuiltinModule::EmitOnCondition.emit_wesl_functions(&mut event_ctx);
        let event_source = event_ctx.assembled_source();
        for field in [
            "event_input_kind",
            "event_input_origin",
            "event_input_position",
            "event_input_velocity",
            "event_input_age",
            "event_input_collision_hit",
            "event_input_collision_distance",
            "event_input_collision_normal",
            "event_input_condition_passed",
            "event_output_position",
            "event_output_collision_normal",
        ] {
            assert!(event_source.contains(field), "missing {field}");
        }
        assert!(!event_source.contains("ember_attr_particle_id[index]"));
        assert!(!event_source.contains("ember_attr_age[index] > 0.0"));
        assert!(!event_source.contains("dot(ember_attr_velocity[index]"));
    }

    #[test]
    fn raytrace_scene_interface_returns_structured_results() {
        let mut ctx = CodegenCtx::new();
        BuiltinDataInterface::SampleRayTraceScene.emit_wesl_functions(&mut ctx);
        let source = ctx.assembled_source();

        for function in [
            "trace_ray_closest_hit",
            "trace_ray_closest_distance",
            "trace_ray_closest_normal",
            "trace_ray_closest_material",
            "trace_ray_closest_back_face",
            "trace_ray_any",
        ] {
            assert!(
                source.contains(&format!("fn {function}")),
                "missing {function}"
            );
        }
        for field in [
            "scene_raytrace_hit",
            "scene_raytrace_distance",
            "scene_raytrace_normal",
            "scene_raytrace_material",
            "scene_raytrace_back_face",
        ] {
            assert!(source.contains(field), "missing {field}");
        }
        assert!(!source.contains("raytrace_tlas"));
    }
}
