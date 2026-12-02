//! Explicit compiled material execution tables.
//!
//! The table is the only place where authoring identities become hot-path
//! indices.  A package can enter the table only through a validated
//! [`CompiledEntry`], and every binding is checked against the owning plan,
//! program, package and permutation space before it is returned.

use alloc::{collections::BTreeMap, string::String, sync::Arc, vec::Vec};

use prism_render_architecture::abi::{AbiHash, AbiVersion};
use prism_render_architecture::shader_package::{
    ArtifactDigest, ExecutionFamily, ModuleId, PackageState, PermutationError, PermutationIndex,
    PermutationSpace, ShaderPackageId, ShaderPackageManifest, ShaderPackageRegistry,
    ShaderPackageVariantManifest, VariantManifestError,
};

use crate::{
    compile_optical_response_body, BlendDomain, BuiltinProgram, ChannelMask, CompiledEntry,
    OpticalCodegenError, OpticalOp, OpticalProgram, OpticalTerminalResolver, ProgramId, ProgramRef,
    ResponseChannel, ResponseManifest, ResponseMaskSource, ShadingPlan,
};

#[cfg(test)]
#[path = "../text/unit/optical_source_sharing.rs"]
mod source_sharing_tests;

/// GPU response-program kind written by the execution-table upload.
pub const RESPONSE_PROGRAM_KIND_LIT: u32 = 0;
pub const RESPONSE_PROGRAM_KIND_NPR: u32 = 1;
pub const RESPONSE_PROGRAM_KIND_UNLIT: u32 = 2;
pub const RESPONSE_PROGRAM_KIND_CUSTOM: u32 = 3;

/// Fixed ABI width of one execution-plan row. Keeping the row a multiple of
/// 16 bytes makes storage-buffer indexing portable and leaves explicit slots
/// for mask resolution rather than encoding semantics in a hash.
pub const EXECUTION_PLAN_ROW_WORDS: usize = 8;
/// Fixed ABI width of one admitted optical-program descriptor row.
pub const OPTICAL_PROGRAM_ROW_WORDS: usize = 8;
/// Fixed ABI width of one canonical optical instruction row.
pub const OPTICAL_NODE_ROW_WORDS: usize = 12;
pub const EXECUTION_MASK_NONE: u32 = 0;
pub const EXECUTION_MASK_TEXTURE: u32 = 1;
pub const EXECUTION_MASK_VERTEX_ATTRIBUTE: u32 = 2;
pub const EXECUTION_MASK_UV_CHANNEL: u32 = 3;
pub const EXECUTION_MASK_REGION: u32 = 4;
pub const EXECUTION_MASK_DYNAMIC_CHANNEL: u32 = 5;

/// The kind of dense table index that failed validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionTable {
    Plan,
    Program,
    Package,
    OpticalProgram,
}

/// A checked dense index into one execution table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct PlanIndex(u32);

/// A checked dense index into the compiled response-program table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct ResponseProgramIndex(u32);

/// A checked dense index into the verified shader-package table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct PackageIndex(u32);

/// A checked dense index into the admitted optical-program table.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct OpticalProgramIndex(u32);

pub type ShadingPlanIndex = PlanIndex;
pub type ProgramIndex = ResponseProgramIndex;

macro_rules! dense_index_impl {
    ($name:ident, $kind:expr) => {
        impl $name {
            /// The raw value which is never a valid table index.
            pub const INVALID: u32 = u32::MAX;

            /// Builds an index only when `raw` addresses an existing entry.
            pub fn from_raw(raw: u32, len: usize) -> Result<Self, MaterialExecutionError> {
                if raw == Self::INVALID {
                    return Err(MaterialExecutionError::ReservedIndex { kind: $kind });
                }
                if (raw as usize) >= len {
                    return Err(MaterialExecutionError::IndexOutOfBounds {
                        kind: $kind,
                        index: raw,
                        len,
                    });
                }
                Ok(Self(raw))
            }

            /// Returns the dense table coordinate.
            #[must_use]
            pub const fn get(self) -> u32 {
                self.0
            }
        }
    };
}

dense_index_impl!(PlanIndex, ExecutionTable::Plan);
dense_index_impl!(ResponseProgramIndex, ExecutionTable::Program);
dense_index_impl!(PackageIndex, ExecutionTable::Package);
dense_index_impl!(OpticalProgramIndex, ExecutionTable::OpticalProgram);

/// Errors raised while building or resolving execution bindings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaterialExecutionError {
    ReservedIndex {
        kind: ExecutionTable,
    },
    IndexOutOfBounds {
        kind: ExecutionTable,
        index: u32,
        len: usize,
    },
    InvalidProgramId,
    PackageUnavailable,
    PackageNotReady,
    PackageNotVerified,
    PackageChanged,
    PackageCodeChanged,
    DuplicateProgram(ProgramRef),
    DuplicatePlan,
    UnknownProgram(ResponseProgramIndex),
    PackageMismatch {
        program: ResponseProgramIndex,
        expected: PackageIndex,
        found: PackageIndex,
    },
    PlanProgramMismatch {
        plan: PlanIndex,
        program: ResponseProgramIndex,
    },
    InvalidPlanShape,
    InvalidBlendedChannels,
    InvalidExecutionFamily,
    Permutation(PermutationError),
    PermutationCountMismatch {
        declared: u64,
        actual: u64,
    },
    VariantManifest(VariantManifestError),
    UnresolvedMaskSource(String),
    InvalidOpticalProgram,
    MissingOpticalSource(OpticalProgramIndex),
    MissingOpticalResponseSource,
    OpticalCodegen(OpticalCodegenError),
}

/// One verified package table entry.
#[derive(Clone, Debug)]
pub struct MaterialExecutionPackage {
    manifest: ShaderPackageManifest,
    digest: ArtifactDigest,
}

impl MaterialExecutionPackage {
    #[must_use]
    pub fn manifest(&self) -> &ShaderPackageManifest {
        &self.manifest
    }

    #[must_use]
    pub const fn digest(&self) -> ArtifactDigest {
        self.digest
    }
}

/// One compiled response-program table entry.
#[derive(Clone, Debug)]
pub struct MaterialExecutionProgram {
    program: ProgramRef,
    package: PackageIndex,
    module_id: ModuleId,
    permutations: PermutationSpace,
    digest: ArtifactDigest,
    /// The validated executable and its response-function source payload.
    /// Keeping this cold-path copy beside the dense identity lets the render
    /// linker build the finite WESL dispatch table without re-opening an
    /// authoring registry or inventing a fallback implementation.
    /// Registered programs carry their validated source artifact. Builtins are
    /// fixed in the native shader and therefore carry package identity only.
    compiled: Option<CompiledEntry>,
}

impl MaterialExecutionProgram {
    #[must_use]
    pub const fn program(&self) -> ProgramRef {
        self.program
    }

    #[must_use]
    pub const fn package(&self) -> PackageIndex {
        self.package
    }

    #[must_use]
    pub const fn module_id(&self) -> ModuleId {
        self.module_id
    }

    #[must_use]
    pub const fn permutations(&self) -> &PermutationSpace {
        &self.permutations
    }

    #[must_use]
    pub const fn digest(&self) -> ArtifactDigest {
        self.digest
    }

    #[must_use]
    pub fn compiled_entry(&self) -> Option<&CompiledEntry> {
        self.compiled.as_ref()
    }
}

#[derive(Clone, Debug)]
struct MaterialExecutionPlan {
    source: ShadingPlan,
    execution_family: ExecutionFamily,
    left: ResponseProgramIndex,
    right: Option<ResponseProgramIndex>,
    blended_channels: ChannelMask,
    mask_kind: u32,
    mask_index: u32,
    blend_domain: u32,
    optical_program: Option<OpticalProgramIndex>,
}

/// Resolves authoring mask names to stable runtime indices. Intrinsic masks
/// need no resolver; texture/channel names must be admitted by the owning
/// asset/material registry before entering the GPU table.
pub trait MaskSourceResolver {
    fn texture_index(&self, semantic: &str) -> Option<u32>;
}

fn resolve_mask_source(
    source: &ShadingPlan,
    resolver: Option<&dyn MaskSourceResolver>,
) -> Result<(u32, u32), MaterialExecutionError> {
    let ShadingPlan::MaskBlend { mask, .. } = source else {
        return Ok((EXECUTION_MASK_NONE, 0));
    };
    match mask {
        ResponseMaskSource::VertexAttr => Ok((EXECUTION_MASK_VERTEX_ATTRIBUTE, 0)),
        ResponseMaskSource::UvChannel => Ok((EXECUTION_MASK_UV_CHANNEL, 0)),
        ResponseMaskSource::RegionMask => Ok((EXECUTION_MASK_REGION, 0)),
        ResponseMaskSource::Channel(name) => crate::SURFACE_CHANNELS
            .iter()
            .find(|channel| channel.id == name)
            .map(|channel| (EXECUTION_MASK_DYNAMIC_CHANNEL, channel.header_word))
            .ok_or_else(|| MaterialExecutionError::UnresolvedMaskSource(name.clone())),
        ResponseMaskSource::Texture(name) => resolver
            .and_then(|resolver| resolver.texture_index(name))
            .map(|index| (EXECUTION_MASK_TEXTURE, index))
            .ok_or_else(|| MaterialExecutionError::UnresolvedMaskSource(name.clone())),
    }
}

fn blend_domain_word(source: &ShadingPlan) -> u32 {
    match source {
        ShadingPlan::Single { .. } => 0,
        ShadingPlan::MaskBlend { domain, .. } => match domain {
            crate::BlendDomain::FullRadiance => 0,
            crate::BlendDomain::DirectOnly => 1,
            crate::BlendDomain::CustomChannelMask(_) => 2,
        },
    }
}

fn validate_blended_channels(
    source: &ShadingPlan,
    blended_channels: ChannelMask,
) -> Result<(), MaterialExecutionError> {
    let expected = match source {
        ShadingPlan::Single { .. } => ChannelMask::default(),
        ShadingPlan::MaskBlend { domain, .. } => match domain {
            crate::BlendDomain::FullRadiance => ChannelMask::radiance(),
            crate::BlendDomain::DirectOnly => ChannelMask::one(crate::ResponseChannel::Direct),
            crate::BlendDomain::CustomChannelMask(channels) => *channels,
        },
    };

    // Require exact equality rather than merely a subset: the row is a runtime
    // contract, so accepting extra or omitted channels would let its domain
    // disagree with the authored plan. This also rejects non-radiance and
    // unknown bits because `expected` is derived only from legal plan values.
    let valid = match source {
        ShadingPlan::Single { .. } => blended_channels.0 == 0,
        ShadingPlan::MaskBlend { .. } => {
            expected.0 != 0
                && ChannelMask::radiance().contains(expected)
                && blended_channels == expected
        }
    };
    if valid {
        Ok(())
    } else {
        Err(MaterialExecutionError::InvalidBlendedChannels)
    }
}

/// A fully checked hot-path execution binding.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MaterialExecutionBinding {
    pub shading_plan_index: PlanIndex,
    pub response_program_index: ResponseProgramIndex,
    pub package_index: PackageIndex,
    pub permutation_index: PermutationIndex,
}

impl MaterialExecutionBinding {
    /// Returns the five words used by a GPU header extension: three dense
    /// table indices followed by the checked permutation's low/high words.
    #[must_use]
    pub const fn to_words(self) -> [u32; 5] {
        [
            self.shading_plan_index.get(),
            self.response_program_index.get(),
            self.package_index.get(),
            self.permutation_index.get() as u32,
            (self.permutation_index.get() >> 32) as u32,
        ]
    }
}

/// Compiled plan/program/package tables used to resolve material headers.
#[derive(Clone, Debug, Default)]
pub struct MaterialExecutionTables {
    // Clones retain an immutable publication receipt. Actual mutations replace
    // it before changing rows; no counter or content hash can wrap/alias it.
    publication: Arc<()>,
    plans: Vec<MaterialExecutionPlan>,
    programs: Vec<MaterialExecutionProgram>,
    packages: Vec<MaterialExecutionPackage>,
    optical_programs: Vec<OpticalProgram>,
    optical_response_sources: Vec<Option<Arc<str>>>,
    optical_coverage_sources: Vec<Option<Arc<str>>>,
    // Authored programs retain exact identities, while byte-identical code
    // shares one stable representative descriptor and one source allocation.
    optical_source_owners: Vec<Option<OpticalProgramIndex>>,
    optical_executables: Vec<OpticalProgramIndex>,
    // Digest lookup bounds cold-path comparisons to collision candidates;
    // byte equality remains authoritative even for a digest collision.
    optical_source_digest_index: BTreeMap<ArtifactDigest, Vec<OpticalProgramIndex>>,
}

impl MaterialExecutionTables {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether both catalogs are unchanged clones of one exact publication.
    /// Independently rebuilt catalogs conservatively require re-publication.
    /// Holding either receipt prevents allocator address reuse from aliasing it.
    #[must_use]
    pub fn same_publication(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.publication, &other.publication)
    }

    fn begin_catalog_change(&mut self) {
        self.publication = Arc::new(());
    }

    /// Builds the canonical builtin execution catalog used by the Native
    /// material path. Builtin responses are implemented by the fixed native
    /// shader, so this catalog contains verified package identity and dense
    /// plan/program rows but no registered response source.
    #[must_use]
    pub fn builtin() -> Self {
        let mut tables = Self::new();
        let permutations = PermutationSpace::new([1]);
        let programs = [
            BuiltinProgram::Lit,
            BuiltinProgram::Npr,
            BuiltinProgram::Unlit,
        ];
        let mut program_indices = Vec::with_capacity(programs.len());

        for program in programs {
            let name = match program {
                BuiltinProgram::Lit => "builtin.render_fabric.lit",
                BuiltinProgram::Npr => "builtin.render_fabric.npr",
                BuiltinProgram::Unlit => "builtin.render_fabric.unlit",
            };
            let package = ShaderPackageId::new(name);
            let digest = ArtifactDigest::from_bytes(name.as_bytes());
            let variants = ShaderPackageVariantManifest::from_digests(&permutations, [digest])
                .expect("the canonical builtin permutation manifest is valid");
            tables.packages.push(MaterialExecutionPackage {
                manifest: ShaderPackageManifest {
                    id: package,
                    source_revision: "builtin-material-v1".into(),
                    entry_point: "main".into(),
                    abi_version: AbiVersion::from_parts(1, 0),
                    abi_hash: AbiHash::from_bytes(
                        crate::response_source::RESPONSE_FUNCTION_ABI.as_bytes(),
                    ),
                    variants,
                },
                digest,
            });
            let package_index = PackageIndex(
                u32::try_from(tables.packages.len() - 1)
                    .expect("builtin package table fits in u32"),
            );
            let program_index = ResponseProgramIndex(
                u32::try_from(tables.programs.len()).expect("builtin program table fits in u32"),
            );
            tables.programs.push(MaterialExecutionProgram {
                program: ProgramRef::Builtin(program),
                package: package_index,
                module_id: ModuleId::SPINE,
                permutations: permutations.clone(),
                digest,
                compiled: None,
            });
            program_indices.push((program, program_index));
        }

        for (program, program_index) in program_indices {
            let family = match program {
                BuiltinProgram::Lit => ExecutionFamily::FusedBuiltin,
                BuiltinProgram::Npr | BuiltinProgram::Unlit => ExecutionFamily::SplitResponse,
            };
            tables.plans.push(MaterialExecutionPlan {
                source: ShadingPlan::single_builtin(program),
                execution_family: family,
                left: program_index,
                right: None,
                blended_channels: ChannelMask::default(),
                mask_kind: EXECUTION_MASK_NONE,
                mask_index: 0,
                blend_domain: 0,
                optical_program: None,
            });
        }
        tables
    }

    /// Builds the builtin catalog plus the canonical dynamic-channel blend
    /// plans consumed by the Native composition path. The base catalog remains
    /// intentionally small; scene-owned plans are still required for custom
    /// registered responses.
    #[must_use]
    pub fn builtin_with_mask_blends() -> Self {
        let mut tables = Self::builtin();
        let lit = tables
            .binding_for_plan(&ShadingPlan::single_builtin(BuiltinProgram::Lit))
            .expect("canonical builtin Lit plan has a binding")
            .response_program_index;
        let npr = tables
            .binding_for_plan(&ShadingPlan::single_builtin(BuiltinProgram::Npr))
            .expect("canonical builtin NPR plan has a binding")
            .response_program_index;
        let source = ShadingPlan::MaskBlend {
            left: ProgramRef::Builtin(BuiltinProgram::Lit),
            right: ProgramRef::Builtin(BuiltinProgram::Npr),
            mask: ResponseMaskSource::Channel("wetness".into()),
            domain: BlendDomain::DirectOnly,
        };
        tables
            .register_plan(
                source,
                lit,
                Some(npr),
                ExecutionFamily::Composition,
                ChannelMask::one(ResponseChannel::Direct),
            )
            .expect("canonical builtin Lit/NPR mask blend must validate");
        tables
    }

    /// Returns the zero-permutation binding for an exact plan in this table.
    /// The lookup is intentionally exact: a registered or masked plan cannot
    /// silently alias a builtin single-response binding.
    #[must_use]
    pub fn binding_for_plan(&self, source: &ShadingPlan) -> Option<MaterialExecutionBinding> {
        self.binding_for_plan_and_optical_program(source, None)
    }

    /// Returns the zero-permutation binding for an exact response plan and
    /// optical program tuple. Optical program equality is checked against the
    /// immutable table entry, not just its topology hash, so an authored
    /// record cannot alias a different admitted program.
    #[must_use]
    pub fn binding_for_plan_and_optical_program(
        &self,
        source: &ShadingPlan,
        optical_program: Option<&OpticalProgram>,
    ) -> Option<MaterialExecutionBinding> {
        let plan = self.plans.iter().position(|entry| {
            &entry.source == source
                && match (entry.optical_program, optical_program) {
                    (None, None) => true,
                    (Some(index), Some(expected)) => self
                        .optical_programs
                        .get(index.get() as usize)
                        .is_some_and(|actual| actual == expected),
                    _ => false,
                }
        })?;
        let plan = PlanIndex(u32::try_from(plan).ok()?);
        let entry = self.plans.get(plan.get() as usize)?;
        let program = entry.left;
        let package = self.programs.get(program.get() as usize)?.package;
        self.bind(plan, program, package, PermutationIndex::ZERO)
            .ok()
    }

    /// Returns the validated source bodies required by a runtime Native
    /// linker. Builtins remain in the fixed shader and are not emitted here.
    #[must_use]
    pub fn registered_response_sources(
        &self,
    ) -> alloc::vec::Vec<crate::response_source::RegisteredResponseSource> {
        let mut sources = self
            .programs
            .iter()
            .filter_map(|program| match program.program {
                ProgramRef::Registered(id) => {
                    let compiled = program.compiled.as_ref()?;
                    Some(crate::response_source::RegisteredResponseSource::new(
                        id.0,
                        compiled
                            .response_source()
                            .map_or_else(Vec::new, |source| source.bodies().to_vec()),
                    ))
                }
                ProgramRef::Builtin(_) => None,
            })
            .collect::<Vec<_>>();
        sources.sort_by_key(crate::response_source::RegisteredResponseSource::program_id);
        sources
    }

    /// Emits the finite WESL/WGSL link section for this exact execution table.
    #[must_use]
    pub fn registered_response_wgsl(&self) -> String {
        let optical_sources = self
            .optical_executables
            .iter()
            .filter_map(|index| {
                self.optical_response_source(*index).map(|body| {
                    crate::response_source::OpticalResponseSource::new(
                        index.get(),
                        String::from(body),
                        self.optical_coverage_source(*index).map(String::from),
                    )
                })
            })
            .collect::<Vec<_>>();
        crate::response_source::linked_registered_response_wgsl_with_optical(
            &self.registered_response_sources(),
            &optical_sources,
        )
    }

    /// Adds a package only after checking that the registry contains the same
    /// ready state and the same verified executable digest.
    pub fn register_package(
        &mut self,
        compiled: &CompiledEntry,
        packages: &ShaderPackageRegistry,
    ) -> Result<PackageIndex, MaterialExecutionError> {
        let manifest = compiled.package_manifest();
        let registered = packages
            .get(&manifest.id)
            .ok_or(MaterialExecutionError::PackageUnavailable)?;
        if registered.manifest.id != manifest.id
            || registered.manifest.source_revision != manifest.source_revision
            || registered.manifest.entry_point != manifest.entry_point
            || registered.manifest.abi_version != manifest.abi_version
            || registered.manifest.abi_hash != manifest.abi_hash
            || registered.manifest.permutation_count() != manifest.permutation_count()
            || registered.manifest.variants != manifest.variants
        {
            return Err(MaterialExecutionError::PackageChanged);
        }
        if registered.state != PackageState::Ready {
            return Err(MaterialExecutionError::PackageNotReady);
        }
        let artifact = packages
            .verified_artifact(&manifest.id)
            .ok_or(MaterialExecutionError::PackageNotVerified)?;
        if artifact.digest() != compiled.digest() {
            return Err(MaterialExecutionError::PackageCodeChanged);
        }

        if let Some((index, existing)) = self
            .packages
            .iter()
            .enumerate()
            .find(|(_, existing)| existing.manifest.id == manifest.id)
        {
            if existing.digest != compiled.digest() || !same_manifest(&existing.manifest, manifest)
            {
                return Err(MaterialExecutionError::PackageChanged);
            }
            let raw =
                u32::try_from(index).map_err(|_| MaterialExecutionError::IndexOutOfBounds {
                    kind: ExecutionTable::Package,
                    index: u32::MAX,
                    len: self.packages.len(),
                })?;
            return PackageIndex::from_raw(raw, self.packages.len());
        }

        let index = checked_new_package_index(self.packages.len())?;
        self.begin_catalog_change();
        self.packages.push(MaterialExecutionPackage {
            manifest: manifest.clone(),
            digest: compiled.digest(),
        });
        Ok(index)
    }

    /// Adds a compiled response entry. The permutation space must exactly
    /// describe the package's declared compiled variant count.
    pub fn register_program(
        &mut self,
        program: ProgramRef,
        compiled: &CompiledEntry,
        package: PackageIndex,
        module_id: ModuleId,
        permutations: PermutationSpace,
    ) -> Result<ResponseProgramIndex, MaterialExecutionError> {
        if matches!(program, ProgramRef::Registered(ProgramId(id)) if id == u32::MAX) {
            return Err(MaterialExecutionError::InvalidProgramId);
        }
        let package_entry = self.package(package)?;
        if !same_manifest(&package_entry.manifest, compiled.package_manifest())
            || package_entry.digest != compiled.digest()
        {
            return Err(MaterialExecutionError::PackageCodeChanged);
        }
        let actual = permutations
            .checked_total()
            .map_err(MaterialExecutionError::Permutation)?;
        compiled
            .package_manifest()
            .validate_variants_against(&permutations)
            .map_err(MaterialExecutionError::VariantManifest)?;
        if actual != compiled.package_manifest().permutation_count() {
            return Err(MaterialExecutionError::PermutationCountMismatch {
                declared: compiled.package_manifest().permutation_count(),
                actual,
            });
        }
        if self.programs.iter().any(|entry| entry.program == program) {
            return Err(MaterialExecutionError::DuplicateProgram(program));
        }
        let index = checked_new_program_index(self.programs.len())?;
        self.begin_catalog_change();
        self.programs.push(MaterialExecutionProgram {
            program,
            package,
            module_id,
            permutations,
            digest: compiled.digest(),
            compiled: Some(compiled.clone()),
        });
        Ok(index)
    }

    /// Adds a plan after checking that its dense program references match the
    /// authoring plan shape. `execution_family` is explicit and therefore is
    /// not inferred from a hash or from a stale authoring field.
    pub fn register_plan(
        &mut self,
        source: ShadingPlan,
        left: ResponseProgramIndex,
        right: Option<ResponseProgramIndex>,
        execution_family: ExecutionFamily,
        blended_channels: ChannelMask,
    ) -> Result<PlanIndex, MaterialExecutionError> {
        self.register_plan_with_mask_resolver(
            source,
            left,
            right,
            execution_family,
            blended_channels,
            None,
        )
    }

    /// Registers a plan and associates it with one admitted optical program.
    /// The association is stored in the immutable plan row so every binding
    /// selecting this plan observes the same canonical descriptor.
    pub fn register_plan_with_optical_program(
        &mut self,
        source: ShadingPlan,
        left: ResponseProgramIndex,
        right: Option<ResponseProgramIndex>,
        execution_family: ExecutionFamily,
        blended_channels: ChannelMask,
        optical_program: Option<OpticalProgramIndex>,
    ) -> Result<PlanIndex, MaterialExecutionError> {
        self.register_plan_with_optical_program_and_mask_resolver(
            source,
            left,
            right,
            execution_family,
            blended_channels,
            optical_program,
            None,
        )
    }

    pub fn register_plan_with_mask_resolver(
        &mut self,
        source: ShadingPlan,
        left: ResponseProgramIndex,
        right: Option<ResponseProgramIndex>,
        execution_family: ExecutionFamily,
        blended_channels: ChannelMask,
        resolver: Option<&dyn MaskSourceResolver>,
    ) -> Result<PlanIndex, MaterialExecutionError> {
        self.register_plan_with_optical_program_and_mask_resolver(
            source,
            left,
            right,
            execution_family,
            blended_channels,
            None,
            resolver,
        )
    }

    fn register_plan_with_optical_program_and_mask_resolver(
        &mut self,
        source: ShadingPlan,
        left: ResponseProgramIndex,
        right: Option<ResponseProgramIndex>,
        execution_family: ExecutionFamily,
        blended_channels: ChannelMask,
        optical_program: Option<OpticalProgramIndex>,
        resolver: Option<&dyn MaskSourceResolver>,
    ) -> Result<PlanIndex, MaterialExecutionError> {
        validate_blended_channels(&source, blended_channels)?;
        let (mask_kind, mask_index) = resolve_mask_source(&source, resolver)?;
        if let Some(optical_program) = optical_program {
            self.optical_program(optical_program)?;
            if self
                .optical_response_sources
                .get(optical_program.get() as usize)
                .and_then(Option::as_ref)
                .is_none()
                || self.optical_source_owner(optical_program).is_none()
            {
                return Err(MaterialExecutionError::MissingOpticalSource(
                    optical_program,
                ));
            }
        }
        let left_entry = self.program(left)?;
        if let Some(right) = right {
            self.program(right)?;
        }
        match &source {
            ShadingPlan::Single { .. } if right.is_some() => {
                return Err(MaterialExecutionError::InvalidPlanShape)
            }
            ShadingPlan::MaskBlend { .. } if right.is_none() => {
                return Err(MaterialExecutionError::InvalidPlanShape)
            }
            ShadingPlan::Single { program } => {
                if left_entry.program != *program {
                    return Err(MaterialExecutionError::PlanProgramMismatch {
                        plan: PlanIndex(u32::MAX),
                        program: left,
                    });
                }
                if execution_family == ExecutionFamily::Composition
                    || (execution_family == ExecutionFamily::FusedBuiltin
                        && (!matches!(program, ProgramRef::Builtin(_))
                            || !program_supports_fused(*program)))
                    || (execution_family == ExecutionFamily::SplitResponse
                        && !program_supports_split(*program))
                {
                    return Err(MaterialExecutionError::InvalidExecutionFamily);
                }
            }
            ShadingPlan::MaskBlend {
                left: source_left,
                right: source_right,
                ..
            } => {
                let right = match right {
                    Some(right) => right,
                    None => return Err(MaterialExecutionError::InvalidPlanShape),
                };
                if left_entry.program != *source_left
                    || self.program(right)?.program != *source_right
                {
                    return Err(MaterialExecutionError::PlanProgramMismatch {
                        plan: PlanIndex(u32::MAX),
                        program: left,
                    });
                }
                let builtin_pair = matches!(source_left, ProgramRef::Builtin(_))
                    && matches!(source_right, ProgramRef::Builtin(_));
                if execution_family == ExecutionFamily::SplitResponse
                    || (execution_family == ExecutionFamily::FusedBuiltin && !builtin_pair)
                    || (execution_family == ExecutionFamily::FusedBuiltin
                        && (!program_supports_fused(*source_left)
                            || !program_supports_fused(*source_right)))
                    || (execution_family == ExecutionFamily::Composition
                        && (!program_supports_split(*source_left)
                            || !program_supports_split(*source_right)))
                {
                    return Err(MaterialExecutionError::InvalidExecutionFamily);
                }
            }
        }
        if self.plans.iter().any(|entry| {
            entry.source == source
                && entry.left == left
                && entry.right == right
                && entry.execution_family == execution_family
                && entry.blended_channels == blended_channels
                && entry.mask_kind == mask_kind
                && entry.mask_index == mask_index
                && entry.blend_domain == blend_domain_word(&source)
                && entry.optical_program == optical_program
        }) {
            return Err(MaterialExecutionError::DuplicatePlan);
        }
        let index = checked_new_plan_index(self.plans.len())?;
        let blend_domain = blend_domain_word(&source);
        self.begin_catalog_change();
        self.plans.push(MaterialExecutionPlan {
            source,
            execution_family,
            left,
            right,
            blended_channels,
            mask_kind,
            mask_index,
            blend_domain,
            optical_program,
        });
        Ok(index)
    }

    /// Adds an already-admitted optical program to the immutable execution
    /// catalog. Equality is checked in addition to the stable topology hash so
    /// a hash collision cannot alias executable data.
    pub fn register_optical_program(
        &mut self,
        program: OpticalProgram,
    ) -> Result<OpticalProgramIndex, MaterialExecutionError> {
        if let Some((index, _)) = self
            .optical_programs
            .iter()
            .enumerate()
            .find(|(_, existing)| **existing == program)
        {
            let raw =
                u32::try_from(index).map_err(|_| MaterialExecutionError::InvalidOpticalProgram)?;
            return OpticalProgramIndex::from_raw(raw, self.optical_programs.len());
        }
        let raw = u32::try_from(self.optical_programs.len())
            .map_err(|_| MaterialExecutionError::InvalidOpticalProgram)?;
        let index = OpticalProgramIndex::from_raw(raw, self.optical_programs.len() + 1)?;
        self.begin_catalog_change();
        self.optical_programs.push(program);
        self.optical_response_sources.push(None);
        self.optical_coverage_sources.push(None);
        self.optical_source_owners.push(None);
        Ok(index)
    }

    /// Registers an admitted program with an atomic response/coverage pair.
    /// A missing coverage executable remains explicit: full response shading
    /// is available, but geometry-only visibility must fail closed.
    pub fn register_optical_program_with_sources(
        &mut self,
        program: OpticalProgram,
        response_body: String,
        coverage_body: Option<String>,
    ) -> Result<OpticalProgramIndex, MaterialExecutionError> {
        if response_body.trim().is_empty() || response_body.len() > 64 * 1024 {
            return Err(MaterialExecutionError::InvalidOpticalProgram);
        }
        if coverage_body.as_ref().is_some_and(|body| body.trim().is_empty() || body.len() > 64 * 1024) {
            return Err(MaterialExecutionError::InvalidOpticalProgram);
        }
        let index = self.register_optical_program(program)?;
        if let Some(existing) = self.optical_response_source(index) {
            if existing != response_body || self.optical_coverage_source(index) != coverage_body.as_deref() {
                return Err(MaterialExecutionError::InvalidOpticalProgram);
            }
            return Ok(index);
        }
        // Both complete bodies decide sharing. The response digest is only a
        // lookup hint; a matching response cannot alias different coverage.
        let digest = ArtifactDigest::from_bytes(response_body.as_bytes());
        let owner = self
            .optical_source_digest_index
            .get(&digest)
            .and_then(|owners| {
                owners.iter().copied().find(|owner| {
                    self.optical_response_source(*owner) == Some(response_body.as_str())
                        && self.optical_coverage_source(*owner) == coverage_body.as_deref()
                })
            });
        self.begin_catalog_change();
        if let Some(owner) = owner {
            self.optical_response_sources[index.get() as usize] =
                self.optical_response_sources[owner.get() as usize].clone();
            self.optical_coverage_sources[index.get() as usize] =
                self.optical_coverage_sources[owner.get() as usize].clone();
            self.optical_source_owners[index.get() as usize] = Some(owner);
        } else {
            self.optical_response_sources[index.get() as usize] = Some(Arc::from(response_body));
            self.optical_coverage_sources[index.get() as usize] = coverage_body.map(Arc::from);
            self.optical_source_owners[index.get() as usize] = Some(index);
            self.optical_executables.push(index);
            self.optical_source_digest_index
                .entry(digest)
                .or_default()
                .push(index);
        }
        Ok(index)
    }

    /// Admits an optical program and generates its finite response source from
    /// the immutable terminal resolver in the same table mutation. A missing
    /// terminal, unsupported operation, or invalid payload prevents any
    /// optical table row from being published.
    pub fn register_optical_program_with_resolver<R: OpticalTerminalResolver>(
        &mut self,
        program: OpticalProgram,
        resolver: &R,
    ) -> Result<OpticalProgramIndex, MaterialExecutionError> {
        let response_body = compile_optical_response_body(&program, resolver)
            .map_err(MaterialExecutionError::OpticalCodegen)?;
        let coverage_body = crate::optical_codegen::compile_optical_coverage_body(&program, resolver)
            .map_err(MaterialExecutionError::OpticalCodegen)?;
        self.register_optical_program_with_sources(program, response_body, Some(coverage_body))
    }

    /// Returns the generated source for an admitted optical program. `None`
    /// means the program exists only as an unpublishable CPU/identity entry.
    #[must_use]
    pub fn optical_response_source(&self, index: OpticalProgramIndex) -> Option<&str> {
        self.optical_response_sources
            .get(index.get() as usize)
            .and_then(Option::as_deref)
    }

    /// Explicit geometry-only executable. Missing coverage source is invalid
    /// for visibility queries; a full lighting response is never a fallback.
    pub fn optical_coverage_source(&self, index: OpticalProgramIndex) -> Option<&str> {
        self.optical_coverage_sources.get(index.get() as usize).and_then(Option::as_deref)
    }

    /// Stable representative descriptor for an exact generated function body.
    /// GPU plans dispatch through this owner; CPU binding admission still
    /// requires the material's complete authored program and original index.
    #[must_use]
    pub fn optical_source_owner(&self, index: OpticalProgramIndex) -> Option<OpticalProgramIndex> {
        self.optical_source_owners
            .get(index.get() as usize)
            .copied()
            .flatten()
    }

    /// Unique linked optical functions, excluding uncompiled identity entries.
    #[must_use]
    pub fn optical_executables(&self) -> usize {
        self.optical_executables.len()
    }

    /// Registers a plan whose response contracts have already passed the
    /// authoritative [`ResponseRegistry`] validation. The compiled entries in
    /// `validated` must be the same entries used to create the program rows.
    pub fn register_validated_plan(
        &mut self,
        source: ShadingPlan,
        validated: &crate::ValidatedPlan<'_>,
        left: ResponseProgramIndex,
        right: Option<ResponseProgramIndex>,
    ) -> Result<PlanIndex, MaterialExecutionError> {
        let left_entry = self.program(left)?;
        if left_entry.digest != validated.left.compiled_entry().digest() {
            return Err(MaterialExecutionError::PackageCodeChanged);
        }
        if let Some(right_index) = right {
            let right_entry = self.program(right_index)?;
            let validated_right = validated
                .right
                .ok_or(MaterialExecutionError::InvalidPlanShape)?;
            if right_entry.digest != validated_right.compiled_entry().digest() {
                return Err(MaterialExecutionError::PackageCodeChanged);
            }
        } else if validated.right.is_some() {
            return Err(MaterialExecutionError::InvalidPlanShape);
        }
        self.register_plan(
            source,
            left,
            right,
            validated.execution_family,
            validated.blended_channels,
        )
    }

    /// Resolves raw serialized indices only after checking every dense table
    /// coordinate and the package/permutation ownership relation.
    pub fn bind_raw(
        &self,
        plan: u32,
        program: u32,
        package: u32,
        permutation: u64,
    ) -> Result<MaterialExecutionBinding, MaterialExecutionError> {
        let plan = PlanIndex::from_raw(plan, self.plans.len())?;
        let program = ResponseProgramIndex::from_raw(program, self.programs.len())?;
        let package = PackageIndex::from_raw(package, self.packages.len())?;
        let permutation = self
            .program(program)?
            .permutations
            .check_index(permutation)
            .map_err(MaterialExecutionError::Permutation)?;
        self.bind(plan, program, package, permutation)
    }

    /// Resolves a typed binding and verifies that the selected program belongs
    /// to the selected plan and package.
    pub fn bind(
        &self,
        plan: PlanIndex,
        program: ResponseProgramIndex,
        package: PackageIndex,
        permutation: PermutationIndex,
    ) -> Result<MaterialExecutionBinding, MaterialExecutionError> {
        let plan_entry = self.plan(plan)?;
        let program_entry = self.program(program)?;
        self.package(package)?;
        if plan_entry.left != program && plan_entry.right != Some(program) {
            return Err(MaterialExecutionError::PlanProgramMismatch { plan, program });
        }
        if program_entry.package != package {
            return Err(MaterialExecutionError::PackageMismatch {
                program,
                expected: program_entry.package,
                found: package,
            });
        }
        let permutation = program_entry
            .permutations
            .check_index(permutation.get())
            .map_err(MaterialExecutionError::Permutation)?;
        Ok(MaterialExecutionBinding {
            shading_plan_index: plan,
            response_program_index: program,
            package_index: package,
            permutation_index: permutation,
        })
    }

    #[must_use]
    pub fn plans(&self) -> usize {
        self.plans.len()
    }

    #[must_use]
    pub fn programs(&self) -> usize {
        self.programs.len()
    }

    #[must_use]
    pub fn packages(&self) -> usize {
        self.packages.len()
    }

    /// Returns the compact GPU plan rows. The row contains the program indices
    /// accepted by the plan plus its verified execution family; the shader uses
    /// all three words to reject a forged plan/program tuple and to derive the
    /// response bucket key without a legacy-class projection.
    /// The optical selector is the stable source-owner descriptor, so another
    /// authored program with identical code does not change the linked shader.
    #[must_use]
    pub fn gpu_plan_rows(&self) -> Vec<[u32; EXECUTION_PLAN_ROW_WORDS]> {
        self.plans
            .iter()
            .map(|plan| {
                [
                    plan.left.get(),
                    plan.right.map_or(u32::MAX, |index| index.get()),
                    plan.execution_family as u32,
                    plan.blended_channels.0,
                    plan.mask_kind,
                    plan.mask_index,
                    plan.blend_domain,
                    plan.optical_program
                        .and_then(|index| self.optical_source_owner(index))
                        .map_or(u32::MAX, OpticalProgramIndex::get),
                ]
            })
            .collect()
    }

    /// Returns one descriptor row per admitted optical program. `node_offset`
    /// addresses the flattened rows returned by [`Self::gpu_optical_node_rows`].
    #[must_use]
    pub fn gpu_optical_program_rows(&self) -> Vec<[u32; OPTICAL_PROGRAM_ROW_WORDS]> {
        let mut node_offset = 0u32;
        self.optical_programs
            .iter()
            .map(|program| {
                let root = program
                    .nodes()
                    .iter()
                    .position(|node| node.id == program.root())
                    .map_or(u32::MAX, |index| index as u32);
                let hash = program.hash().get();
                let row = [
                    node_offset,
                    program.nodes().len() as u32,
                    root,
                    hash as u32,
                    (hash >> 32) as u32,
                    program.cost().instruction_cost as u32,
                    program.cost().depth as u32,
                    0,
                ];
                node_offset = node_offset.saturating_add(program.nodes().len() as u32);
                row
            })
            .collect()
    }

    /// Returns canonical optical instruction rows in program order. References
    /// use dependency-first indices, while scalar payloads use IEEE-754 bits.
    pub fn gpu_optical_node_rows(
        &self,
    ) -> Result<Vec<[u32; OPTICAL_NODE_ROW_WORDS]>, MaterialExecutionError> {
        let mut rows = Vec::new();
        for program in &self.optical_programs {
            let indices: BTreeMap<_, _> = program
                .nodes()
                .iter()
                .enumerate()
                .map(|(index, node)| (node.id, index as u32))
                .collect();
            for node in program.nodes() {
                let reference = |id| {
                    indices
                        .get(&id)
                        .copied()
                        .ok_or(MaterialExecutionError::InvalidOpticalProgram)
                };
                let mut row = [u32::MAX; OPTICAL_NODE_ROW_WORDS];
                row[0] = optical_opcode(&node.op);
                match &node.op {
                    OpticalOp::ScalarConstant { value } | OpticalOp::CoverageConstant { value } => {
                        row[5] = value.to_bits()
                    }
                    OpticalOp::ColorConstant { value } | OpticalOp::NormalConstant { value } => {
                        row[5] = value[0].to_bits();
                        row[6] = value[1].to_bits();
                        row[7] = value[2].to_bits();
                    }
                    OpticalOp::SurfaceClosure {
                        schema,
                        content_hash,
                    } => {
                        row[5] = *content_hash as u32;
                        row[6] = (*content_hash >> 32) as u32;
                        row[11] = schema.get() as u32;
                    }
                    OpticalOp::Interface { eta_a, eta_b } => {
                        row[5] = eta_a.to_bits();
                        row[6] = eta_b.to_bits();
                    }
                    OpticalOp::Medium {
                        absorption,
                        thickness,
                    } => {
                        row[5] = absorption[0].to_bits();
                        row[6] = absorption[1].to_bits();
                        row[7] = absorption[2].to_bits();
                        row[8] = thickness.to_bits();
                    }
                    OpticalOp::ParameterBlend { a, b, weight }
                    | OpticalOp::Mix { a, b, weight } => {
                        row[1] = reference(*a)?;
                        row[2] = reference(*b)?;
                        row[3] = reference(*weight)?;
                    }
                    OpticalOp::Layer {
                        top,
                        bottom,
                        interface,
                        medium,
                    } => {
                        row[1] = reference(*top)?;
                        row[2] = reference(*bottom)?;
                        row[3] = reference(*interface)?;
                        row[4] = reference(*medium)?;
                    }
                    OpticalOp::Coverage { surface, mask } => {
                        row[1] = reference(*surface)?;
                        row[2] = reference(*mask)?;
                    }
                }
                rows.push(row);
            }
        }
        Ok(rows)
    }

    /// Returns compact GPU program rows: response kind, owning package and the
    /// full 64-bit permutation-space count split into two words, followed by
    /// the stable `ProgramId` used by response bucket identity.
    #[must_use]
    pub fn gpu_program_rows(&self) -> Vec<[u32; 5]> {
        self.programs
            .iter()
            .map(|program| {
                let kind = match program.program {
                    ProgramRef::Builtin(BuiltinProgram::Lit) => RESPONSE_PROGRAM_KIND_LIT,
                    ProgramRef::Builtin(BuiltinProgram::Npr) => RESPONSE_PROGRAM_KIND_NPR,
                    ProgramRef::Builtin(BuiltinProgram::Unlit) => RESPONSE_PROGRAM_KIND_UNLIT,
                    ProgramRef::Registered(_) => RESPONSE_PROGRAM_KIND_CUSTOM,
                };
                let count = program.permutations.checked_total().unwrap_or(0);
                let program_id = match program.program {
                    ProgramRef::Builtin(BuiltinProgram::Lit) => 0,
                    ProgramRef::Builtin(BuiltinProgram::Npr) => 1,
                    ProgramRef::Builtin(BuiltinProgram::Unlit) => 2,
                    ProgramRef::Registered(id) => id.0,
                };
                [
                    kind,
                    program.package.get(),
                    count as u32,
                    (count >> 32) as u32,
                    program_id,
                ]
            })
            .collect()
    }

    /// Returns the verified execution family for a checked binding.
    #[must_use]
    pub fn execution_family_for_binding(
        &self,
        binding: MaterialExecutionBinding,
    ) -> Result<ExecutionFamily, MaterialExecutionError> {
        Ok(self.plan(binding.shading_plan_index)?.execution_family)
    }

    /// Returns the verified response endpoints and execution family for a
    /// bound plan. Classification uses this cold-table lookup to build the
    /// two-arm continuous Lit/NPR work item without materialising the entire
    /// GPU plan table on every frame.
    pub fn plan_endpoints(
        &self,
        plan: PlanIndex,
    ) -> Result<(ProgramRef, Option<ProgramRef>, ExecutionFamily), MaterialExecutionError> {
        let entry = self.plan(plan)?;
        let left = self.program(entry.left)?.program();
        let right = entry
            .right
            .map(|index| self.program(index).map(|program| program.program()))
            .transpose()?;
        Ok((left, right, entry.execution_family))
    }

    /// Returns the channel mask declared by a verified plan.
    pub fn plan_blended_channels(
        &self,
        plan: PlanIndex,
    ) -> Result<ChannelMask, MaterialExecutionError> {
        Ok(self.plan(plan)?.blended_channels)
    }

    /// Returns the optional dense optical-program index attached to a plan.
    /// Consumers use this to prove that an authored optical program and the
    /// immutable execution snapshot describe the same material tuple.
    pub fn plan_optical_program(
        &self,
        plan: PlanIndex,
    ) -> Result<Option<OpticalProgramIndex>, MaterialExecutionError> {
        Ok(self.plan(plan)?.optical_program)
    }

    /// Number of verified package rows exposed to the GPU bounds check.
    #[must_use]
    pub const fn gpu_package_count(&self) -> u32 {
        self.packages.len() as u32
    }

    /// Returns an admitted optical program by dense index.
    #[must_use]
    pub fn optical_program(
        &self,
        index: OpticalProgramIndex,
    ) -> Result<&OpticalProgram, MaterialExecutionError> {
        self.optical_programs.get(index.get() as usize).ok_or(
            MaterialExecutionError::IndexOutOfBounds {
                kind: ExecutionTable::OpticalProgram,
                index: index.get(),
                len: self.optical_programs.len(),
            },
        )
    }

    #[must_use]
    pub fn package(
        &self,
        index: PackageIndex,
    ) -> Result<&MaterialExecutionPackage, MaterialExecutionError> {
        self.packages
            .get(index.get() as usize)
            .ok_or(MaterialExecutionError::IndexOutOfBounds {
                kind: ExecutionTable::Package,
                index: index.get(),
                len: self.packages.len(),
            })
    }

    #[must_use]
    pub fn program(
        &self,
        index: ResponseProgramIndex,
    ) -> Result<&MaterialExecutionProgram, MaterialExecutionError> {
        self.programs
            .get(index.get() as usize)
            .ok_or(MaterialExecutionError::UnknownProgram(index))
    }

    fn plan(&self, index: PlanIndex) -> Result<&MaterialExecutionPlan, MaterialExecutionError> {
        self.plans
            .get(index.get() as usize)
            .ok_or(MaterialExecutionError::IndexOutOfBounds {
                kind: ExecutionTable::Plan,
                index: index.get(),
                len: self.plans.len(),
            })
    }
}

fn checked_raw(kind: ExecutionTable, len: usize) -> Result<u32, MaterialExecutionError> {
    let raw = u32::try_from(len).map_err(|_| MaterialExecutionError::IndexOutOfBounds {
        kind,
        index: u32::MAX,
        len,
    })?;
    if raw == u32::MAX {
        return Err(MaterialExecutionError::ReservedIndex { kind });
    }
    Ok(raw)
}

fn checked_new_plan_index(len: usize) -> Result<PlanIndex, MaterialExecutionError> {
    Ok(PlanIndex(checked_raw(ExecutionTable::Plan, len)?))
}

fn checked_new_program_index(len: usize) -> Result<ResponseProgramIndex, MaterialExecutionError> {
    Ok(ResponseProgramIndex(checked_raw(
        ExecutionTable::Program,
        len,
    )?))
}

fn checked_new_package_index(len: usize) -> Result<PackageIndex, MaterialExecutionError> {
    Ok(PackageIndex(checked_raw(ExecutionTable::Package, len)?))
}

fn optical_opcode(operation: &OpticalOp) -> u32 {
    match operation {
        OpticalOp::ScalarConstant { .. } => 0,
        OpticalOp::ColorConstant { .. } => 1,
        OpticalOp::NormalConstant { .. } => 2,
        OpticalOp::CoverageConstant { .. } => 3,
        OpticalOp::SurfaceClosure { .. } => 4,
        OpticalOp::Interface { .. } => 5,
        OpticalOp::Medium { .. } => 6,
        OpticalOp::ParameterBlend { .. } => 7,
        OpticalOp::Mix { .. } => 8,
        OpticalOp::Layer { .. } => 9,
        OpticalOp::Coverage { .. } => 10,
    }
}

fn program_supports_fused(program: ProgramRef) -> bool {
    match program {
        ProgramRef::Builtin(builtin) => ResponseManifest::from_builtin(builtin)
            .map(|manifest| manifest.execution.supports_fused)
            .unwrap_or(false),
        ProgramRef::Registered(_) => false,
    }
}

fn program_supports_split(program: ProgramRef) -> bool {
    match program {
        ProgramRef::Builtin(builtin) => ResponseManifest::from_builtin(builtin)
            .map(|manifest| manifest.execution.supports_split)
            .unwrap_or(false),
        // Registered programs are admitted by ResponseRegistry only when they
        // explicitly support split execution; there is no fused custom path.
        ProgramRef::Registered(_) => true,
    }
}

fn same_manifest(left: &ShaderPackageManifest, right: &ShaderPackageManifest) -> bool {
    left.id == right.id
        && left.source_revision == right.source_revision
        && left.entry_point == right.entry_point
        && left.abi_version == right.abi_version
        && left.abi_hash == right.abi_hash
        && left.permutation_count() == right.permutation_count()
        && left.variants == right.variants
}

#[cfg(test)]
#[path = "../text/unit/execution_publication.rs"]
mod publication_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ClosureSchemaId, OpticalBudget, OpticalGraphBuilder, OpticalNodeId, OpticalTerminalPayload,
    };
    use prism_render_architecture::abi::{AbiHash, AbiVersion};
    use prism_render_architecture::shader_package::{
        ArtifactDigest, ManifestExpectation, PermutationSpace, ShaderPackageId,
        ShaderPackageManifest, ShaderPackageVariantManifest,
    };

    fn package_manifest() -> ShaderPackageManifest {
        ShaderPackageManifest {
            id: ShaderPackageId::new("execution-test"),
            source_revision: "rev-1".into(),
            entry_point: "main".into(),
            abi_version: AbiVersion::from_parts(1, 0),
            abi_hash: AbiHash::from_bytes(b"execution-test"),
            variants: ShaderPackageVariantManifest::from_digests(
                &PermutationSpace::new([2]),
                [ArtifactDigest([1; 32]), ArtifactDigest([2; 32])],
            )
            .unwrap(),
        }
    }

    fn binary() -> Vec<u32> {
        vec![
            0x07230203,
            0x00010000,
            0,
            5,
            0,
            (2 << 16) | 17,
            1,
            (3 << 16) | 14,
            0,
            1,
            (5 << 16) | 15,
            5,
            3,
            0x6e69616d,
            0,
            (6 << 16) | 16,
            3,
            17,
            1,
            1,
            1,
            (2 << 16) | 19,
            1,
            (3 << 16) | 33,
            2,
            1,
            (5 << 16) | 54,
            1,
            3,
            0,
            2,
            (2 << 16) | 248,
            4,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ]
    }

    fn compiled() -> CompiledEntry {
        CompiledEntry::from_spirv(package_manifest(), binary()).unwrap()
    }

    fn ready_packages(entry: &CompiledEntry) -> ShaderPackageRegistry {
        let mut packages = ShaderPackageRegistry::new();
        packages
            .register_verified(entry.artifact().clone())
            .unwrap();
        let expectation =
            ManifestExpectation::new(package_manifest().abi_version, package_manifest().abi_hash);
        packages
            .validate(&package_manifest().id, &expectation)
            .unwrap();
        packages
    }

    fn optical_program_fixture_with_weight(weight_value: f32) -> OpticalProgram {
        let mut builder = OpticalGraphBuilder::new();
        let top = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 0x1122_3344_5566_7788)
            .unwrap();
        let bottom = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 0x99aa_bbcc_ddee_ff00)
            .unwrap();
        let weight = builder.scalar(weight_value).unwrap();
        let mixed = builder.mix(top, bottom, weight).unwrap();
        let interface = builder.interface(1.0, 1.5).unwrap();
        let medium = builder.medium([0.1, 0.2, 0.3], 2.0).unwrap();
        let layered = builder.layer(mixed, bottom, interface, medium).unwrap();
        let coverage = builder.coverage_mask(0.75).unwrap();
        let root = builder.coverage(layered, coverage).unwrap();
        builder.finish(root, OpticalBudget::default()).unwrap()
    }

    fn optical_program_fixture() -> OpticalProgram {
        optical_program_fixture_with_weight(0.25)
    }

    fn optical_resolver(
        schema: ClosureSchemaId,
        content_hash: u64,
    ) -> Option<OpticalTerminalPayload> {
        if schema != ClosureSchemaId::new(7) {
            return None;
        }
        match content_hash {
            0x1122_3344_5566_7788 => {
                OpticalTerminalPayload::new([0.2, 0.2, 0.2], [0.7, 0.7, 0.7]).ok()
            }
            0x99aa_bbcc_ddee_ff00 => {
                OpticalTerminalPayload::new([0.1, 0.1, 0.1], [0.8, 0.8, 0.8]).ok()
            }
            _ => None,
        }
    }

    fn optical_node_index(program: &OpticalProgram, id: OpticalNodeId) -> u32 {
        program
            .nodes()
            .iter()
            .position(|node| node.id == id)
            .unwrap() as u32
    }

    #[test]
    fn only_verified_compiled_packages_enter_the_table() {
        let entry = compiled();
        let packages = ready_packages(&entry);
        let mut tables = MaterialExecutionTables::new();
        let package = tables.register_package(&entry, &packages).unwrap();
        assert_eq!(package.get(), 0);
        assert_eq!(tables.package(package).unwrap().digest(), entry.digest());
    }

    #[test]
    fn raw_sentinels_and_out_of_range_indices_are_rejected() {
        assert!(matches!(
            PlanIndex::from_raw(u32::MAX, 1),
            Err(MaterialExecutionError::ReservedIndex { .. })
        ));
        assert!(matches!(
            ResponseProgramIndex::from_raw(1, 1),
            Err(MaterialExecutionError::IndexOutOfBounds { .. })
        ));
        assert!(matches!(
            PackageIndex::from_raw(0, 0),
            Err(MaterialExecutionError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn binding_checks_plan_program_package_and_permutation_ownership() {
        let entry = compiled();
        let packages = ready_packages(&entry);
        let mut tables = MaterialExecutionTables::new();
        let package = tables.register_package(&entry, &packages).unwrap();
        let program = tables
            .register_program(
                ProgramRef::Builtin(BuiltinProgram::Lit),
                &entry,
                package,
                ModuleId(7),
                PermutationSpace::try_new([2]).unwrap(),
            )
            .unwrap();
        let plan = tables
            .register_plan(
                ShadingPlan::single_builtin(BuiltinProgram::Lit),
                program,
                None,
                ExecutionFamily::FusedBuiltin,
                ChannelMask::default(),
            )
            .unwrap();
        let binding = tables
            .bind_raw(plan.get(), program.get(), package.get(), 1)
            .unwrap();
        assert_eq!(binding.to_words(), [0, 0, 0, 1, 0]);
        assert!(matches!(
            tables.bind_raw(plan.get(), program.get(), package.get(), 2),
            Err(MaterialExecutionError::Permutation(_))
        ));
        assert!(matches!(
            tables.bind_raw(plan.get(), program.get(), u32::MAX, 0),
            Err(MaterialExecutionError::ReservedIndex { .. })
        ));
    }

    #[test]
    fn gpu_descriptor_rows_encode_the_verified_dense_tables() {
        let entry = compiled();
        let packages = ready_packages(&entry);
        let mut tables = MaterialExecutionTables::new();
        let package = tables.register_package(&entry, &packages).unwrap();
        let program = tables
            .register_program(
                ProgramRef::Builtin(BuiltinProgram::Lit),
                &entry,
                package,
                ModuleId(7),
                PermutationSpace::try_new([2]).unwrap(),
            )
            .unwrap();
        let plan = tables
            .register_plan(
                ShadingPlan::single_builtin(BuiltinProgram::Lit),
                program,
                None,
                ExecutionFamily::FusedBuiltin,
                ChannelMask::default(),
            )
            .unwrap();

        assert_eq!(
            tables.gpu_plan_rows(),
            vec![[
                program.get(),
                u32::MAX,
                ExecutionFamily::FusedBuiltin as u32,
                0,
                0,
                0,
                0,
                u32::MAX,
            ]]
        );
        assert_eq!(
            tables.gpu_program_rows(),
            vec![[RESPONSE_PROGRAM_KIND_LIT, package.get(), 2, 0, 0]]
        );
        assert_eq!(tables.gpu_package_count(), 1);
        assert_eq!(
            tables
                .bind_raw(plan.get(), program.get(), package.get(), 1)
                .unwrap()
                .to_words(),
            [0, 0, 0, 1, 0]
        );
    }

    #[test]
    fn builtin_catalog_has_dense_bindings_without_registered_sources() {
        let tables = MaterialExecutionTables::builtin();
        assert_eq!(tables.plans(), 3);
        assert_eq!(tables.programs(), 3);
        assert_eq!(tables.packages(), 3);
        assert!(tables.registered_response_sources().is_empty());

        for (index, program) in [
            BuiltinProgram::Lit,
            BuiltinProgram::Npr,
            BuiltinProgram::Unlit,
        ]
        .into_iter()
        .enumerate()
        {
            let binding = tables
                .binding_for_plan(&ShadingPlan::single_builtin(program))
                .expect("canonical builtin plan has a binding");
            let dense = index as u32;
            assert_eq!(binding.to_words(), [dense, dense, dense, 0, 0]);
        }

        let registered = ShadingPlan::Single {
            program: ProgramRef::Registered(ProgramId(7)),
        };
        assert!(tables.binding_for_plan(&registered).is_none());
    }

    #[test]
    fn builtin_mask_blend_catalog_publishes_the_dynamic_lit_npr_plan() {
        let tables = MaterialExecutionTables::builtin_with_mask_blends();
        let source = ShadingPlan::MaskBlend {
            left: ProgramRef::Builtin(BuiltinProgram::Lit),
            right: ProgramRef::Builtin(BuiltinProgram::Npr),
            mask: ResponseMaskSource::Channel("wetness".into()),
            domain: BlendDomain::DirectOnly,
        };
        let binding = tables
            .binding_for_plan(&source)
            .expect("canonical dynamic Lit/NPR plan has a binding");
        assert_eq!(binding.shading_plan_index.get(), 3);
        assert_eq!(binding.response_program_index.get(), 0);
        assert_eq!(
            tables.plan_endpoints(binding.shading_plan_index).unwrap().2,
            ExecutionFamily::Composition
        );
        assert_eq!(
            tables.gpu_plan_rows()[3],
            [
                0,
                1,
                ExecutionFamily::Composition as u32,
                1,
                EXECUTION_MASK_DYNAMIC_CHANNEL,
                0,
                1,
                u32::MAX
            ]
        );
    }

    #[test]
    fn optical_binding_requires_an_exact_admitted_program() {
        let source = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
        let optical = optical_program_fixture();
        let different = optical_program_fixture_with_weight(0.75);
        let mut tables = MaterialExecutionTables::builtin();
        let optical_index = tables
            .register_optical_program_with_resolver(optical.clone(), &optical_resolver)
            .unwrap();
        let base = tables
            .binding_for_plan(&source)
            .expect("builtin source has a no-optical binding");
        let optical_plan = tables
            .register_plan_with_optical_program(
                source.clone(),
                base.response_program_index,
                None,
                ExecutionFamily::SplitResponse,
                ChannelMask::default(),
                Some(optical_index),
            )
            .unwrap();

        let binding = tables
            .binding_for_plan_and_optical_program(&source, Some(&optical))
            .expect("matching optical program has a binding");
        assert_eq!(binding.shading_plan_index, optical_plan);
        assert!(tables
            .binding_for_plan_and_optical_program(&source, Some(&different))
            .is_none());
        assert!(tables
            .binding_for_plan_and_optical_program(&source, None)
            .is_some());
    }

    #[test]
    fn gpu_optical_rows_encode_program_identity_nodes_and_plan_binding() {
        let optical = optical_program_fixture();
        let mut tables = MaterialExecutionTables::new();
        let optical_index = tables
            .register_optical_program_with_resolver(optical.clone(), &optical_resolver)
            .unwrap();

        let program_rows = tables.gpu_optical_program_rows();
        assert_eq!(program_rows.len(), 1);
        let root_index = optical_node_index(&optical, optical.root());
        let hash = optical.hash().get();
        assert_eq!(
            program_rows[0],
            [
                0,
                optical.nodes().len() as u32,
                root_index,
                hash as u32,
                (hash >> 32) as u32,
                optical.cost().instruction_cost as u32,
                optical.cost().depth as u32,
                0,
            ]
        );

        let node_rows = tables.gpu_optical_node_rows().unwrap();
        assert_eq!(node_rows.len(), optical.nodes().len());
        for node in &optical.nodes()[..] {
            let index = optical_node_index(&optical, node.id) as usize;
            assert_eq!(node_rows[index][0], optical_opcode(&node.op));
        }

        let scalar_index = optical
            .nodes()
            .iter()
            .position(|node| matches!(node.op, OpticalOp::ScalarConstant { .. }))
            .unwrap();
        assert_eq!(node_rows[scalar_index][5], 0.25f32.to_bits());

        let surface_index = optical
            .nodes()
            .iter()
            .position(|node| {
                matches!(
                    node.op,
                    OpticalOp::SurfaceClosure {
                        content_hash: 0x1122_3344_5566_7788,
                        ..
                    }
                )
            })
            .unwrap();
        assert_eq!(node_rows[surface_index][5], 0x5566_7788);
        assert_eq!(node_rows[surface_index][6], 0x1122_3344);
        assert_eq!(node_rows[surface_index][11], 7);

        let mix_index = optical
            .nodes()
            .iter()
            .position(|node| matches!(node.op, OpticalOp::Mix { .. }))
            .unwrap();
        let OpticalOp::Mix { a, b, weight } = &optical.nodes()[mix_index].op else {
            unreachable!();
        };
        assert_eq!(
            &node_rows[mix_index][1..4],
            &[
                optical_node_index(&optical, *a),
                optical_node_index(&optical, *b),
                optical_node_index(&optical, *weight),
            ]
        );

        let entry = compiled();
        let packages = ready_packages(&entry);
        let package = tables.register_package(&entry, &packages).unwrap();
        let response = tables
            .register_program(
                ProgramRef::Builtin(BuiltinProgram::Lit),
                &entry,
                package,
                ModuleId(7),
                PermutationSpace::try_new([2]).unwrap(),
            )
            .unwrap();
        let plan = tables
            .register_plan_with_optical_program(
                ShadingPlan::single_builtin(BuiltinProgram::Lit),
                response,
                None,
                ExecutionFamily::FusedBuiltin,
                ChannelMask::default(),
                Some(optical_index),
            )
            .unwrap();
        assert_eq!(
            tables.gpu_plan_rows()[plan.get() as usize][7],
            optical_index.get()
        );
    }

    #[test]
    fn optical_plan_without_static_source_is_rejected_before_binding() {
        let source = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
        let optical = optical_program_fixture();
        let mut tables = MaterialExecutionTables::builtin();
        let optical_index = tables.register_optical_program(optical).unwrap();
        let base = tables
            .binding_for_plan(&source)
            .expect("builtin source has a no-optical binding");

        assert_eq!(
            tables.register_plan_with_optical_program(
                source,
                base.response_program_index,
                None,
                ExecutionFamily::SplitResponse,
                ChannelMask::default(),
                Some(optical_index),
            ),
            Err(MaterialExecutionError::MissingOpticalSource(optical_index))
        );
        assert!(tables
            .binding_for_plan_and_optical_program(
                &ShadingPlan::single_builtin(BuiltinProgram::Unlit),
                Some(tables.optical_program(optical_index).unwrap())
            )
            .is_none());
    }

    #[test]
    fn same_execution_generation_links_generated_optical_source() {
        let optical = optical_program_fixture();
        let mut tables = MaterialExecutionTables::new();
        let index = tables
            .register_optical_program_with_resolver(optical, &optical_resolver)
            .unwrap();
        let source = tables.registered_response_wgsl();

        assert!(source.contains("RegisteredOpticalResponse"));
        assert!(source.contains(&format!("prism_native_optical_p{}", index.get())));
        assert!(source.contains(&format!("case {}u", index.get())));
        assert!(tables.optical_response_source(index).is_some());
        let module = naga::front::wgsl::parse_str(&source).expect("linked optical source parses");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("linked optical source validates");
    }

    #[test]
    fn failed_optical_codegen_does_not_publish_a_partial_table_entry() {
        let mut tables = MaterialExecutionTables::new();
        let error = tables
            .register_optical_program_with_resolver(optical_program_fixture(), &|_, _| None)
            .expect_err("unresolved terminal must stop optical publication");
        assert!(matches!(
            error,
            MaterialExecutionError::OpticalCodegen(OpticalCodegenError::MissingTerminal { .. })
        ));
        assert!(tables.gpu_optical_program_rows().is_empty());
        assert!(!tables
            .registered_response_wgsl()
            .contains("prism_native_optical_p0"));
    }

    #[test]
    fn register_plan_requires_channels_to_match_the_plan_domain_and_shape() {
        use crate::{BlendDomain, ResponseChannel, ResponseMaskSource};

        let entry = compiled();
        let packages = ready_packages(&entry);
        let mut tables = MaterialExecutionTables::new();
        let package = tables.register_package(&entry, &packages).unwrap();
        let lit = tables
            .register_program(
                ProgramRef::Builtin(BuiltinProgram::Lit),
                &entry,
                package,
                ModuleId(7),
                PermutationSpace::try_new([2]).unwrap(),
            )
            .unwrap();
        let npr = tables
            .register_program(
                ProgramRef::Builtin(BuiltinProgram::Npr),
                &entry,
                package,
                ModuleId(8),
                PermutationSpace::try_new([2]).unwrap(),
            )
            .unwrap();
        let channels = ChannelMask::radiance();
        let source_for = |domain| ShadingPlan::MaskBlend {
            left: ProgramRef::Builtin(BuiltinProgram::Lit),
            right: ProgramRef::Builtin(BuiltinProgram::Npr),
            mask: ResponseMaskSource::RegionMask,
            domain,
        };
        let family = ExecutionFamily::Composition;

        for (domain, expected) in [
            (BlendDomain::FullRadiance, channels),
            (
                BlendDomain::DirectOnly,
                ChannelMask::one(ResponseChannel::Direct),
            ),
            (
                BlendDomain::CustomChannelMask(
                    ChannelMask::one(ResponseChannel::Reflection)
                        .union(ChannelMask::one(ResponseChannel::Emission)),
                ),
                ChannelMask::one(ResponseChannel::Reflection)
                    .union(ChannelMask::one(ResponseChannel::Emission)),
            ),
        ] {
            tables
                .register_plan(source_for(domain), lit, Some(npr), family, expected)
                .unwrap();
        }

        for (domain, supplied) in [
            // Domain mismatch: DirectOnly cannot claim the complete set.
            (BlendDomain::DirectOnly, channels),
            // Omitted domain channels are invalid too.
            (
                BlendDomain::FullRadiance,
                ChannelMask::one(ResponseChannel::Direct),
            ),
            // Alpha, auxiliary, and unknown bits are not radiance channels.
            (
                BlendDomain::CustomChannelMask(ChannelMask(1 << 5)),
                ChannelMask(1 << 5),
            ),
            (
                BlendDomain::CustomChannelMask(ChannelMask(1 << 6)),
                ChannelMask(1 << 6),
            ),
            (
                BlendDomain::CustomChannelMask(ChannelMask(1 << 7)),
                ChannelMask(1 << 7),
            ),
            // Empty custom domains are forbidden.
            (
                BlendDomain::CustomChannelMask(ChannelMask(0)),
                ChannelMask(0),
            ),
        ] {
            assert_eq!(
                tables.register_plan(source_for(domain), lit, Some(npr), family, supplied,),
                Err(MaterialExecutionError::InvalidBlendedChannels),
            );
        }

        assert_eq!(
            tables.register_plan(
                ShadingPlan::single_builtin(BuiltinProgram::Lit),
                lit,
                None,
                ExecutionFamily::FusedBuiltin,
                ChannelMask::one(ResponseChannel::Direct),
            ),
            Err(MaterialExecutionError::InvalidBlendedChannels),
        );
        assert!(matches!(
            tables.register_plan(
                ShadingPlan::single_builtin(BuiltinProgram::Lit),
                lit,
                Some(npr),
                ExecutionFamily::FusedBuiltin,
                ChannelMask::default(),
            ),
            Err(MaterialExecutionError::InvalidPlanShape)
        ));
        assert!(matches!(
            tables.register_plan(
                source_for(BlendDomain::DirectOnly),
                lit,
                None,
                family,
                ChannelMask::one(ResponseChannel::Direct),
            ),
            Err(MaterialExecutionError::InvalidPlanShape)
        ));
    }

    #[test]
    fn mask_blend_preserves_validated_fused_and_composition_families() {
        use crate::{BlendDomain, ResponseChannel, ResponseMaskSource};

        let entry = compiled();
        let packages = ready_packages(&entry);
        let mut tables = MaterialExecutionTables::new();
        let package = tables.register_package(&entry, &packages).unwrap();
        let references = [
            ProgramRef::Builtin(BuiltinProgram::Lit),
            ProgramRef::Builtin(BuiltinProgram::Npr),
            ProgramRef::Registered(ProgramId(0)),
        ];
        let programs: Vec<_> = references
            .into_iter()
            .enumerate()
            .map(|(index, program)| {
                tables
                    .register_program(
                        program,
                        &entry,
                        package,
                        ModuleId(index as u64),
                        PermutationSpace::try_new([2]).unwrap(),
                    )
                    .unwrap()
            })
            .collect();
        let channels = ChannelMask::one(ResponseChannel::Direct);
        for right in [1, 2] {
            let source = ShadingPlan::MaskBlend {
                left: references[0],
                right: references[right],
                mask: ResponseMaskSource::RegionMask,
                domain: BlendDomain::DirectOnly,
            };
            assert_eq!(
                tables.register_plan(
                    source.clone(),
                    programs[0],
                    Some(programs[right]),
                    ExecutionFamily::SplitResponse,
                    channels,
                ),
                Err(MaterialExecutionError::InvalidExecutionFamily),
            );
            let fused = tables.register_plan(
                source.clone(),
                programs[0],
                Some(programs[right]),
                ExecutionFamily::FusedBuiltin,
                channels,
            );
            assert_eq!(fused, Err(MaterialExecutionError::InvalidExecutionFamily));
            let composition = tables
                .register_plan(
                    source,
                    programs[0],
                    Some(programs[right]),
                    ExecutionFamily::Composition,
                    channels,
                )
                .unwrap();
            assert_eq!(
                tables.gpu_plan_rows()[composition.get() as usize][2],
                ExecutionFamily::Composition as u32
            );
        }
        assert_eq!(
            tables.register_plan(
                ShadingPlan::Single {
                    program: references[2]
                },
                programs[2],
                None,
                ExecutionFamily::FusedBuiltin,
                ChannelMask::default(),
            ),
            Err(MaterialExecutionError::InvalidExecutionFamily),
        );
    }
}
