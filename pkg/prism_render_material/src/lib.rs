//! Versioned material IR and runtime ABI shared by every Prism renderer.

#![expect(missing_docs, reason = "The ABI is documented as it freezes.")]

extern crate alloc;

mod authoring;
pub mod bake;
pub mod capability;
pub mod directional_codegen;
pub use directional_codegen::exterior_facing_interfaces;
pub mod directional_parameters;
pub mod directional_transport;
pub mod execution;
mod handle;
pub mod instance;
mod ir;
mod normal_map;
mod openpbr;
pub mod optical;
pub mod optical_codegen;
pub mod procedural_vt;
mod record;
pub mod reduction;
mod registry;
pub mod render_state;
mod resources;
pub mod response_source;
pub mod medium_stack;
pub mod rough_transport;
mod sampler;
pub mod schedule;
pub mod shading_plan;
pub mod spectral;
pub mod state_graph;
mod surface;
mod surface_layout;
mod texture_addressing;
mod texture_blend;
mod texture_blur;
mod texture_codec;
mod texture_color;
mod texture_ewa;
mod texture_filter;
pub mod thin_film;
mod texture_lod;
mod texture_mipgen;
mod texture_morphology;
mod texture_resize;
mod texture_sample;
mod texture_upsample;
mod validation;

/// Canonical production WESL sources owned by the material ABI crate.
///
/// The render integration registers these bytes with its asset system, but the
/// material crate remains the only source of truth. Keeping the source and
/// bytes available here also lets CPU/GPU parity tests consume exactly the
/// production shader instead of maintaining a copied fixture.
pub mod shaders {
    /// Source for the material header, texture record, and surface ABI.
    pub const MATERIAL_SHADER_SOURCE: &str = include_str!("shaders/material.wesl");
    /// Source for bindless material texture sampling.
    pub const MATERIAL_SAMPLE_SHADER_SOURCE: &str = include_str!("shaders/material_sample.wesl");
    /// Resource-free directional texture footprint shared with VT feedback.
    pub const MATERIAL_TEXTURE_FOOTPRINT_SHADER_SOURCE: &str =
        include_str!("shaders/material_texture_footprint.wesl");
    /// Resource-free camera, triangle and specular-path ray differentials.
    pub const MATERIAL_RAY_DIFFERENTIAL_SHADER_SOURCE: &str =
        include_str!("shaders/material_ray_differential.wesl");
    /// Source for material virtual-texture page resolution.
    pub const MATERIAL_VIRTUAL_TEXTURE_SHADER_SOURCE: &str =
        include_str!("shaders/material_virtual_texture.wesl");
    /// Schema-generated word-heap surface decoder.
    pub const MATERIAL_UNPACK_SHADER_SOURCE: &str = include_str!("shaders/material_unpack.wesl");
    /// Schema-generated material classification compute shader.
    pub const MATERIAL_CLASSIFICATION_SHADER_SOURCE: &str =
        include_str!("shaders/material_classification.wesl");
    /// Geometry-coverage shader shared by raster and ray consumers.
    pub const MATERIAL_COVERAGE_SHADER_SOURCE: &str =
        include_str!("shaders/material_coverage.wesl");

    /// Embedded bytes for the material shader source.
    pub const MATERIAL_SHADER_BYTES: &[u8] = include_bytes!("shaders/material.wesl");
    /// Embedded geometry-coverage shader shared by raster and ray consumers.
    pub const MATERIAL_COVERAGE_SHADER_BYTES: &[u8] = include_bytes!("shaders/material_coverage.wesl");
    /// Embedded bytes for the material sample shader source.
    pub const MATERIAL_SAMPLE_SHADER_BYTES: &[u8] = include_bytes!("shaders/material_sample.wesl");
    /// Embedded bytes for the shared directional texture footprint.
    pub const MATERIAL_TEXTURE_FOOTPRINT_SHADER_BYTES: &[u8] =
        include_bytes!("shaders/material_texture_footprint.wesl");
    /// Embedded bytes for the material virtual-texture shader source.
    pub const MATERIAL_VIRTUAL_TEXTURE_SHADER_BYTES: &[u8] =
        include_bytes!("shaders/material_virtual_texture.wesl");
    /// Embedded bytes for the schema-generated word-heap decoder.
    pub const MATERIAL_UNPACK_SHADER_BYTES: &[u8] = include_bytes!("shaders/material_unpack.wesl");
    /// Embedded bytes for the schema-generated classification shader.
    pub const MATERIAL_CLASSIFICATION_SHADER_BYTES: &[u8] =
        include_bytes!("shaders/material_classification.wesl");
}

pub use authoring::{FACE_SHADOW_SDF_SEMANTIC, ILLUMINATION_MASK_SEMANTIC, MEASURED_BRDF_SEMANTIC};
pub use bake::{
    bake_layer_stack, sanitize_weight, ConstantMask, LayerParams, LayerStack, LayerWeights,
    MaskSource, PageBake, TexelCoord,
};
pub use execution::{
    ExecutionTable, MaskSourceResolver, MaterialExecutionBinding, MaterialExecutionError,
    MaterialExecutionPackage, MaterialExecutionProgram, MaterialExecutionTables, PackageIndex,
    OpticalProgramIndex, PlanIndex, ProgramIndex, ResponseProgramIndex, ShadingPlanIndex,
    EXECUTION_MASK_DYNAMIC_CHANNEL, EXECUTION_MASK_NONE, EXECUTION_MASK_REGION,
    EXECUTION_MASK_TEXTURE, EXECUTION_MASK_UV_CHANNEL, EXECUTION_MASK_VERTEX_ATTRIBUTE,
    EXECUTION_PLAN_ROW_WORDS, OPTICAL_NODE_ROW_WORDS, OPTICAL_PROGRAM_ROW_WORDS,
    RESPONSE_PROGRAM_KIND_CUSTOM, RESPONSE_PROGRAM_KIND_LIT,
    RESPONSE_PROGRAM_KIND_NPR, RESPONSE_PROGRAM_KIND_UNLIT,
};
pub use handle::{MaterialCapacityError, MaterialHandleAllocator, MaterialHandleError};
pub use ir::{
    ClosureKind, MaterialGraph, MaterialNode, MaterialNodeId, MaterialValue, NormalizedMaterial,
};
pub use normal_map::{
    anisotropic_ggx_from_covariance, average_unit_normals, blend_linear, blend_rnm,
    blend_surface_gradient, blend_surface_gradient_pair, blend_triplanar_whiteout, blend_udn,
    blend_whiteout, decode_ag, decode_rg, equirect_decode, equirect_encode, ggx_alpha_to_variance,
    height_to_normal, hemi_oct_decode, hemi_oct_decode_unorm, hemi_oct_encode,
    hemi_oct_encode_unorm, lean_average, lean_covariance, lean_effective_variance,
    lean_from_normal, lean_from_slope, lean_resolve_normal, normal_to_slope, object_to_tangent,
    orthonormalize_basis, power_from_roughness, reconstruct_z, reduce_normal_roughness_2x,
    resolve_surface_gradient, roughness_from_power, scale_strength, slope_covariance_eigen,
    slope_covariance_from_eigen, slope_to_normal, spheremap_decode, spheremap_decode_unorm,
    spheremap_encode, spheremap_encode_unorm, stereographic_decode, stereographic_encode,
    tangent_to_object, toksvig_factor, toksvig_roughness, triplanar_weights, unorm_to_snorm,
    variance_to_ggx_alpha, HeightGradient, LeanMoments, NormalLayer, SlopeEigen, TangentBasis,
};
pub use openpbr::{
    openpbr_conformance, project_to_openpbr, DroppedLobe, OpenPbrConformance, OpenPbrProjection,
};
pub use optical::{
    BudgetResource, ClosureSchemaId, ColorPort, CoveragePort, ExteriorMedium, InterfaceAnisotropy,
    InterfaceGlint, InterfacePort, InvalidValueReason, MediumPort, NormalPort, OpticalBudget,
    OpticalCost,
    OpticalError,
    OpticalGraph, OpticalGraphBuilder, OpticalGraphHash, OpticalNode, OpticalNodeId, OpticalOp,
    OpticalPortType, OpticalProgram, ScalarPort, SurfaceClosurePort, ThinFilm,
    EXTERIOR_IOR_TOLERANCE, OPTICAL_IR_VERSION,
};
pub use optical_codegen::{
    compile_optical_coverage_body, compile_optical_response_body, optical_response_function,
    OpticalCodegenError,
    OpticalTerminalPayload, OpticalTerminalResolver, OPTICAL_RESPONSE_ABI,
};
pub use procedural_vt::{
    bake_procedural_vt, ProceduralVtBakeConfig, ProceduralVtBakeError, MAX_PROCEDURAL_VT_BAKE_BYTES,
};
pub use record::{
    decode_illumination_blend_weight, decode_illumination_blend_weight_strict,
    fallback_material_header, fallback_material_record, inactive_material_header, DynamicChannels,
    GpuMaterialHeader, GpuMaterialTexture, GpuSurfaceParameters, IlluminationBlendMetadataError,
    MaterialDomain, MaterialFeatureFlags, MaterialRecord, MaterialRenderClass, RenderDomain,
    FALLBACK_MATERIAL_HANDLE, ILLUMINATION_BLEND_SENTINEL, ILLUMINATION_BLEND_UNORM_MAX,
    NO_VIRTUAL_TEXTURE, PORTABLE_TEXTURE_ATLAS,
};
pub use registry::{
    MaterialRegistry, MaterialRegistryError, MaterialSnapshot, MaterialTextureResidencyUpdate,
};
pub use render_state::{
    material_pipeline_state, pipeline_state_for_material, MaterialBlendMode, MaterialCullMode,
    MaterialDepthTest, MaterialPipelineState, MaterialRenderPhase, MaterialRenderTarget,
};
pub use resources::{MaterialResourceHandle, MaterialResourceKind, MaterialResourceTable};
pub use sampler::{MaterialSamplerPolicy, MaterialSamplerPolicyError};
pub use schedule::{
    ArchetypeKey, CompileJob, CompileRequest, CompileScheduler, MaterialFeatureSet,
    RequestDisposition, RequestPriority, ScheduleError, SchedulePlan, SchedulerLimits,
    SchedulerStats, DEFAULT_CACHE_CAPACITY, DEFAULT_MAX_IN_FLIGHT, DEFAULT_MAX_PENDING,
    DEFAULT_MAX_PER_FRAME, PREFETCH_DEADLINE_FRAMES, VISIBLE_DEADLINE_FRAMES,
};
pub use shading_plan::{
    is_exact_stylized_lobe_name, BlendDomain, BuiltinProgram, CacheChannel, CacheContract,
    ChannelMask, CompiledEntry, CompiledEntryError, ContractError, CostClass,
    CustomResponseReceipt, ExecutionContract, ExecutionFamily, FieldId, FieldMapping,
    LightingContract, LobeId, MaskSource as ResponseMaskSource, OutputContract,
    PlanValidationContext, ProgramId, ProgramRef, Reason, RegisteredResponse, RegistryError,
    ResponseChannel, ResponseManifest, ResponseRegistry, ResponseRegistryConfig, ShadingPlan,
    SurfaceContract, SurfaceFieldCatalog, TemporalRequirement, ValidatedPlan, STYLIZED_LOBE_NAME,
};
pub use spectral::{
    cie_xyz_at, film_reflectance_linear_srgb, film_reflectance_spectral,
    film_transmittance_linear_srgb, film_transmittance_spectral, hero_estimate_linear_srgb,
    hero_estimate_xyz, hero_wavelength, hero_weight, linear_srgb_to_xyz, spectral_film_bake,
    spectrum_to_linear_srgb, spectrum_to_xyz, three_channel_reflectance_linear_srgb,
    xyz_to_linear_srgb, CieSample, FilmSpectrum, CIE_1931_2DEG_CMF, CIE_MAX_WAVELENGTH_NM,
    CIE_MIN_WAVELENGTH_NM, CIE_SAMPLE_COUNT, CIE_WAVELENGTH_STEP_NM, HERO_WAVELENGTH_SAMPLES,
    LINEAR_SRGB_TO_XYZ, PERFECT_DIFFUSE_WHITE_LINEAR_SRGB, PERFECT_DIFFUSE_WHITE_XYZ,
    SPECTRAL_FILM_SAMPLE_COUNT, SPECTRAL_FILM_WAVELENGTHS_NM, SPECTRAL_FILM_WEIGHTS_LINEAR_SRGB,
    TRISTIMULUS_INTEGRALS, XYZ_TO_LINEAR_SRGB,
};
pub use surface::{
    GpuAnisotropyLobe, GpuClearCoatLobe, GpuEmissionLobe, GpuGlintLobe, GpuMeasuredBrdfLobe,
    GpuNprFaceLobe, GpuSheenLobe, GpuSubsurfaceLobe, GpuSurfaceCore, GpuThinFilmLobe,
    GpuTransmissionLobe, LobeMask, LobeRegion, SurfaceParameterBlock, SurfaceUnpackError,
    SURFACE_CORE_WORDS, SURFACE_LOBE_WORDS,
};
pub use surface_layout::SURFACE_ABI_VERSION as MATERIAL_ABI_VERSION;
pub use surface_layout::{
    CacheAuxLayout, ChannelLayout, IdentityExtensionLayout, LobeLayout, ResponseProgramLayout,
    SurfaceFieldLayout, SURFACE_ABI_VERSION, SURFACE_CACHE_AUX, SURFACE_CHANNELS, SURFACE_FIELDS,
    SURFACE_IDENTITY_EXTENSIONS, SURFACE_LOBES, SURFACE_LOBE_CLOSURES, SURFACE_LOBE_COUNT,
    SURFACE_LOBE_WORDS_BY_SLOT, SURFACE_MAX_WORDS, SURFACE_RESPONSE_PROGRAMS,
    SURFACE_SCHEMA_VERSION,
};
pub use texture_addressing::{address_uv, wrap_coord, AddressResult, WrapMode};
pub use texture_blend::{
    blend_channel, blend_nonseparable, blend_nonseparable_rgba8, blend_rgba8, BlendMode,
    NonSeparableBlendMode,
};
pub use texture_blur::{
    bilateral_blur, bilateral_blur_plane, blur_plane, box_blur, box_blur_plane, gaussian_blur,
    gaussian_weights_1d, joint_bilateral_blur, joint_bilateral_blur_plane, unsharp_mask,
    unsharp_mask_plane,
};
pub use texture_codec::{
    bc6h_mode_bits, bc7_mode, decode_astc_4x4_hdr, decode_astc_4x4_ldr, decode_astc_4x4_weights,
    decode_astc_4x4_weights_ise, decode_astc_hdr, decode_astc_ldr, decode_astc_void_extent_hdr,
    decode_astc_void_extent_ldr, decode_bc1, decode_bc2, decode_bc3, decode_bc4, decode_bc4_signed,
    decode_bc5, decode_bc5_signed, decode_bc6h_mode10_signed, decode_bc6h_mode10_unsigned,
    decode_bc6h_mode11_signed, decode_bc6h_mode11_unsigned, decode_bc6h_mode12_signed,
    decode_bc6h_mode12_unsigned, decode_bc6h_mode13_signed, decode_bc6h_mode13_unsigned,
    decode_bc6h_mode14_signed, decode_bc6h_mode14_unsigned, decode_bc6h_mode1_signed,
    decode_bc6h_mode1_unsigned, decode_bc6h_mode2_signed, decode_bc6h_mode2_unsigned,
    decode_bc6h_mode3_signed, decode_bc6h_mode3_unsigned, decode_bc6h_mode4_signed,
    decode_bc6h_mode4_unsigned, decode_bc6h_mode5_signed, decode_bc6h_mode5_unsigned,
    decode_bc6h_mode6_signed, decode_bc6h_mode6_unsigned, decode_bc6h_mode7_signed,
    decode_bc6h_mode7_unsigned, decode_bc6h_mode8_signed, decode_bc6h_mode8_unsigned,
    decode_bc6h_mode9_signed, decode_bc6h_mode9_unsigned, decode_bc6h_signed, decode_bc6h_unsigned,
    decode_bc7, decode_bc7_mode0, decode_bc7_mode1, decode_bc7_mode2, decode_bc7_mode3,
    decode_bc7_mode4, decode_bc7_mode5, decode_bc7_mode6, decode_bc7_mode7, decode_eac_r11_snorm,
    decode_eac_r11_unorm, decode_eac_rg11_snorm, decode_eac_rg11_unorm, decode_etc2_rgb8,
    encode_astc_single_partition_10x5_ldr, encode_astc_single_partition_10x5_ldr_mode373,
    encode_astc_single_partition_10x6_ldr, encode_astc_single_partition_4x4_ldr,
    encode_astc_single_partition_4x4_ldr_q192, encode_astc_single_partition_4x4_ldr_quality,
    encode_astc_single_partition_4x4_ldr_rgba, encode_astc_single_partition_4x4_ldr_rgba_q6,
    encode_astc_single_partition_5x4_ldr, encode_astc_single_partition_5x5_ldr,
    encode_astc_single_partition_6x5_ldr, encode_astc_single_partition_6x5_ldr_mode355,
    encode_astc_single_partition_6x5_ldr_mode369, encode_astc_single_partition_6x5_ldr_mode371,
    encode_astc_single_partition_6x6_ldr, encode_astc_single_partition_8x5_ldr,
    encode_astc_single_partition_8x6_ldr, encode_astc_single_partition_8x8_ldr, encode_bc1,
    encode_bc2, encode_bc3, encode_bc4, encode_bc4_signed, encode_bc5, encode_bc5_signed,
    encode_bc6h_mode11_signed, encode_bc6h_mode11_unsigned, encode_bc7_mode4, encode_bc7_mode5,
    encode_bc7_mode6, encode_etc2_rgb8, etc2_rgb8_mode, half_bits_to_f32, rgb565_to_rgb888,
    AstcError, Bc6hError, Bc7Error, BcFormat, BcSourceError, BcTexelSource, Etc2Error, Etc2Mode,
};
pub use texture_color::{
    downsample as chroma_downsample, hsl_to_rgb, hsv_to_rgb, rgb_to_hsl, rgb_to_hsv, rgb_to_ycbcr,
    rgb_to_ycocg, rgb_to_ycocg_r, upsample as chroma_upsample, ycbcr_to_rgb, ycocg_r_to_rgb,
    ycocg_to_rgb, ChromaPlane, ChromaSubsampling, YCbCrMatrix,
};
pub use texture_ewa::{ewa_sample_plane, ewa_sample_rgba8};
pub use texture_filter::{
    bicubic_catmull_rom, bilinear, bspline_cubic, bspline_cubic_fast, bspline_cubic_weights,
    catmull_rom_weights, cubic_mitchell, filter_resolved, filter_resolved_bicubic,
    filter_resolved_bspline, filter_resolved_mitchell, mitchell_netravali_weights, trilinear,
    trilinear_bicubic, trilinear_bspline, trilinear_mitchell, wrap_texel, TexelAddr, TexelSource,
    MITCHELL_B, MITCHELL_C,
};
pub use texture_lod::{
    anisotropic_taps, build_material_vt_atlas_tile, cone_mip_level, mip_from_isotropic_footprint,
    trilinear_mip, AnisoTaps, AnisotropicMip, MaterialPageLookup, MaterialPageReference,
    MaterialVtAtlasConfig, MaterialVtAtlasTile, MaterialVtAtlasUploadError, MaterialVtError,
    MaterialVtFormat, MaterialVtMipMetadata, MaterialVtPage, MaterialVtPageKeyIter,
    MaterialVtPageMetadata, MaterialVtPageRow, MaterialVtPageRows, MaterialVtRow,
    MaterialVtSourceDescriptor, MaterialVtSourceLayout, MaterialVtSourceSnapshot, PageRequest,
    RayCone, RayDifferential, TriangleLodConstant, TrilinearMip, VirtualTexture, MAX_ANISO_TAPS,
    MIN_COS_INCIDENCE,
};
pub use texture_mipgen::{
    alpha_test_coverage, apply_alpha_scale, box_downsample, gaussian_downsample,
    generate_mip_chain, generate_mip_chain_gaussian, generate_mip_chain_kaiser,
    generate_mip_chain_premultiplied, generate_mip_chain_tent, generate_mip_chain_windowed,
    kaiser_downsample, linear_to_srgb, premultiplied_box_downsample, preserve_alpha_coverage,
    solve_alpha_scale, srgb_to_linear, tent_downsample, windowed_downsample, ColorSpace,
    GaussianFilter, KaiserFilter, Rgba8Image, TentFilter, WindowedKernel,
};
pub use texture_morphology::{close_plane, dilate_plane, erode_plane, open_plane};
pub use texture_resize::{resize, ResizeFilter};
pub use texture_sample::{resolve_cone, resolve_differential, SampleRequest, SampleResolved};
pub use texture_upsample::{joint_bilateral_upsample_plane, joint_bilateral_upsample_rgba8};
pub use thin_film::{film_reflectance, film_transmittance, FILM_CHANNEL_WAVELENGTHS_NM};
pub use validation::{validate_graph, MaterialValidationError};

#[cfg(test)]
mod tests;
