//! ABI contracts for a Native material evaluation pass consumed by GI.
//!
//! A secondary hit is not allowed to treat a triangle-indexed radiance row as
//! a material evaluation. The native evaluator must consume one coherent
//! material snapshot (headers, packed parameters, texture rows and execution
//! tables), and the matching VT publication, then publish a per-hit response
//! stamped with the hit identity. Portable sampling uses the source-backed VT
//! path; bindless sampling additionally proves the exact image-heap owner and
//! generations. Group 0 owns hit/output state, group 1 the material/VT snapshot,
//! and group 2 the packed execution table. World position and winding normal
//! remain independent of interpolated or normal-mapped shading frames.

use bytemuck::{Pod, Zeroable};

use super::hit_attributes::RayHitIdentity;

/// Version of the Native GI material-evaluator binding contract.
pub const NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION: u32 = 4;
/// Native trace ray stride: geometry/PDF, known flag and four world derivatives.
/// The final four words are reserved zero; no ABI3 ray reader is retained.
pub const NATIVE_GI_TRACE_RAY_WORDS: usize = 28;
/// Hit payload consumed by the Native evaluator, including unmodified ray
/// direction, world hit position and the triangle's winding normal. This is
/// distinct from the architecture's geometry-only traversal query ABI.
/// Words 0..30 retain hit identity/interpolants and ray direction; 30..33 are
/// world position, and 33..36 the unit winding normal. Words 36..40 carry UV
/// derivatives, 40 their absolute determinant area, 41 the known-footprint
/// flag, and 42..44 reserved zero. Unknown footprints require zero payload;
/// known zero derivatives remain distinct. Stride is 176 bytes.
pub const NATIVE_GI_TRACE_HIT_WORDS: usize = 44;
/// Number of words in [`NativeGiMaterialEvaluatorConfig`].
pub const NATIVE_GI_MATERIAL_EVALUATOR_CONFIG_WORDS: usize = 16;
/// Number of words in one per-hit evaluator result.
pub const NATIVE_GI_MATERIAL_EVALUATION_WORDS: usize = 20;
/// Byte stride of one per-hit evaluator result.
pub const NATIVE_GI_MATERIAL_EVALUATION_BYTES: u64 =
    (NATIVE_GI_MATERIAL_EVALUATION_WORDS * core::mem::size_of::<u32>()) as u64;
/// Number of `u32` words in one VT page-table entry consumed by the shader.
pub const NATIVE_GI_VT_PAGE_TABLE_ENTRY_WORDS: u32 = 4;

/// Binding group used by the candidate pass for Native material resources.
pub const NATIVE_GI_MATERIAL_EVALUATOR_GROUP: u32 = 1;
/// Header snapshot storage binding in [`NATIVE_GI_MATERIAL_EVALUATOR_GROUP`].
pub const NATIVE_GI_MATERIAL_HEADERS_BINDING: u32 = 0;
/// Packed material-parameter word heap binding in the material group.
pub const NATIVE_GI_MATERIAL_PARAMETERS_BINDING: u32 = 1;
/// Material texture-row snapshot binding in the material group.
pub const NATIVE_GI_MATERIAL_TEXTURE_ROWS_BINDING: u32 = 2;
/// Packed execution tables use a separate group to preserve the storage limit.
pub const NATIVE_GI_EXECUTION_TABLE_GROUP: u32 = 2;
/// Consecutive plan/program rows share this single storage binding.
pub const NATIVE_GI_EXECUTION_TABLE_BINDING: u32 = 0;
/// Packed light-tree hierarchy (header, nodes, leaves) in the execution group.
///
/// This binding is the only one in the evaluator whose presence is optional: the
/// light tree adds a ninth storage buffer, and the portable floor is eight, so a
/// device that cannot afford it gets a pipeline layout without this entry and a
/// shader that never mentions the tree. See
/// `lighting_trace_gpu`'s evaluator construction for the admission test.
pub const NATIVE_GI_LIGHT_TREE_BINDING: u32 = 1;
/// VT page-table storage binding.
pub const NATIVE_GI_VT_PAGE_TABLE_BINDING: u32 = 5;
/// VT configuration storage binding.
pub const NATIVE_GI_VT_CONFIG_BINDING: u32 = 6;
/// VT physical atlas binding.
pub const NATIVE_GI_VT_ATLAS_BINDING: u32 = 7;
/// VT atlas sampler binding.
pub const NATIVE_GI_VT_SAMPLER_BINDING: u32 = 8;
/// Number of portable material-group entries; binding numbers contain gaps.
pub const NATIVE_GI_MATERIAL_EVALUATOR_BINDING_COUNT: u32 = 7;
/// Bindless material-group entries include image/sampler/generation arrays.
pub const NATIVE_GI_BINDLESS_MATERIAL_EVALUATOR_BINDING_COUNT: u32 = 10;
/// Per-dispatch evaluator configuration group.
pub const NATIVE_GI_EVALUATOR_STATE_GROUP: u32 = 0;
/// Per-dispatch trace-hit input binding.
pub const NATIVE_GI_TRACE_HITS_BINDING: u32 = 0;
/// Per-dispatch evaluator configuration binding.
pub const NATIVE_GI_EVALUATOR_CONFIG_BINDING: u32 = 1;
/// Per-hit material-evaluator output binding.
pub const NATIVE_GI_EVALUATIONS_BINDING: u32 = 2;
/// Shared shading-quality uniform binding in group 0.
pub const NATIVE_GI_LOBE_SAMPLE_BUDGET_BINDING: u32 = 6;
/// Authored image array in the bindless material group.
pub const NATIVE_GI_TEXTURE_HEAP_BINDING: u32 = 3;
/// Matching sampler array in the bindless material group.
pub const NATIVE_GI_SAMPLER_HEAP_BINDING: u32 = 4;
/// Same-owner texture/sampler generation storage in the bindless material group.
pub const NATIVE_GI_TEXTURE_GENERATIONS_BINDING: u32 = 9;

/// Returns whether one authored texture row names the exact texture/sampler
/// generation published for the evaluator dispatch.
///
/// This is the CPU contract twin of the Native evaluator's WGSL row check.
/// `generation_table` is indexed by both the texture and sampler indices; a
/// row is never authorized by index bounds alone because a recycled slot must
/// not silently sample a different resource.
#[must_use]
pub fn native_gi_texture_row_is_valid(
    index: u32,
    generation: u32,
    sampler_index: u32,
    slot_count: u32,
    generation_table: &[u32],
) -> bool {
    if generation == 0 || slot_count == 0 || generation_table.len() != slot_count as usize {
        return false;
    }
    let Some(texture_generation) = generation_table.get(index as usize) else {
        return false;
    };
    let Some(sampler_generation) = generation_table.get(sampler_index as usize) else {
        return false;
    };
    *texture_generation == generation && *sampler_generation == generation
}

/// Configuration stamped beside the resources of one coherent material frame.
///
/// All counts are logical element/word counts, not allocation capacities. The
/// consumer uses them to reject stale or truncated bindings before indexing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Pod, Zeroable)]
pub struct NativeGiMaterialEvaluatorConfig {
    /// Must equal [`NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION`].
    pub abi_version: u32,
    /// Material snapshot epoch, low word.
    pub material_epoch_low: u32,
    /// Material snapshot epoch, high word.
    pub material_epoch_high: u32,
    /// Verified execution-table publication version.
    pub execution_table_version: u32,
    /// VT publication generation, low word.
    pub vt_generation_low: u32,
    /// VT publication generation, high word.
    pub vt_generation_high: u32,
    /// Number of material-header rows.
    pub material_header_count: u32,
    /// Number of addressable words in the packed parameter heap.
    pub parameter_word_count: u32,
    /// Number of material texture rows.
    pub texture_row_count: u32,
    /// Number of verified execution-plan rows.
    pub execution_plan_count: u32,
    /// Number of verified response-program rows.
    pub execution_program_count: u32,
    /// Number of bindless texture/sampler slots in both arrays.
    pub texture_slot_count: u32,
    /// Number of words in the VT page table.
    pub vt_page_table_word_count: u32,
    /// Explicit incident source: 1 is analytic scene input without area
    /// emitters, 3 the same publication carrying area emitters, 2 a test
    /// oracle. Zero is unavailable and cannot authorize a material dispatch.
    ///
    /// The value names the capability class of the publication, so a consumer
    /// that only understands modes 1/2 rejects mode 3 instead of silently
    /// dropping the area rows the producer published.
    pub lighting_mode: u32,
    /// Keeps the uniform at the declared 16-word ABI size.
    pub _padding: [u32; 2],
}

impl NativeGiMaterialEvaluatorConfig {
    /// A zeroed config is intentionally incomplete and cannot authorize a pass.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            abi_version: 0,
            material_epoch_low: 0,
            material_epoch_high: 0,
            execution_table_version: 0,
            vt_generation_low: 0,
            vt_generation_high: 0,
            material_header_count: 0,
            parameter_word_count: 0,
            texture_row_count: 0,
            execution_plan_count: 0,
            execution_program_count: 0,
            texture_slot_count: 0,
            vt_page_table_word_count: 0,
            lighting_mode: 0,
            _padding: [0; 2],
        }
    }

    /// Returns the snapshot/texture/VT invariants required by the seam.
    pub fn validate(self) -> Result<(), NativeGiMaterialEvaluatorConfigError> {
        if self.abi_version != NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION {
            return Err(NativeGiMaterialEvaluatorConfigError::UnsupportedAbiVersion(
                self.abi_version,
            ));
        }
        if self.execution_table_version == 0
            || self.material_header_count == 0
            || self.texture_row_count == 0
        {
            return Err(NativeGiMaterialEvaluatorConfigError::IncompleteMaterialSnapshot);
        }
        if self.parameter_word_count == 0
            || self.execution_plan_count == 0
            || self.execution_program_count == 0
        {
            return Err(NativeGiMaterialEvaluatorConfigError::IncompleteMaterialSnapshot);
        }
        // Logical slot counts alone cannot prove a direct-image heap. The
        // render owner separately validates actual resources and generations.
        let has_vt_resources = self.vt_page_table_word_count != 0;
        let has_vt_generation = self.vt_generation_low != 0 || self.vt_generation_high != 0;
        if has_vt_resources != has_vt_generation {
            return Err(NativeGiMaterialEvaluatorConfigError::IncompleteTextureOrVtState);
        }
        if has_vt_resources
            && (self.vt_page_table_word_count < NATIVE_GI_VT_PAGE_TABLE_ENTRY_WORDS
                || self.vt_page_table_word_count % NATIVE_GI_VT_PAGE_TABLE_ENTRY_WORDS != 0)
        {
            return Err(NativeGiMaterialEvaluatorConfigError::InvalidVtPageTableLayout);
        }
        if !matches!(self.lighting_mode, 1 | 2 | 3) {
            return Err(
                NativeGiMaterialEvaluatorConfigError::UnsupportedLightingMode(self.lighting_mode),
            );
        }
        if self._padding != [0; 2] {
            return Err(NativeGiMaterialEvaluatorConfigError::ReservedWordsNonZero);
        }
        Ok(())
    }
}

/// Why a Native evaluator config cannot authorize a candidate pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeGiMaterialEvaluatorConfigError {
    /// No explicit supported incident-light publication was supplied.
    UnsupportedLightingMode(u32),
    /// The producer and consumer do not agree on the seam version.
    UnsupportedAbiVersion(u32),
    /// A material snapshot or its verified execution tables are absent.
    IncompleteMaterialSnapshot,
    /// Texture rows, texture slots, or the VT page table are absent.
    IncompleteTextureOrVtState,
    /// The VT page table is not a non-empty sequence of complete 4-word entries.
    InvalidVtPageTableLayout,
    /// Reserved feature/padding words were populated before being specified.
    ReservedWordsNonZero,
}

/// One evaluator result for one traced hit.
///
/// The first four words are the evaluated response (`valid` is word three).
/// The remaining twelve words repeat the hit identity so candidate generation
/// can reject a response produced from a different material publication.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct NativeGiMaterialEvaluationRecord {
    /// Evaluated outgoing response for the traced secondary direction.
    pub response_rgb: [f32; 3],
    /// `1` only when the response was produced by the Native evaluator.
    pub valid: u32,
    /// Stable instance identity.
    pub instance_id: u32,
    /// Stable geometry identity.
    pub geometry_id: u32,
    /// Dense material slot.
    pub material_index: u32,
    /// Material generation.
    pub material_generation: u32,
    /// Material record revision.
    pub material_revision: u32,
    /// Material snapshot epoch, low word.
    pub material_epoch_low: u32,
    /// Material snapshot epoch, high word.
    pub material_epoch_high: u32,
    /// Verified execution plan index.
    pub execution_plan_index: u32,
    /// Verified response-program index.
    pub execution_program_index: u32,
    /// Verified package index.
    pub execution_package_index: u32,
    /// Verified permutation index, low word.
    pub execution_permutation_low: u32,
    /// Verified permutation index, high word.
    pub execution_permutation_high: u32,
    /// Response-program kind proven by the execution row.
    pub response_kind: u32,
    /// Execution-family proof for the evaluated arm.
    pub execution_family: u32,
    /// Mask/blend proof: the accepted plan's blended channel mask.
    pub blended_channels: u32,
    /// Response source proof: builtin or registered stable program id.
    pub response_program_id: u32,
}

impl NativeGiMaterialEvaluationRecord {
    /// Number of 32-bit words in the storage-buffer record.
    pub const WORDS: usize = NATIVE_GI_MATERIAL_EVALUATION_WORDS;

    /// Returns the stamped material snapshot identity.
    #[must_use]
    pub const fn snapshot(self) -> super::hit_attributes::RayHitMaterialSnapshot {
        super::hit_attributes::RayHitMaterialSnapshot {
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

    /// Validates the output without accepting a triangle-radiance fallback.
    pub fn validate(&self) -> Result<(), NativeGiMaterialEvaluationError> {
        if self.valid != 1 {
            return Err(NativeGiMaterialEvaluationError::NotEvaluated);
        }
        if !self
            .response_rgb
            .into_iter()
            .all(|value| value.is_finite() && value >= 0.0)
        {
            return Err(NativeGiMaterialEvaluationError::InvalidResponse);
        }
        if self.instance_id == u32::MAX
            || self.geometry_id == u32::MAX
            || !self.snapshot().is_complete()
            || self.response_kind > 3
            || self.execution_family > 2
            || self.response_program_id == u32::MAX
        {
            return Err(NativeGiMaterialEvaluationError::MissingSnapshotProof);
        }
        Ok(())
    }

    /// Accepts this result only for the exact hit and immutable evaluator
    /// snapshot that produced it.
    pub fn validate_for_hit(
        &self,
        hit: RayHitIdentity,
        config: NativeGiMaterialEvaluatorConfig,
    ) -> Result<(), NativeGiMaterialEvaluationError> {
        self.validate()?;
        config
            .validate()
            .map_err(|_| NativeGiMaterialEvaluationError::InvalidEvaluatorSnapshot)?;
        let expected_epoch =
            (config.material_epoch_low as u64) | ((config.material_epoch_high as u64) << 32);
        if self.instance_id != hit.instance_id
            || self.geometry_id != hit.geometry_id
            || self.snapshot() != hit.material_snapshot()
            || self.snapshot().material_epoch != expected_epoch
            || self.material_index >= config.material_header_count
            || self.execution_plan_index >= config.execution_plan_count
            || self.execution_program_index >= config.execution_program_count
        {
            return Err(NativeGiMaterialEvaluationError::SnapshotMismatch);
        }
        Ok(())
    }
}

/// Why an evaluator result cannot be consumed by GI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeGiMaterialEvaluationError {
    /// The evaluator did not publish a valid result for the hit.
    NotEvaluated,
    /// The response contains a negative or non-finite channel.
    InvalidResponse,
    /// The response is not stamped with a complete material proof.
    MissingSnapshotProof,
    /// The evaluator resources do not describe a published material snapshot.
    InvalidEvaluatorSnapshot,
    /// The response was produced for another hit or material publication.
    SnapshotMismatch,
}

#[cfg(test)]
mod tests {
    use super::*;

    const INVALID: u32 = u32::MAX;
    const MASK_KIND_NONE: u32 = 0;
    const MASK_KIND_TEXTURE: u32 = 1;
    const MASK_KIND_VERTEX_ATTRIBUTE: u32 = 2;
    const MASK_KIND_UV_CHANNEL: u32 = 3;
    const MASK_KIND_REGION: u32 = 4;
    const MASK_KIND_DYNAMIC_CHANNEL: u32 = 5;
    const BLEND_DOMAIN_FULL_RADIANCE: u32 = 0;
    const BLEND_DOMAIN_DIRECT_ONLY: u32 = 1;
    const BLEND_DOMAIN_CUSTOM_CHANNELS: u32 = 2;
    const RESPONSE_CHANNEL_DIRECT: u32 = 1;
    const RESPONSE_CHANNEL_RADIANCE: u32 = 31;

    fn native_mask_contract_is_valid(plan: [u32; 8]) -> bool {
        if plan[1] == INVALID {
            return plan[4] == MASK_KIND_NONE
                && plan[5] == 0
                && plan[3] == 0
                && plan[6] == BLEND_DOMAIN_FULL_RADIANCE;
        }
        plan[4] == MASK_KIND_DYNAMIC_CHANNEL && plan[5] <= 3
    }

    fn native_blend_domain_is_valid(plan: [u32; 8]) -> bool {
        if plan[1] == INVALID {
            return plan[6] == BLEND_DOMAIN_FULL_RADIANCE;
        }
        match plan[6] {
            BLEND_DOMAIN_FULL_RADIANCE => plan[3] == RESPONSE_CHANNEL_RADIANCE,
            BLEND_DOMAIN_DIRECT_ONLY => plan[3] == RESPONSE_CHANNEL_DIRECT,
            BLEND_DOMAIN_CUSTOM_CHANNELS => {
                plan[3] != 0 && plan[3] & !RESPONSE_CHANNEL_RADIANCE == 0
            }
            _ => false,
        }
    }

    fn valid_config() -> NativeGiMaterialEvaluatorConfig {
        NativeGiMaterialEvaluatorConfig {
            lighting_mode: 1,
            abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
            material_epoch_low: 9,
            execution_table_version: 2,
            vt_generation_low: 4,
            material_header_count: 8,
            parameter_word_count: 32,
            texture_row_count: 8,
            execution_plan_count: 4,
            execution_program_count: 4,
            texture_slot_count: 0,
            vt_page_table_word_count: 16,
            ..NativeGiMaterialEvaluatorConfig::empty()
        }
    }

    fn valid_hit() -> RayHitIdentity {
        RayHitIdentity {
            instance_id: 3,
            geometry_id: 5,
            material_index: 2,
            material_generation: 7,
            material_revision: 11,
            material_epoch: 9,
            execution_binding: [1, 2, 3, 4, 0],
        }
    }

    fn valid_evaluation() -> NativeGiMaterialEvaluationRecord {
        NativeGiMaterialEvaluationRecord {
            response_rgb: [0.4, 0.7, 1.2],
            valid: 1,
            instance_id: 3,
            geometry_id: 5,
            material_index: 2,
            material_generation: 7,
            material_revision: 11,
            material_epoch_low: 9,
            material_epoch_high: 0,
            execution_plan_index: 1,
            execution_program_index: 2,
            execution_package_index: 3,
            execution_permutation_low: 4,
            execution_permutation_high: 0,
            response_kind: 2,
            execution_family: 0,
            blended_channels: 0,
            response_program_id: 2,
        }
    }

    #[test]
    fn evaluation_is_bound_to_the_exact_hit_and_snapshot() {
        let evaluation = valid_evaluation();
        assert_eq!(
            evaluation.validate_for_hit(valid_hit(), valid_config()),
            Ok(())
        );

        let mut stale_hit = valid_hit();
        stale_hit.material_generation += 1;
        assert_eq!(
            evaluation.validate_for_hit(stale_hit, valid_config()),
            Err(NativeGiMaterialEvaluationError::SnapshotMismatch)
        );

        let mut stale_config = valid_config();
        stale_config.material_epoch_low += 1;
        assert_eq!(
            evaluation.validate_for_hit(valid_hit(), stale_config),
            Err(NativeGiMaterialEvaluationError::SnapshotMismatch)
        );

        let mut out_of_range = valid_evaluation();
        out_of_range.execution_plan_index = 4;
        assert_eq!(
            out_of_range.validate_for_hit(valid_hit(), valid_config()),
            Err(NativeGiMaterialEvaluationError::SnapshotMismatch)
        );

        let mut invalid_material_index = valid_evaluation();
        invalid_material_index.material_index = valid_config().material_header_count;
        let mut matching_hit = valid_hit();
        matching_hit.material_index = invalid_material_index.material_index;
        assert_eq!(
            invalid_material_index.validate_for_hit(matching_hit, valid_config()),
            Err(NativeGiMaterialEvaluationError::SnapshotMismatch)
        );
    }

    #[test]
    fn evaluator_config_rejects_incomplete_snapshot_and_vt_state() {
        assert_eq!(
            NativeGiMaterialEvaluatorConfig::empty().validate(),
            Err(NativeGiMaterialEvaluatorConfigError::UnsupportedAbiVersion(
                0
            ))
        );
        let mut config = NativeGiMaterialEvaluatorConfig {
            lighting_mode: 1,
            abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
            execution_table_version: 1,
            material_header_count: 1,
            parameter_word_count: 1,
            texture_row_count: 1,
            execution_plan_count: 1,
            execution_program_count: 1,
            texture_slot_count: 0,
            vt_page_table_word_count: 0,
            ..NativeGiMaterialEvaluatorConfig::empty()
        };
        config.vt_page_table_word_count = 1;
        config.vt_generation_low = 1;
        assert_eq!(
            config.validate(),
            Err(NativeGiMaterialEvaluatorConfigError::InvalidVtPageTableLayout)
        );
        config.vt_page_table_word_count = 4;
        assert_eq!(config.validate(), Ok(()));
        config.vt_page_table_word_count = 3;
        assert_eq!(
            config.validate(),
            Err(NativeGiMaterialEvaluatorConfigError::InvalidVtPageTableLayout)
        );
        config.vt_page_table_word_count = 8;
        assert_eq!(config.validate(), Ok(()));
        config.vt_page_table_word_count = 0;
        assert_eq!(
            config.validate(),
            Err(NativeGiMaterialEvaluatorConfigError::IncompleteTextureOrVtState)
        );

        config.vt_generation_low = 0;
        assert_eq!(
            config.validate(),
            Ok(()),
            "untextured evaluator snapshots use the disabled VT contract"
        );
        config.texture_slot_count = 1;
        assert_eq!(
            config.validate(),
            Ok(()),
            "metadata admission does not replace the consumer's heap-owner proof"
        );

        // The lighting class names the publication's capability, so the class
        // carrying area emitters is admissible and anything unnamed stays
        // fail-closed.
        config.lighting_mode = 3;
        assert_eq!(
            config.validate(),
            Ok(()),
            "mode 3 is the analytic publication with area emitters"
        );
        for unsupported in [0, 4, u32::MAX] {
            config.lighting_mode = unsupported;
            assert_eq!(
                config.validate(),
                Err(NativeGiMaterialEvaluatorConfigError::UnsupportedLightingMode(unsupported))
            );
        }
    }

    #[test]
    fn texture_row_proof_rejects_generation_index_and_sampler_mismatches() {
        let table = [0, 1, 1, 7, 7, 7];
        assert!(native_gi_texture_row_is_valid(3, 7, 4, 6, &table));
        assert!(!native_gi_texture_row_is_valid(3, 8, 4, 6, &table));
        assert!(!native_gi_texture_row_is_valid(u32::MAX, 7, 4, 6, &table));
        assert!(!native_gi_texture_row_is_valid(3, 7, u32::MAX, 6, &table));
        assert!(!native_gi_texture_row_is_valid(3, 7, 2, 6, &table));
        assert!(!native_gi_texture_row_is_valid(3, 7, 4, 5, &table));
        assert!(!native_gi_texture_row_is_valid(3, 7, 4, 6, &table[..5]));
        assert!(!native_gi_texture_row_is_valid(3, 0, 4, 6, &table));
    }

    #[test]
    fn native_execution_plan_mask_kind_and_blend_domain_contract_is_fail_closed() {
        let single = [
            0,
            INVALID,
            0,
            0,
            MASK_KIND_NONE,
            0,
            BLEND_DOMAIN_FULL_RADIANCE,
            INVALID,
        ];
        assert!(native_mask_contract_is_valid(single));
        assert!(native_blend_domain_is_valid(single));

        let mut malformed_single = single;
        malformed_single[4] = MASK_KIND_TEXTURE;
        assert!(!native_mask_contract_is_valid(malformed_single));

        let mut blend = [
            0,
            1,
            2,
            RESPONSE_CHANNEL_RADIANCE,
            MASK_KIND_DYNAMIC_CHANNEL,
            3,
            BLEND_DOMAIN_FULL_RADIANCE,
            INVALID,
        ];
        assert!(native_mask_contract_is_valid(blend));
        assert!(native_blend_domain_is_valid(blend));

        for kind in [
            MASK_KIND_TEXTURE,
            MASK_KIND_VERTEX_ATTRIBUTE,
            MASK_KIND_UV_CHANNEL,
            MASK_KIND_REGION,
        ] {
            blend[4] = kind;
            assert!(
                !native_mask_contract_is_valid(blend),
                "unsupported trace mask kind must fail closed: {kind}"
            );
        }
        blend[4] = MASK_KIND_DYNAMIC_CHANNEL;

        for (domain, channels, expected) in [
            (BLEND_DOMAIN_FULL_RADIANCE, RESPONSE_CHANNEL_RADIANCE, true),
            (BLEND_DOMAIN_DIRECT_ONLY, RESPONSE_CHANNEL_DIRECT, true),
            (
                BLEND_DOMAIN_CUSTOM_CHANNELS,
                RESPONSE_CHANNEL_DIRECT | 8,
                true,
            ),
            (BLEND_DOMAIN_FULL_RADIANCE, RESPONSE_CHANNEL_DIRECT, false),
            (BLEND_DOMAIN_DIRECT_ONLY, RESPONSE_CHANNEL_RADIANCE, false),
            (BLEND_DOMAIN_CUSTOM_CHANNELS, 0, false),
            (BLEND_DOMAIN_CUSTOM_CHANNELS, 1 << 5, false),
            (99, RESPONSE_CHANNEL_RADIANCE, false),
        ] {
            blend[3] = channels;
            blend[6] = domain;
            assert_eq!(
                native_blend_domain_is_valid(blend),
                expected,
                "unexpected domain/channel admission for domain={domain}, channels={channels}"
            );
        }

        blend[5] = 4;
        blend[6] = BLEND_DOMAIN_FULL_RADIANCE;
        blend[3] = RESPONSE_CHANNEL_RADIANCE;
        assert!(!native_mask_contract_is_valid(blend));
    }

    #[test]
    fn native_execution_plan_preserves_registered_and_optical_sentinels() {
        let builtin = [
            0,
            INVALID,
            0,
            0,
            MASK_KIND_NONE,
            0,
            BLEND_DOMAIN_FULL_RADIANCE,
            INVALID,
        ];
        let registered_with_optical = [
            2,
            INVALID,
            1,
            0,
            MASK_KIND_NONE,
            0,
            BLEND_DOMAIN_FULL_RADIANCE,
            7,
        ];

        assert_eq!(
            builtin[1], INVALID,
            "single plans use the right-arm sentinel"
        );
        assert_eq!(builtin[7], INVALID, "no optical response uses its sentinel");
        assert_eq!(
            registered_with_optical[0], 2,
            "registered response stays a program index"
        );
        assert_eq!(
            registered_with_optical[7], 7,
            "optical response stays a separate static index"
        );
        assert!(native_mask_contract_is_valid(registered_with_optical));
        assert!(native_blend_domain_is_valid(registered_with_optical));
    }

    #[test]
    fn evaluation_result_requires_native_proof_and_finite_response() {
        let mut result = NativeGiMaterialEvaluationRecord {
            response_rgb: [1.0, 2.0, 3.0],
            valid: 1,
            instance_id: 4,
            geometry_id: 5,
            material_index: 6,
            material_generation: 7,
            material_revision: 8,
            material_epoch_low: 9,
            material_epoch_high: 0,
            execution_plan_index: 10,
            execution_program_index: 11,
            execution_package_index: 12,
            execution_permutation_low: 13,
            execution_permutation_high: 14,
            response_kind: 2,
            execution_family: 0,
            blended_channels: 0,
            response_program_id: 2,
        };
        assert_eq!(result.validate(), Ok(()));
        result.valid = 0;
        assert_eq!(
            result.validate(),
            Err(NativeGiMaterialEvaluationError::NotEvaluated)
        );
    }
}
