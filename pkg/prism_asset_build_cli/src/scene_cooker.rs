//! Standard saved-scene source cooker registered in editable workspace builds.

use prism_asset_build_core::{
    BuildResources, EditableCookDependency, EditableCookInput, EditableCooker,
    EditableCookerDescriptor, ProcessorError, ProcessorIdentity,
};
use prism_scene_bake::{
    bake_scene_bytes, decode_scene_source, BakeLimits, SceneSourceCodecLimits, SCENE_SOURCE_KIND,
    SCENE_TEMPLATE_KIND, SCENE_TEMPLATE_SCHEMA,
};

const MAX_SCENE_ARTIFACT_BYTES: u64 = 256 * 1024 * 1024;
const SCENE_COOKER_ID: u128 = 0x5052_4953_4d5f_5343_454e_455f_434f_4f4b;

/// Deterministic PRSA-source to PRST-template cooker for the standard asset CLI.
pub struct EditableSceneCooker;

impl EditableCooker for EditableSceneCooker {
    fn descriptor(&self) -> EditableCookerDescriptor {
        EditableCookerDescriptor {
            authoring_kind: SCENE_SOURCE_KIND,
            identity: ProcessorIdentity::new(SCENE_COOKER_ID, 1),
            output_kind: SCENE_TEMPLATE_KIND,
            output_schema: SCENE_TEMPLATE_SCHEMA,
            alignment: 16,
            max_output_bytes: MAX_SCENE_ARTIFACT_BYTES,
            resources: BuildResources {
                memory_bytes: 2 * 1024 * 1024 * 1024,
                ..BuildResources::default()
            },
        }
    }

    fn cook(
        &self,
        input: &EditableCookInput,
        _dependencies: &[EditableCookDependency<'_>],
    ) -> Result<Vec<u8>, ProcessorError> {
        let limits = SceneSourceCodecLimits {
            max_bytes: 256 * 1024 * 1024,
            bake: BakeLimits {
                max_column_bytes: 128 * 1024 * 1024,
                ..BakeLimits::default()
            },
        };
        let source = decode_scene_source(&input.authoring_payload, limits).map_err(|error| {
            ProcessorError::new(format!("invalid scene authoring payload: {error:?}"))
        })?;
        let bytes = bake_scene_bytes(&source, limits.bake)
            .map_err(|error| ProcessorError::new(format!("scene bake failed: {error:?}")))?;
        if bytes.len() as u64 > MAX_SCENE_ARTIFACT_BYTES {
            return Err(ProcessorError::new(
                "baked scene template exceeds the standard artifact byte limit",
            ));
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_asset::StableGuid;
    use prism_asset_build_core::AssetId;
    use prism_scene::{decode_template, TemplateDecodeLimits};
    use prism_scene_bake::{
        encode_scene_source, ComponentSchema, SceneSource, SourceComponent, SourceEntity,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn input(asset: AssetId) -> EditableCookInput {
        let component = prism_scene::ComponentTypeId::from_raw(9);
        let mut schemas = BTreeMap::new();
        schemas.insert(
            component,
            ComponentSchema {
                row_bytes: 4,
                entity_reference_offsets: Vec::new(),
            },
        );
        let source = SceneSource {
            guid: StableGuid::from_u128(asset.0),
            entities: vec![SourceEntity {
                local: prism_scene::LocalEntityId::new(0),
                name: Some("root".to_owned()),
                parent: None,
                tier: prism_scene::ResidencyTier::Interactive,
                components: vec![SourceComponent {
                    component,
                    row: 17u32.to_le_bytes().to_vec(),
                }],
            }],
            schemas,
            nested: Vec::new(),
            dependencies: Vec::new(),
        };
        let authoring_payload =
            encode_scene_source(&source, SceneSourceCodecLimits::default()).unwrap();
        EditableCookInput {
            asset,
            kind: SCENE_SOURCE_KIND,
            flags: 0,
            canonical_settings: Vec::new(),
            subassets: Vec::new(),
            dependencies: Vec::new(),
            subasset_references: Vec::new(),
            authoring_payload: Arc::from(authoring_payload),
        }
    }

    #[test]
    fn cooks_saved_scene_source_to_runtime_template() {
        let asset = AssetId(41);
        let output = EditableSceneCooker.cook(&input(asset), &[]).unwrap();
        let template = decode_template(&output, TemplateDecodeLimits::default()).unwrap();
        assert_eq!(template.guid, StableGuid::from_u128(asset.0));
        assert_eq!(template.plan.entity_count, 1);
        assert_eq!(
            template.names.get("root"),
            Some(prism_scene::LocalEntityId::new(0))
        );
    }

    #[test]
    fn preserves_scene_guid_and_rejects_corrupt_payload() {
        let asset = AssetId(42);
        let output = EditableSceneCooker.cook(&input(asset), &[]).unwrap();
        assert_eq!(
            decode_template(&output, TemplateDecodeLimits::default())
                .unwrap()
                .guid,
            StableGuid::from_u128(asset.0)
        );

        let mut corrupt = input(asset);
        corrupt.authoring_payload = Arc::from(&b"bad"[..]);
        assert!(EditableSceneCooker.cook(&corrupt, &[]).is_err());
    }
}
