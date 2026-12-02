//! Versioned runtime data for statically compiled optical topology.
//!
//! Values and runtime addresses never participate in a program layout key.
//! The parameter span has its own header, bounds and layout identity; it is not
//! appended to a surface block and interpreted through unused surface words.

use crate::{
    directional_codegen::DirectionalOpticalTerminal, LobeMask, OpticalCodegenError, OpticalNodeId,
    OpticalOp, OpticalProgram, SurfaceParameterBlock,
};
use alloc::{sync::Arc, vec::Vec};

pub const DIRECTIONAL_PARAMETER_VERSION: u32 = 1;
pub const DIRECTIONAL_PARAMETER_HEADER_WORDS: usize = 8;
pub const DIRECTIONAL_PARAMETER_OWNER_WORD: usize = 4;
/// Every supported physical lobe has a stable slot, including a zero-weight
/// lobe that an instance may enable without changing executable topology.
pub const DIRECTIONAL_PARAMETER_LOBES: LobeMask = LobeMask::KHR_REGION.union(LobeMask::THIN_FILM);
pub const MAX_DIRECTIONAL_PARAMETER_WORDS: usize = 16_384;

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalParameterSlot {
    pub node: OpticalNodeId,
    pub offset_words: u32,
    pub surface_words: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalParameterLayout {
    graph_hash: u64,
    hash: u64,
    words: u32,
    slots: Vec<DirectionalParameterSlot>,
}

impl DirectionalParameterLayout {
    pub fn compile(program: &OpticalProgram) -> Result<Self, OpticalCodegenError> {
        let surface_words =
            SurfaceParameterBlock::from_full(&Default::default(), DIRECTIONAL_PARAMETER_LOBES)
                .pack()
                .len() as u32;
        let mut words = DIRECTIONAL_PARAMETER_HEADER_WORDS as u32;
        let mut slots = Vec::new();
        for node in program.nodes() {
            if matches!(node.op, OpticalOp::ParameterBlend { .. }) {
                return Err(OpticalCodegenError::UnsupportedOperation {
                    node: node.id,
                    operation: "runtime ParameterBlend",
                });
            }
            if matches!(
                node.op,
                OpticalOp::SurfaceClosure { .. } | OpticalOp::ParameterBlend { .. }
            ) {
                slots.push(DirectionalParameterSlot {
                    node: node.id,
                    offset_words: words,
                    surface_words,
                });
                words = words
                    .checked_add(surface_words + 9)
                    .ok_or(OpticalCodegenError::SourceTooLarge)?;
            }
        }
        if words as usize > MAX_DIRECTIONAL_PARAMETER_WORDS {
            return Err(OpticalCodegenError::SourceTooLarge);
        }
        let graph_hash = program.hash().get();
        let mut hash = 0xcbf29ce484222325u64;
        for word in [
            DIRECTIONAL_PARAMETER_VERSION,
            crate::MATERIAL_ABI_VERSION,
            graph_hash as u32,
            (graph_hash >> 32) as u32,
            DIRECTIONAL_PARAMETER_LOBES.bits(),
            surface_words,
            slots.len() as u32,
        ] {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        Ok(Self {
            graph_hash,
            hash,
            words,
            slots,
        })
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
    pub fn word_count(&self) -> u32 {
        self.words
    }
    pub fn slots(&self) -> &[DirectionalParameterSlot] {
        &self.slots
    }
    pub fn matches(&self, program: &OpticalProgram) -> bool {
        self.graph_hash == program.hash().get()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalParameterBlock {
    layout: Arc<DirectionalParameterLayout>,
    terminals: Vec<DirectionalOpticalTerminal>,
}

impl DirectionalParameterBlock {
    pub fn new(
        layout: Arc<DirectionalParameterLayout>,
        terminals: Vec<DirectionalOpticalTerminal>,
    ) -> Result<Self, OpticalCodegenError> {
        if terminals.len() != layout.slots.len() {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        for terminal in &terminals {
            terminal.validate()?;
        }
        Ok(Self { layout, terminals })
    }
    pub fn layout(&self) -> &Arc<DirectionalParameterLayout> {
        &self.layout
    }
    pub fn terminals(&self) -> &[DirectionalOpticalTerminal] {
        &self.terminals
    }
    /// Failure preserves the previous admitted value and all other slots.
    pub fn set_terminal(
        &mut self,
        index: usize,
        terminal: DirectionalOpticalTerminal,
    ) -> Result<(), OpticalCodegenError> {
        terminal.validate()?;
        let slot = self
            .terminals
            .get_mut(index)
            .ok_or(OpticalCodegenError::InvalidTerminalPayload)?;
        *slot = terminal;
        Ok(())
    }
    pub fn pack(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.layout.words as usize);
        words.extend([
            DIRECTIONAL_PARAMETER_VERSION,
            self.layout.hash as u32,
            (self.layout.hash >> 32) as u32,
            self.layout.words,
        ]);
        words.extend([0, 0, 0, crate::MATERIAL_ABI_VERSION]);
        for terminal in &self.terminals {
            words.extend(
                SurfaceParameterBlock::from_full(&terminal.parameters, DIRECTIONAL_PARAMETER_LOBES)
                    .pack(),
            );
            words.extend(
                terminal
                    .normal
                    .into_iter()
                    .chain(terminal.tangent)
                    .chain(terminal.beam_transmittance)
                    .map(f32::to_bits),
            );
        }
        words
    }
    pub fn pack_for_owner(&self, surface_offset: u32, generation: u32, revision: u32) -> Vec<u32> {
        let mut words = self.pack();
        words[DIRECTIONAL_PARAMETER_OWNER_WORD..DIRECTIONAL_PARAMETER_OWNER_WORD + 3]
            .copy_from_slice(&[surface_offset, generation, revision]);
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        directional_codegen::{
            compile_bound_directional_response_body, DirectionalOpticalTerminal,
        },
        ClosureSchemaId, GpuMaterialHeader, GpuSurfaceParameters, OpticalGraphBuilder,
    };
    use alloc::vec;

    fn program(hash: u64) -> OpticalProgram {
        let mut b = OpticalGraphBuilder::new();
        let root = b
            .surface_with_content_hash(ClosureSchemaId::new(7), hash)
            .unwrap();
        b.finish(root, Default::default()).unwrap()
    }
    fn block() -> DirectionalParameterBlock {
        DirectionalParameterBlock::new(
            Arc::new(DirectionalParameterLayout::compile(&program(1)).unwrap()),
            vec![
                DirectionalOpticalTerminal::new(GpuSurfaceParameters::default(), [0.7; 3]).unwrap(),
            ],
        )
        .unwrap()
    }

    #[test]
    fn numeric_edits_change_payload_without_changing_layout_or_source() {
        let mut data = block();
        let old = data.pack();
        let source = compile_bound_directional_response_body(&program(1), data.layout()).unwrap();
        let key = data.layout().hash();
        let mut t = data.terminals()[0];
        t.parameters.base_color = [0.1, 0.2, 0.3, 1.0];
        t.parameters.specular_roughness = 0.73;
        t.normal = [0.6, 0.0, 0.8];
        data.set_terminal(0, t).unwrap();
        assert_ne!(old, data.pack());
        assert_eq!(data.layout().hash(), key);
        assert_eq!(
            source,
            compile_bound_directional_response_body(&program(1), data.layout()).unwrap()
        );
        let slot = &data.layout().slots()[0];
        let words = data.pack();
        let surface = SurfaceParameterBlock::unpack(
            DIRECTIONAL_PARAMETER_LOBES,
            &words[slot.offset_words as usize..(slot.offset_words + slot.surface_words) as usize],
        )
        .unwrap()
        .to_full();
        assert_eq!(surface.base_color, t.parameters.base_color);
        assert_eq!(surface.specular_roughness, t.parameters.specular_roughness);
    }

    #[test]
    fn invalid_edit_preserves_old_data_and_foreign_layout_is_rejected() {
        let mut data = block();
        let old = data.clone();
        let mut t = data.terminals()[0];
        t.tangent = t.normal;
        assert_eq!(
            data.set_terminal(0, t),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
        assert_eq!(data, old);
        assert_eq!(
            compile_bound_directional_response_body(&program(2), data.layout()),
            Err(OpticalCodegenError::InvalidTerminalPayload)
        );
        assert!(DirectionalParameterBlock::new(data.layout().clone(), vec![]).is_err());
    }

    #[test]
    fn owner_proof_and_data_span_are_explicit_words() {
        let data = block();
        let words = data.pack_for_owner(43, 7, 11);
        assert_eq!(words.len(), data.layout().word_count() as usize);
        assert_eq!(
            &words[..4],
            &[
                DIRECTIONAL_PARAMETER_VERSION,
                data.layout().hash() as u32,
                (data.layout().hash() >> 32) as u32,
                data.layout().word_count()
            ]
        );
        assert_eq!(&words[4..8], &[43, 7, 11, crate::MATERIAL_ABI_VERSION]);
    }

    #[test]
    fn abi8_read_window_preserves_old_fields_and_clears_complex_span() {
        let current = GpuMaterialHeader {
            generation: 7,
            revision: 13,
            parameter_offset: 31,
            optical_parameter_offset: 67,
            optical_parameter_size: 128,
            ..Default::default()
        };
        let words: &[u32] = bytemuck::cast_slice(core::slice::from_ref(&current));
        let old = GpuMaterialHeader::decode_versioned_words(8, &words[..29]).unwrap();
        assert_eq!(
            (old.generation, old.revision, old.parameter_offset),
            (7, 13, 31)
        );
        assert_eq!(
            (old.optical_parameter_offset, old.optical_parameter_size),
            (0, 0)
        );
        assert_eq!(
            GpuMaterialHeader::decode_versioned_words(9, words).unwrap(),
            current
        );
        assert!(GpuMaterialHeader::decode_versioned_words(8, words).is_err());
        assert!(GpuMaterialHeader::decode_versioned_words(9, &words[..29]).is_err());
        assert!(GpuMaterialHeader::decode_versioned_words(10, words).is_err());
    }

    #[test]
    fn registry_rejects_foreign_program_data_without_changing_live_rows() {
        let mut registry = crate::MaterialRegistry::new(1);
        let handle = registry.allocate().unwrap();
        let old = crate::fallback_material_record(handle, 1);
        registry.publish(old.clone()).unwrap();
        registry.take_dirty();
        let before = registry.snapshot();
        let mut bad = old.clone();
        bad.revision = 2;
        bad.optical_program = Some(program(2));
        bad.optical_parameters = Some(block());
        assert_eq!(
            registry.publish(bad),
            Err(crate::MaterialRegistryError::InvalidOpticalParameters)
        );
        assert_eq!(registry.get(handle), Some(&old));
        assert_eq!(registry.snapshot(), before);
        assert!(registry.take_dirty().is_empty());

        let mut empty = crate::MaterialRegistry::new(1);
        let mut bad = crate::fallback_material_record(
            prism_render_architecture::abi::GenerationalHandle::new(1, 7),
            1,
        );
        bad.optical_program = Some(program(2));
        bad.optical_parameters = Some(block());
        assert_eq!(
            empty.adopt_and_publish(bad),
            Err(crate::MaterialRegistryError::InvalidOpticalParameters)
        );
        let allocated = empty.allocate().unwrap();
        assert_eq!(
            (allocated.index, allocated.generation),
            (1, 1),
            "invalid optical publication must not adopt a handle"
        );
    }

    #[test]
    fn runtime_parameter_blend_is_not_frozen_as_an_independent_terminal() {
        let mut b = OpticalGraphBuilder::new();
        let a = b
            .surface_with_content_hash(ClosureSchemaId::new(7), 1)
            .unwrap();
        let z = b
            .surface_with_content_hash(ClosureSchemaId::new(7), 2)
            .unwrap();
        let weight = b.scalar(0.5).unwrap();
        let root = b.parameter_blend(a, z, weight).unwrap();
        let p = b.finish(root, Default::default()).unwrap();
        assert!(matches!(
            DirectionalParameterLayout::compile(&p),
            Err(OpticalCodegenError::UnsupportedOperation {
                operation: "runtime ParameterBlend",
                ..
            })
        ));
    }
}
