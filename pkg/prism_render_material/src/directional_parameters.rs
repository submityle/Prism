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

mod input;
pub use input::{DirectionalInputSlot, DirectionalInputValue};

#[cfg(test)]
mod validation_tests;

#[cfg(test)]
#[path = "../text/unit/directional_inputs.rs"]
mod input_tests;

pub const DIRECTIONAL_PARAMETER_VERSION: u32 = 3;
pub const DIRECTIONAL_PARAMETER_HEADER_WORDS: usize = 12;
pub const DIRECTIONAL_PARAMETER_OWNER_WORD: usize = 4;
/// Total texture-row count, including the base prefix and every layer partition.
pub const DIRECTIONAL_PARAMETER_TEXTURE_COUNT_WORD: usize = 9;
/// Every supported physical lobe has a stable slot, including a zero-weight
/// lobe that an instance may enable without changing executable topology.
pub const DIRECTIONAL_PARAMETER_LOBES: LobeMask = LobeMask::KHR_REGION.union(LobeMask::THIN_FILM);
pub const MAX_DIRECTIONAL_PARAMETER_WORDS: usize = 16_384;
pub const MAX_LAYER_TEXTURES: u32 = 32;
pub const MAX_OPTICAL_TEXTURES: u32 = 128;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DirectionalTextureRange {
    pub start: u32,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalParameterSlot {
    pub node: OpticalNodeId,
    pub offset_words: u32,
    pub surface_words: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalParameterLayout {
    graph_hash: u64,
    nodes: Vec<OpticalNodeId>,
    hash: u64,
    words: u32,
    slots: Vec<DirectionalParameterSlot>,
    inputs: Vec<DirectionalInputSlot>,
}

impl DirectionalParameterLayout {
    pub fn compile(program: &OpticalProgram) -> Result<Self, OpticalCodegenError> {
        Self::compile_with_blend_schemas(program, &[])
    }
    /// Each listed schema explicitly declares the dense OpenPBR interpolation
    /// contract. Other/custom laws require their own trusted lowering policy.
    /// Computed blends allocate no independent editable terminal span.
    pub fn compile_with_blend_schemas(
        program: &OpticalProgram,
        schemas: &[crate::ClosureSchemaId],
    ) -> Result<Self, OpticalCodegenError> {
        use alloc::collections::BTreeMap;
        let surface_words =
            SurfaceParameterBlock::from_full(&Default::default(), DIRECTIONAL_PARAMETER_LOBES)
                .pack()
                .len() as u32;
        let mut words = DIRECTIONAL_PARAMETER_HEADER_WORDS as u32;
        let mut slots = Vec::new();
        let mut inputs = Vec::new();
        let mut node_schemas = BTreeMap::new();
        for node in program.nodes() {
            match node.op {
                OpticalOp::SurfaceClosure { schema, .. } => {
                    node_schemas.insert(node.id, schema);
                }
                OpticalOp::ParameterBlend { a, b, .. } => {
                    let schema = node_schemas
                        .get(&a)
                        .copied()
                        .ok_or(OpticalCodegenError::InvalidTerminalPayload)?;
                    if node_schemas.get(&b) != Some(&schema) || !schemas.contains(&schema) {
                        return Err(OpticalCodegenError::UnsupportedOperation {
                            node: node.id,
                            operation: "runtime ParameterBlend",
                        });
                    }
                    node_schemas.insert(node.id, schema);
                }
                _ => {}
            }
            if matches!(node.op, OpticalOp::SurfaceClosure { .. }) {
                slots.push(DirectionalParameterSlot {
                    node: node.id,
                    offset_words: words,
                    surface_words,
                });
                words = words
                    .checked_add(surface_words + 11)
                    .ok_or(OpticalCodegenError::SourceTooLarge)?;
            }
        }
        // Sources follow terminal data; resource partitions and terminal offsets
        // remain independent of how many optical controls the graph consumes.
        for node in program.nodes() {
            if let Some(default) = DirectionalInputValue::from_op(
                &node.op,
                program.interface_roughness(node.id),
                program.interface_normal_variance(node.id),
            )
            {
                default.validate()?;
                inputs.push(DirectionalInputSlot {
                    node: node.id,
                    offset_words: words,
                    default,
                    rough_capable: program.is_rough_capable(node.id),
                });
                words = words
                    .checked_add(4)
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
            DIRECTIONAL_PARAMETER_LOBES.bits(),
            surface_words,
            slots.len() as u32,
        ]
        .into_iter()
        .chain(bound_topology_words(program)?)
        {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        }
        Ok(Self {
            graph_hash,
            nodes: program.nodes().iter().map(|node| node.id).collect(),
            hash,
            words,
            slots,
            inputs,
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
    /// Runtime scalar, coverage, interface and absorbing-medium sources.
    pub fn inputs(&self) -> &[DirectionalInputSlot] {
        &self.inputs
    }
    pub fn matches(&self, program: &OpticalProgram) -> bool {
        self.graph_hash == program.hash().get()
            && self
                .nodes
                .iter()
                .copied()
                .eq(program.nodes().iter().map(|node| node.id))
    }
}

// Executable identity retains ordered dependencies and closure schema, but
// excludes authored content keys and defaults now supplied by parameter spans.
// The exact graph hash is still retained separately for CPU owner admission.
fn bound_topology_words(program: &OpticalProgram) -> Result<Vec<u32>, OpticalCodegenError> {
    use alloc::collections::BTreeMap;
    let indices: BTreeMap<_, _> = program
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i as u32))
        .collect();
    let mut words = alloc::vec![program.nodes().len() as u32];
    for node in program.nodes() {
        let (tag, refs): (u32, &[OpticalNodeId]) = match &node.op {
            OpticalOp::ScalarConstant { .. } => (0, &[]),
            OpticalOp::CoverageConstant { .. } => (1, &[]),
            // Smooth and rough-capable interfaces share an opcode but must not
            // share executable layout identity: rough-capable interfaces accept
            // runtime roughness in word 2 and compile eight GGX branches.
            OpticalOp::Interface { .. } => {
                (if program.is_rough_capable(node.id) { 11 } else { 2 }, &[])
            }
            OpticalOp::Medium { .. } => (3, &[]),
            OpticalOp::SurfaceClosure { schema, .. } => {
                words.extend([4, schema.get() as u32, (schema.get() >> 32) as u32]);
                continue;
            }
            OpticalOp::Mix { a, b, weight } => (5, &[*a, *b, *weight]),
            OpticalOp::Layer {
                top,
                bottom,
                interface,
                medium,
            } => (6, &[*top, *bottom, *interface, *medium]),
            OpticalOp::Coverage { surface, mask } => (7, &[*surface, *mask]),
            OpticalOp::ColorConstant { .. } => (8, &[]),
            OpticalOp::NormalConstant { .. } => (9, &[]),
            OpticalOp::ParameterBlend { a, b, weight } => (10, &[*a, *b, *weight]),
        };
        words.push(tag);
        for id in refs {
            words.push(
                *indices
                    .get(id)
                    .ok_or(OpticalCodegenError::MissingDependency {
                        node: node.id,
                        dependency: *id,
                    })?,
            );
        }
    }
    words.push(
        *indices
            .get(&program.root())
            .ok_or(OpticalCodegenError::InvalidTerminalPayload)?,
    );
    Ok(words)
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalParameterBlock {
    layout: Arc<DirectionalParameterLayout>,
    terminals: Vec<DirectionalOpticalTerminal>,
    base_texture_count: u32,
    texture_ranges: Vec<DirectionalTextureRange>,
    inputs: Vec<DirectionalInputValue>,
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
        let texture_ranges = alloc::vec![DirectionalTextureRange::default();terminals.len()];
        let inputs = layout.inputs.iter().map(|slot| slot.default).collect();
        Ok(Self {
            layout,
            terminals,
            base_texture_count: 0,
            texture_ranges,
            inputs,
        })
    }
    pub fn layout(&self) -> &Arc<DirectionalParameterLayout> {
        &self.layout
    }
    pub fn terminals(&self) -> &[DirectionalOpticalTerminal] {
        &self.terminals
    }
    pub fn base_texture_count(&self) -> u32 {
        self.base_texture_count
    }
    pub fn texture_ranges(&self) -> &[DirectionalTextureRange] {
        &self.texture_ranges
    }
    pub fn texture_count(&self) -> u32 {
        self.texture_ranges
            .last()
            .map_or(self.base_texture_count, |r| r.start + r.count)
    }
    /// Current values in the immutable layout's source order.
    pub fn inputs(&self) -> &[DirectionalInputValue] {
        &self.inputs
    }
    /// Replace a complete source set in layout order, validating before any
    /// mutation. Instance publication uses this linear pass instead of repeated
    /// node lookups; invalid batches preserve every previous source value.
    pub fn set_inputs(
        &mut self,
        values: &[DirectionalInputValue],
    ) -> Result<(), OpticalCodegenError> {
        if values.len() != self.layout.inputs.len() {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        for (slot, value) in self.layout.inputs.iter().zip(values) {
            if slot.default.tag() != value.tag() {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
            if let DirectionalInputValue::Interface {
                roughness,
                normal_variance,
                ..
            } = value
            {
                if !slot.rough_capable && (*roughness != 0.0 || *normal_variance != 0.0) {
                    return Err(OpticalCodegenError::InvalidTerminalPayload);
                }
            }
            value.validate()?;
        }
        self.inputs.copy_from_slice(values);
        Ok(())
    }
    /// A failed typed or physical admission leaves the previous value intact.
    /// Shared graph sources update every consumer together.
    pub fn set_input(
        &mut self,
        node: OpticalNodeId,
        value: DirectionalInputValue,
    ) -> Result<(), OpticalCodegenError> {
        let index = self
            .layout
            .inputs
            .iter()
            .position(|slot| slot.node == node)
            .ok_or(OpticalCodegenError::InvalidTerminalPayload)?;
        if self.layout.inputs[index].default.tag() != value.tag() {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        if let DirectionalInputValue::Interface {
            roughness,
            normal_variance,
            ..
        } = value
        {
            if !self.layout.inputs[index].rough_capable
                && (roughness != 0.0 || normal_variance != 0.0)
            {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
        }
        value.validate()?;
        self.inputs[index] = value;
        Ok(())
    }
    pub fn validate_textures(
        &self,
        rows: &[crate::GpuMaterialTexture],
    ) -> Result<(), OpticalCodegenError> {
        if rows.len() != self.texture_count() as usize {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        for range in &self.texture_ranges {
            for row in &rows[range.start as usize..(range.start + range.count) as usize] {
                if !matches!(row.semantic,0..=7|11..=41)
                    || row.generation == 0
                    || row.index == u32::MAX
                    || row.sampler_index == u32::MAX
                {
                    return Err(OpticalCodegenError::InvalidTerminalPayload);
                }
            }
        }
        Ok(())
    }
    /// All rows form one exact partition: base prefix, then dependency-ordered
    /// layers. No overlap, orphaned row or cross-material address is permitted.
    pub fn set_texture_partition(
        &mut self,
        base: u32,
        counts: &[u32],
    ) -> Result<(), OpticalCodegenError> {
        if counts.len() != self.terminals.len() || base > MAX_OPTICAL_TEXTURES {
            return Err(OpticalCodegenError::InvalidTerminalPayload);
        }
        let mut end = base;
        let mut ranges = Vec::with_capacity(counts.len());
        for &count in counts {
            if count > MAX_LAYER_TEXTURES {
                return Err(OpticalCodegenError::InvalidTerminalPayload);
            }
            ranges.push(DirectionalTextureRange { start: end, count });
            end = end
                .checked_add(count)
                .filter(|&n| n <= MAX_OPTICAL_TEXTURES)
                .ok_or(OpticalCodegenError::InvalidTerminalPayload)?;
        }
        self.base_texture_count = base;
        self.texture_ranges = ranges;
        Ok(())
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
        words.extend([self.base_texture_count, 0, 0, 0]);
        words[DIRECTIONAL_PARAMETER_TEXTURE_COUNT_WORD] = self.texture_count();
        for (terminal, range) in self.terminals.iter().zip(&self.texture_ranges) {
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
            words.extend([range.start, range.count]);
        }
        for input in &self.inputs {
            words.extend(input.words());
        }
        words
    }
    pub fn pack_for_owner(
        &self,
        surface_offset: u32,
        texture_offset: u32,
        generation: u32,
        revision: u32,
    ) -> Vec<u32> {
        let mut words = self.pack();
        words[DIRECTIONAL_PARAMETER_OWNER_WORD..DIRECTIONAL_PARAMETER_OWNER_WORD + 3]
            .copy_from_slice(&[surface_offset, generation, revision]);
        words[10] = texture_offset;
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
        ClosureSchemaId, GpuSurfaceParameters, OpticalGraphBuilder,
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
        let words = data.pack_for_owner(43, 19, 7, 11);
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
        assert_eq!(words[10], 19);
    }

    #[test]
    fn texture_partition_is_bounded_transactional_and_separate_from_executable() {
        let mut data = block();
        let source = compile_bound_directional_response_body(&program(1), data.layout()).unwrap();
        data.set_texture_partition(2, &[2]).unwrap();
        assert_eq!(
            data.texture_ranges(),
            &[DirectionalTextureRange { start: 2, count: 2 }]
        );
        assert_eq!(data.texture_count(), 4);
        assert_eq!(
            source,
            compile_bound_directional_response_body(&program(1), data.layout()).unwrap()
        );
        let old = data.clone();
        for (base, counts) in [
            (0, alloc::vec![]),
            (0, alloc::vec![33]),
            (128, alloc::vec![1]),
            (u32::MAX, alloc::vec![2]),
        ] {
            assert!(data.set_texture_partition(base, &counts).is_err());
            assert_eq!(data, old);
        }
        let mut rows = alloc::vec![crate::GpuMaterialTexture::non_virtual(3,1,0,3);4];
        assert!(data.validate_textures(&rows).is_ok());
        rows[0].semantic = 10;
        assert!(
            data.validate_textures(&rows).is_ok(),
            "base semantics are independent"
        );
        rows[2].semantic = 10;
        assert!(
            data.validate_textures(&rows).is_err(),
            "unconsumed response masks cannot be layered BSDF inputs"
        );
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
