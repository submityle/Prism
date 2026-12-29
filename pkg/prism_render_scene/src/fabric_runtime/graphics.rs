//! Validation and lowering into the existing Fabric graph recorder.
use super::*;
use prism_render_architecture::render_fabric::{
    AccessKind, BoundResource, CompiledFeatureGraph, PassSpec, QueueClass, RuntimePassContext,
    RuntimeResourceHandle,
};
use prism_render_driver::{BufferUsages, IndexFormat, VertexStepMode};
use prism_render_graph::BufferUse;
use std::num::NonZeroU64;

fn invalid(pass: PassKey, command: usize, reason: &'static str) -> SceneFabricRuntimeError {
    SceneFabricRuntimeError::Command {
        pass,
        command,
        reason,
    }
}

/// No lookup by ResourceKey or expanded-vector index is permitted here.
fn buffer_slice<'a>(
    pass: &PassSpec,
    resources: &'a [BoundResource],
    command: usize,
    slice: SceneFabricBufferSlice,
    expected: BufferUse,
    required_usage: BufferUsages,
) -> Result<(&'a BoundResource, u64), SceneFabricRuntimeError> {
    let bad_access = || SceneFabricRuntimeError::CommandAccess {
        pass: pass.key(),
        command,
        access: slice.access,
    };
    let access = pass
        .access(slice.access.identity, slice.access.ordinal)
        .ok_or_else(bad_access)?;
    if access.declaration.access.buffer_use() != Some(expected) {
        return Err(bad_access());
    }
    let resource = &resources[access.resource.0 as usize];
    let ResourceLayout::Buffer { bytes, usage } = resource.template.layout else {
        return Err(bad_access());
    };
    if !usage.contains(required_usage) {
        return Err(bad_access());
    }
    validate_slice_range(pass.key(), command, bytes, slice.offset, slice.bytes)?;
    let base = match resource.external.map(|binding| binding.physical) {
        Some(PhysicalResource::Buffer { offset, .. }) => offset,
        None => 0,
        Some(PhysicalResource::Texture(_)) => return Err(bad_access()),
    };
    let absolute = base
        .checked_add(slice.offset)
        .ok_or_else(|| invalid(pass.key(), command, "physical buffer offset overflow"))?;
    absolute
        .checked_add(slice.bytes)
        .ok_or_else(|| invalid(pass.key(), command, "physical buffer end overflow"))?;
    Ok((resource, absolute))
}

fn validate_slice_range(
    pass: PassKey,
    command: usize,
    available: u64,
    offset: u64,
    bytes: u64,
) -> Result<(), SceneFabricRuntimeError> {
    if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > available) {
        return Err(invalid(
            pass,
            command,
            "buffer slice exceeds the compiled resource",
        ));
    }
    Ok(())
}

fn index_width(format: IndexFormat) -> u64 {
    match format {
        IndexFormat::Uint16 => 2,
        IndexFormat::Uint32 => 4,
    }
}

// Always pass an explicit bound to the native vertex/index command. GPU-authored
// indices/counts must never widen a semantic slice into a neighbouring allocation.
fn binding_size(slice: SceneFabricBufferSlice) -> NonZeroU64 {
    NonZeroU64::new(slice.bytes).expect("typed command buffer size was validated")
}

fn validate_range(
    pass: PassKey,
    command: usize,
    range: &std::ops::Range<u32>,
) -> Result<(), SceneFabricRuntimeError> {
    if range.start >= range.end {
        return Err(invalid(
            pass,
            command,
            "draw range must be nonempty and ordered",
        ));
    }
    Ok(())
}

fn vertex_required(end: u32, stride: u64, attribute_end: u64) -> Option<u64> {
    u64::from(end.checked_sub(1)?)
        .checked_mul(stride)?
        .checked_add(attribute_end)
}

pub(super) fn validate(
    compiled: &CompiledFeatureGraph,
    recorders: &[SceneFabricPass<'_>],
    rhi: &SceneRhi,
) -> Result<(), SceneFabricRuntimeError> {
    let limits = rhi.device().wgpu_device().limits();
    let passes: BTreeMap<_, _> = compiled
        .passes()
        .iter()
        .map(|pass| (pass.key(), pass))
        .collect();
    for recorder in recorders {
        let pass = passes[&recorder.pass()]; // recorder coverage was validated before imports
        validate_queue(pass.key(), pass.template().queue, recorder)?;
        match recorder {
            SceneFabricPass::Compute { .. } => {}
            SceneFabricPass::Graphics { draws, .. } => {
                for (command, draw) in draws.iter().enumerate() {
                    validate_draw(pass, compiled.resources(), &limits, command, draw)?;
                }
            }
            SceneFabricPass::Transfer { texture_copies, .. } => {
                validate_texture_copies(pass, compiled.resources(), texture_copies)?;
            }
        }
    }
    Ok(())
}

fn validate_queue(
    pass: PassKey,
    queue: QueueClass,
    recorder: &SceneFabricPass<'_>,
) -> Result<(), SceneFabricRuntimeError> {
    match recorder {
        SceneFabricPass::Compute { .. } if queue != QueueClass::Compute => {
            Err(SceneFabricRuntimeError::NonComputePass(pass))
        }
        SceneFabricPass::Graphics { .. } if queue != QueueClass::Graphics => Err(invalid(
            pass,
            0,
            "graphics commands require the Graphics queue",
        )),
        SceneFabricPass::Transfer { .. } if queue != QueueClass::Transfer => {
            Err(invalid(pass, 0, "copy commands require the Transfer queue"))
        }
        _ => Ok(()),
    }
}

fn validate_texture_copies(
    pass: &PassSpec,
    resources: &[BoundResource],
    copies: &[SceneFabricTextureCopy],
) -> Result<(), SceneFabricRuntimeError> {
    for (index, copy) in copies.iter().enumerate() {
        let resolve = |access: SceneFabricAccess,
                       expected: AccessKind|
         -> Result<&ResourceLayout, SceneFabricRuntimeError> {
            let declared = pass
                .access(access.identity, access.ordinal)
                .ok_or_else(|| SceneFabricRuntimeError::CommandAccess {
                    pass: pass.key(),
                    command: index,
                    access,
                })?;
            if declared.declaration.access != expected {
                return Err(SceneFabricRuntimeError::CommandAccess {
                    pass: pass.key(),
                    command: index,
                    access,
                });
            }
            Ok(&resources[declared.resource.0 as usize].template.layout)
        };
        let ResourceLayout::Texture {
            extent: src_extent,
            dimension: src_dimension,
            format: src_format,
            samples: src_samples,
            mip_levels: src_mips,
            ..
        } = resolve(copy.source, AccessKind::TransferRead)?
        else {
            return Err(invalid(pass.key(), index, "copy source is not a texture"));
        };
        let ResourceLayout::Texture {
            extent: dst_extent,
            dimension: dst_dimension,
            format: dst_format,
            samples: dst_samples,
            mip_levels: dst_mips,
            ..
        } = resolve(copy.destination, AccessKind::TransferWrite)?
        else {
            return Err(invalid(
                pass.key(),
                index,
                "copy destination is not a texture",
            ));
        };
        let size = [
            copy.extent.width,
            copy.extent.height,
            copy.extent.depth_or_array_layers,
        ];
        if size.contains(&0)
            || copy.source_mip_level >= *src_mips
            || copy.destination_mip_level >= *dst_mips
            || src_format != dst_format
            || src_dimension != dst_dimension
            || *src_samples != 1
            || *dst_samples != 1
        {
            return Err(invalid(
                pass.key(),
                index,
                "texture copy layouts or mip levels are incompatible",
            ));
        }
        let mip_extent =
            |extent: [u32; 3], dimension: prism_render_driver::TextureDimension, mip: u32| {
                [
                    (extent[0] >> mip).max(1),
                    (extent[1] >> mip).max(1),
                    if dimension == prism_render_driver::TextureDimension::D3 {
                        (extent[2] >> mip).max(1)
                    } else {
                        extent[2]
                    },
                ]
            };
        let src_mip_extent = mip_extent(*src_extent, *src_dimension, copy.source_mip_level);
        let dst_mip_extent = mip_extent(*dst_extent, *dst_dimension, copy.destination_mip_level);
        if !texture_region_in_bounds(copy.source_origin, size, src_mip_extent)
            || !texture_region_in_bounds(copy.destination_origin, size, dst_mip_extent)
        {
            return Err(invalid(
                pass.key(),
                index,
                "texture copy region is out of bounds",
            ));
        }
    }
    Ok(())
}

fn texture_region_in_bounds(origin: [u32; 3], extent: [u32; 3], bounds: [u32; 3]) -> bool {
    (0..3).all(|axis| {
        origin[axis]
            .checked_add(extent[axis])
            .is_some_and(|end| end <= bounds[axis])
    })
}

#[cfg(test)]
mod transfer_tests {
    use super::texture_region_in_bounds;

    #[test]
    fn texture_copy_bounds_cover_3d_edges_and_overflow() {
        assert!(texture_region_in_bounds([4, 3, 2], [4, 5, 6], [8, 8, 8]));
        assert!(!texture_region_in_bounds([5, 3, 2], [4, 5, 6], [8, 8, 8]));
        assert!(!texture_region_in_bounds(
            [0, 0, u32::MAX],
            [1, 1, 2],
            [1, 1, 8]
        ));
    }
}

fn validate_draw(
    pass: &PassSpec,
    resources: &[BoundResource],
    limits: &wgpu_types::Limits,
    command: usize,
    draw: &SceneFabricDraw<'_>,
) -> Result<(), SceneFabricRuntimeError> {
    let key = pass.key();
    let mut groups = BTreeSet::new();
    for group in &draw.bind_groups {
        if group.index >= limits.max_bind_groups || !groups.insert(group.index) {
            return Err(invalid(
                key,
                command,
                "duplicate or out-of-limit graphics bind-group slot",
            ));
        }
        // Native validation additionally checks dynamic offsets against the
        // opaque bind group's own binding types and enabled alignment limits.
    }
    match &draw.command {
        SceneFabricDrawCommand::Draw {
            vertices,
            instances,
        } => {
            validate_range(key, command, vertices)?;
            validate_range(key, command, instances)?;
            if draw.index_buffer.is_some() {
                return Err(invalid(
                    key,
                    command,
                    "non-indexed draw has an index binding",
                ));
            }
        }
        SceneFabricDrawCommand::Indexed {
            indices, instances, ..
        } => {
            validate_range(key, command, indices)?;
            validate_range(key, command, instances)?;
        }
        SceneFabricDrawCommand::Indirect { .. } if draw.index_buffer.is_some() => {
            return Err(invalid(
                key,
                command,
                "non-indexed indirect draw has an index binding",
            ));
        }
        _ => {}
    }
    let indexed = matches!(
        draw.command,
        SceneFabricDrawCommand::Indexed { .. } | SceneFabricDrawCommand::IndexedIndirect { .. }
    );
    if indexed != draw.index_buffer.is_some() {
        return Err(invalid(
            key,
            command,
            "indexed command requires exactly one index binding",
        ));
    }
    if let Some(index) = &draw.index_buffer {
        let (_, offset) = buffer_slice(
            pass,
            resources,
            command,
            index.slice,
            BufferUse::Index,
            BufferUsages::INDEX,
        )?;
        let width = index_width(index.format);
        if !offset.is_multiple_of(width) || !index.slice.bytes.is_multiple_of(width) {
            return Err(invalid(
                key,
                command,
                "index offset/size does not match the index format",
            ));
        }
        if let SceneFabricDrawCommand::Indexed { indices, .. } = &draw.command {
            if u64::from(indices.end)
                .checked_mul(width)
                .is_none_or(|end| end > index.slice.bytes)
            {
                return Err(invalid(
                    key,
                    command,
                    "index range exceeds the declared index slice",
                ));
            }
        }
    }
    let mut slots = BTreeSet::new();
    for vertex in &draw.vertex_buffers {
        if vertex.slot >= limits.max_vertex_buffers || !slots.insert(vertex.slot) {
            return Err(invalid(
                key,
                command,
                "duplicate or out-of-limit vertex slot",
            ));
        }
        let (_, offset) = buffer_slice(
            pass,
            resources,
            command,
            vertex.slice,
            BufferUse::Vertex,
            BufferUsages::VERTEX,
        )?;
        if !offset.is_multiple_of(4)
            || !vertex.stride.is_multiple_of(4)
            || vertex.stride > u64::from(limits.max_vertex_buffer_array_stride)
            || vertex.attribute_end == 0
            || vertex.attribute_end > vertex.slice.bytes
            || (vertex.stride != 0 && vertex.attribute_end > vertex.stride)
        {
            return Err(invalid(
                key,
                command,
                "invalid vertex offset, stride or attribute range",
            ));
        }
        let end = match (&draw.command, vertex.step_mode) {
            (SceneFabricDrawCommand::Draw { vertices, .. }, VertexStepMode::Vertex) => {
                Some(vertices.end)
            }
            (
                SceneFabricDrawCommand::Draw { instances, .. }
                | SceneFabricDrawCommand::Indexed { instances, .. },
                VertexStepMode::Instance,
            ) => Some(instances.end),
            _ => None,
        };
        // GPU-authored index values/counts are not CPU-authenticated. The
        // explicit native binding size still confines their accessible range.
        if let Some(end) = end {
            if vertex_required(end, vertex.stride, vertex.attribute_end)
                .is_none_or(|bytes| bytes > vertex.slice.bytes)
            {
                return Err(invalid(
                    key,
                    command,
                    "vertex/instance range exceeds the declared vertex slice",
                ));
            }
        }
    }
    let arguments = match draw.command {
        SceneFabricDrawCommand::Indirect { arguments } => Some((arguments, 16)),
        SceneFabricDrawCommand::IndexedIndirect { arguments } => Some((arguments, 20)),
        _ => None,
    };
    if let Some((arguments, required)) = arguments {
        let (_, offset) = buffer_slice(
            pass,
            resources,
            command,
            arguments,
            BufferUse::Indirect,
            BufferUsages::INDIRECT,
        )?;
        if !offset.is_multiple_of(4) || arguments.bytes < required {
            return Err(invalid(
                key,
                command,
                "indirect argument record is unaligned or truncated",
            ));
        }
    }
    Ok(())
}

fn resolve_buffer(
    context: &mut RuntimePassContext<'_, '_>,
    slice: SceneFabricBufferSlice,
) -> (
    prism_render_graph::BufferHandle,
    prism_render_driver::BufferId,
    u64,
) {
    let usage = *context
        .access(slice.access.identity, slice.access.ordinal)
        .expect("typed command access was validated against this compiled pass");
    let RuntimeResourceHandle::Buffer { handle, offset, .. } = usage.handle else {
        unreachable!("typed command buffer kind was validated")
    };
    let buffer = context.commands().buffer(handle);
    (
        handle,
        buffer,
        offset
            .checked_add(slice.offset)
            .expect("validated physical offset"),
    )
}

pub(super) struct RecordedDraw {
    pub pipeline: prism_render_driver::RenderPipelineId,
    pub groups: Vec<(u32, prism_render_driver::BindGroupId, Vec<u32>)>,
    pub vertices: Vec<SceneFabricVertexBuffer>,
    pub index: Option<SceneFabricIndexBuffer>,
    pub command: SceneFabricDrawCommand,
}

pub(super) fn record(context: &mut RuntimePassContext<'_, '_>, draws: Vec<RecordedDraw>) {
    for draw in draws {
        context.commands().set_render_pipeline(draw.pipeline);
        for (index, group, offsets) in draw.groups {
            context
                .commands()
                .set_render_bind_group(index, group, offsets);
        }
        for vertex in draw.vertices {
            let (_, buffer, offset) = resolve_buffer(context, vertex.slice);
            context.commands().set_vertex_buffer(
                vertex.slot,
                buffer,
                offset,
                Some(binding_size(vertex.slice)),
            );
        }
        if let Some(index) = draw.index {
            let (_, buffer, offset) = resolve_buffer(context, index.slice);
            context.commands().set_index_buffer(
                buffer,
                index.format,
                offset,
                Some(binding_size(index.slice)),
            );
        }
        match draw.command {
            SceneFabricDrawCommand::Draw {
                vertices,
                instances,
            } => {
                context.commands().draw(vertices, instances);
            }
            SceneFabricDrawCommand::Indexed {
                indices,
                base_vertex,
                instances,
            } => {
                context
                    .commands()
                    .draw_indexed(indices, base_vertex, instances);
            }
            SceneFabricDrawCommand::Indirect { arguments } => {
                let (handle, _, offset) = resolve_buffer(context, arguments);
                context.commands().draw_indirect(handle, offset);
            }
            SceneFabricDrawCommand::IndexedIndirect { arguments } => {
                let (handle, _, offset) = resolve_buffer(context, arguments);
                context.commands().draw_indexed_indirect(handle, offset);
            }
        }
    }
}

#[cfg(test)]
mod tests;
