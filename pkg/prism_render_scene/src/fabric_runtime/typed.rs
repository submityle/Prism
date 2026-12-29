//! Typed command inputs; scheduling and attachment selection stay in Fabric.
use super::*;
use bevy_render::render_resource::RenderPipeline;
use prism_render_driver::Extent3d;
use std::ops::Range;

/// Original declaration ordinal plus its exact scope. `None` means shared,
/// never "first object". Generation/history/role are part of object identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneFabricAccess {
    pub ordinal: usize,
    pub identity: Option<ObjectResourceIdentity>,
}

/// Byte range relative to the compiled resource's base, not the native buffer.
#[derive(Clone, Copy, Debug)]
pub struct SceneFabricBufferSlice {
    pub access: SceneFabricAccess,
    pub offset: u64,
    pub bytes: u64,
}

pub struct SceneFabricBindGroup<'a> {
    pub index: u32,
    pub group: &'a BindGroup,
    pub dynamic_offsets: Vec<u32>,
}

/// Layout metadata must match the imported native pipeline (native validation
/// remains authoritative because RenderPipeline has no vertex reflection).
/// The declared buffer access must map to BufferUse::Vertex, not storage/index.
pub struct SceneFabricVertexBuffer {
    pub slot: u32,
    pub slice: SceneFabricBufferSlice,
    pub stride: u64,
    /// Maximum attribute offset + format width in one vertex/instance.
    pub attribute_end: u64,
    pub step_mode: prism_render_driver::VertexStepMode,
}

pub struct SceneFabricIndexBuffer {
    pub slice: SceneFabricBufferSlice,
    pub format: prism_render_driver::IndexFormat,
}

pub enum SceneFabricDrawCommand {
    Draw {
        vertices: Range<u32>,
        instances: Range<u32>,
    },
    Indexed {
        indices: Range<u32>,
        base_vertex: i32,
        instances: Range<u32>,
    },
    Indirect {
        arguments: SceneFabricBufferSlice,
    },
    IndexedIndirect {
        arguments: SceneFabricBufferSlice,
    },
}

/// Callers must specify every pipeline input required by this draw. Native
/// pipelines are opaque: omitted slots are not authenticated from prior draws.
/// Bind groups/pipelines must belong to the adopted device and match declared
/// shader resources; opaque native bind groups do not expose that reflection.
pub struct SceneFabricDraw<'a> {
    pub pipeline: &'a RenderPipeline,
    pub bind_groups: Vec<SceneFabricBindGroup<'a>>,
    pub vertex_buffers: Vec<SceneFabricVertexBuffer>,
    pub index_buffer: Option<SceneFabricIndexBuffer>,
    pub command: SceneFabricDrawCommand,
}

/// Texture-to-texture copy declared against exact Fabric read/write accesses.
/// Subresource and extent checks are completed before any import is minted.
#[derive(Clone, Copy, Debug)]
pub struct SceneFabricTextureCopy {
    pub source: SceneFabricAccess,
    pub source_mip_level: u32,
    pub source_origin: [u32; 3],
    pub destination: SceneFabricAccess,
    pub destination_mip_level: u32,
    pub destination_origin: [u32; 3],
    pub extent: Extent3d,
}

/// Exactly one domain-batch recorder per PassKey. Resources expand per object;
/// passes and shared services do not. The existing runtime orders these passes.
pub enum SceneFabricPass<'a> {
    Compute {
        pass: PassKey,
        dispatches: Vec<SceneFabricDispatch<'a>>,
    },
    Graphics {
        pass: PassKey,
        draws: Vec<SceneFabricDraw<'a>>,
    },
    Transfer {
        pass: PassKey,
        texture_copies: Vec<SceneFabricTextureCopy>,
    },
}

impl<'a> SceneFabricPass<'a> {
    pub fn pass(&self) -> PassKey {
        match self {
            Self::Compute { pass, .. }
            | Self::Graphics { pass, .. }
            | Self::Transfer { pass, .. } => *pass,
        }
    }
    pub(super) fn dispatches(&self) -> &[SceneFabricDispatch<'a>] {
        match self {
            Self::Compute { dispatches, .. } => dispatches,
            Self::Graphics { .. } | Self::Transfer { .. } => &[],
        }
    }
    #[cfg(test)]
    pub(super) fn pass_mut(&mut self) -> &mut PassKey {
        match self {
            Self::Compute { pass, .. }
            | Self::Graphics { pass, .. }
            | Self::Transfer { pass, .. } => pass,
        }
    }
    #[cfg(test)]
    pub(super) fn dispatches_mut(&mut self) -> &mut Vec<SceneFabricDispatch<'a>> {
        match self {
            Self::Compute { dispatches, .. } => dispatches,
            Self::Graphics { .. } | Self::Transfer { .. } => panic!("expected compute recorder"),
        }
    }
}

pub(super) fn validate_passes(
    active: &[PassKey],
    recorders: &[SceneFabricPass<'_>],
) -> Result<(), SceneFabricRuntimeError> {
    validate_metadata(
        active,
        recorders.iter().map(|recorder| {
            let commands = match recorder {
                SceneFabricPass::Compute { dispatches, .. } => {
                    CommandCoverage::Compute(dispatches.iter().map(|dispatch| dispatch.workgroups))
                }
                SceneFabricPass::Graphics { draws, .. } => CommandCoverage::Graphics(draws.len()),
                SceneFabricPass::Transfer { texture_copies, .. } => {
                    CommandCoverage::Transfer(texture_copies.len())
                }
            };
            (recorder.pass(), commands)
        }),
    )
}

/// The production coverage gate also accepts metadata-only callers, so CPU
/// regression tests exercise this same implementation without native handles.
pub(super) enum CommandCoverage<D> {
    Compute(D),
    Graphics(usize),
    Transfer(usize),
}

pub(super) fn validate_metadata<C, D>(
    active: &[PassKey],
    recorders: C,
) -> Result<(), SceneFabricRuntimeError>
where
    C: IntoIterator<Item = (PassKey, CommandCoverage<D>)>,
    D: IntoIterator<Item = [u32; 3]>,
{
    use prism_render_architecture::render_fabric::FabricRuntimeError;
    if active.is_empty() {
        return Err(SceneFabricRuntimeError::EmptyActivePasses);
    }
    let mut selected = BTreeSet::new();
    for &pass in active {
        if !selected.insert(pass) {
            return Err(FabricCompileError::DuplicateActivePass(pass).into());
        }
    }
    let mut seen = BTreeSet::new();
    for (pass, commands) in recorders {
        if !selected.contains(&pass) {
            return Err(FabricRuntimeError::UnexpectedRecorder(pass).into());
        }
        if !seen.insert(pass) {
            return Err(FabricRuntimeError::DuplicateRecorder(pass).into());
        }
        match commands {
            CommandCoverage::Compute(dispatches) => {
                let mut dispatches = dispatches.into_iter().peekable();
                if dispatches.peek().is_none() {
                    return Err(SceneFabricRuntimeError::EmptyDispatches(pass));
                }
                for (dispatch, workgroups) in dispatches.enumerate() {
                    if workgroups.contains(&0) {
                        return Err(SceneFabricRuntimeError::ZeroWorkgroups { pass, dispatch });
                    }
                }
            }
            CommandCoverage::Graphics(0) => {
                return Err(SceneFabricRuntimeError::Command {
                    pass,
                    command: 0,
                    reason: "graphics recorder has no draw commands",
                });
            }
            CommandCoverage::Transfer(0) => {
                return Err(SceneFabricRuntimeError::Command {
                    pass,
                    command: 0,
                    reason: "transfer recorder has no copy commands",
                });
            }
            _ => {}
        }
    }
    for &pass in active {
        if !seen.contains(&pass) {
            return Err(FabricRuntimeError::MissingRecorder(pass).into());
        }
    }
    Ok(())
}
