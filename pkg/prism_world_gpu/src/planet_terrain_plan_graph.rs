//! Executes the merged frame draw plan's tile segment as one indirect draw.
//!
//! [`crate::frame_draw_plan`] decides *which tiles survive* this frame: its tile
//! kernel frustum-tests every candidate against the viewer, drops the rejects,
//! and compacts the survivors into the front of the record buffer, publishing
//! the survivor count in `plan_counts[0]`. Until now nothing consumed that
//! buffer as a draw source: the product frame went through
//! [`crate::planet_terrain_render_graph`], which re-derives the draw list from
//! the CPU-side cache and records one draw per tile (or one per batch group).
//!
//! This module is the missing link. [`build_planet_terrain_frame_graph`] turns a
//! published plan into a [`RenderGraph`] whose terrain pass issues a single
//! [`prism_render_driver::RenderCommand::MultiDrawIndirect`] over the plan's own
//! record buffer:
//!
//! * the culling decision made on the device is the *only* decision, so the two
//!   lines cannot fork;
//! * the command stream stops growing with the tile count — five commands and
//!   one draw for any number of survivors, against `2 + 3 * N` for the unbatched
//!   cache layout and `N + 4` for a pooled but unmerged one
//!   ([`planet_terrain_plan_command_count`] is that closed form);
//! * no record is re-packed, re-uploaded, or read back on the host.
//!
//! # Zero copy
//!
//! The plan's record buffer is imported as-is and bound as the indirect source
//! at byte offset zero, where the tile segment begins. The tile segment is
//! written by the compute kernel in exactly the
//! [`DRAW_INDEXED_INDIRECT_ARGS_SIZE`]-byte `index_count, instance_count,
//! first_index, base_vertex, first_instance` layout the driver expects — a
//! property asserted at compile time below, not assumed — so the records are
//! drawn in place. The only host datum the graph needs is the four-byte count
//! word `plan_counts[0]`, which the plan publishes as its public counter header
//! rather than something this module has to read out of the record buffer.
//! [`PlanetTerrainPlanAdmission::staged_bytes`] reports the bytes staged here and
//! is always zero, so a caller can assert the property instead of trusting it.
//!
//! # Empty frames
//!
//! An empty plan is a valid frame, and [`PlanetTerrainColorLoad`]-style clearing
//! is a caller choice rather than a side effect:
//!
//! * `PlanetTerrainPlanFrame::clear == None` and zero survivors: the graph is
//!   returned with **no pass at all**. Terrain composes into whatever earlier
//!   passes left in the colour target, so losing the last tile of a frame must
//!   not repaint the screen.
//! * `clear == Some(colour)` and zero survivors: one pass whose colour
//!   attachment is `LoadOp::Clear(colour)` and which records **zero** commands.
//!   A dedicated target therefore reads back as exactly that colour — the
//!   property that catches a plan whose buffer still holds last frame's
//!   survivors.
//!
//! # Capability gate
//!
//! The path needs two capabilities, and a missing one is a hard error rather than
//! a silent change of draw semantics:
//!
//! * `multi_draw_indirect` — one command, `count` records. `wgpu` treats this as
//!   core (it expands the records itself when the backend lacks
//!   `MULTI_DRAW_INDIRECT_COUNT`), but it is modelled as a flag so a test can
//!   inject an adapter that refuses it.
//! * `indirect_first_instance` — `Features::INDIRECT_FIRST_INSTANCE`. This one is
//!   real: the tile kernel stores the candidate slot number in every record's
//!   `first_instance`, which is non-zero for every survivor but slot zero, so a
//!   device without the feature would silently draw the wrong instances.
//!
//! `MULTI_DRAW_INDIRECT_COUNT` is *not* required. Reading the draw count from the
//! buffer would be the purist's form — no host-side count at all — but the render
//! graph and driver expose no `*_count` command, and Metal (the product target)
//! does not implement the feature. [`PlanetTerrainPlanCaps::multi_draw_indirect_count`]
//! records the truth for diagnostics; the count is supplied by the host from the
//! plan's published header, which is exactly the "no readback" contract above.
//!
//! # Deliberate difference from the sibling entry point
//!
//! [`crate::planet_terrain_render_graph::build_planet_terrain_render_graph`]
//! rejects a planet that sits wholly outside one frustum plane, because it is the
//! authority on visibility. This entry point does **not** re-apply that test. The
//! plan already encoded it — the kernel tested the same planes for every
//! candidate — and a second CPU decision could only disagree with the device,
//! turning one source of truth into two. A caller that wants a whole-planet gate
//! applies it before dispatching the plan.
//!
//! # Precision
//!
//! Every size, count, and budget is validated before the first graph mutation, so
//! a rejected frame leaves no half-declared graph behind.

use core::fmt;
use core::num::NonZeroU64;
use std::collections::BTreeMap;
use std::vec::Vec;

use prism_render_driver::{
    Color, DepthLoadOp, Extent3d, IndexFormat, LoadOp, DRAW_INDEXED_INDIRECT_ARGS_SIZE,
};
use prism_render_graph::{CompileError, ExecuteContext, PassFlags, RenderGraph};

use crate::frame_draw_plan::{
    FrameDrawPlan, FRAME_DRAW_PLAN_COUNT_WORDS, FRAME_DRAW_PLAN_INDIRECT_BYTES,
};
use crate::planet_terrain_render_graph::{
    import_buffer, nonzero, validate_bounds, validate_extent, validate_target,
    PlanetTerrainDrawStage, PlanetTerrainFrame, PlanetTerrainImportedBuffer,
    PlanetTerrainRenderGraphError, PlanetTerrainTargets,
};

/// Bytes between two consecutive indirect records, `20`.
///
/// This is the plan's tile record stride and the driver's indirect argument
/// stride at once; the assertion below fails the build if the two ever diverge.
pub const PLANET_TERRAIN_PLAN_RECORD_STRIDE: u32 = DRAW_INDEXED_INDIRECT_ARGS_SIZE;

/// Commands a non-empty plan frame records: pipeline, bind group, vertex
/// buffer, index buffer, indirect draw.
pub const PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW: u32 = 5;

/// Pass name of the plan-driven indirect pass.
pub const PLANET_TERRAIN_PLAN_PASS_NAME: &str = "planet terrain tiles (plan indirect)";

/// Pass name of the pass that only clears a dedicated target for an empty plan.
pub const PLANET_TERRAIN_PLAN_CLEAR_PASS_NAME: &str = "planet terrain tiles (plan clear)";

// The whole zero-copy argument rests on the plan's record stride being the
// driver's indirect ABI. If either side changes, this stops compiling.
const _: () = assert!(FRAME_DRAW_PLAN_INDIRECT_BYTES == DRAW_INDEXED_INDIRECT_ARGS_SIZE as u64);
const _: () = assert!(FRAME_DRAW_PLAN_COUNT_WORDS > 0);

/// The plan's tile segment, as the publish step left it.
///
/// The counters are the plan's public header, not a readback: `plan_counts` is
/// what [`FrameDrawPlan::count_words`] produces on the host that dispatched the
/// kernel, so nothing here maps the record buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainPlanRecords {
    /// The merged plan's record buffer. The tile segment starts at byte zero,
    /// followed by the scatter segment.
    pub records: PlanetTerrainImportedBuffer,
    /// Record slots in the tile segment, `FrameDrawLayout::tile_capacity`.
    pub tile_capacity: u32,
    /// Counter header the plan published, in device order.
    pub plan_counts: [u32; FRAME_DRAW_PLAN_COUNT_WORDS as usize],
}

impl PlanetTerrainPlanRecords {
    /// Describes `plan`'s tile segment backed by `records`.
    ///
    /// # Errors
    ///
    /// Returns [`PlanetTerrainPlanGraphError::RecordBufferTooSmall`] when the
    /// record buffer is shorter than the plan's own tile segment, which means the
    /// buffer and the plan describe different layouts.
    pub fn from_plan(
        plan: &FrameDrawPlan,
        records: PlanetTerrainImportedBuffer,
    ) -> Result<Self, PlanetTerrainPlanGraphError> {
        let tile_capacity = plan.layout.tile_capacity;
        let described = Self {
            records,
            tile_capacity,
            plan_counts: plan.count_words(),
        };
        described.check_segment()?;
        Ok(described)
    }

    /// Records the plan publishes as drawable, `plan_counts[0]`.
    #[must_use]
    pub const fn tile_draw_count(&self) -> u32 {
        self.plan_counts[0]
    }

    /// Positional scatter records the plan publishes, `plan_counts[1]`.
    #[must_use]
    pub const fn scatter_record_count(&self) -> u32 {
        self.plan_counts[1]
    }

    /// Byte offset of the tile segment, always zero.
    ///
    /// The plan places the tile segment first by construction, so the indirect
    /// source never needs a non-zero base offset — which matters, because an
    /// offset would have to satisfy the alignment the driver checks.
    #[must_use]
    pub const fn tile_segment_offset(&self) -> u64 {
        0
    }

    /// Bytes of the whole tile segment, `tile_capacity * 20`.
    #[must_use]
    pub const fn tile_segment_bytes(&self) -> u64 {
        (self.tile_capacity as u64).saturating_mul(PLANET_TERRAIN_PLAN_RECORD_STRIDE as u64)
    }

    /// Bytes the recorded command reads, `tile_draw_count * 20`.
    #[must_use]
    pub const fn indirect_bytes(&self) -> u64 {
        (self.tile_draw_count() as u64).saturating_mul(PLANET_TERRAIN_PLAN_RECORD_STRIDE as u64)
    }

    /// The record buffer against the segment it claims to hold.
    fn check_segment(&self) -> Result<(), PlanetTerrainPlanGraphError> {
        let needed = self.tile_segment_bytes();
        if self.records.bytes < needed {
            return Err(PlanetTerrainPlanGraphError::RecordBufferTooSmall {
                bytes: self.records.bytes,
                needed,
            });
        }
        Ok(())
    }
}

/// The single vertex/index buffer pair every tile record indexes into.
///
/// A plan's records are positional: each one names an index range inside one
/// shared pool, so the frame binds exactly two geometry buffers however many
/// tiles survive. Cross-checking the two records of one frame is what lets the
/// stream stay at five commands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainPlanBuffers {
    /// The pool the records' `base_vertex` addresses.
    pub vertex: PlanetTerrainImportedBuffer,
    /// The pool the records' `first_index` addresses.
    pub index: PlanetTerrainImportedBuffer,
}

/// Everything one plan-driven terrain frame is built from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetTerrainPlanFrame {
    /// The plan's tile segment and published counters.
    pub records: PlanetTerrainPlanRecords,
    /// The geometry pool the records index into.
    pub buffers: PlanetTerrainPlanBuffers,
    /// Colour to clear the target to before drawing.
    ///
    /// `None` composes into the frame: the colour attachment loads, and an empty
    /// plan declares no pass at all. `Some(colour)` means the terrain target is
    /// dedicated to this frame, so an empty plan still clears it — the only way a
    /// test can prove the plan buffer's stale survivors were not drawn.
    pub clear: Option<Color>,
}

impl PlanetTerrainPlanFrame {
    /// Whether the pass clears its colour target instead of composing into it.
    #[must_use]
    pub const fn clears(&self) -> bool {
        self.clear.is_some()
    }
}

/// Device capabilities the plan-driven draw path needs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainPlanCaps {
    /// Whether one command may issue `count` indirect draws.
    pub multi_draw_indirect: bool,
    /// Whether an indirect record may carry a non-zero `first_instance`.
    pub indirect_first_instance: bool,
    /// Whether the backend can read the draw count from a buffer.
    ///
    /// Reported for diagnostics only. The path never needs it: the count comes
    /// from the plan's published header, and Metal cannot do it at all.
    pub multi_draw_indirect_count: bool,
}

impl PlanetTerrainPlanCaps {
    /// No capability at all; every build is rejected.
    pub const NONE: Self = Self {
        multi_draw_indirect: false,
        indirect_first_instance: false,
        multi_draw_indirect_count: false,
    };

    /// What `wgpu` reports for an adapter with `features`.
    ///
    /// `multi_draw_indirect` is true unconditionally because
    /// `wgpu` implements `multi_draw_indexed_indirect` in core and expands the
    /// records itself when the backend lacks the count feature.
    #[must_use]
    pub fn from_features(features: wgpu::Features) -> Self {
        Self {
            multi_draw_indirect: true,
            indirect_first_instance: features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            multi_draw_indirect_count: features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        }
    }

    /// Whether the capabilities satisfy every requirement of the path.
    #[must_use]
    pub const fn admits_plan_draw(&self) -> bool {
        self.multi_draw_indirect && self.indirect_first_instance
    }
}

/// Fail-closed budget for one plan-driven terrain frame.
///
/// All three limits are checked by [`PlanetTerrainPlanBudget::admit`] before the
/// caller's frame reaches the graph, so a refused frame costs no allocation. A
/// limit equal to the value it admits passes; one less is rejected, which is the
/// property the tests pin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainPlanBudget {
    /// Record slots the graph may read from the tile segment.
    ///
    /// Must also respect the device's multi-draw limit, which `wgpu` does not
    /// expose through [`PlanetTerrainPlanCaps`]; the caller that sized the plan
    /// layout is the one that knows it.
    pub max_tile_records: u32,
    /// Bytes of indirect arguments the frame may draw from,
    /// `tile_draw_count * 20`.
    pub max_indirect_bytes: u64,
    /// Total imported bytes: records, both pools, and the two uniforms.
    pub max_total_bytes: u64,
}

impl PlanetTerrainPlanBudget {
    /// A budget that fits an ordinary planetary frame.
    pub const DEFAULT: Self = Self {
        max_tile_records: 1 << 14,
        max_indirect_bytes: (1 << 14) * 20,
        max_total_bytes: 512 * 1024 * 1024,
    };

    /// Admits `plan` against `frame` or rejects it, without touching a device.
    ///
    /// # Errors
    ///
    /// Returns [`PlanetTerrainPlanGraphError::DegenerateRecordBudget`],
    /// [`PlanetTerrainPlanGraphError::DegenerateIndirectBudget`] or
    /// [`PlanetTerrainPlanGraphError::DegenerateTotalBudget`] for a zero limit,
    /// and [`PlanetTerrainPlanGraphError::RecordBudgetExceeded`],
    /// [`PlanetTerrainPlanGraphError::IndirectBudgetExceeded`] or
    /// [`PlanetTerrainPlanGraphError::TotalBudgetExceeded`] when the frame is
    /// larger than the limit.
    pub fn admit(
        &self,
        plan: &PlanetTerrainPlanFrame,
        frame: &PlanetTerrainFrame,
    ) -> Result<PlanetTerrainPlanAdmission, PlanetTerrainPlanGraphError> {
        if self.max_tile_records == 0 {
            return Err(PlanetTerrainPlanGraphError::DegenerateRecordBudget);
        }
        if self.max_indirect_bytes == 0 {
            return Err(PlanetTerrainPlanGraphError::DegenerateIndirectBudget);
        }
        if self.max_total_bytes == 0 {
            return Err(PlanetTerrainPlanGraphError::DegenerateTotalBudget);
        }
        let tile_records = plan.records.tile_capacity;
        let draws = plan.records.tile_draw_count();
        if tile_records > self.max_tile_records || draws > self.max_tile_records {
            return Err(PlanetTerrainPlanGraphError::RecordBudgetExceeded {
                records: tile_records.max(draws),
                max_tile_records: self.max_tile_records,
            });
        }
        let indirect_bytes = plan.records.indirect_bytes();
        if indirect_bytes > self.max_indirect_bytes {
            return Err(PlanetTerrainPlanGraphError::IndirectBudgetExceeded {
                bytes: indirect_bytes,
                max_indirect_bytes: self.max_indirect_bytes,
            });
        }
        let total_bytes = plan
            .records
            .records
            .bytes
            .saturating_add(plan.buffers.vertex.bytes)
            .saturating_add(plan.buffers.index.bytes)
            .saturating_add(frame.view_projection.bytes)
            .saturating_add(frame.planet.bytes);
        if total_bytes > self.max_total_bytes {
            return Err(PlanetTerrainPlanGraphError::TotalBudgetExceeded {
                bytes: total_bytes,
                max_total_bytes: self.max_total_bytes,
            });
        }
        Ok(PlanetTerrainPlanAdmission {
            tile_records,
            draws,
            indirect_bytes,
            total_bytes,
            staged_bytes: 0,
        })
    }
}

/// What one frame was admitted for, mirroring [`crate::FrameDrawPlanAdmission`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanetTerrainPlanAdmission {
    /// Record slots the graph may read.
    pub tile_records: u32,
    /// Records that draw, `plan_counts[0]`.
    pub draws: u32,
    /// Bytes of indirect arguments read, `draws * 20`.
    pub indirect_bytes: u64,
    /// Total imported bytes.
    pub total_bytes: u64,
    /// Bytes staged on the host for this frame, always zero.
    pub staged_bytes: u64,
}

impl PlanetTerrainPlanAdmission {
    /// Commands a frame admitted this way records.
    ///
    /// Five when anything draws, none when the plan is empty — an empty frame
    /// with a clearing target still records nothing, because clearing is an
    /// attachment operation rather than a command.
    #[must_use]
    pub const fn command_count(&self) -> u32 {
        if self.draws == 0 {
            0
        } else {
            PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW
        }
    }
}

/// Why a plan-driven terrain graph was refused.
#[derive(Debug)]
pub enum PlanetTerrainPlanGraphError {
    /// A capability the path needs is missing.
    MultiDrawIndirectUnsupported,
    /// The records carry a slot number in `first_instance`, so the device must
    /// honour a non-zero `first_instance` for an indirect draw.
    IndirectFirstInstanceUnsupported,
    /// The record budget is zero, so no frame can ever be admitted.
    DegenerateRecordBudget,
    /// The indirect-byte budget is zero, so no frame can ever be admitted.
    DegenerateIndirectBudget,
    /// The total-byte budget is zero, so no frame can ever be admitted.
    DegenerateTotalBudget,
    /// The tile segment or its live prefix exceeds `max_tile_records`.
    RecordBudgetExceeded {
        /// Record slots the frame needs.
        records: u32,
        /// Slots the budget admits.
        max_tile_records: u32,
    },
    /// The live indirect arguments exceed `max_indirect_bytes`.
    IndirectBudgetExceeded {
        /// Bytes the frame reads.
        bytes: u64,
        /// Bytes the budget admits.
        max_indirect_bytes: u64,
    },
    /// The imported bytes exceed `max_total_bytes`.
    TotalBudgetExceeded {
        /// Bytes the frame imports.
        bytes: u64,
        /// Bytes the budget admits.
        max_total_bytes: u64,
    },
    /// The plan published more survivors than its own tile segment can hold.
    PlanCountsExceedCapacity {
        /// `plan_counts[0]`.
        published: u32,
        /// Record slots in the tile segment.
        tile_capacity: u32,
    },
    /// The record buffer is shorter than the tile segment it is asked to serve.
    RecordBufferTooSmall {
        /// Bytes the buffer declares.
        bytes: u64,
        /// Bytes the segment needs.
        needed: u64,
    },
    /// A texture or buffer the frame imports names no bytes or no texels.
    EmptyBuffer {
        /// Which resource was empty.
        resource: &'static str,
    },
    /// A structural check inherited from the sibling entry point failed.
    Invalid {
        /// The inherited reason.
        source: PlanetTerrainRenderGraphError,
    },
}

impl From<PlanetTerrainRenderGraphError> for PlanetTerrainPlanGraphError {
    fn from(source: PlanetTerrainRenderGraphError) -> Self {
        Self::Invalid { source }
    }
}

impl From<CompileError> for PlanetTerrainPlanGraphError {
    fn from(source: CompileError) -> Self {
        Self::Invalid {
            source: PlanetTerrainRenderGraphError::from(source),
        }
    }
}

impl fmt::Display for PlanetTerrainPlanGraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MultiDrawIndirectUnsupported => {
                write!(
                    formatter,
                    "the adapter cannot issue a multi-draw indirect command"
                )
            }
            Self::IndirectFirstInstanceUnsupported => write!(
                formatter,
                "the adapter cannot honour a non-zero first_instance in an indirect record"
            ),
            Self::DegenerateRecordBudget => {
                write!(formatter, "the plan record budget admits no record")
            }
            Self::DegenerateIndirectBudget => {
                write!(
                    formatter,
                    "the plan indirect byte budget admits no argument"
                )
            }
            Self::DegenerateTotalBudget => {
                write!(formatter, "the plan total byte budget admits no byte")
            }
            Self::RecordBudgetExceeded {
                records,
                max_tile_records,
            } => write!(
                formatter,
                "plan needs {records} record slots but the budget admits {max_tile_records}"
            ),
            Self::IndirectBudgetExceeded {
                bytes,
                max_indirect_bytes,
            } => write!(
                formatter,
                "plan reads {bytes} indirect bytes but the budget admits {max_indirect_bytes}"
            ),
            Self::TotalBudgetExceeded {
                bytes,
                max_total_bytes,
            } => write!(
                formatter,
                "plan imports {bytes} bytes but the budget admits {max_total_bytes}"
            ),
            Self::PlanCountsExceedCapacity {
                published,
                tile_capacity,
            } => write!(
                formatter,
                "plan published {published} survivors but the tile segment holds {tile_capacity}"
            ),
            Self::RecordBufferTooSmall { bytes, needed } => write!(
                formatter,
                "the record buffer declares {bytes} bytes but the tile segment needs {needed}"
            ),
            Self::EmptyBuffer { resource } => write!(formatter, "{resource} is empty"),
            Self::Invalid { source } => write!(formatter, "{source}"),
        }
    }
}

impl std::error::Error for PlanetTerrainPlanGraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid { source } => Some(source),
            _ => None,
        }
    }
}

/// Commands a plan-driven frame records for a plan with `draws` survivors.
///
/// The closed form the module documentation quotes: five for any non-empty plan,
/// zero for an empty one. It is a `const fn` so a caller can price a frame
/// before building it, exactly as
/// [`crate::planet_terrain_batch_plan`] does for the per-tile form.
#[must_use]
pub const fn planet_terrain_plan_command_count(draws: u32) -> u32 {
    if draws == 0 {
        0
    } else {
        PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW
    }
}

/// Builds the product frame graph that consumes a published plan.
///
/// The terrain pass reads its draw list straight from `plan.records.records` with
/// one [`prism_render_driver::RenderCommand::MultiDrawIndirect`] over
/// `plan_counts[0]` records at offset zero, so the survivors the device selected
/// are the survivors that draw, with nothing re-packed on the way.
///
/// # Errors
///
/// Every check runs before the first graph mutation:
///
/// * [`PlanetTerrainPlanGraphError::MultiDrawIndirectUnsupported`] and
///   [`PlanetTerrainPlanGraphError::IndirectFirstInstanceUnsupported`] when
///   `caps` cannot issue the command the plan needs,
/// * [`PlanetTerrainPlanGraphError::PlanCountsExceedCapacity`] when the plan
///   published more survivors than its own segment holds,
/// * the [`PlanetTerrainPlanBudget`] rejections from
///   [`PlanetTerrainPlanBudget::admit`],
/// * [`PlanetTerrainPlanGraphError::RecordBufferTooSmall`] when the record
///   buffer is shorter than the tile segment,
/// * [`PlanetTerrainPlanGraphError::EmptyBuffer`] for an empty geometry pool or
///   an empty uniform,
/// * [`PlanetTerrainPlanGraphError::Invalid`] for the extent, target, and bounds
///   checks shared with the sibling entry point.
///
/// An empty plan is **not** an error: see the module documentation for what it
/// builds with and without a clearing target.
pub fn build_planet_terrain_frame_graph(
    extent: Extent3d,
    targets: PlanetTerrainTargets,
    stage: PlanetTerrainDrawStage,
    frame: PlanetTerrainFrame,
    plan: PlanetTerrainPlanFrame,
    caps: PlanetTerrainPlanCaps,
    budget: PlanetTerrainPlanBudget,
) -> Result<RenderGraph, PlanetTerrainPlanGraphError> {
    // Capabilities first: a device that cannot issue the command has no business
    // sizing a graph, and "I silently drew one tile per draw instead" is exactly
    // the semantics change this gate exists to prevent.
    if !caps.multi_draw_indirect {
        return Err(PlanetTerrainPlanGraphError::MultiDrawIndirectUnsupported);
    }
    if !caps.indirect_first_instance {
        return Err(PlanetTerrainPlanGraphError::IndirectFirstInstanceUnsupported);
    }

    validate_extent(extent)?;
    validate_target(&targets.color, "colour target")?;
    validate_target(&targets.depth, "depth target")?;
    validate_bounds(&frame.bounds)?;
    if targets.color.imported.texture == targets.depth.imported.texture {
        return Err(PlanetTerrainPlanGraphError::Invalid {
            source: PlanetTerrainRenderGraphError::AliasedTexture,
        });
    }

    // The plan's own consistency, before the budget is asked about it.
    let draws = plan.records.tile_draw_count();
    if draws > plan.records.tile_capacity {
        return Err(PlanetTerrainPlanGraphError::PlanCountsExceedCapacity {
            published: draws,
            tile_capacity: plan.records.tile_capacity,
        });
    }
    plan.records.check_segment()?;

    // Budget, still before the graph exists.
    let admission = budget.admit(&plan, &frame)?;

    // A pool that names no bytes cannot be bound, and a zero-sized binding is a
    // malformed plan rather than an empty frame: an empty plan needs no pools at
    // all and is handled below.
    if draws > 0 {
        let _ = pool_size(plan.buffers.vertex.bytes, "tile vertex pool")?;
        let _ = pool_size(plan.buffers.index.bytes, "tile index pool")?;
        let _ = pool_size(frame.view_projection.bytes, "view-projection uniform")?;
        let _ = pool_size(frame.planet.bytes, "planet uniform")?;
    }

    if draws == 0 {
        return match plan.clear {
            // Nothing to draw and nothing to repaint: terrain composes, so an
            // empty plan must leave the target exactly as earlier passes left it.
            None => Ok(RenderGraph::new(extent)),
            // A dedicated target still clears, with no command at all.
            Some(colour) => clear_only_graph(extent, targets, colour),
        };
    }

    let count = admission.command_count();
    debug_assert_eq!(count, PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW);

    let mut graph = RenderGraph::new(extent);
    let color_target = graph.try_import_texture(
        "planet terrain colour target",
        targets.color.descriptor,
        targets.color.imported,
    )?;
    let depth_target = graph.try_import_texture(
        "planet terrain depth target",
        targets.depth.descriptor,
        targets.depth.imported,
    )?;
    let mut imported = BTreeMap::new();
    let view_projection = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain view-projection uniform",
        frame.view_projection,
    )?;
    let planet = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain planet uniform",
        frame.planet,
    )?;
    // Imported, never copied: this handle is the plan's own record buffer.
    let records = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain plan records",
        plan.records.records,
    )?;
    let vertex = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain tile vertex pool",
        plan.buffers.vertex,
    )?;
    let index = import_buffer(
        &mut graph,
        &mut imported,
        "planet terrain tile index pool",
        plan.buffers.index,
    )?;

    let vertex_size = pool_size(plan.buffers.vertex.bytes, "tile vertex pool")?;
    let index_size = pool_size(plan.buffers.index.bytes, "tile index pool")?;
    let offset = plan.records.tile_segment_offset();
    let clear = plan.clear;

    graph.try_add_raster_pass(
        PLANET_TERRAIN_PLAN_PASS_NAME,
        PassFlags::NEVER_CULL,
        move |builder| {
            let _ = builder.read_uniform(view_projection);
            let _ = builder.read_uniform(planet);
            let _ = builder.read_vertex(vertex);
            let _ = builder.read_index(index);
            let _ = builder.read_indirect(records);
            // Terrain composes into the frame's existing depth, exactly as the
            // sibling entry point does: loading retains occlusion recorded by earlier
            // opaque passes instead of clearing it.
            let _ = builder.depth_attachment_load(depth_target, DepthLoadOp::Load);
            match clear {
                Some(colour) => {
                    let _ = builder.color_attachment_load(color_target, LoadOp::Clear(colour));
                }
                // `color_attachment` alone would let the SSA default choose the load
                // policy, which is `Clear`; composing has to say so explicitly or the
                // terrain pass would repaint everything recorded before it.
                None => {
                    let _ = builder.color_attachment_load(color_target, LoadOp::Load);
                }
            }
            move |commands: &mut ExecuteContext<'_>| {
                commands
                    .set_render_pipeline(stage.pipeline)
                    .set_render_bind_group(0, stage.bind_group, Vec::new());
                // Resolve every import once up front so a missing one is reported
                // before the command stream is half recorded.
                let _ = commands.buffer(records);
                let vertex = commands.buffer(vertex);
                let index = commands.buffer(index);
                commands
                    .set_vertex_buffer(0, vertex, 0, Some(vertex_size))
                    .set_index_buffer(index, IndexFormat::Uint32, 0, Some(index_size))
                    .multi_draw_indirect(records, offset, draws, PLANET_TERRAIN_PLAN_RECORD_STRIDE);
            }
        },
    )?;
    Ok(graph)
}

/// `bytes` as a binding size, reporting an empty pool in this module's terms.
fn pool_size(
    bytes: u64,
    resource: &'static str,
) -> Result<NonZeroU64, PlanetTerrainPlanGraphError> {
    nonzero(bytes, resource)
        .map_err(|_| PlanetTerrainPlanGraphError::EmptyBuffer { resource })
        .and_then(|size| {
            NonZeroU64::new(size.get()).ok_or(PlanetTerrainPlanGraphError::EmptyBuffer { resource })
        })
}

/// Builds the pass that only clears a dedicated target for an empty plan.
fn clear_only_graph(
    extent: Extent3d,
    targets: PlanetTerrainTargets,
    clear: Color,
) -> Result<RenderGraph, PlanetTerrainPlanGraphError> {
    let mut graph = RenderGraph::new(extent);
    let color_target = graph.try_import_texture(
        "planet terrain colour target",
        targets.color.descriptor,
        targets.color.imported,
    )?;
    let depth_target = graph.try_import_texture(
        "planet terrain depth target",
        targets.depth.descriptor,
        targets.depth.imported,
    )?;
    graph.try_add_raster_pass(
        PLANET_TERRAIN_PLAN_CLEAR_PASS_NAME,
        PassFlags::NEVER_CULL,
        move |builder| {
            let _ = builder.depth_attachment_load(depth_target, DepthLoadOp::Load);
            let _ = builder.color_attachment_load(color_target, LoadOp::Clear(clear));
            move |_commands: &mut ExecuteContext<'_>| {}
        },
    )?;
    Ok(graph)
}
