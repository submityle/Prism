//! Secondary (surface-material) pipeline recipes survive a frame reset.
//!
//! The queue stage re-registers a recipe each time it specializes a draw, so a
//! camera-owned queue would hide a missing registration behind that per-frame
//! work. The host-owned queues (global and per-window) are filled by the host,
//! never by the queue stage, so their registrations must survive
//! [`RenderQueues::clear`] or the next frame's `record_secondary` panics on a
//! perfectly valid item. These tests pin the observable behaviour rather than
//! the private map: they record a phase and inspect the pipeline the recorder
//! was told to bind.

use super::*;
use crate::DrawFunctions;
use crate::draw::MeshRecorder;
use prism_render_driver::{IndexFormat, RenderPipelineId};

/// Records only the pipeline each draw binds; the queue under test owns the
/// vertex/index state, and `record_secondary` must rewrite the pipeline before
/// the draw function sees it.
#[derive(Default)]
struct PipelineLog(Vec<RenderPipelineId>);

impl MeshRecorder for PipelineLog {
    fn set_pipeline(&mut self, pipeline: RenderPipelineId) {
        self.0.push(pipeline);
    }

    fn set_vertex_buffer(
        &mut self,
        _: u32,
        _: BufferId,
        _: u64,
        _: Option<core::num::NonZeroU64>,
    ) {
    }

    fn set_index_buffer(
        &mut self,
        _: BufferId,
        _: IndexFormat,
        _: u64,
        _: Option<core::num::NonZeroU64>,
    ) {
    }

    fn draw(&mut self, _: core::ops::Range<u32>, _: core::ops::Range<u32>) {}

    fn draw_indexed(&mut self, _: core::ops::Range<u32>, _: i32, _: core::ops::Range<u32>) {}

    fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {}

    fn multi_draw_indirect(
        &mut self,
        _: prism_render_graph::BufferHandle,
        _: u64,
        _: u32,
        _: u32,
    ) {
    }
}

fn item(pipeline: RenderPipelineId, draw: crate::DrawFunctionId) -> PhaseItem {
    PhaseItem {
        pipeline,
        draw,
        geometry: GeometryHandle::new(1, 1),
        vertices: vec![BufferId::from_parts(2, 1)],
        vertex_sizes: vec![48],
        indices: Some((BufferId::from_parts(3, 1), IndexFormat::Uint16)),
        index_size: Some(12),
        first: 0,
        count: 6,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: SceneMaterialHandle::new(4, 1),
        scene: SceneHandle::new(5, 1),
        order: 0,
    }
}

/// A draw function that binds the item's (possibly rewritten) pipeline.
fn functions() -> (DrawFunctions, crate::DrawFunctionId) {
    let mut functions = DrawFunctions::new();
    let draw = functions.register(|item, context| context.set_pipeline(item.pipeline));
    (functions, draw)
}

const PRIMARY: RenderPipelineId = RenderPipelineId::from_parts(10, 1);
const SECONDARY: RenderPipelineId = RenderPipelineId::from_parts(11, 1);

fn registered_queue(draw: crate::DrawFunctionId) -> RenderQueues {
    let mut queues = RenderQueues::new();
    queues.register_secondary_pipeline(PRIMARY, SECONDARY);
    queues.push(RenderPhase::Opaque, item(PRIMARY, draw));
    queues
}

#[test]
fn clear_keeps_the_secondary_recipe_of_a_host_owned_queue() {
    let (functions, draw) = functions();
    let mut queues = registered_queue(draw);

    // A host clears and refills its queue every frame: the item comes back, the
    // recipe registration must still be there.
    queues.clear();
    assert!(queues.is_empty(), "clear drops the frame's items");
    queues.push(RenderPhase::Opaque, item(PRIMARY, draw));

    let mut log = PipelineLog::default();
    queues.record_secondary(RenderPhase::Opaque, &mut log, &functions);
    assert_eq!(
        log.0,
        vec![SECONDARY],
        "the paired surface-material recipe is recorded, not the primary"
    );
}

#[test]
fn repeated_clears_are_idempotent_for_pipeline_recipes() {
    let (functions, draw) = functions();
    let mut queues = registered_queue(draw);

    queues.clear();
    queues.clear();
    queues.push(RenderPhase::Opaque, item(PRIMARY, draw));

    let mut log = PipelineLog::default();
    queues.record_secondary(RenderPhase::Opaque, &mut log, &functions);
    assert_eq!(log.0, vec![SECONDARY]);
}

#[test]
fn reset_pipeline_registrations_forgets_every_recipe() {
    let (functions, draw) = functions();
    let mut queues = registered_queue(draw);

    queues.reset_pipeline_registrations();
    queues.clear();
    queues.push(RenderPhase::Opaque, item(PRIMARY, draw));

    // Without its recipe the item cannot be recorded: falling back to the
    // primary pipeline would leave the identity/UV attachments unwritten, so
    // the queue must fail loudly instead.
    let mut log = PipelineLog::default();
    let missing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        queues.record_secondary(RenderPhase::Opaque, &mut log, &functions);
    }));
    assert!(
        missing.is_err(),
        "an unregistered primary pipeline must not silently record the primary recipe"
    );
    assert!(log.0.is_empty(), "nothing is recorded for a missing recipe");
}
