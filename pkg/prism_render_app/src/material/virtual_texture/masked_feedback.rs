//! Bounded pre-discard raster demand. Only selected masked draws bind group 2.
//! A batch is immutable while any camera, submission or readback retains it.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use prism_ecs::prelude::Resource;
use prism_render_driver::{self as rhi, RenderDevice, RenderQueue};

pub(crate) const DRAW_BUDGET: usize = 32;
pub(crate) const SAMPLES_PER_DRAW: usize = 32;
pub(crate) const SAMPLE_WORDS: usize = 12;
pub(crate) const STREAM_BYTES: u64 = (DRAW_BUDGET * SAMPLES_PER_DRAW * SAMPLE_WORDS * 4) as u64;
const UNIFORM_BYTES: u64 = 256;
const MAX_BATCHES: usize = 4;

pub(crate) fn layout_descriptor() -> rhi::BindGroupLayoutDescriptor {
    rhi::BindGroupLayoutDescriptor {
        label: Some("native-masked-vt-demand".into()),
        entries: vec![
            rhi::BindGroupLayoutEntry {
                binding: 0,
                visibility: rhi::ShaderStages::FRAGMENT,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: Some(STREAM_BYTES),
                },
                count: None,
            },
            rhi::BindGroupLayoutEntry {
                binding: 1,
                visibility: rhi::ShaderStages::FRAGMENT,
                ty: rhi::BindingType::Buffer {
                    ty: rhi::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(16),
                },
                count: None,
            },
        ],
    }
}

/// A fresh frame must acquire an idle allocation; backpressure never overwrites
/// a buffer still referenced by a primary raster pass or feedback readback.
pub(crate) struct MaskedFeedbackPool<D: RenderDevice> {
    batches: Vec<Arc<MaskedFeedbackBatch<D>>>,
}
impl<D: RenderDevice> Default for MaskedFeedbackPool<D> {
    fn default() -> Self {
        Self {
            batches: Vec::new(),
        }
    }
}
impl<D: RenderDevice + Send + Sync + 'static> Resource for MaskedFeedbackPool<D> {}

pub(crate) struct MaskedFeedbackBatch<D: RenderDevice> {
    pub device: Arc<D>,
    pub generation: u64,
    frame: AtomicU64,
    layout: rhi::BindGroupLayoutId,
    pub stream: rhi::BufferId,
    uniforms: rhi::BufferId,
    groups: Vec<rhi::BindGroupId>,
}

impl<D: RenderDevice + Send + Sync + 'static> MaskedFeedbackPool<D> {
    pub fn prepare(
        &mut self,
        device: Arc<D>,
        queue: &impl RenderQueue,
        generation: u64,
        frame: u64,
        layout: rhi::BindGroupLayoutId,
        candidates: usize,
    ) -> Option<Arc<MaskedFeedbackBatch<D>>> {
        if candidates == 0 {
            return None;
        }
        let limits = &device.capabilities().limits;
        let alignment = u64::from(limits.min_uniform_buffer_offset_alignment);
        if limits.max_bind_groups < 3
            || limits.max_storage_buffers_per_shader_stage < 6
            || limits.max_storage_buffer_binding_size < STREAM_BYTES
            || limits.max_buffer_size < STREAM_BYTES
            || limits.max_uniform_buffer_binding_size < 16
            || alignment == 0 || UNIFORM_BYTES % alignment != 0
        {
            return None;
        }
        // Creator-owned Drop handles replacement/recovery on the original RHI.
        self.batches.retain(|b| {
            b.generation == generation && b.layout == layout && Arc::ptr_eq(&b.device, &device)
        });
        let idle = self
            .batches
            .iter()
            .position(|b| Arc::strong_count(b) == 1 && b.layout == layout);
        let index = if let Some(index) = idle {
            index
        } else {
            if self.batches.len() == MAX_BATCHES {
                return None;
            }
            let stream = device.create_buffer(&rhi::BufferDescriptor::new(
                STREAM_BYTES,
                rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
            ));
            let uniforms = device.create_buffer(&rhi::BufferDescriptor::new(
                UNIFORM_BYTES * DRAW_BUDGET as u64,
                rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
            ));
            let mut batch = MaskedFeedbackBatch {
                device,
                generation,
                frame: AtomicU64::new(frame),
                layout,
                stream,
                uniforms,
                groups: Vec::new(),
            };
            for draw in 0..DRAW_BUDGET {
                batch
                    .groups
                    .push(batch.device.create_bind_group(&rhi::BindGroupDescriptor {
                        label: Some("native-masked-vt-demand".into()),
                        layout: Some(layout),
                        entries: vec![
                            rhi::BindGroupEntry {
                                binding: 0,
                                resource: rhi::BindingResource::Buffer {
                                    buffer: stream,
                                    offset: 0,
                                    size: Some(STREAM_BYTES),
                                },
                            },
                            rhi::BindGroupEntry {
                                binding: 1,
                                resource: rhi::BindingResource::Buffer {
                                    buffer: uniforms,
                                    offset: draw as u64 * UNIFORM_BYTES,
                                    size: Some(16),
                                },
                            },
                        ],
                    }));
            }
            self.batches.push(Arc::new(batch));
            self.batches.len() - 1
        };
        let batch = &self.batches[index];
        batch.frame.store(frame, Ordering::Relaxed);
        // Fixed 48 KiB reset; no full-resolution plane, GPU clear pass or
        // per-pixel append counter. Each draw owns a disjoint sample partition.
        queue.write_buffer(batch.stream, 0, &[0; STREAM_BYTES as usize]);
        for draw in 0..candidates.min(DRAW_BUDGET) {
            queue.write_buffer(
                batch.uniforms,
                draw as u64 * UNIFORM_BYTES,
                bytemuck::cast_slice(&[
                    (draw * SAMPLES_PER_DRAW) as u32,
                    SAMPLES_PER_DRAW as u32,
                    (frame % 16) as u32,
                    0,
                ]),
            );
        }
        Some(self.batches[index].clone())
    }
}

/// Hold a cohort for a complete 4x4 pixel sweep before rotating draw admission.
/// Every candidate gets a partition, independent of material/pipeline aliases.
pub(crate) fn selected_draw(candidate: usize, candidates: usize, frame: u64) -> Option<usize> {
    if candidate >= candidates || candidates == 0 {
        return None;
    }
    let first = ((u128::from(frame / 16) * DRAW_BUDGET as u128) % candidates as u128) as usize;
    let distance = if candidate >= first {
        candidate - first
    } else {
        candidates - first + candidate
    };
    (distance < candidates.min(DRAW_BUDGET)).then_some(distance)
}

impl<D: RenderDevice + Send + Sync + 'static> MaskedFeedbackBatch<D> {
    pub fn frame(&self) -> u64 {
        self.frame.load(Ordering::Relaxed)
    }
    pub fn draw_index(&self, group: rhi::BindGroupId) -> Option<usize> {
        self.groups.iter().position(|&candidate| candidate == group)
    }
    pub fn group(&self, draw: usize) -> rhi::BindGroupId {
        self.groups[draw]
    }
    pub fn uniforms(&self) -> rhi::BufferId {
        self.uniforms
    }
}
impl<D: RenderDevice> Drop for MaskedFeedbackBatch<D> {
    fn drop(&mut self) {
        for group in self.groups.drain(..) {
            self.device.destroy_bind_group(group);
        }
        self.device.destroy_buffer(self.uniforms);
        self.device.destroy_buffer(self.stream);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_driver::{DeviceDescriptor, Instance, RequestAdapterOptions};
    use prism_render_driver_null::NullInstance;

    #[test]
    fn masked_stream_pool_reuses_only_after_all_submission_leases_retire() {
        let instance = NullInstance::new();
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .unwrap();
        let device = Arc::new(device);
        let layout = device.create_bind_group_layout(&layout_descriptor());
        let mut pool = MaskedFeedbackPool::default();
        assert!(pool
            .prepare(device.clone(), &queue, 1, 0, layout, 0)
            .is_none());
        let first = pool
            .prepare(device.clone(), &queue, 1, 1, layout, 1)
            .unwrap();
        let id = first.stream;
        let weak = Arc::downgrade(&first); // idle feedback cache stores only weak ownership
        let graph_binding = first.clone();
        drop(first);
        let mut held = Vec::new();
        for frame in 2..=MAX_BATCHES {
            let next = pool
                .prepare(device.clone(), &queue, 1, frame as u64, layout, 1)
                .unwrap();
            assert_ne!(next.stream, id);
            held.push(next);
        }
        assert!(pool
            .prepare(device.clone(), &queue, 1, 8, layout, 1)
            .is_none());
        drop(graph_binding);
        let reused = pool
            .prepare(device.clone(), &queue, 1, 9, layout, 1)
            .unwrap();
        assert_eq!(reused.stream, id);
        assert_eq!(weak.upgrade().unwrap().frame(), 9);
        drop(reused);
        drop(held);
        drop(weak);
        drop(pool);
        device.destroy_bind_group_layout(layout);
    }
    #[test]
    fn masked_draw_rotation_covers_overlapping_and_over_budget_items() {
        for count in [1, 2, 32, 33, 64, 97] {
            let mut seen = vec![[false; 16]; count];
            for frame in 0..16 * count as u64 {
                let mut partitions = std::collections::BTreeSet::new();
                for draw in 0..count {
                    if let Some(slot) = selected_draw(draw, count, frame) {
                        assert!(slot < DRAW_BUDGET && partitions.insert(slot));
                        seen[draw][frame as usize % 16] = true;
                    }
                }
                assert_eq!(partitions.len(), count.min(DRAW_BUDGET));
            }
            assert!(seen.iter().all(|phases| phases.iter().all(|&x| x)));
        }
    }
}
