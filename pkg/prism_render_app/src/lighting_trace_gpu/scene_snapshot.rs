//! Immutable scene versions shared by independent mutable trace uploads.
//! Idle allocations are reused only when no prepared/submitted snapshot pins
//! their bytes. Borrowed sources are compared by content, not pointer identity.
use super::*;

pub(super) struct NativeSceneSnapshot {
    device: Arc<dyn RenderDevice + Send + Sync>,
    pub buffer: ResidentBuffer,
    layout: PackedSceneLayout,
    publication: Option<Arc<GpuBvhBuffers>>,
    borrowed: Option<[Vec<u32>; 3]>,
}

impl NativeSceneSnapshot {
    fn matches(&self, source: &BorrowedPackedTraceScene<'_>, layout: PackedSceneLayout) -> bool {
        self.layout == layout
            && match (source.immutable_publication(), &self.publication) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => self.borrowed.as_ref().is_some_and(|stored| {
                    stored
                        .iter()
                        .zip(scene_words(source))
                        .all(|(a, b)| a.as_slice() == b)
                }),
                _ => false,
            }
    }
}
impl Drop for NativeSceneSnapshot {
    fn drop(&mut self) {
        self.device.destroy_buffer(self.buffer.id);
    }
}

fn scene_words<'a>(scene: &BorrowedPackedTraceScene<'a>) -> [&'a [u32]; 3] {
    [
        scene.nodes,
        scene.triangles,
        bytemuck::cast_slice(scene.hit_attributes.unwrap_or(&[])),
    ]
}

pub(super) struct NativeSceneCache {
    device: Arc<dyn RenderDevice + Send + Sync>,
    current: Option<Arc<NativeSceneSnapshot>>,
    idle: Vec<Arc<NativeSceneSnapshot>>,
}
impl NativeSceneCache {
    pub fn new(device: Arc<dyn RenderDevice + Send + Sync>) -> Self {
        Self {
            device,
            current: None,
            idle: Vec::new(),
        }
    }
    pub fn prepare(
        &mut self,
        queue: &dyn RenderQueue,
        source: &BorrowedPackedTraceScene<'_>,
        layout: PackedSceneLayout,
    ) -> (Arc<NativeSceneSnapshot>, bool, bool) {
        if let Some(current) = self.current.as_ref().filter(|s| s.matches(source, layout)) {
            return (current.clone(), false, false);
        }
        if let Some(index) = self
            .idle
            .iter()
            .position(|snapshot| snapshot.matches(source, layout))
        {
            let snapshot = self.idle.swap_remove(index);
            if let Some(previous) = self.current.replace(snapshot.clone()) {
                self.idle.push(previous);
            }
            return (snapshot, false, false);
        }
        let previous = self.current.take();
        let mut next = if previous.as_ref().is_some_and(|s| Arc::strong_count(s) == 1) {
            previous.unwrap()
        } else {
            if let Some(previous) = previous {
                self.idle.push(previous);
            }
            if let Some(index) = self.idle.iter().position(|s| Arc::strong_count(s) == 1) {
                self.idle.swap_remove(index)
            } else {
                let buffer = self.device.create_buffer(&rhi::BufferDescriptor::new(
                    layout.size,
                    rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
                ));
                let mut snapshot = NativeSceneSnapshot {
                    device: self.device.clone(),
                    buffer: ResidentBuffer {
                        id: buffer,
                        capacity_bytes: layout.size,
                    },
                    layout,
                    publication: None,
                    borrowed: None,
                };
                upload(queue, &mut snapshot, source, layout);
                let next = Arc::new(snapshot);
                self.current = Some(next.clone());
                return (next, true, true);
            }
        };
        // Only the cache owns this allocation. No Weak is exposed to readers.
        let snapshot = Arc::get_mut(&mut next).expect("idle scene has no external readers");
        let allocated = snapshot.buffer.capacity_bytes < layout.size;
        if allocated {
            let id = self.device.create_buffer(&rhi::BufferDescriptor::new(
                layout.size,
                rhi::BufferUsages::STORAGE | rhi::BufferUsages::COPY_DST,
            ));
            self.device.destroy_buffer(snapshot.buffer.id);
            snapshot.buffer = ResidentBuffer {
                id,
                capacity_bytes: layout.size,
            };
        }
        upload(queue, snapshot, source, layout);
        self.current = Some(next.clone());
        (next, allocated, true)
    }
    pub fn pooled_bytes(&self) -> u64 {
        self.idle.iter().map(|s| s.buffer.capacity_bytes).sum()
    }
}

fn upload(
    queue: &dyn RenderQueue,
    snapshot: &mut NativeSceneSnapshot,
    source: &BorrowedPackedTraceScene<'_>,
    layout: PackedSceneLayout,
) {
    let id = snapshot.buffer.id;
    queue.write_buffer(
        id,
        0,
        bytemuck::cast_slice(&layout.prefix(source.hit_attributes().is_some())),
    );
    let words = scene_words(source);
    for (index, (words, range)) in words.into_iter().zip(layout.ranges).enumerate() {
        if index == 2 && words.is_empty() {
            queue.write_buffer(
                id,
                range.offset,
                bytemuck::cast_slice(&[0u32; RayHitAttributeRecord::WORDS]),
            );
        } else {
            queue.write_buffer(id, range.offset, bytemuck::cast_slice(words));
        }
    }
    snapshot.layout = layout;
    snapshot.publication = source.immutable_publication().cloned();
    if snapshot.publication.is_some() {
        snapshot.borrowed = None;
    } else {
        let stored = snapshot
            .borrowed
            .get_or_insert_with(|| core::array::from_fn(|_| Vec::new()));
        for (stored, words) in stored.iter_mut().zip(words) {
            stored.clear();
            stored.extend_from_slice(words);
        }
    }
}
