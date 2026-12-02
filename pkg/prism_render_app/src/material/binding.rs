//! The bindless texture arrays a material binding needs.
//!
//! A bindless material shader samples `material_texture_heap[slot]`, and a
//! binding-array target is **dense**: every slot below the bound length must name
//! a real view and sampler, whether an image lives there or not. So this layer
//! materializes one entry per slot — the resident image's prepared view and
//! sampler where the heap has one, the reserved fallback texture elsewhere — from
//! the slot heap and the prepared images.
//!
//! The arrays are rebuilt when the heap's occupancy changes (a slot acquired,
//! freed, or reused): a slot's *generation* protects stale rows, but the array
//! itself has to point at the right texture for the rows that are still valid.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use prism_asset::AssetId;
use prism_ecs::prelude::Resource;
use prism_image::Image;
use prism_render_driver::{
    BindGroupDescriptor, BindGroupEntry, BindGroupId, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindGroupLayoutId, BindingResource, BindingType, BufferBindingType,
    BufferDescriptor, BufferId, BufferUsages, Extent3d, Features, RenderDevice, RenderQueue,
    SamplerBindingType, SamplerId, ShaderStages, TextureFormat, TextureId, TextureSampleType,
    TextureViewDimension, TextureViewId,
};

use super::texture_heap::{bindless_capacity, TextureSlotHeap};
use crate::image::{prepare_image, GpuImage};
use crate::render_asset::RenderAssets;

/// The three reserved fallback textures every bindless array carries.
///
/// They are renderer-owned, not assets: a missing map has to resolve to a
/// *correct* texture (a flat tangent-space normal for a normal slot, white for
/// base colour), and that cannot depend on the simulation having published one.
pub struct FallbackTextures {
    /// Opaque white (`1, 1, 1, 1`).
    pub white: GpuImage,
    /// The flat tangent-space normal (`0.5, 0.5, 1.0`).
    pub flat_normal: GpuImage,
    /// Opaque black (`0, 0, 0, 1`).
    pub black: GpuImage,
}

impl FallbackTextures {
    /// Creates the three 1×1 fallback textures against `device`.
    ///
    /// They go through the same preparation path as an uploaded image, so a
    /// fallback is an ordinary `GpuImage` (view, sampler, extent) and nothing
    /// downstream needs a special case for it.
    #[must_use]
    pub fn new(device: &dyn RenderDevice, queue: &dyn RenderQueue) -> Self {
        let one_by_one = |texel: [u8; 4]| {
            Image::new(
                Extent3d::new_2d(1, 1),
                TextureFormat::Rgba8Unorm,
                texel.to_vec(),
            )
            .expect("a 1x1 RGBA8 image is valid")
        };
        Self {
            white: prepare_image(device, queue, &one_by_one([255, 255, 255, 255]), None),
            flat_normal: prepare_image(device, queue, &one_by_one([128, 128, 255, 255]), None),
            black: prepare_image(device, queue, &one_by_one([0, 0, 0, 255]), None),
        }
    }

    /// The fallback for a reserved slot, by slot index.
    ///
    /// Slot 1 is the flat normal; 0 and 2 are white and black. Any other index is
    /// not reserved and this returns `None`, which the caller treats as a bug
    /// rather than guessing a fallback.
    #[must_use]
    pub const fn for_slot(&self, slot: u32) -> Option<&GpuImage> {
        match slot {
            super::texture_heap::WHITE_SLOT => Some(&self.white),
            super::texture_heap::FLAT_NORMAL_SLOT => Some(&self.flat_normal),
            super::texture_heap::BLACK_SLOT => Some(&self.black),
            _ => None,
        }
    }

    /// Releases the three textures.
    pub fn release(&self, device: &dyn RenderDevice) {
        for texture in [&self.white, &self.flat_normal, &self.black] {
            <GpuImage as crate::render_asset::RenderAsset>::unload(texture, device);
        }
    }
}

/// One dense bindless array pair: a view and a sampler per slot.
pub struct MaterialTextureSlots {
    views: Vec<TextureViewId>,
    samplers: Vec<SamplerId>,
    generations: Vec<u32>,
    generation_buffer: Option<BufferId>,
}

/// A device-owned, immutable generation of the authored image heap bindings.
///
/// The arrays borrow view/sampler IDs from prepared `GpuImage`s, while this
/// owner keeps the generation table and fallback images alive. Frame consumers
/// retain the `Arc` until graph completion, so replacing the publication cannot
/// invalidate an in-flight bind group.
pub struct NativeMaterialTextureBindingOwner {
    device: Arc<dyn RenderDevice + Send + Sync>,
    fallbacks: FallbackTextures,
    slots: MaterialTextureSlots,
    abandoned: AtomicBool,
}

impl NativeMaterialTextureBindingOwner {
    /// Builds one coherent binding generation from the current material heap
    /// and prepared image table.
    #[must_use]
    pub fn build(
        device: Arc<dyn RenderDevice + Send + Sync>,
        queue: &dyn RenderQueue,
        images: &RenderAssets<GpuImage>,
        heap: &TextureSlotHeap,
    ) -> Option<Arc<Self>> {
        let device_capacity =
            bindless_capacity(device.capabilities().limits.max_bindings_per_bind_group)?;
        // Material rows already contain heap indices. Shrinking only the
        // owner would make those rows address resources outside its arrays, so
        // reject an un-clamped heap instead of creating a mismatched binding.
        if heap.capacity() > device_capacity {
            return None;
        }
        let fallbacks = FallbackTextures::new(&*device, queue);
        let slots = MaterialTextureSlots::build(&*device, queue, images, &fallbacks, heap);
        Some(Arc::new(Self {
            device,
            fallbacks,
            slots,
            abandoned: AtomicBool::new(false),
        }))
    }

    /// Dense texture views in heap slot order.
    #[must_use]
    pub fn views(&self) -> &[TextureViewId] {
        self.slots.views()
    }

    /// Dense samplers in heap slot order.
    #[must_use]
    pub fn samplers(&self) -> &[SamplerId] {
        self.slots.samplers()
    }

    /// Published slot generation table.
    #[must_use]
    pub const fn generation_buffer(&self) -> Option<BufferId> {
        self.slots.generation_buffer()
    }

    /// Number of addressable slots in both binding arrays.
    #[must_use]
    pub fn slot_count(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Prevent destruction of resources created by a device generation that
    /// has already been abandoned during recovery.
    pub fn abandon_device(&self) {
        self.abandoned.store(true, Ordering::Release);
    }
}

impl Drop for NativeMaterialTextureBindingOwner {
    fn drop(&mut self) {
        if self.abandoned.load(Ordering::Acquire) {
            return;
        }
        self.slots.release(&*self.device);
        self.fallbacks.release(&*self.device);
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct ReferencedImageBinding {
    slot: u32,
    image: AssetId<Image>,
    texture: Option<TextureId>,
    view: Option<TextureViewId>,
    sampler: Option<SamplerId>,
}

/// Current published authored-image binding generation for native compute
/// consumers. The resource is rebuilt only when the material heap, a resident
/// prepared image, or the device generation changes.
#[derive(Resource, Default)]
pub struct NativeMaterialTextureBindings {
    owner: Option<Arc<NativeMaterialTextureBindingOwner>>,
    initialized: bool,
    device_generation: u64,
    material_version: u64,
    image_version: u64,
    referenced_images: Vec<ReferencedImageBinding>,
}

impl NativeMaterialTextureBindings {
    /// Rebuilds the binding generation when its source publication changed.
    pub fn prepare(
        &mut self,
        device: Arc<dyn RenderDevice + Send + Sync>,
        queue: &dyn RenderQueue,
        device_generation: u64,
        materials: &super::stage::RenderMaterials,
        images: &RenderAssets<GpuImage>,
    ) {
        let material_version = materials.texture_binding_version();
        let images_changed = !self.referenced_images_match(images, materials.textures());
        if self.initialized
            && self.device_generation == device_generation
            && self.material_version == material_version
            && !images_changed
        {
            return;
        }
        if self.device_generation != device_generation {
            if let Some(owner) = self.owner.as_ref() {
                owner.abandon_device();
            }
        }
        self.owner = if device.capabilities().features.contains(Features::BINDLESS) {
            NativeMaterialTextureBindingOwner::build(device, queue, images, materials.textures())
        } else {
            None
        };
        if images_changed {
            self.image_version = self.image_version.wrapping_add(1);
        }
        self.referenced_images = referenced_image_bindings(images, materials.textures());
        self.initialized = true;
        self.device_generation = device_generation;
        self.material_version = material_version;
    }

    fn referenced_images_match(
        &self,
        images: &RenderAssets<GpuImage>,
        heap: &TextureSlotHeap,
    ) -> bool {
        let mut count = 0;
        for (slot, image) in heap.iter_slots() {
            let Some(previous) = self.referenced_images.get(count) else {
                return false;
            };
            if *previous != referenced_image_binding(images, slot, image) {
                return false;
            }
            count += 1;
        }
        count == self.referenced_images.len()
    }

    /// Returns the immutable binding generation for a frame.
    #[must_use]
    pub fn snapshot(&self) -> Option<Arc<NativeMaterialTextureBindingOwner>> {
        self.owner.clone()
    }

    /// Material texture-heap publication paired with the current binding.
    #[must_use]
    pub const fn material_version(&self) -> u64 {
        self.material_version
    }

    /// Prepared-image publication paired with the current binding.
    #[must_use]
    pub const fn image_version(&self) -> u64 {
        self.image_version
    }

    /// Device generation that owns the published texture arrays.
    #[must_use]
    pub const fn device_generation(&self) -> u64 {
        self.device_generation
    }
}

fn referenced_image_binding(
    images: &RenderAssets<GpuImage>,
    slot: u32,
    image: AssetId<Image>,
) -> ReferencedImageBinding {
    let (texture, view, sampler) = images.get(image).map_or((None, None, None), |prepared| {
        (
            Some(prepared.texture),
            Some(prepared.material_view()),
            Some(prepared.sampler),
        )
    });
    ReferencedImageBinding {
        slot,
        image,
        texture,
        view,
        sampler,
    }
}

fn referenced_image_bindings(
    images: &RenderAssets<GpuImage>,
    heap: &TextureSlotHeap,
) -> Vec<ReferencedImageBinding> {
    heap.iter_slots()
        .map(|(slot, image)| referenced_image_binding(images, slot, image))
        .collect()
}

impl MaterialTextureSlots {
    /// Materializes the arrays and generation table for `heap`'s occupancy.
    ///
    /// Entry `slot` is the resident image's raw material view and sampler, or the
    /// reserved fallback when nothing (or nothing valid) lives there. The arrays
    /// run to `heap.capacity()`, because a binding array's length is fixed at
    /// layout time and every addressable slot has to resolve. The generation
    /// table uses the heap's current generation where present, zero for a
    /// never-used dynamic slot, and uploads it through `queue` to a storage
    /// buffer used by binding 9.
    #[must_use]
    pub fn build(
        device: &dyn RenderDevice,
        queue: &dyn RenderQueue,
        images: &RenderAssets<GpuImage>,
        fallbacks: &FallbackTextures,
        heap: &TextureSlotHeap,
    ) -> Self {
        let capacity = heap.capacity();
        let byte_len = (capacity as u64)
            .checked_mul(core::mem::size_of::<u32>() as u64)
            .expect("material texture generation table byte size overflow");
        let limits = device.capabilities().limits;
        assert!(
            byte_len <= limits.max_buffer_size,
            "material texture generation table ({byte_len} bytes) exceeds device max_buffer_size ({})",
            limits.max_buffer_size
        );
        assert!(
            byte_len <= limits.max_storage_buffer_binding_size,
            "material texture generation table ({byte_len} bytes) exceeds device max_storage_buffer_binding_size ({})",
            limits.max_storage_buffer_binding_size
        );
        let mut views = Vec::with_capacity(capacity as usize);
        let mut samplers = Vec::with_capacity(capacity as usize);
        let mut generations = Vec::with_capacity(capacity as usize);
        for slot in 0..capacity {
            let generation = if slot < heap.high_water() {
                heap.generation_of(slot)
                    .expect("every allocated slot below high-water has a generation")
            } else {
                // The heap stores generations only for reserved or previously
                // allocated slots. A never-used slot must remain the shader's
                // zero invalid sentinel, not inherit generation one.
                0
            };
            generations.push(generation);
            // Start with the correct reserved/default fallback. Resident
            // dynamic slots are overlaid in one pass below; calling
            // `image_at` here would scan the heap map once per slot.
            let fallback = fallbacks.for_slot(slot).unwrap_or(&fallbacks.white);
            views.push(fallback.view);
            samplers.push(fallback.sampler);
        }
        // `image_at` is intentionally an inverse map implemented as a scan for
        // callers that need one lookup. Binding publication touches every slot,
        // so iterate the resident entries once instead of turning a 1,000-slot
        // rebuild into O(capacity * live_images).
        for (slot, image) in heap.iter_slots() {
            if let Some(image) = images.get(image) {
                views[slot as usize] = image.material_view();
                samplers[slot as usize] = image.sampler;
            }
        }
        let byte_len = usize::try_from(byte_len)
            .expect("material texture generation table does not fit host address space");
        let mut bytes = Vec::with_capacity(byte_len);
        for generation in &generations {
            bytes.extend_from_slice(&generation.to_le_bytes());
        }
        let generation_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("prism material texture generation table".into()),
            size: bytes.len() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(generation_buffer, 0, &bytes);
        Self {
            views,
            samplers,
            generations,
            generation_buffer: Some(generation_buffer),
        }
    }

    /// The view per slot, in slot order.
    #[must_use]
    pub fn views(&self) -> &[TextureViewId] {
        &self.views
    }

    /// The sampler per slot, in slot order.
    #[must_use]
    pub fn samplers(&self) -> &[SamplerId] {
        &self.samplers
    }

    /// The number of slots the arrays cover.
    #[must_use]
    pub fn len(&self) -> usize {
        self.views.len()
    }

    /// Whether the arrays are empty (a zero-capacity heap, which cannot exist).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    /// Current generation per slot, in slot order. Never-used dynamic slots are
    /// zero (the shader's invalid/stale sentinel); reserved slots are one.
    #[must_use]
    pub fn generations(&self) -> &[u32] {
        &self.generations
    }

    /// The GPU generation-table buffer, if this value has not been released.
    #[must_use]
    pub const fn generation_buffer(&self) -> Option<BufferId> {
        self.generation_buffer
    }

    /// Releases the owned generation-table buffer. Destroy every bind group
    /// that references this buffer before calling this method; those groups
    /// retain the buffer as a binding dependency until they are destroyed.
    /// Releasing twice is harmless.
    pub fn release(&mut self, device: &dyn RenderDevice) {
        if let Some(buffer) = self.generation_buffer.take() {
            device.destroy_buffer(buffer);
        }
    }
}

/// The material ABI's binding: three storage buffers plus the two bindless
/// arrays every material texture resolves through.
///
/// The bindings mirror what the shading passes read — the header row, the packed
/// parameter block its offset names, its texture rows, and the slot-addressed
/// texture/sampler arrays — so a material's data reaches a shader without the
/// shader knowing which material it is.
pub struct MaterialBindingLayout {
    layout: BindGroupLayoutId,
    /// How many elements the two arrays hold (the slot heap's capacity).
    pub slots: u32,
}

impl MaterialBindingLayout {
    /// Builds the layout against `device`, or `None` when the device cannot bind
    /// descriptor arrays.
    ///
    /// Bindless is a capability, not a given: a backend that cannot index a
    /// texture array dynamically has nothing to bind here, and the caller must
    /// take its non-bindless path rather than build a group the shader cannot
    /// use.
    #[must_use]
    pub fn new(device: &dyn RenderDevice, slots: u32) -> Option<Self> {
        if !device.capabilities().features.contains(Features::BINDLESS) {
            return None;
        }
        let slots =
            bindless_capacity(device.capabilities().limits.max_bindings_per_bind_group)?.min(slots);
        if slots <= super::texture_heap::FIRST_DYNAMIC_SLOT {
            return None;
        }
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prism material".into()),
            entries: Self::entries(slots),
        });
        Some(Self { layout, slots })
    }

    /// The RHI layout id.
    #[must_use]
    pub const fn layout(&self) -> BindGroupLayoutId {
        self.layout
    }

    /// Builds the group from the three ABI buffers, slot arrays, and owned
    /// generation table. `rows` must be the real texture-row buffer; headers are
    /// never a valid substitute.
    #[must_use]
    pub fn create_group(
        &self,
        device: &dyn RenderDevice,
        headers: BufferId,
        parameters: BufferId,
        rows: BufferId,
        slots: &MaterialTextureSlots,
    ) -> BindGroupId {
        let buffer = |buffer: BufferId| BindingResource::Buffer {
            buffer,
            offset: 0,
            size: None,
        };
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("prism material".into()),
            layout: Some(self.layout),
            entries: alloc::vec![
                BindGroupEntry {
                    binding: 0,
                    resource: buffer(headers),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: buffer(parameters),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: buffer(rows),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureViewArray(slots.views().to_vec()),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::SamplerArray(slots.samplers().to_vec()),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: buffer(
                        slots.generation_buffer.expect(
                            "material texture slots must be live when creating a bind group",
                        )
                    ),
                },
            ],
        })
    }

    /// The layout's bindings, so a test or a reflection pass can inspect them
    /// without a device.
    ///
    /// Group layout: `0` headers, `1` parameters, `2` texture rows, `3` texture
    /// array, `4` sampler array, and `9` slot generations. The two arrays carry a
    /// `count`, because an array binding with `count = None` would silently bind
    /// a single resource where the shader indexes dynamically.
    #[must_use]
    pub fn entries(slots: u32) -> alloc::vec::Vec<BindGroupLayoutEntry> {
        let slots = slots.min(super::texture_heap::BINDLESS_ARRAY_CAPACITY_CEILING);
        alloc::vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::TextureArray {
                    sample_type: TextureSampleType::Float,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: Some(slots),
            },
            BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::SamplerArray(SamplerBindingType::Filtering),
                count: Some(slots),
            },
            BindGroupLayoutEntry {
                binding: 9,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ]
    }
}
