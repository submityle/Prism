//! Unit tests for the null backend.
//!
//! These run on any host: the backend needs no GPU, and the fake window reports
//! its handle ABI as unavailable (the null surface never inspects it). The
//! tests cover the full bring-up chain, the resource create/destroy lifecycle
//! including generational slot recycling, and one configure → acquire → present
//! cycle.

use alloc::sync::Arc;

use prism_render_driver as rhi;
use rhi::{
    Adapter, Backend, BufferDescriptor, BufferUsages, DeviceDescriptor, DeviceType, Extent3d,
    ImageDataLayout, Instance, PipelineBinaryCacheBlob, PipelineBinaryCacheError,
    PipelineBinaryCacheIdentity, PresentMode, RenderDevice, RenderQueue, RequestAdapterOptions,
    Surface, SurfaceConfig, SurfaceError, TextureDescriptor, TextureFormat, TextureUsages,
    TextureWrite,
};

use crate::{NullDevice, NullInstance, NullQueue};

/// A window handle stub that reports the handle ABI as unavailable.
///
/// The null surface accepts any handle and never reads it, so an unavailable
/// handle is a valid stand-in for a real window in a headless test.
struct FakeWindow;

#[test]
fn configured_instance_preserves_the_baseline_and_device_request_contract() {
    let baseline = NullInstance::default()
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    assert_eq!(baseline.capabilities().features, rhi::Features::NONE);
    assert_eq!(baseline.capabilities().limits, rhi::Limits::baseline());

    let instance = NullInstance::with_capabilities(rhi::DeviceCapabilities {
        backend: Backend::Metal,
        features: rhi::Features::INDIRECT_DRAW,
        limits: rhi::Limits::desktop(),
    });
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    assert_eq!(adapter.info().backend, Backend::Noop);
    assert_eq!(adapter.capabilities().backend, Backend::Noop);
    assert_eq!(
        instance.enumerate_adapters()[0].capabilities(),
        adapter.capabilities()
    );
    let descriptor = DeviceDescriptor {
        required_features: rhi::Features::INDIRECT_DRAW,
        required_limits: rhi::Limits::desktop(),
        ..DeviceDescriptor::default()
    };
    let (device, _) = instance.create_device(&adapter, &descriptor).unwrap();
    assert_eq!(device.capabilities(), adapter.capabilities());
    assert!(NullInstance::new()
        .create_device(&baseline, &descriptor)
        .is_err());
    let unsupported = DeviceDescriptor {
        required_features: rhi::Features::RAY_TRACING,
        ..descriptor.clone()
    };
    assert!(instance.create_device(&adapter, &unsupported).is_err());
    let oversized = DeviceDescriptor {
        required_limits: rhi::Limits {
            max_storage_buffers_per_shader_stage: adapter
                .capabilities()
                .limits
                .max_storage_buffers_per_shader_stage
                + 1,
            ..descriptor.required_limits
        },
        ..descriptor
    };
    assert!(instance.create_device(&adapter, &oversized).is_err());
}

#[test]
fn null_backend_never_fabricates_pipeline_binary_data() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, _) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let identity = PipelineBinaryCacheIdentity::new(Backend::Noop, 0, 0, 1, [7; 32]);

    assert_eq!(
        device.pipeline_binary_cache_identity([7; 32]),
        None,
        "null has no native cache identity"
    );
    assert_eq!(
        device.initialize_pipeline_binary_cache(&identity),
        Err(PipelineBinaryCacheError::Unsupported)
    );
    assert_eq!(
        device.import_pipeline_binary_cache(
            &identity,
            &PipelineBinaryCacheBlob::new(identity, vec![1, 2, 3]),
        ),
        Err(PipelineBinaryCacheError::Unsupported)
    );
    assert_eq!(
        device.export_pipeline_binary_cache([7; 32]),
        Err(PipelineBinaryCacheError::Unsupported)
    );
}

impl raw_window_handle::HasWindowHandle for FakeWindow {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        Err(raw_window_handle::HandleError::Unavailable)
    }
}

impl raw_window_handle::HasDisplayHandle for FakeWindow {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        Err(raw_window_handle::HandleError::Unavailable)
    }
}

#[test]
fn instance_brings_up_null_device_and_recycles_slots() {
    let instance = NullInstance::new();

    let adapters = instance.enumerate_adapters();
    assert_eq!(
        adapters.len(),
        1,
        "the null instance exposes exactly one adapter"
    );

    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("the null instance always has an adapter");
    assert_eq!(adapter.info().backend, Backend::Noop);
    assert_eq!(adapter.info().device_type, DeviceType::Cpu);

    let (device, queue): (NullDevice, NullQueue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null adapter accepts the default device request");

    assert_eq!(device.capabilities().backend, Backend::Noop);
    assert_eq!(device.live_resource_count(), 0);

    let buffer = device.create_buffer(&BufferDescriptor::new(
        256,
        BufferUsages::UNIFORM.union(BufferUsages::COPY_DST),
    ));
    let texture = device.create_texture(&TextureDescriptor::new_2d(
        Extent3d::new_2d(64, 64),
        TextureFormat::Rgba8Unorm,
        TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_DST),
    ));
    assert_eq!(device.live_resource_count(), 2);

    // The null queue accepts uploads and submissions as no-ops.
    queue.write_buffer(buffer, 0, &[0u8; 16]);
    queue.write_texture(
        TextureWrite {
            texture,
            mip_level: 0,
            origin: [0, 0, 0],
            size: Extent3d::new_2d(64, 64),
        },
        &[0u8; 64 * 64 * 4],
        ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(64 * 4),
            rows_per_image: Some(64),
        },
    );
    queue.submit(&[]);

    device.destroy_buffer(buffer);
    assert_eq!(device.live_resource_count(), 1);

    // Re-creating a buffer reuses the freed slot with a bumped generation, so
    // the destroyed id can never alias the new resource.
    let recycled = device.create_buffer(&BufferDescriptor::new(16, BufferUsages::COPY_SRC));
    assert_eq!(recycled.index(), buffer.index(), "the freed slot is reused");
    assert_ne!(
        recycled.generation(),
        buffer.generation(),
        "the generation bumps on reuse"
    );
    assert_eq!(device.live_resource_count(), 2);

    device.destroy_texture(texture);
    assert_eq!(device.live_resource_count(), 1);

    // Destroying an already-freed id is a safe no-op.
    device.destroy_buffer(buffer);
    assert_eq!(device.live_resource_count(), 1);
}

#[test]
fn rgba32uint_texture_and_explicit_view_recycle_ids() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, _queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let descriptor = TextureDescriptor::new_2d(
        Extent3d::new_2d(3, 2),
        TextureFormat::Rgba32Uint,
        TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::STORAGE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST,
    );
    let texture = device.create_texture(&descriptor);
    let view_descriptor = rhi::TextureViewDescriptor {
        format: Some(TextureFormat::Rgba32Uint),
        ..Default::default()
    };
    let view = device.create_texture_view(texture, &view_descriptor);
    assert_eq!(device.live_resource_count(), 2);
    device.destroy_texture_view(view);
    device.destroy_texture(texture);
    assert_eq!(device.live_resource_count(), 0);

    // Null validates only resource-table lifecycle, not GPU data semantics.
    let next_texture = device.create_texture(&descriptor);
    let next_view = device.create_texture_view(next_texture, &view_descriptor);
    assert_eq!(next_texture.index(), texture.index());
    assert_ne!(next_texture.generation(), texture.generation());
    assert_eq!(next_view.index(), view.index());
    assert_ne!(next_view.generation(), view.generation());
    device.destroy_texture_view(view);
    device.destroy_texture(texture);
    assert_eq!(device.live_resource_count(), 2);
    device.destroy_texture_view(next_view);
    device.destroy_texture(next_texture);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn surface_configure_acquire_present_cycle() {
    let instance = NullInstance::new();
    let window = Arc::new(FakeWindow);
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("the null instance always has an adapter");
    let (device, queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null adapter accepts the default device request");
    let mut surface = instance
        .create_surface(Arc::clone(&window), &device, &queue)
        .expect("the null surface is always creatable");

    let caps = surface.capabilities();
    assert!(caps.formats.contains(&TextureFormat::Rgba8Unorm));
    assert!(caps.present_modes.contains(&PresentMode::Fifo));

    // Acquiring before configuration has no swapchain to hand out.
    assert!(matches!(surface.acquire(), Err(SurfaceError::Outdated)));

    let config = SurfaceConfig::new(TextureFormat::Rgba8Unorm, 1280, 720);
    surface.configure(&config).expect("configure");
    assert_eq!(surface.size(), Extent3d::new_2d(1280, 720));

    let frame = surface.acquire().expect("frame");
    assert!(!surface.is_suboptimal(&frame));
    let image = surface.image(&frame);
    assert_eq!(image.format, TextureFormat::Rgba8Unorm);
    assert_eq!(image.size, Extent3d::new_2d(1280, 720));
    assert_eq!(
        device.live_resource_count(),
        2,
        "the frame mints a texture and a view on the device"
    );

    surface.present(frame).expect("present");
    assert_eq!(
        device.live_resource_count(),
        0,
        "present releases the swapchain image"
    );

    // A configuration the surface cannot satisfy is rejected.
    let unsupported = SurfaceConfig {
        format: TextureFormat::R32Float,
        ..config
    };
    assert!(matches!(
        surface.configure(&unsupported),
        Err(SurfaceError::Unsupported)
    ));
}
