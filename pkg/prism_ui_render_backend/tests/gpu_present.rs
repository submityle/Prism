//! Real-device surface-style raster tests. Readback exists only in this test.
#![cfg(feature = "gpu")]

use std::sync::OnceLock;
use std::time::Duration;

use prism_ui_layout::{Point, Rect, Size};
use prism_ui_render_backend::{
    rasterize, DrawCommand, DrawList, Framebuffer, GlyphCmd, GpuPresentError, GpuPresenter,
    LayerCmd, RectCmd, ShadowCmd,
};
use prism_ui_style::Color;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
// R8 output quantization, half-float accumulation and hardware atlas filtering.
// Straight RGB is compared wherever either RGBA8 alpha is nonzero; hidden RGB
// below the R8 alpha rounding threshold is undefined for visual parity. Always
// compare premultiplied RGB too, so no visible error is masked by this rule.
const TOLERANCE: f32 = 3.0 / 255.0;

struct Gpu {
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

struct Readback {
    width: u32,
    height: u32,
    pixels: Vec<[f32; 4]>,
}

impl Readback {
    fn pixel(&self, x: u32, y: u32) -> [f32; 4] {
        self.pixels[(y * self.width + x) as usize]
    }
}

fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = futures_lite::future::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .ok()?;
        eprintln!("Loom presenter parity adapter: {:?}", adapter.get_info());
        let (device, queue) =
            futures_lite::future::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok()?;
        Some(Gpu {
            _instance: instance,
            device,
            queue,
        })
    });
    if gpu.is_none() {
        assert!(std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "PRISM_REQUIRE_GPU is set, but Loom presenter tests could not acquire an adapter/device");
        eprintln!(
            "Loom presenter test skipped: no usable GPU (set PRISM_REQUIRE_GPU=1 to require one)"
        );
    }
    gpu.as_ref()
}

fn rect(x: f32, y: f32, width: f32, height: f32) -> Rect {
    Rect::new(Point::new(x, y), Size::new(width, height))
}

fn box_cmd(x: f32, y: f32, w: f32, h: f32, color: Color) -> RectCmd {
    RectCmd {
        rect: rect(x, y, w, h),
        fill: Some(color),
        radius: 0.0,
        border_width: 0.0,
        border_color: None,
        opacity: 1.0,
    }
}

fn target(gpu: &Gpu, width: u32, height: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Loom presenter parity offscreen"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn readback(
    gpu: &Gpu,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
) -> wgpu::Buffer {
    let padded_row = (texture.width() * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Loom parity test-only readback"),
        size: u64::from(padded_row) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(texture.height()),
            },
        },
        texture.size(),
    );
    buffer
}

fn map_frame(gpu: &Gpu, buffer: &wgpu::Buffer, width: u32, height: u32) -> Readback {
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    buffer.map_async(wgpu::MapMode::Read, .., move |result| {
        send.send(result).expect("map callback receiver");
    });
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(30)),
        })
        .expect("GPU poll");
    receive
        .recv_timeout(Duration::from_secs(30))
        .expect("map callback")
        .expect("map result");
    let data = buffer.get_mapped_range(..).expect("mapped test buffer");
    let padded_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for row in data.chunks_exact(padded_row as usize).take(height as usize) {
        for pixel in row[..width as usize * 4].chunks_exact(4) {
            pixels.push([
                pixel[0] as f32 / 255.0,
                pixel[1] as f32 / 255.0,
                pixel[2] as f32 / 255.0,
                pixel[3] as f32 / 255.0,
            ]);
        }
    }
    drop(data);
    buffer.unmap();
    Readback {
        width,
        height,
        pixels,
    }
}

fn render(
    gpu: &Gpu,
    presenter: &GpuPresenter,
    texture: &wgpu::Texture,
    clear: Option<wgpu::Color>,
) -> Readback {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let validation = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    presenter
        .encode(&mut encoder, &view, clear)
        .expect("encode GPU presenter");
    let buffer = readback(gpu, &mut encoder, texture);
    gpu.queue.submit([encoder.finish()]);
    let frame = map_frame(gpu, &buffer, texture.width(), texture.height());
    assert!(
        futures_lite::future::block_on(validation.pop()).is_none(),
        "GPU validation error"
    );
    frame
}

fn assert_parity(cpu: &Framebuffer, gpu: &Readback) {
    assert_eq!((cpu.width(), cpu.height()), (gpu.width, gpu.height));
    let mut worst = (0, 0, [0.0; 4], [0.0; 4], 0.0f32);
    for y in 0..cpu.height() {
        for x in 0..cpu.width() {
            let a = cpu.pixel(x, y);
            let b = gpu.pixel(x, y);
            assert!(a.into_iter().chain(b).all(f32::is_finite));
            let mut d = (a[3] - b[3]).abs();
            for channel in 0..3 {
                d = d.max((a[channel] * a[3] - b[channel] * b[3]).abs());
                if a[3] >= 0.5 / 255.0 || b[3] > 0.0 {
                    d = d.max((a[channel] - b[channel]).abs());
                }
            }
            if d > worst.4 {
                worst = (x, y, a, b, d);
            }
        }
    }
    assert!(
        worst.4 <= TOLERANCE,
        "GPU present/CPU parity > {TOLERANCE}; worst {worst:?}"
    );
    eprintln!(
        "Loom presenter CPU/RGBA8 maximum channel error: {}",
        worst.4
    );
}

fn parity(list: &DrawList, width: u32, height: u32) {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut presenter =
        GpuPresenter::new(&gpu.device, &gpu.queue, FORMAT, 1024).expect("presenter creation");
    presenter
        .prepare(&gpu.device, &gpu.queue, list, width, height)
        .expect("prepare");
    let texture = target(gpu, width, height, FORMAT);
    let actual = render(gpu, &presenter, &texture, Some(wgpu::Color::TRANSPARENT));
    assert_parity(&rasterize(list, width, height), &actual);
}

#[test]
fn rounded_fill_border_shadow_expansion_and_paint_order_parity() {
    let mut list = DrawList::new();
    list.push_shadow(ShadowCmd {
        rect: rect(24.25, 20.0, 24.0, 21.5),
        radius: 7.0,
        blur: 12.0,
        offset: Point::new(-7.0, 6.0),
        color: Color::rgba(0.25, 0.12, 0.4, 0.7),
        opacity: 0.8,
    });
    let mut first = box_cmd(23.25, 19.5, 26.0, 22.0, Color::rgba(0.9, 0.15, 0.08, 0.6));
    first.radius = 6.0;
    first.border_width = 2.25;
    first.border_color = Some(Color::rgba(0.1, 0.6, 0.9, 0.65));
    list.push_rect(first);
    list.push_rect(RectCmd {
        fill: None,
        rect: rect(32.0, 14.0, 24.5, 32.0),
        ..first
    });
    list.push_rect(box_cmd(
        41.0,
        23.0,
        13.5,
        12.25,
        Color::rgba(0.1, 0.9, 0.25, 0.4),
    ));
    // Hard-edged, shifted shadow exercises the blur==0 branch.
    list.push_shadow(ShadowCmd {
        rect: rect(60.0, 5.0, 10.0, 8.0),
        radius: 2.0,
        blur: 0.0,
        offset: Point::new(2.0, -1.0),
        color: Color::rgba(0.9, 0.3, 0.1, 0.5),
        opacity: 1.0,
    });
    parity(&list, 83, 67);
}

#[test]
fn nested_opacity_inclusive_clip_and_disjoint_clip_parity() {
    let mut list = DrawList::new();
    list.push(DrawCommand::PushLayer(LayerCmd {
        bounds: rect(6.5, 5.5, 50.0, 39.0),
        opacity: 0.75,
    }));
    list.push(DrawCommand::PushLayer(LayerCmd {
        bounds: rect(10.5, 9.5, 26.0, 24.0),
        opacity: 0.5,
    }));
    list.push_rect(RectCmd {
        radius: 5.0,
        border_width: 3.0,
        border_color: Some(Color::rgba(0.9, 0.1, 0.3, 0.7)),
        ..box_cmd(2.25, 1.75, 55.0, 44.0, Color::rgba(0.2, 0.8, 0.5, 0.85))
    });
    list.push(DrawCommand::PushLayer(LayerCmd {
        bounds: rect(60.0, 50.0, 10.0, 10.0),
        opacity: 1.0,
    }));
    list.push_rect(box_cmd(
        0.0,
        0.0,
        80.0,
        70.0,
        Color::rgba(1.0, 0.0, 0.0, 1.0),
    ));
    list.push(DrawCommand::PopLayer);
    list.push(DrawCommand::PopLayer);
    list.push(DrawCommand::PopLayer);
    parity(&list, 81, 71);
}

#[test]
fn sdf_glyphs_empty_run_and_clipped_text_parity() {
    let mut list = DrawList::new();
    list.push_rect(box_cmd(
        0.0,
        0.0,
        193.0,
        91.0,
        Color::rgba(0.06, 0.09, 0.13, 1.0),
    ));
    for (y, size, text) in [
        (2.0, 12.0, "Loom winit"),
        (23.0, 19.0, "GPU: Aa09!?"),
        (53.0, 31.0, "UI"),
    ] {
        let text = list.intern(text);
        list.push(DrawCommand::Glyph(GlyphCmd {
            rect: rect(1.25, y, 180.0, 29.0),
            color: Color::rgba(0.8, 0.9, 1.0, 0.85),
            size,
            opacity: 0.8,
            text,
        }));
    }
    list.push(DrawCommand::PushLayer(LayerCmd {
        bounds: rect(100.5, 57.5, 40.0, 26.0),
        opacity: 0.65,
    }));
    let text = list.intern("Clipped");
    list.push(DrawCommand::Glyph(GlyphCmd {
        rect: rect(87.0, 54.0, 95.0, 33.0),
        color: Color::rgba(1.0, 0.8, 0.3, 1.0),
        size: 25.0,
        opacity: 1.0,
        text,
    }));
    list.push(DrawCommand::PopLayer);
    list.push(DrawCommand::Glyph(GlyphCmd {
        rect: rect(185.25, 2.0, 5.0, 8.0),
        color: Color::rgba(0.9, 0.3, 0.2, 0.7),
        size: 12.0,
        opacity: 0.8,
        text: Default::default(),
    }));
    parity(&list, 193, 91);
}

#[test]
fn translucent_glyphs_and_many_overlapping_primitives_parity() {
    let mut list = DrawList::new();
    for i in 0..80 {
        let f = i as f32;
        list.push_rect(RectCmd {
            radius: f % 7.0,
            ..box_cmd(
                8.0 + f * 0.11,
                7.0 + f * 0.07,
                39.0,
                27.0,
                Color::rgba((f % 9.0) / 9.0, 0.3, 0.85, 0.025),
            )
        });
    }
    let text = list.intern("Aa09");
    list.push(DrawCommand::Glyph(GlyphCmd {
        rect: rect(3.0, 35.0, 58.0, 25.0),
        color: Color::rgba(0.8, 0.5, 0.2, 0.75),
        size: 20.0,
        opacity: 0.8,
        text,
    }));
    parity(&list, 67, 65);
}

#[test]
fn retained_buffer_dirty_growth_resize_and_empty_frame() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut presenter = GpuPresenter::new(&gpu.device, &gpu.queue, FORMAT, 100).expect("presenter");
    let mut list = DrawList::new();
    for _ in 0..65 {
        list.push_rect(box_cmd(3.0, 4.0, 8.0, 9.0, Color::rgba(0.2, 0.4, 0.8, 0.1)));
    }
    presenter
        .prepare(&gpu.device, &gpu.queue, &list, 19, 23)
        .expect("grow");
    assert_eq!(presenter.primitive_count(), 65);
    assert_eq!(presenter.primitive_capacity(), 100);
    let uploads = presenter.primitive_uploads();
    presenter
        .prepare(&gpu.device, &gpu.queue, &list, 19, 23)
        .expect("unchanged");
    assert_eq!(presenter.primitive_uploads(), uploads);
    let texture = target(gpu, 19, 23, FORMAT);
    assert_parity(
        &rasterize(&list, 19, 23),
        &render(gpu, &presenter, &texture, Some(wgpu::Color::TRANSPARENT)),
    );
    presenter
        .prepare(&gpu.device, &gpu.queue, &list, 27, 31)
        .expect("resize");
    assert_eq!(presenter.primitive_capacity(), 100);
    let texture = target(gpu, 27, 31, FORMAT);
    assert_parity(
        &rasterize(&list, 27, 31),
        &render(gpu, &presenter, &texture, Some(wgpu::Color::TRANSPARENT)),
    );
    presenter
        .prepare(&gpu.device, &gpu.queue, &DrawList::new(), 27, 31)
        .expect("empty");
    assert_eq!(presenter.primitive_count(), 0);
    let actual = render(gpu, &presenter, &texture, Some(wgpu::Color::TRANSPARENT));
    assert_parity(&rasterize(&DrawList::new(), 27, 31), &actual);
    presenter
        .prepare(&gpu.device, &gpu.queue, &list, 27, 31)
        .expect("restore");
    assert!(presenter.primitive_uploads() > uploads);
}

#[test]
fn clear_straight_alpha_and_load_over_opaque_target() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut presenter = GpuPresenter::new(&gpu.device, &gpu.queue, FORMAT, 8).expect("presenter");
    let list = DrawList::new();
    presenter
        .prepare(&gpu.device, &gpu.queue, &list, 17, 19)
        .expect("empty");
    let texture = target(gpu, 17, 19, FORMAT);
    let clear = wgpu::Color {
        r: 0.2,
        g: 0.4,
        b: 0.7,
        a: 0.35,
    };
    let actual = render(gpu, &presenter, &texture, Some(clear));
    for (a, b) in actual.pixel(4, 3).into_iter().zip([0.2, 0.4, 0.7, 0.35]) {
        assert!((a - b).abs() < TOLERANCE);
    }
    let mut base = DrawList::new();
    base.push_rect(box_cmd(
        0.0,
        0.0,
        17.0,
        19.0,
        Color::rgba(0.1, 0.3, 0.7, 1.0),
    ));
    presenter
        .prepare(&gpu.device, &gpu.queue, &base, 17, 19)
        .expect("base");
    render(gpu, &presenter, &texture, Some(wgpu::Color::TRANSPARENT));
    let mut overlay = DrawList::new();
    overlay.push_rect(box_cmd(
        2.25,
        3.5,
        9.0,
        11.0,
        Color::rgba(0.9, 0.1, 0.2, 0.45),
    ));
    presenter
        .prepare(&gpu.device, &gpu.queue, &overlay, 17, 19)
        .expect("overlay");
    let actual = render(gpu, &presenter, &texture, None);
    base.push_rect(box_cmd(
        2.25,
        3.5,
        9.0,
        11.0,
        Color::rgba(0.9, 0.1, 0.2, 0.45),
    ));
    assert_parity(&rasterize(&base, 17, 19), &actual);
}

#[test]
fn budgets_invalid_inputs_and_failed_prepare_preserve_frame() {
    let Some(gpu) = gpu() else {
        return;
    };
    assert!(matches!(
        GpuPresenter::new(&gpu.device, &gpu.queue, FORMAT, 0),
        Err(GpuPresentError::InvalidBudget)
    ));
    assert!(matches!(
        GpuPresenter::new(&gpu.device, &gpu.queue, FORMAT, usize::MAX),
        Err(GpuPresentError::InvalidBudget)
    ));
    let limits = gpu.device.limits();
    let max_bytes = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size));
    assert!(matches!(
        GpuPresenter::new(
            &gpu.device,
            &gpu.queue,
            FORMAT,
            (max_bytes / 128) as usize + 1
        ),
        Err(GpuPresentError::BufferLimitExceeded { .. })
    ));
    assert!(matches!(
        GpuPresenter::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Depth32Float,
            4
        ),
        Err(GpuPresentError::UnsupportedFormat(_))
    ));
    let mut presenter = GpuPresenter::new(&gpu.device, &gpu.queue, FORMAT, 2).expect("presenter");
    let texture = target(gpu, 23, 21, FORMAT);
    let view = texture.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    assert!(matches!(
        presenter.encode(&mut encoder, &view, None),
        Err(GpuPresentError::NotPrepared)
    ));
    let mut valid = DrawList::new();
    let cmd = box_cmd(1.0, 2.0, 8.0, 9.0, Color::rgba(0.9, 0.3, 0.1, 0.6));
    valid.push_rect(cmd);
    presenter
        .prepare(&gpu.device, &gpu.queue, &valid, 23, 21)
        .expect("valid");
    assert!(matches!(
        presenter.prepare(&gpu.device, &gpu.queue, &valid, 0, 21),
        Err(GpuPresentError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        presenter.prepare(&gpu.device, &gpu.queue, &valid, u32::MAX, u32::MAX),
        Err(GpuPresentError::InvalidDimensions { .. })
    ));
    let max = limits.max_texture_dimension_2d;
    assert!(
        presenter
            .prepare(&gpu.device, &gpu.queue, &valid, max, max)
            .is_err(),
        "largest viewport must exceed attachment budget"
    );
    let mut too_many = valid.clone();
    too_many.push_rect(cmd);
    too_many.push_rect(cmd);
    assert!(matches!(
        presenter.prepare(&gpu.device, &gpu.queue, &too_many, 23, 21),
        Err(GpuPresentError::PrimitiveBudgetExceeded { .. })
    ));
    let mut text = DrawList::new();
    let run = text.intern("A B C");
    text.push(DrawCommand::Glyph(GlyphCmd {
        rect: cmd.rect,
        color: cmd.fill.expect("fill"),
        size: 16.0,
        opacity: 1.0,
        text: run,
    }));
    assert!(matches!(
        presenter.prepare(&gpu.device, &gpu.queue, &text, 23, 21),
        Err(GpuPresentError::PrimitiveBudgetExceeded { .. })
    ));
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e30] {
        let mut invalid = DrawList::new();
        invalid.push_rect(RectCmd {
            radius: value,
            ..cmd
        });
        assert!(matches!(
            presenter.prepare(&gpu.device, &gpu.queue, &invalid, 23, 21),
            Err(GpuPresentError::InvalidInput { .. })
        ));
    }
    let mut invalid = DrawList::new();
    invalid.push_rect(RectCmd {
        opacity: f32::NAN,
        ..cmd
    });
    assert!(matches!(
        presenter.prepare(&gpu.device, &gpu.queue, &invalid, 23, 21),
        Err(GpuPresentError::InvalidInput { .. })
    ));
    let mut invalid = DrawList::new();
    invalid.push(DrawCommand::PopLayer);
    assert!(matches!(
        presenter.prepare(&gpu.device, &gpu.queue, &invalid, 23, 21),
        Err(GpuPresentError::InvalidLayers)
    ));
    let mismatch = target(gpu, 24, 21, FORMAT).create_view(&Default::default());
    assert!(matches!(
        presenter.encode(&mut encoder, &mismatch, None),
        Err(GpuPresentError::TargetMismatch)
    ));
    let mismatch =
        target(gpu, 23, 21, wgpu::TextureFormat::Bgra8Unorm).create_view(&Default::default());
    assert!(matches!(
        presenter.encode(&mut encoder, &mismatch, None),
        Err(GpuPresentError::TargetMismatch)
    ));
    assert!(matches!(
        presenter.encode(
            &mut encoder,
            &view,
            Some(wgpu::Color {
                r: f64::NAN,
                ..wgpu::Color::BLACK
            })
        ),
        Err(GpuPresentError::InvalidClearColor)
    ));
    assert_eq!(presenter.primitive_count(), 1);
    assert_parity(
        &rasterize(&valid, 23, 21),
        &render(gpu, &presenter, &texture, Some(wgpu::Color::TRANSPARENT)),
    );
}

#[test]
fn host_scaled_physical_geometry_at_fractional_and_double_dpi_parity() {
    for scale in [1.25, 2.0] {
        let physical = |x, y, w, h| rect(x * scale, y * scale, w * scale, h * scale);
        let mut list = DrawList::new();
        list.push(DrawCommand::PushLayer(LayerCmd {
            bounds: physical(3.0, 2.0, 48.0, 35.0),
            opacity: 0.8,
        }));
        list.push_shadow(ShadowCmd {
            rect: physical(8.0, 5.0, 29.0, 24.0),
            radius: 5.0 * scale,
            blur: 4.0 * scale,
            offset: Point::new(2.0 * scale, 3.0 * scale),
            color: Color::rgba(0.1, 0.2, 0.5, 0.6),
            opacity: 0.9,
        });
        list.push_rect(RectCmd {
            rect: physical(8.0, 5.0, 29.0, 24.0),
            radius: 5.0 * scale,
            border_width: 1.25 * scale,
            border_color: Some(Color::rgba(0.2, 0.8, 0.3, 0.75)),
            ..box_cmd(0.0, 0.0, 0.0, 0.0, Color::rgba(0.6, 0.3, 0.2, 0.7))
        });
        let text = list.intern("Dpi 2x");
        list.push(DrawCommand::Glyph(GlyphCmd {
            rect: physical(6.0, 8.0, 43.0, 20.0),
            size: 15.0 * scale,
            color: Color::rgba(0.8, 0.7, 0.2, 0.8),
            opacity: 0.9,
            text,
        }));
        list.push(DrawCommand::PopLayer);
        parity(&list, (56.0 * scale) as u32, (42.0 * scale) as u32);
    }
}

#[test]
fn surface_formats_compile_and_srgb_resolve_encodes_linear_colors() {
    let Some(gpu) = gpu() else {
        return;
    };
    for format in [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgb10a2Unorm,
        wgpu::TextureFormat::Rgba16Float,
    ] {
        GpuPresenter::new(&gpu.device, &gpu.queue, format, 8).expect("surface pipeline");
    }
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut presenter =
        GpuPresenter::new(&gpu.device, &gpu.queue, format, 8).expect("sRGB presenter");
    let mut list = DrawList::new();
    list.push_rect(box_cmd(0.0, 0.0, 9.0, 7.0, Color::rgba(0.1, 0.3, 0.7, 1.0)));
    presenter
        .prepare(&gpu.device, &gpu.queue, &list, 9, 7)
        .expect("prepare");
    let actual = render(
        gpu,
        &presenter,
        &target(gpu, 9, 7, format),
        Some(wgpu::Color::TRANSPARENT),
    );
    let linear_to_srgb = |v: f32| {
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    for (actual, expected) in actual.pixel(4, 3).into_iter().zip([
        linear_to_srgb(0.1),
        linear_to_srgb(0.3),
        linear_to_srgb(0.7),
        1.0,
    ]) {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "sRGB resolve {actual} != {expected}"
        );
    }
}
