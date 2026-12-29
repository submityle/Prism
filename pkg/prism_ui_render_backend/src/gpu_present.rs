//! Bounded, retained GPU presentation of Loom draw lists into a caller's surface.
//!
//! Each primitive is one bounded quad, in paint order. A reusable linear
//! premultiplied RGBA16F attachment preserves translucent fill/border ordering;
//! a fullscreen GPU resolve restores the CPU reference's straight-alpha output.
//! Neither preparation nor encoding maps or reads back a pixel buffer.

use alloc::vec::Vec;
use core::fmt;

use prism_ui_layout::Rect;
use prism_ui_style::Color;
use wgpu::{Device, Queue};

use crate::draw::{DrawCommand, DrawList};
use crate::gpu::{build_atlas_texture, encode_prims, PRIM_STRIDE};

const PRIM_BYTES: u64 = (PRIM_STRIDE * size_of::<f32>()) as u64;
const ACCUMULATION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// At most 256 MiB for the reusable accumulation attachment (including 8K UHD).
const MAX_ACCUMULATION_BYTES: u64 = 256 * 1024 * 1024;
const MAX_LAYER_DEPTH: usize = 256;
// Keeps squared SDF distances, glyph layout and expansion arithmetic finite.
const MAX_COORDINATE: f32 = 1.0e12;

/// A rejected presentation configuration, draw list, or target.
#[derive(Debug)]
pub enum GpuPresentError {
    /// The primitive budget must be nonzero and representable by a GPU draw.
    InvalidBudget,
    /// The configured primitive buffer exceeds the device's allocation/binding limit.
    BufferLimitExceeded {
        /// Requested primitive buffer bytes.
        requested_bytes: u64,
        /// Maximum buffer bytes available to this presenter.
        limit_bytes: u64,
    },
    /// The draw list's expanded primitive reservation exceeds its configured budget.
    PrimitiveBudgetExceeded {
        /// Required reservation (text reserves one primitive per character).
        required: usize,
        /// Configured maximum primitive count.
        limit: usize,
    },
    /// Zero, unsupported, or over-device-limit viewport extent.
    InvalidDimensions {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
        /// Device's maximum 2D texture dimension.
        max_dimension: u32,
    },
    /// The viewport exceeds the presenter's independent attachment memory budget.
    AttachmentBudgetExceeded {
        /// Requested RGBA16F bytes.
        requested_bytes: u64,
        /// Maximum retained RGBA16F bytes.
        limit_bytes: u64,
    },
    /// A draw command has nonfinite, out-of-range, or invalid geometry/color.
    InvalidInput {
        /// Zero-based command index.
        command: usize,
        /// Rejected field or derived value.
        field: &'static str,
    },
    /// A layer push/pop is unbalanced or nesting exceeds 256 layers.
    InvalidLayers,
    /// Device limits cannot support the vertex/fragment storage and atlas bindings.
    UnsupportedDevice,
    /// Only RGBA/BGRA8 (linear or sRGB), RGB10A2 and RGBA16F targets are supported.
    UnsupportedFormat(wgpu::TextureFormat),
    /// Preparation must use the exact device/queue pair supplied at construction.
    DeviceMismatch,
    /// A successful preparation is required before encoding.
    NotPrepared,
    /// The full-resolution target is not a compatible single-sample 2D attachment.
    TargetMismatch,
    /// The clear color must have finite, normalized linear RGBA components.
    InvalidClearColor,
    /// Resource or pipeline creation failed validation or allocation.
    Gpu(wgpu::Error),
}

impl fmt::Display for GpuPresentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget => write!(f, "primitive budget must be in 1..=u32::MAX"),
            Self::BufferLimitExceeded {
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "primitive buffer needs {requested_bytes} bytes, device limit is {limit_bytes}"
            ),
            Self::PrimitiveBudgetExceeded { required, limit } => write!(
                f,
                "draw list reserves {required} primitives, budget is {limit}"
            ),
            Self::InvalidDimensions {
                width,
                height,
                max_dimension,
            } => write!(
                f,
                "invalid viewport {width}x{height}, maximum dimension is {max_dimension}"
            ),
            Self::AttachmentBudgetExceeded {
                requested_bytes,
                limit_bytes,
            } => {
                write!(f,
                "presentation attachment needs {requested_bytes} bytes, budget is {limit_bytes}")
            }
            Self::InvalidInput { command, field } => {
                write!(f, "invalid draw command {command}: {field}")
            }
            Self::InvalidLayers => write!(f, "unbalanced or excessively nested draw layers"),
            Self::UnsupportedDevice => write!(f, "device lacks Loom presentation binding limits"),
            Self::UnsupportedFormat(format) => {
                write!(f, "unsupported presentation format {format:?}")
            }
            Self::DeviceMismatch => write!(
                f,
                "presentation device or queue changed; recreate presenter"
            ),
            Self::NotPrepared => write!(f, "prepare the presenter before encoding"),
            Self::TargetMismatch => write!(
                f,
                "target format, extent, samples, dimension or usage mismatch"
            ),
            Self::InvalidClearColor => write!(f, "clear color must be finite linear RGBA in 0..=1"),
            Self::Gpu(error) => write!(f, "GPU presentation resource creation failed: {error}"),
        }
    }
}

impl std::error::Error for GpuPresentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gpu(error) => Some(error),
            _ => None,
        }
    }
}

struct Attachment {
    view: wgpu::TextureView,
    resolve_bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

/// A reusable surface presenter; owns no window, surface, submission or CPU pixels.
///
/// Call `prepare` when the draw list or physical viewport changes, then `encode`
/// for each acquired surface. Submit that encoder before preparing another frame:
/// queue writes update the retained buffers, not snapshots in unsubmitted encoders.
/// Recreate this object when the device or surface format changes.
///
/// All geometry and viewport dimensions are physical device pixels. The host
/// must convert logical layout coordinates before `prepare`, including radius,
/// stroke, shadow blur/offset, glyph size and layer bounds. DPI changes require
/// rebuilding that physical draw list and preparing it at the new surface size;
/// this API deliberately does not infer a scale factor from viewport dimensions.
pub struct GpuPresenter {
    device: Device,
    queue: Queue,
    format: wgpu::TextureFormat,
    max_primitives: usize,
    primitive_capacity: usize,
    primitives: wgpu::Buffer,
    dimensions: wgpu::Buffer,
    primitive_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    primitive_bind_group: wgpu::BindGroup,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    raster_pipeline: wgpu::RenderPipeline,
    straight_pipeline: wgpu::RenderPipeline,
    over_pipeline: wgpu::RenderPipeline,
    attachment: Option<Attachment>,
    uploaded: Vec<f32>,
    primitive_count: u32,
    primitive_uploads: u64,
}

impl GpuPresenter {
    /// Creates a presenter using a matching device/queue pair and surface format.
    ///
    /// The primitive budget includes expanded text; preflight conservatively
    /// reserves one primitive per Unicode character (including spaces), or one
    /// for an empty run's legacy block. Buffers start small and grow geometrically
    /// up to this budget. Resource creation errors are returned, not suppressed.
    pub fn new(
        device: &Device,
        queue: &Queue,
        format: wgpu::TextureFormat,
        max_primitives: usize,
    ) -> Result<Self, GpuPresentError> {
        let limits = device.limits();
        validate_budget(max_primitives, &limits)?;
        if !matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba8UnormSrgb
                | wgpu::TextureFormat::Bgra8Unorm
                | wgpu::TextureFormat::Bgra8UnormSrgb
                | wgpu::TextureFormat::Rgb10a2Unorm
                | wgpu::TextureFormat::Rgba16Float
        ) {
            return Err(GpuPresentError::UnsupportedFormat(format));
        }
        if limits.max_storage_buffers_per_shader_stage < 1
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_sampled_textures_per_shader_stage < 1
            || limits.max_samplers_per_shader_stage < 1
            || limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < 5
            || limits.max_uniform_buffer_binding_size < 16
            || limits.max_color_attachment_bytes_per_sample < 8
        {
            return Err(GpuPresentError::UnsupportedDevice);
        }
        gpu_resources(device, || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("loom present shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("gpu_present.wgsl").into()),
            });
            let primitive_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("loom present primitives layout"),
                    entries: &[
                        buffer_entry(
                            0,
                            wgpu::BufferBindingType::Storage { read_only: true },
                            wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ),
                        buffer_entry(
                            1,
                            wgpu::BufferBindingType::Uniform,
                            wgpu::ShaderStages::VERTEX,
                        ),
                        texture_entry(2, true),
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });
            let resolve_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("loom present resolve layout"),
                    entries: &[texture_entry(4, false)],
                });
            let raster_pipeline = pipeline(
                device,
                &shader,
                &primitive_layout,
                "quad_vertex",
                "quad_fragment",
                ACCUMULATION_FORMAT,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            );
            let straight_pipeline = pipeline(
                device,
                &shader,
                &resolve_layout,
                "resolve_vertex",
                "resolve_straight",
                format,
                None,
            );
            let over_pipeline = pipeline(
                device,
                &shader,
                &resolve_layout,
                "resolve_vertex",
                "resolve_over",
                format,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            );
            let (atlas_view, atlas_sampler) = build_atlas_texture(device, queue);
            let primitive_capacity = max_primitives.min(64);
            let primitives = primitive_buffer(device, primitive_capacity);
            let dimensions = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("loom present viewport"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let primitive_bind_group = primitive_bind_group(
                device,
                &primitive_layout,
                &primitives,
                &dimensions,
                &atlas_view,
                &atlas_sampler,
            );
            Self {
                device: device.clone(),
                queue: queue.clone(),
                format,
                max_primitives,
                primitive_capacity,
                primitives,
                dimensions,
                primitive_layout,
                resolve_layout,
                primitive_bind_group,
                atlas_view,
                atlas_sampler,
                raster_pipeline,
                straight_pipeline,
                over_pipeline,
                attachment: None,
                uploaded: Vec::new(),
                primitive_count: 0,
                primitive_uploads: 0,
            }
        })
    }

    /// Validates and uploads a dirty draw list/viewport; unchanged bytes are not uploaded.
    ///
    /// All input and budget errors leave the previously prepared frame usable.
    /// Dimensions must be nonzero and fit both device limits and a 256 MiB
    /// RGBA16F attachment. Colors/opacity are normalized; geometry is finite,
    /// nonnegative in size/radius/blur/stroke and bounded to ±1e12 device pixels.
    /// Layer clipping and multiplicative opacity match the existing CPU twin;
    /// this does not introduce a different isolated-group opacity model.
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        list: &DrawList,
        width: u32,
        height: u32,
    ) -> Result<(), GpuPresentError> {
        if device != &self.device || queue != &self.queue {
            return Err(GpuPresentError::DeviceMismatch);
        }
        validate_dimensions(width, height, device.limits().max_texture_dimension_2d)?;
        validate_list(list, self.max_primitives)?;
        let encoded = encode_prims(list);
        let count = encoded.len() / PRIM_STRIDE;
        if count > self.max_primitives {
            return Err(GpuPresentError::PrimitiveBudgetExceeded {
                required: count,
                limit: self.max_primitives,
            });
        }
        for prim in encoded.chunks_exact(PRIM_STRIDE) {
            // Unbounded clip lanes intentionally contain +/- infinity. Replace
            // them with finite viewport bounds before uploading to the shader.
            if prim[..28]
                .iter()
                .any(|x| !x.is_finite() || x.abs() > MAX_COORDINATE)
            {
                return Err(GpuPresentError::InvalidInput {
                    command: 0,
                    field: "encoded primitive",
                });
            }
        }
        let mut encoded = encoded;
        for prim in encoded.chunks_exact_mut(PRIM_STRIDE) {
            prim[28] = prim[28].clamp(0.0, width as f32);
            prim[29] = prim[29].clamp(0.0, height as f32);
            prim[30] = prim[30].clamp(0.0, width as f32);
            prim[31] = prim[31].clamp(0.0, height as f32);
        }
        let resized = self
            .attachment
            .as_ref()
            .is_none_or(|a| a.width != width || a.height != height);
        // Allocate all replacements before mutating the prepared state.
        let attachment = if resized {
            Some(gpu_resources(device, || {
                attachment(device, &self.resolve_layout, width, height)
            })?)
        } else {
            None
        };
        let replacement = if count > self.primitive_capacity {
            let capacity = count
                .checked_next_power_of_two()
                .unwrap_or(self.max_primitives)
                .min(self.max_primitives);
            Some(gpu_resources(device, || {
                let buffer = primitive_buffer(device, capacity);
                let group = primitive_bind_group(
                    device,
                    &self.primitive_layout,
                    &buffer,
                    &self.dimensions,
                    &self.atlas_view,
                    &self.atlas_sampler,
                );
                (buffer, group, capacity)
            })?)
        } else {
            None
        };
        let replaced = replacement.is_some();
        if let Some((buffer, group, capacity)) = replacement {
            self.primitives = buffer;
            self.primitive_bind_group = group;
            self.primitive_capacity = capacity;
        }
        if replaced || encoded != self.uploaded {
            if !encoded.is_empty() {
                queue.write_buffer(&self.primitives, 0, bytemuck::cast_slice(&encoded));
                self.primitive_uploads = self.primitive_uploads.saturating_add(1);
            }
            self.uploaded = encoded;
        }
        if resized {
            queue.write_buffer(
                &self.dimensions,
                0,
                bytemuck::cast_slice(&[width, height, 0, 0]),
            );
            self.attachment = attachment;
        }
        self.primitive_count = count as u32;
        Ok(())
    }

    /// Records bounded primitive rasterization and a GPU-only surface resolve.
    ///
    /// `Some(clear)` clears the linear accumulation to that straight RGBA color
    /// and replaces the target with straight RGBA (sRGB formats encode RGB).
    /// RGBA16F accumulation introduces half-float rounding; unpremultiplication
    /// can magnify hidden RGB error at near-zero alpha, including pixels whose
    /// alpha rounds to zero in an 8-bit surface. This is not an f32 readback path.
    /// `None` loads the existing target and composites UI over it using
    /// premultiplied-alpha blending: the destination must be opaque or already
    /// premultiplied. An arbitrary translucent straight-alpha destination cannot
    /// be correctly composited by fixed-function blending without sampling it.
    ///
    /// The target must be the full, default mip-0/layer-0 view of a matching 2D
    /// single-sample texture with `RENDER_ATTACHMENT` usage. The encoder and
    /// target must belong to the original device; wgpu enforces their ownership.
    /// This method neither submits, waits, allocates, uploads nor reads back.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clear: Option<wgpu::Color>,
    ) -> Result<(), GpuPresentError> {
        let a = self
            .attachment
            .as_ref()
            .ok_or(GpuPresentError::NotPrepared)?;
        let texture = target.texture();
        if texture.width() != a.width
            || texture.height() != a.height
            || texture.format() != self.format
            || texture.sample_count() != 1
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.depth_or_array_layers() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(GpuPresentError::TargetMismatch);
        }
        let color = clear.unwrap_or(wgpu::Color::TRANSPARENT);
        if [color.r, color.g, color.b, color.a]
            .iter()
            .any(|c| !c.is_finite() || !(0.0..=1.0).contains(c))
        {
            return Err(GpuPresentError::InvalidClearColor);
        }
        let premultiplied_clear = wgpu::Color {
            r: color.r * color.a,
            g: color.g * color.a,
            b: color.b * color.a,
            a: color.a,
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("loom bounded quad raster"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &a.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(premultiplied_clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.raster_pipeline);
            pass.set_bind_group(0, &self.primitive_bind_group, &[]);
            pass.draw(0..6, 0..self.primitive_count);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("loom surface resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if clear.is_some() {
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                        } else {
                            wgpu::LoadOp::Load
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(if clear.is_some() {
                &self.straight_pipeline
            } else {
                &self.over_pipeline
            });
            pass.set_bind_group(0, &a.resolve_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }

    /// Current retained primitive-buffer capacity; never exceeds the configured budget.
    #[must_use]
    pub fn primitive_capacity(&self) -> usize {
        self.primitive_capacity
    }

    /// Actual encoded primitive count of the last successful preparation.
    #[must_use]
    pub fn primitive_count(&self) -> u32 {
        self.primitive_count
    }

    /// Cumulative primitive uploads; unchanged prepares do not increment it.
    #[must_use]
    pub fn primitive_uploads(&self) -> u64 {
        self.primitive_uploads
    }
}

fn validate_budget(max: usize, limits: &wgpu::Limits) -> Result<(), GpuPresentError> {
    if max == 0 || max > u32::MAX as usize {
        return Err(GpuPresentError::InvalidBudget);
    }
    let bytes = (max as u64)
        .checked_mul(PRIM_BYTES)
        .ok_or(GpuPresentError::InvalidBudget)?;
    let limit = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size));
    if bytes > limit {
        return Err(GpuPresentError::BufferLimitExceeded {
            requested_bytes: bytes,
            limit_bytes: limit,
        });
    }
    Ok(())
}

fn validate_dimensions(width: u32, height: u32, max: u32) -> Result<(), GpuPresentError> {
    if width == 0 || height == 0 || width > max || height > max {
        return Err(GpuPresentError::InvalidDimensions {
            width,
            height,
            max_dimension: max,
        });
    }
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|n| n.checked_mul(8))
        .unwrap_or(u64::MAX);
    if bytes > MAX_ACCUMULATION_BYTES {
        return Err(GpuPresentError::AttachmentBudgetExceeded {
            requested_bytes: bytes,
            limit_bytes: MAX_ACCUMULATION_BYTES,
        });
    }
    Ok(())
}

fn validate_list(list: &DrawList, max: usize) -> Result<(), GpuPresentError> {
    let mut reservation = 0usize;
    let mut depth = 0usize;
    for (index, command) in list.commands().iter().enumerate() {
        let invalid = |field| GpuPresentError::InvalidInput {
            command: index,
            field,
        };
        let number = |v: f32| v.is_finite() && v.abs() <= MAX_COORDINATE;
        let nonnegative = |v: f32| number(v) && v >= 0.0;
        let unit = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
        let color = |c: Color| [c.r, c.g, c.b, c.a].into_iter().all(unit);
        let rect = |r: Rect| {
            [r.left(), r.top(), r.right(), r.bottom()]
                .into_iter()
                .all(number)
                && nonnegative(r.size.width)
                && nonnegative(r.size.height)
        };
        let count = match *command {
            DrawCommand::Rect(r) => {
                if !rect(r.rect) || !nonnegative(r.radius) || !nonnegative(r.border_width) {
                    return Err(invalid("rectangle geometry"));
                }
                if !unit(r.opacity)
                    || r.fill.is_some_and(|c| !color(c))
                    || r.border_color.is_some_and(|c| !color(c))
                {
                    return Err(invalid("rectangle color/opacity"));
                }
                1
            }
            DrawCommand::Shadow(s) => {
                if !rect(s.rect)
                    || !nonnegative(s.radius)
                    || !nonnegative(s.blur)
                    || !number(s.offset.x)
                    || !number(s.offset.y)
                {
                    return Err(invalid("shadow geometry"));
                }
                if !unit(s.opacity) || !color(s.color) {
                    return Err(invalid("shadow color/opacity"));
                }
                1
            }
            DrawCommand::Glyph(g) => {
                if !rect(g.rect) || !nonnegative(g.size) {
                    return Err(invalid("glyph geometry"));
                }
                if !unit(g.opacity) || !color(g.color) {
                    return Err(invalid("glyph color/opacity"));
                }
                // This bound is checked before the shared encoder allocates
                // its per-run character/primitive vectors.
                list.text(g.text).chars().count().max(1)
            }
            DrawCommand::PushLayer(l) => {
                if !rect(l.bounds) || !unit(l.opacity) {
                    return Err(invalid("layer bounds/opacity"));
                }
                depth += 1;
                if depth > MAX_LAYER_DEPTH {
                    return Err(GpuPresentError::InvalidLayers);
                }
                0
            }
            DrawCommand::PopLayer => {
                depth = depth.checked_sub(1).ok_or(GpuPresentError::InvalidLayers)?;
                0
            }
        };
        reservation = reservation.saturating_add(count);
        if reservation > max {
            return Err(GpuPresentError::PrimitiveBudgetExceeded {
                required: reservation,
                limit: max,
            });
        }
    }
    if depth != 0 {
        return Err(GpuPresentError::InvalidLayers);
    }
    Ok(())
}

// Error scopes only surround infrequent resource creation, never frame encoding
// or queue submission. Native wgpu resolves these without waiting for GPU work.
fn gpu_resources<T>(device: &Device, create: impl FnOnce() -> T) -> Result<T, GpuPresentError> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = create();
    let validation = futures_lite::future::block_on(validation.pop());
    let internal = futures_lite::future::block_on(internal.pop());
    let oom = futures_lite::future::block_on(oom.pop());
    if let Some(error) = validation.or(internal).or(oom) {
        return Err(GpuPresentError::Gpu(error));
    }
    Ok(value)
}

fn buffer_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn primitive_buffer(device: &Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("loom retained primitives"),
        size: capacity as u64 * PRIM_BYTES,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn primitive_bind_group(
    device: &Device,
    layout: &wgpu::BindGroupLayout,
    primitives: &wgpu::Buffer,
    dims: &wgpu::Buffer,
    atlas: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loom retained primitive bindings"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: primitives.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: dims.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(atlas),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn attachment(
    device: &Device,
    layout: &wgpu::BindGroupLayout,
    width: u32,
    height: u32,
) -> Attachment {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("loom retained RGBA16F accumulation"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ACCUMULATION_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loom retained resolve bindings"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
    Attachment {
        view,
        resolve_bind_group,
        width,
        height,
    }
}

fn pipeline(
    device: &Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    vertex: &str,
    fragment: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(fragment),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_checks_are_allocation_free_and_overflow_safe() {
        let limits = wgpu::Limits::default();
        assert!(matches!(
            validate_budget(0, &limits),
            Err(GpuPresentError::InvalidBudget)
        ));
        assert!(matches!(
            validate_budget(usize::MAX, &limits),
            Err(GpuPresentError::InvalidBudget)
        ));
        let max = (limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size))
            / PRIM_BYTES) as usize;
        assert!(validate_budget(max, &limits).is_ok());
        assert!(matches!(
            validate_budget(max + 1, &limits),
            Err(GpuPresentError::BufferLimitExceeded { .. })
        ));
        assert!(validate_dimensions(7680, 4320, 16384).is_ok());
        assert!(matches!(
            validate_dimensions(16384, 16384, 16384),
            Err(GpuPresentError::AttachmentBudgetExceeded { .. })
        ));
        assert!(matches!(
            validate_dimensions(0, 100, 16384),
            Err(GpuPresentError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            validate_dimensions(u32::MAX, u32::MAX, 16384),
            Err(GpuPresentError::InvalidDimensions { .. })
        ));
    }
}
