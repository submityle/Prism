//! Camera composition-guide extraction and native viewport line rendering.

use alloc::vec::Vec;

use prism_camera::CompositionGizmoKind;
use prism_camera_ecs::{CameraCompositionGizmos, PublishedViews};
use wgpu::{CommandEncoder, TextureView};

use crate::{DesktopGpu, DesktopViewportBounds};

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct CompositionVertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CompositionFrame {
    pub vertices: Vec<CompositionVertex>,
    pub scissor: [u32; 4],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CompositionDrawCommand {
    pub scissor: [u32; 4],
    pub vertices: u32,
}

impl CompositionFrame {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update<'a>(
        &mut self,
        guides: impl Iterator<Item = &'a CameraCompositionGizmos>,
        views: &PublishedViews,
        bounds: DesktopViewportBounds,
        scissor: [u32; 4],
    ) {
        self.clear(scissor);
        let left = bounds.physical.left();
        let top = bounds.physical.top();
        let width = bounds.physical.size.width;
        let height = bounds.physical.size.height;
        let target_width = bounds.surface_extent[0] as f32;
        let target_height = bounds.surface_extent[1] as f32;
        if ![left, top, width, height, target_width, target_height]
            .iter()
            .all(|v| v.is_finite())
            || width <= 0.0
            || height <= 0.0
            || target_width <= 0.0
            || target_height <= 0.0
            || scissor[2] == 0
            || scissor[3] == 0
        {
            return;
        }
        for camera in guides {
            let Some(view) = views.iter().find(|view| view.entity == camera.entity) else {
                continue;
            };
            let viewport = view.data.viewport_px;
            if viewport.size[0] == 0 || viewport.size[1] == 0 {
                continue;
            }
            for line in &camera.gizmos {
                let color = color(line.kind);
                for point in [line.a, line.b] {
                    let target_x = viewport.origin[0] as f32 + point.x * viewport.size[0] as f32;
                    let target_y = viewport.origin[1] as f32 + point.y * viewport.size[1] as f32;
                    let x = left + target_x / target_width * width;
                    let y = top + target_y / target_height * height;
                    if x.is_finite() && y.is_finite() {
                        self.vertices.push(CompositionVertex {
                            position: [x, y],
                            color,
                        });
                    }
                }
            }
        }
    }

    pub fn clear(&mut self, scissor: [u32; 4]) {
        self.vertices.clear();
        self.scissor = scissor;
    }

    pub fn draw_vertex_count(&self) -> u32 {
        self.vertices.len() as u32
    }

    pub fn draw_command(&self) -> Option<CompositionDrawCommand> {
        let vertices = self.draw_vertex_count();
        (vertices >= 2 && vertices.is_multiple_of(2) && self.scissor[2] > 0 && self.scissor[3] > 0)
            .then_some(CompositionDrawCommand {
                scissor: self.scissor,
                vertices,
            })
    }
}

fn color(kind: CompositionGizmoKind) -> [f32; 4] {
    use CompositionGizmoKind as K;
    match kind {
        K::ThirdsVertical | K::ThirdsHorizontal => [0.25, 0.9, 0.65, 0.78],
        K::GoldenVertical | K::GoldenHorizontal => [1.0, 0.78, 0.22, 0.82],
        K::TitleSafe => [0.28, 0.72, 1.0, 0.9],
        K::ActionSafe => [1.0, 0.45, 0.24, 0.9],
    }
}

pub(crate) struct CompositionGuidePainter {
    pipeline: wgpu::RenderPipeline,
    binding: wgpu::BindGroup,
    extent: wgpu::Buffer,
    vertices: wgpu::Buffer,
    capacity: u64,
    upload: Vec<u8>,
}

impl CompositionGuidePainter {
    pub fn new(gpu: &DesktopGpu) -> Self {
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("composition guide extent"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let extent = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composition guide target extent"),
            size: 8,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let binding = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composition guide extent binding"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: extent.as_entire_binding(),
            }],
        });
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("composition guide lines"),
                source: wgpu::ShaderSource::Wgsl(include_str!("composition_overlay.wgsl").into()),
            });
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("composition guide pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("composition guide overlay"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 24,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 8,
                                shader_location: 1,
                            },
                        ],
                    })],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: gpu.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            });
        // CompositionGuide emits at most eight lines (sixths/thirds,
        // golden-ratio, title-safe and action-safe): two vertices per line.
        let capacity = 24 * 16;
        let vertices = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composition guide vertices"),
            size: capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            binding,
            extent,
            vertices,
            capacity,
            upload: Vec::new(),
        }
    }

    pub fn paint(
        &mut self,
        gpu: &DesktopGpu,
        encoder: &mut CommandEncoder,
        target: &TextureView,
        frame: &CompositionFrame,
        surface_extent: [u32; 2],
    ) {
        let Some(command) = frame.draw_command() else {
            return;
        };
        self.upload.clear();
        for vertex in &frame.vertices {
            for value in vertex.position.into_iter().chain(vertex.color) {
                self.upload.extend_from_slice(&value.to_le_bytes());
            }
        }
        let required = self.upload.len() as u64;
        if required > self.capacity {
            self.capacity = required.next_power_of_two();
            self.vertices = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("composition guide vertices"),
                size: self.capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        gpu.queue.write_buffer(&self.vertices, 0, &self.upload);
        gpu.queue
            .write_buffer(&self.extent, 0, &extent_bytes(surface_extent));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("camera composition guides"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_scissor_rect(
            command.scissor[0],
            command.scissor[1],
            command.scissor[2],
            command.scissor[3],
        );
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.binding, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.draw(0..command.vertices, 0..1);
    }
}

fn extent_bytes(extent: [u32; 2]) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&(extent[0] as f32).to_le_bytes());
    bytes[4..].copy_from_slice(&(extent[1] as f32).to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_app::prelude::App;
    use prism_camera_ecs::{CameraBundle, CameraPlugin, CompositionGuideComponent};
    use prism_ui_layout::{Point, Rect, Size};

    fn bounds() -> DesktopViewportBounds {
        DesktopViewportBounds {
            logical: Rect::new(Point::new(10.0, 20.0), Size::new(100.0, 50.0)),
            physical: Rect::new(Point::new(20.0, 40.0), Size::new(200.0, 100.0)),
            surface_extent: [400, 200],
        }
    }

    #[test]
    fn consumes_published_camera_guides_maps_pixels_and_clears_without_stale_vertices() {
        let mut app = App::new();
        app.add_plugins(CameraPlugin::new([400, 200]));
        app.world_mut().spawn((
            CameraBundle::default(),
            CompositionGuideComponent(prism_camera::CompositionGuide {
                thirds: true,
                golden_ratio: false,
                title_safe: 0.0,
                action_safe: 0.0,
            }),
        ));
        app.update();
        let views = app.world().resource::<PublishedViews>();
        let guides = app
            .world()
            .resource::<prism_camera_ecs::PublishedCompositionGizmos>();
        assert_eq!(guides.iter().count(), 1);
        let mut frame = CompositionFrame::new();
        frame.update(guides.iter(), views, bounds(), [20, 40, 200, 100]);
        assert_eq!(frame.draw_vertex_count(), 12);
        assert_eq!(
            frame.draw_command(),
            Some(CompositionDrawCommand {
                scissor: [20, 40, 200, 100],
                vertices: 12,
            })
        );
        assert!((frame.vertices[0].position[0] - (20.0 + 200.0 / 3.0)).abs() < 0.0001);
        assert_eq!(frame.vertices[0].position[1], 40.0);
        assert!((frame.vertices[1].position[0] - (20.0 + 200.0 / 3.0)).abs() < 0.0001);
        assert_eq!(frame.vertices[1].position[1], 140.0);
        let capacity = frame.vertices.capacity();
        frame.update(core::iter::empty(), views, bounds(), [20, 40, 200, 100]);
        assert_eq!(frame.draw_vertex_count(), 0);
        assert_eq!(frame.draw_command(), None);
        assert_eq!(frame.vertices.capacity(), capacity);
    }
}
