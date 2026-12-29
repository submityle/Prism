#![cfg_attr(not(feature = "std"), no_std)]
//! Loom GPU-driven retained draw-stream backend.
//!
//! Deepened design lives in `docs/prism_ui_loom_design_zh.md` §9.8. This crate
//! turns the `prism_ui` runtime's minimal [`BackendOp`](prism_ui::BackendOp)
//! stream into a GPU-friendly, paint-ordered draw stream and provides a
//! headless CPU reference backend so an optional `wgpu` backend can be
//! validated against it pixel-for-pixel.
//!
//! The pipeline is deliberately layered, one concern per module:
//!
//! - [`sdf`] — closed-form signed-distance primitives shared by every backend.
//! - [`draw`] — the flat, absolute [`DrawList`](draw::DrawList) hand-off format.
//! - [`scene`] — a [`RetainedScene`](scene::RetainedScene) that absorbs
//!   [`BackendOp`](prism_ui::BackendOp)s and lowers them to a `DrawList`.
//! - [`batch`] — coalesces the draw list into instanced GPU batches.
//! - [`layer`] — parses compositing layers for independent recompositing.
//! - [`raster`] — the headless golden-twin rasteriser.
//!
//! `unsafe` is confined to the optional `gpu` feature (wgpu buffer mapping); the
//! default build is safe.
//!
//! ```
//! use prism_ui::{Backend, BackendId, BackendOp, ElementKind, PaintStyle};
//! use prism_ui_layout::{Point, Size};
//! use prism_ui_render_backend::scene::RetainedScene;
//! use prism_ui_render_backend::{batch, raster};
//!
//! let mut scene = RetainedScene::default();
//! scene.apply(BackendOp::Create {
//!     id: BackendId(1),
//!     kind: ElementKind::Box,
//!     parent: None,
//!     index: 0,
//! });
//! scene.apply(BackendOp::SetLayout {
//!     id: BackendId(1),
//!     location: Point::new(2.0, 2.0),
//!     size: Size::new(6.0, 6.0),
//! });
//! let paint = PaintStyle {
//!     background_color: Some(prism_ui_style::Color::rgba(1.0, 0.0, 0.0, 1.0)),
//!     ..PaintStyle::default()
//! };
//! scene.apply(BackendOp::SetPaint { id: BackendId(1), paint });
//!
//! let list = scene.to_draw_list();
//! assert_eq!(list.len(), 1);
//!
//! // The same list drives both the GPU batcher and the reference rasteriser.
//! let batches = batch::batch(&list);
//! assert_eq!(batch::instance_count(&batches), 1);
//!
//! let fb = raster::rasterize(&list, 10, 10);
//! // Dead centre of the box is fully covered red.
//! assert!(fb.pixel(5, 5)[0] > 0.9);
//! ```
#![cfg_attr(not(feature = "gpu"), forbid(unsafe_code))]

extern crate alloc;

pub mod arc;
pub mod batch;
pub mod bounds;
pub mod calipers;
pub mod circle;
pub mod clip;
pub mod convex_decomp;
pub mod convexity;
pub mod curve;
pub mod dash;
pub mod draw;
pub mod element_renderer;
pub mod ellipse;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod gpu_present;
pub mod gradient;
pub mod hull;
pub mod inside;
pub mod layer;
pub mod line_raster;
pub mod measure;
pub mod minkowski;
pub mod nearest;
pub mod nine_slice;
pub mod obb;
pub mod offset;
pub mod point_convex;
pub mod polygon;
pub mod polyline;
pub mod polyline_sdf;
pub mod raster;
pub mod scene;
pub mod sdf;
pub mod segment;
pub mod segment_clip;
pub mod simplicity;
pub mod simplify;
pub mod triangulate;
mod vec2;
pub mod width;

pub use arc::{arc_segment_count, flatten_arc};
pub use batch::{batch, instance_count, Batch, GlyphInstance, RectInstance, ShadowInstance};
pub use bounds::{bounds, contains, expand, intersection, union};
pub use calipers::{convex_diameter, convex_diameter_pair};
pub use circle::{min_enclosing_circle, Circle};
pub use clip::clip_polygon;
pub use convex_decomp::convex_decompose;
pub use convexity::is_convex;
pub use curve::CubicBezier;
pub use dash::dash_polyline;
pub use draw::{DrawCommand, DrawList, GlyphCmd, LayerCmd, RectCmd, ShadowCmd};
pub use element_renderer::ElementRenderer;
pub use ellipse::flatten_ellipse;
#[cfg(feature = "gpu")]
pub use gpu::GpuRasterizer;
#[cfg(feature = "gpu")]
pub use gpu_present::{GpuPresentError, GpuPresenter};
pub use gradient::{ConicGradient, LinearGradient, RadialGradient, Stop};
pub use hull::convex_hull;
pub use inside::{point_in_polygon, point_in_polygon_nonzero, winding_number};
pub use layer::{Layer, LayerTree};
pub use line_raster::{raster_line, raster_polyline};
pub use measure::{area, centroid, perimeter, signed_area};
pub use minkowski::minkowski_sum;
pub use nearest::{
    closest_point_on_polygon, closest_point_on_polyline, closest_point_on_segment,
    closest_points_between_segments, segment_segment_distance,
};
pub use nine_slice::{nine_slice, split_nine, NineSlice};
pub use obb::{min_area_obb, Obb};
pub use offset::offset_convex;
pub use point_convex::point_in_convex;
pub use polygon::{sd_polygon, sd_triangle};
pub use polyline::{
    point_at_distance, polyline_length, resample_uniform, sub_polyline, tangent_at_distance,
};
pub use polyline_sdf::sd_polyline;
pub use raster::{rasterize, Framebuffer};
pub use scene::RetainedScene;
pub use segment::segment_intersection;
pub use segment_clip::clip_segment_rect;
pub use simplicity::{first_self_intersection, is_simple_polygon, polyline_self_intersects};
pub use simplify::{simplify, simplify_closed};
pub use triangulate::{triangulate, try_triangulate};
pub use width::convex_width;
