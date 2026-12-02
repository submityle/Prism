//! Material-aware traversal shares the canonical intersection/interpolation
//! kernel. A hole never changes the original ray interval; invalid material
//! data participates as an occluding bound, including at coplanar boundaries.

use super::{
    wgsl_function_body, BorrowedPackedTraceScene, TraceGpuError, TraceGraphBuffer,
    TraceGraphTexture, TRACE_WGSL,
};
use prism_render_driver as rhi;
use rhi::{RenderDevice, RenderQueue};
use std::{borrow::Cow, sync::Arc};

/// Integer sampled textures keep the complete split-scene admission range
/// without adding storage bindings to the eight-buffer material evaluator.
/// Every load is exact u32; filtering and color conversion are never involved.
pub(super) struct CoveredTraceGpu {
    device: Arc<dyn RenderDevice + Send + Sync>,
    layout: rhi::BindGroupLayoutId,
    pipeline_layout: rhi::PipelineLayoutId,
    executable: Option<(Arc<str>, rhi::ShaderModuleId, rhi::ComputePipelineId)>,
    retired_executables: Vec<(rhi::ShaderModuleId, rhi::ComputePipelineId)>,
    textures: Option<Arc<CoveredSceneStorage>>,
    retired_textures: Vec<Arc<CoveredSceneStorage>>,
    scratch: Vec<u32>,
    pub scene_uploads: u64,
}

struct WordTexture {
    texture: rhi::TextureId,
    view: rhi::TextureViewId,
    words: u32,
    extent: rhi::Extent3d,
}

impl CoveredTraceGpu {
    pub fn matches_scene(&self, scene: &BorrowedPackedTraceScene<'_>) -> bool {
        self.textures
            .as_ref()
            .is_some_and(|storage| storage.matches(scene))
    }

    pub fn metrics(&self) -> (u64, u64, usize, u64) {
        let bytes = |t: &WordTexture| {
            u64::from(t.extent.width)
                * u64::from(t.extent.height)
                * u64::from(t.extent.depth_or_array_layers)
                * 16
        };
        (
            self.textures
                .as_ref()
                .map_or(0, |storage| storage.textures.iter().map(bytes).sum()),
            self.retired_textures
                .iter()
                .flat_map(|s| s.textures.iter())
                .map(bytes)
                .sum(),
            self.scratch.capacity() * 4,
            self.scene_uploads,
        )
    }
    pub fn new(
        device: Arc<dyn RenderDevice + Send + Sync>,
        material_layout: rhi::BindGroupLayoutId,
        execution_layout: rhi::BindGroupLayoutId,
    ) -> Self {
        let mut entries = vec![];
        for binding in [0, 1, 2, 6, 7] {
            entries.push(rhi::BindGroupLayoutEntry {
                binding,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Buffer {
                    ty: match binding {
                        1 | 6 | 7 => rhi::BufferBindingType::Uniform,
                        _ => rhi::BufferBindingType::Storage {
                            read_only: binding == 0,
                        },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        for binding in [3, 4, 5] {
            entries.push(rhi::BindGroupLayoutEntry {
                binding,
                visibility: rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Texture {
                    sample_type: rhi::TextureSampleType::Uint,
                    view_dimension: rhi::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
            label: Some("native-covered-trace-layout".into()),
            entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&rhi::PipelineLayoutDescriptor {
            label: Some("native-covered-trace-pipeline-layout".into()),
            bind_group_layouts: vec![layout, material_layout, execution_layout],
            push_constant_ranges: vec![],
        });
        Self {
            device,
            layout,
            pipeline_layout,
            executable: None,
            retired_executables: vec![],
            textures: None,
            retired_textures: vec![],
            scratch: vec![],
            scene_uploads: 0,
        }
    }

    pub fn prepare(
        &mut self,
        frame: &mut CoveredFrameBindings,
        queue: &dyn RenderQueue,
        scene: &BorrowedPackedTraceScene<'_>,
        buffers: [TraceGraphBuffer; 4], // rays, configuration, hits, quality
        ray_count: u32,
        feedback: Option<super::TraceGiFeedbackConfig>,
        response_link: &str,
        bindless: bool,
    ) -> Result<
        (
            rhi::ComputePipelineId,
            rhi::BindGroupId,
            [TraceGraphTexture; 3],
            Arc<CoveredSceneStorage>,
        ),
        TraceGpuError,
    > {
        let attributes = scene
            .hit_attributes
            .ok_or(TraceGpuError::StorageBindingLimit)?;
        let words = [
            scene.nodes,
            scene.triangles,
            bytemuck::cast_slice(attributes),
        ];
        // A -> B -> A can share immutable A even while an older graph reads it.
        // Source proof belongs to the allocation, not to the mutable producer.
        let unchanged = self.matches_scene(scene) || {
            if let Some(index) = self.retired_textures.iter().position(|s| s.matches(scene)) {
                let storage = self.retired_textures.swap_remove(index);
                if let Some(previous) = self.textures.replace(storage) {
                    self.retired_textures.push(previous);
                }
                true
            } else {
                false
            }
        };
        if !unchanged {
            let limits = self.device.capabilities().limits;
            // Validate the entire generation before creating or publishing any
            // replacement resource. No partial scene can become visible.
            let extents = words.map(|data| {
                word_texture_extent(
                    data.len(),
                    limits.max_texture_dimension_2d,
                    limits.max_texture_array_layers,
                )
            });
            let [Ok(nodes), Ok(triangles), Ok(attributes)] = extents else {
                return Err(TraceGpuError::StorageBindingLimit);
            };
            if let Some(previous) = self.textures.take() {
                self.retired_textures.push(previous);
            }
            let extents = [nodes, triangles, attributes];
            let reuse = self.retired_textures.iter().position(|storage| {
                Arc::strong_count(storage) == 1
                    && storage.textures.iter().zip(extents).all(|(t, (w, h, l))| {
                        t.extent.width == w
                            && t.extent.height == h
                            && t.extent.depth_or_array_layers == l
                    })
            });
            let mut storage = reuse.map(|index| self.retired_textures.swap_remove(index));
            self.retired_textures
                .retain(|storage| Arc::strong_count(storage) > 1);
            let mut prepared = Vec::with_capacity(3);
            for (index, (data, (width, height, layers))) in
                words.into_iter().zip(extents).enumerate()
            {
                let (texture, view) = if let Some(storage) = storage.as_ref() {
                    (
                        storage.textures[index].texture,
                        storage.textures[index].view,
                    )
                } else {
                    let texture = self.device.create_texture(&rhi::TextureDescriptor {
                        label: Some("native-covered-trace-words".into()),
                        size: rhi::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: layers,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: rhi::TextureDimension::D2,
                        format: rhi::TextureFormat::Rgba32Uint,
                        usage: rhi::TextureUsages::COPY_DST | rhi::TextureUsages::TEXTURE_BINDING,
                    });
                    let view = self.device.create_texture_view(
                        texture,
                        &rhi::TextureViewDescriptor {
                            dimension: rhi::TextureViewDimension::D2Array,
                            ..Default::default()
                        },
                    );
                    (texture, view)
                };
                let row_words = width as usize * 4;
                let layer_words = row_words * height as usize;
                for layer in 0..layers {
                    let start = layer as usize * layer_words;
                    let part = &data[start..data.len().min(start + layer_words)];
                    let rows = part.len() / row_words;
                    if rows > 0 {
                        queue.write_texture(
                            rhi::TextureWrite {
                                texture,
                                mip_level: 0,
                                origin: [0, 0, layer],
                                size: rhi::Extent3d::new_2d(width, rows as u32),
                            },
                            bytemuck::cast_slice(&part[..rows * row_words]),
                            rhi::ImageDataLayout {
                                offset: 0,
                                bytes_per_row: Some(width * 16),
                                rows_per_image: Some(rows as u32),
                            },
                        );
                    }
                    let tail = &part[rows * row_words..];
                    if !tail.is_empty() {
                        self.scratch.clear();
                        self.scratch.extend_from_slice(tail);
                        self.scratch.resize(row_words, 0);
                        queue.write_texture(
                            rhi::TextureWrite {
                                texture,
                                mip_level: 0,
                                origin: [0, rows as u32, layer],
                                size: rhi::Extent3d::new_2d(width, 1),
                            },
                            bytemuck::cast_slice(&self.scratch),
                            rhi::ImageDataLayout {
                                offset: 0,
                                bytes_per_row: Some(width * 16),
                                rows_per_image: Some(1),
                            },
                        );
                    }
                }
                prepared.push(WordTexture {
                    texture,
                    view,
                    words: data.len() as u32,
                    extent: rhi::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: layers,
                    },
                });
            }
            let textures = prepared.try_into().ok().expect("three scene regions");
            if let Some(storage) = storage.as_mut() {
                Arc::get_mut(storage)
                    .expect("idle texture storage is exclusive")
                    .textures = textures;
            } else {
                storage = Some(Arc::new(CoveredSceneStorage {
                    device: self.device.clone(),
                    textures,
                    publication: None,
                    borrowed_words: None,
                }));
            }
            let snapshot = Arc::get_mut(storage.as_mut().expect("scene storage exists"))
                .expect("uploaded scene storage is exclusive");
            snapshot.publication = scene.immutable_publication().cloned();
            if snapshot.publication.is_some() {
                snapshot.borrowed_words = None;
            } else {
                let stored = snapshot
                    .borrowed_words
                    .get_or_insert_with(|| core::array::from_fn(|_| Vec::new()));
                for (stored, source) in stored.iter_mut().zip(words) {
                    stored.clear();
                    stored.extend_from_slice(source);
                }
            }
            self.textures = storage;
            self.scene_uploads += 1;
        }
        let storage = self.textures.as_ref().expect("scene uploaded");
        let textures = &storage.textures;
        let views = textures.each_ref().map(|t| t.view);
        queue.write_buffer(
            frame.counts,
            0,
            bytemuck::cast_slice(&[
                textures[0].words,
                textures[1].words,
                textures[2].words,
                ray_count,
                if feedback.is_some() {
                    ray_count * super::HIT_WORDS as u32
                } else {
                    0
                },
                if feedback.is_some() { ray_count } else { 0 },
                feedback.map_or(0, |config| config.phase as u32),
                feedback.map_or(0, |config| (config.phase >> 32) as u32),
            ]),
        );
        if self
            .executable
            .as_ref()
            .is_none_or(|(source, _, _)| source.as_ref() != response_link)
        {
            let source = shader_source(response_link, bindless);
            let shader = self
                .device
                .create_shader_module(&rhi::ShaderModuleDescriptor {
                    label: Some("native-covered-trace".into()),
                    source: rhi::ShaderSource::Wgsl(Cow::Owned(source)),
                });
            let pipeline = self
                .device
                .create_compute_pipeline(&rhi::ComputePipelineDescriptor {
                    label: Some("native-covered-trace".into()),
                    layout: Some(self.pipeline_layout),
                    module: shader,
                    entry_point: "main".into(),
                });
            if let Some((_, old_shader, old_pipeline)) = self.executable.take() {
                self.retired_executables.push((old_shader, old_pipeline));
            }
            self.executable = Some((Arc::from(response_link), shader, pipeline));
        }
        if frame
            .group
            .as_ref()
            .is_none_or(|(_, old, old_views)| old != &buffers || old_views != &views)
        {
            let mut entries = Vec::new();
            for (binding, buffer) in [0, 1, 2, 6].into_iter().zip(buffers) {
                entries.push(rhi::BindGroupEntry {
                    binding,
                    resource: rhi::BindingResource::Buffer {
                        buffer: buffer.id,
                        offset: 0,
                        size: Some(buffer.size_bytes),
                    },
                });
            }
            entries.push(rhi::BindGroupEntry {
                binding: 7,
                resource: rhi::BindingResource::Buffer {
                    buffer: frame.counts,
                    offset: 0,
                    size: Some(32),
                },
            });
            for (binding, view) in [3, 4, 5].into_iter().zip(views) {
                entries.push(rhi::BindGroupEntry {
                    binding,
                    resource: rhi::BindingResource::TextureView(view),
                });
            }
            let group = self.device.create_bind_group(&rhi::BindGroupDescriptor {
                label: Some("native-covered-trace".into()),
                layout: Some(self.layout),
                entries,
            });
            if let Some((old, _, _)) = frame.group.replace((group, buffers, views)) {
                self.device.destroy_bind_group(old);
            }
        }
        let textures = textures.each_ref().map(|t| TraceGraphTexture {
            texture: t.texture,
            view: t.view,
            extent: t.extent,
        });
        Ok((
            self.executable.as_ref().unwrap().2,
            frame.group.as_ref().unwrap().0,
            textures,
            storage.clone(),
        ))
    }
}

pub(super) fn word_texture_extent(
    words: usize,
    limit: u32,
    array_layers: u32,
) -> Result<(u32, u32, u32), TraceGpuError> {
    if limit == 0 || array_layers == 0 || words > u32::MAX as usize || limit > u32::MAX / 16 {
        return Err(TraceGpuError::StorageBindingLimit);
    }
    let texels = (words as u64).div_ceil(4).max(1);
    let width = texels.min(u64::from(limit));
    let layers = texels.div_ceil(width * u64::from(limit));
    if layers > u64::from(array_layers) {
        return Err(TraceGpuError::StorageBindingLimit);
    }
    // Balance the rows across the minimum required layer count. Reserving a
    // full D×D last layer can otherwise waste almost an entire texture page.
    let height = texels.div_ceil(width * layers);
    Ok((width as u32, height as u32, layers as u32))
}

impl Drop for CoveredTraceGpu {
    fn drop(&mut self) {
        if let Some((_, shader, pipeline)) = self.executable.take() {
            self.retired_executables.push((shader, pipeline));
        }
        for (shader, pipeline) in self.retired_executables.drain(..) {
            self.device.destroy_compute_pipeline(pipeline);
            self.device.destroy_shader_module(shader);
        }
        self.textures = None;
        self.retired_textures.clear();
        self.device.destroy_pipeline_layout(self.pipeline_layout);
        self.device.destroy_bind_group_layout(self.layout);
    }
}
// Frame-local mutable state. Only an idle upload slot can update these bytes
// or replace the descriptor; scene textures and pipelines remain shared.
pub(super) struct CoveredFrameBindings {
    device: Arc<dyn RenderDevice + Send + Sync>,
    counts: rhi::BufferId,
    group: Option<(
        rhi::BindGroupId,
        [TraceGraphBuffer; 4],
        [rhi::TextureViewId; 3],
    )>,
}
impl CoveredFrameBindings {
    pub fn new(device: Arc<dyn RenderDevice + Send + Sync>) -> Self {
        let counts = device.create_buffer(&rhi::BufferDescriptor::new(
            32,
            rhi::BufferUsages::UNIFORM | rhi::BufferUsages::COPY_DST,
        ));
        Self {
            device,
            counts,
            group: None,
        }
    }
    pub fn counts_buffer(&self) -> TraceGraphBuffer {
        TraceGraphBuffer {
            id: self.counts,
            size_bytes: 32,
        }
    }
}
impl Drop for CoveredFrameBindings {
    fn drop(&mut self) {
        if let Some((group, _, _)) = self.group.take() {
            self.device.destroy_bind_group(group);
        }
        self.device.destroy_buffer(self.counts);
    }
}

pub(super) struct CoveredSceneStorage {
    device: Arc<dyn RenderDevice + Send + Sync>,
    textures: [WordTexture; 3],
    publication: Option<Arc<prism_render_architecture::ray_scene::GpuBvhBuffers>>,
    borrowed_words: Option<[Vec<u32>; 3]>,
}
impl CoveredSceneStorage {
    fn matches(&self, scene: &BorrowedPackedTraceScene<'_>) -> bool {
        match (scene.immutable_publication(), self.publication.as_ref()) {
            (Some(current), Some(previous)) => Arc::ptr_eq(current, previous),
            (None, None) => self.borrowed_words.as_ref().is_some_and(|previous| {
                previous
                    .iter()
                    .zip([
                        scene.nodes,
                        scene.triangles,
                        bytemuck::cast_slice(scene.hit_attributes.unwrap_or(&[])),
                    ])
                    .all(|(a, b)| a.as_slice() == b)
            }),
            _ => false,
        }
    }
}
impl Drop for CoveredSceneStorage {
    fn drop(&mut self) {
        for texture in &self.textures {
            self.device.destroy_texture_view(texture.view);
        }
        for texture in &self.textures {
            self.device.destroy_texture(texture.texture);
        }
    }
}

pub(super) fn shader_source(response_link: &str, bindless: bool) -> String {
    let source = super::native_registered_evaluator_shader_source(response_link, bindless);
    let source = super::replace_wgsl_function_body(&source, "main", r#"
        let ri=global_id.x;
        if ri>=covered_counts.w || ri>=arrayLength(&trace_hits)/28u || ri>=arrayLength(&covered_output)/44u {return;}
        let result=covered_trace(ri);
        for(var i=0u;i<44u;i++) {covered_output[ri*44u+i]=result[i];}
        if covered_counts.feedback.y==covered_counts.w && covered_counts.feedback.y>0u
            && covered_counts.feedback.x==covered_counts.w*44u
            && covered_counts.feedback.x<=arrayLength(&covered_output)
            && covered_counts.feedback.y<=(arrayLength(&covered_output)-covered_counts.feedback.x)/12u {
            let base=covered_counts.feedback.x+ri*12u;
            for(var i=0u;i<12u;i++) {covered_output[base+i]=covered_feedback_sample[i];}
        }
    "#).expect("native evaluator entry");
    let source = source.replace(
        "var<storage, read_write> evaluations: array<NativeGiMaterialEvaluationRecord>",
        "var<storage, read_write> covered_output: array<u32>",
    );
    assert!(source.contains("covered_output: array<u32>"));
    format!("{source}\n{}\n{TEXTURE_READS}", geometry_library())
}

const TEXTURE_READS: &str = r#"
@group(0) @binding(3) var covered_nodes:texture_2d_array<u32>;
@group(0) @binding(4) var covered_triangles:texture_2d_array<u32>;
@group(0) @binding(5) var covered_attributes:texture_2d_array<u32>;
struct CoveredCounts { x:u32, y:u32, z:u32, w:u32, feedback:vec4<u32>, }
@group(0) @binding(7) var<uniform> covered_counts:CoveredCounts;
var<private> covered_feedback_sample:array<u32,12>;
var<private> covered_feedback_rank:u32;
var<private> covered_feedback_triangle:u32;
fn covered_feedback_hash(value:u32)->u32 {
    var x=value;x=(x^(x>>16u))*0x7feb352du;
    x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn covered_feedback_consider(ri:u32,hit:array<u32,44>) {
    if covered_counts.feedback.y==0u || hit[41u]!=1u {return;}
    // The caller already verified this boundary's independent coverage. A
    // legal hole contributes demand before it is skipped; invalid identities
    // and unknown footprints never acquire a known LOD0 request.
    let footprint=native_hit_footprint(hit);
    if !footprint.valid || footprint.known!=1u {return;}
    let seed=covered_feedback_hash(covered_counts.feedback.z
        ^covered_feedback_hash(covered_counts.feedback.w^0x9e3779b9u)^ri);
    let rank=covered_feedback_hash(hit[5u]^seed);
    if covered_feedback_sample[0u]!=0u && (rank>covered_feedback_rank
        || (rank==covered_feedback_rank && hit[5u]>=covered_feedback_triangle)) {return;}
    covered_feedback_rank=rank;covered_feedback_triangle=hit[5u];
    covered_feedback_sample[0u]=1u;
    covered_feedback_sample[1u]=hit[8u];
    covered_feedback_sample[2u]=hit[9u];
    covered_feedback_sample[3u]=hit[10u];
    covered_feedback_sample[4u]=hit[18u];
    covered_feedback_sample[5u]=hit[19u];
    covered_feedback_sample[6u]=bitcast<u32>(footprint.scalar);
    covered_feedback_sample[7u]=0u;
    for(var i=0u;i<4u;i++){covered_feedback_sample[8u+i]=hit[36u+i];}
}
fn nodes_length()->u32{return covered_counts.x;}
fn attributes_length()->u32{return covered_counts.z;}
fn nodes_word(i:u32)->u32{if i>=covered_counts.x {return 0xffffffffu;}let n=textureDimensions(covered_nodes);let t=i/4u;let row=t/n.x;return textureLoad(covered_nodes,vec2<i32>(i32(t%n.x),i32(row%n.y)),i32(row/n.y),0)[i%4u];}
fn triangles_word(i:u32)->u32{if i>=covered_counts.y {return 0xffffffffu;}let n=textureDimensions(covered_triangles);let t=i/4u;let row=t/n.x;return textureLoad(covered_triangles,vec2<i32>(i32(t%n.x),i32(row%n.y)),i32(row/n.y),0)[i%4u];}
fn attributes_word(i:u32)->u32{if i>=covered_counts.z {return 0xffffffffu;}let n=textureDimensions(covered_attributes);let t=i/4u;let row=t/n.x;return textureLoad(covered_attributes,vec2<i32>(i32(t%n.x),i32(row%n.y)),i32(row/n.y),0)[i%4u];}
fn covered_ray_word(i:u32)->u32{return trace_hits[i];}
fn covered_scene_valid()->bool {
    let n=textureDimensions(covered_nodes);let t=textureDimensions(covered_triangles);let a=textureDimensions(covered_attributes);
    return covered_counts.x>0u && covered_counts.x%12u==0u && covered_counts.y>0u && covered_counts.y%12u==0u
        && covered_counts.z%40u==0u && covered_counts.z/40u==covered_counts.y/12u
        && (covered_counts.x-1u)/4u/n.x/n.y<textureNumLayers(covered_nodes)
        && (covered_counts.y-1u)/4u/t.x/t.y<textureNumLayers(covered_triangles)
        && (covered_counts.z-1u)/4u/a.x/a.y<textureNumLayers(covered_attributes);
}
"#;

/// Reuse geometry arithmetic rather than maintaining a second intersection,
/// frame or ray-differential implementation for material-aware visibility.
pub(super) fn geometry_library() -> String {
    let mut source =
        include_str!("../../../prism_render_material/src/shaders/material_ray_differential.wesl")
            .to_owned();
    source.push_str("\nvar<private> covered_hit: array<u32,44>;\n");
    let helpers = [
        "f",
        "vec3at",
        "finite",
        "finite3",
        "slab",
        "tri_hit",
        "clear_hit",
        "ray_vec3",
        "attribute_uv",
        "attribute_vec3",
        "trace_ray_footprint_valid",
    ];
    let mut geometry = String::new();
    for name in helpers {
        let marker = format!("fn {name}(");
        let start = TRACE_WGSL.find(&marker).expect("canonical trace helper");
        let body = wgsl_function_body(TRACE_WGSL, name).expect("canonical helper body");
        let open = TRACE_WGSL[start..].find('{').expect("helper body") + start;
        geometry.push_str(&TRACE_WGSL[start..=open]);
        geometry.push_str(body);
        geometry.push_str("}\n");
    }
    let main = wgsl_function_body(TRACE_WGSL, "main").expect("canonical traversal");
    let (_, interpolate) = main
        .split_once("let ab=best_triangle*40u;")
        .expect("canonical hit interpolation boundary");
    geometry.push_str(
        "fn interpolate(rb:u32,best_triangle:u32,closest:f32,bu:f32,bv:f32){\n\
         let hb=0u; let o=ray_vec3(rb); let d=ray_vec3(rb+4u);\n\
         let best_id=triangles_word(best_triangle*12u+9u);\n\
         let ab=best_triangle*40u;",
    );
    geometry.push_str(interpolate);
    geometry.push_str("}\n");
    geometry = indexed_reads(&geometry, "rays", "covered_ray_word");
    geometry = identifier(&geometry, "hits", "covered_hit");
    for name in helpers.into_iter().chain(["interpolate"]) {
        geometry = identifier(&geometry, name, &format!("covered_{name}"));
    }
    source.push_str(&geometry);
    source.push_str(TRAVERSAL);
    source
}

/// Replace a WGSL identifier without touching longer mangled identifiers.
pub(super) fn identifier(source: &str, from: &str, to: &str) -> String {
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    for (start, _) in source.match_indices(from) {
        let end = start + from.len();
        let is_ident = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
        if start < cursor
            || start > 0 && is_ident(source.as_bytes()[start - 1])
            || end < source.len() && is_ident(source.as_bytes()[end])
        {
            continue;
        }
        result.push_str(&source[cursor..start]);
        result.push_str(to);
        cursor = end;
    }
    result.push_str(&source[cursor..]);
    result
}

/// Indexed reads may contain nested indexing; balance brackets before replacing
/// them with a checked view accessor. All input is shipping WGSL, never assets.
pub(super) fn indexed_reads(source: &str, array: &str, accessor: &str) -> String {
    let marker = format!("{array}[");
    let mut result = String::with_capacity(source.len());
    let mut cursor = 0;
    while let Some(relative) = source[cursor..].find(&marker) {
        let start = cursor + relative;
        let input = start + marker.len();
        let mut depth = 1;
        let mut end = input;
        for (offset, byte) in source.as_bytes()[input..].iter().enumerate() {
            match byte {
                b'[' => depth += 1,
                b']' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                end = input + offset;
                break;
            }
        }
        assert_eq!(depth, 0, "balanced shipping WGSL index");
        result.push_str(&source[cursor..start]);
        result.push_str(accessor);
        result.push('(');
        result.push_str(&indexed_reads(&source[input..end], array, accessor));
        result.push(')');
        cursor = end + 1;
    }
    result.push_str(&source[cursor..]);
    result
}

const TRAVERSAL: &str = r#"
fn covered_trace(ri:u32)->array<u32,44> {
    let rb=ri*28u;
    covered_clear_hit(0u,0u);
    var best=covered_hit;
    if !covered_scene_valid() || !covered_trace_ray_footprint_valid(rb) {
        covered_clear_hit(0u,2u); return covered_hit;
    }
    let o=covered_ray_vec3(rb);
    let d=covered_ray_vec3(rb+4u);
    let tmin=covered_f(covered_ray_word(rb+3u));
    var closest=covered_f(covered_ray_word(rb+7u));
    if !covered_finite3(o) || !covered_finite3(d)
        || !covered_finite(tmin) || !covered_finite(closest)
        || tmin<0.0 || closest<tmin || dot(d,d)<=1e-20 {
        covered_clear_hit(0u,2u); return covered_hit;
    }
    var node=0u;
    var stack:array<u32,64>;
    var sp=0u;
    var steps=0u;
    loop {
        if steps>=nodes_length()/12u*2u+1u {
            covered_clear_hit(0u,2u); return covered_hit;
        }
        steps++;
        let nb=node*12u;
        if covered_slab(nb,o,d,tmin,closest) {
            let count=nodes_word(nb+8u);
            if count>0u {
                let start=nodes_word(nb+6u);
                for(var i=0u;i<count;i++) {
                    let ti=start+i;
                    let h=covered_tri_hit(ti*12u,o,d,tmin,closest);
                    if h.x<0.0 {continue;}
                    covered_interpolate(rb,ti,h.x,h.y,h.z);
                    var state=2u;
                    if covered_hit[0u]==1u {
                        let coverage=native_query_hit_coverage(covered_hit);
                        if coverage.valid {
                            covered_feedback_consider(ri,covered_hit);
                            // Fractional coverage still represents a boundary;
                            // transmittance estimators own its stochastic use.
                            if coverage.coverage==0.0 {continue;}
                            state=1u;
                        }
                    }
                    // Invalid coplanar material remains blocking regardless of
                    // leaf/BVH order. A strictly nearer hit may supersede it.
                    if state==1u && best[0u]==2u && h.x==closest {continue;}
                    closest=h.x;
                    best=covered_hit;
                    best[0u]=state;
                    best[1u]=triangles_word(ti*12u+9u);
                    best[2u]=bitcast<u32>(h.x);
                    best[5u]=ti;
                }
                if sp==0u {break;}
                sp--; node=stack[sp];
            } else {
                let left=node+1u;
                let right=nodes_word(nb+7u);
                let axis=nodes_word(nb+9u);
                var near=left; var far=right;
                if d[axis]<0.0 {near=right; far=left;}
                if sp>=64u {covered_clear_hit(0u,2u); return covered_hit;}
                stack[sp]=far; sp++; node=near;
            }
        } else {
            if sp==0u {break;}
            sp--; node=stack[sp];
        }
    }
    return best;
}
"#;
