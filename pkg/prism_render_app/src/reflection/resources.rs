//! `GPU` resources and upload bookkeeping for the composite reflection
//! provider.
//!
//! The reflection lane adds five group-0 bindings (`2`, `3`, `7`, `8`, `9`) that
//! are all textures, one sampler and one 16-byte uniform — never a storage
//! buffer, because the composite lane already sits on the
//! `max_storage_buffers_per_shader_stage = 8` baseline (`9` with bindless). See
//! [`super`] for the energy split and [`super::bake`] for the `CPU` data.
//!
//! # Fallback contract
//!
//! A bundle always owns *valid* resources: a `128`-edge, zeroed radiance cube
//! (all 8 mips), a zeroed `16`-edge irradiance cube and a zeroed `DFG` lattice.
//! The uniform buffer starts with [`ReflectionUniforms::absent`], whose
//! `flags = 0` makes [`super::composite`]'s entry helper return exactly
//! `vec3(0.0)` before touching a texture. Consequences:
//!
//! * a frame with no environment is bit-identical to the pre-wiring frame;
//! * a device generation change can rebuild the bundle without a second
//!   upload path, because the new textures are already bindable and black;
//! * every degradation has a structured [`ReflectionFallback`] reason instead
//!   of a silently missing binding — a dark reflection plane must always be
//!   explainable.

use std::sync::{Arc, Mutex};

use prism_render_driver::{
    BufferDescriptor, BufferId, BufferUsages, Extent3d, ImageDataLayout, RenderDevice, RenderQueue,
    SamplerId, TextureDescriptor, TextureDimension, TextureFormat, TextureId, TextureUsages,
    TextureViewDescriptor, TextureViewDimension, TextureViewId, TextureWrite,
};

use super::bake::{BakedEnvironment, EnvironmentBakeError};
use super::composite::ReflectionUniforms;
use super::{
    REFLECTION_DFG_SIZE, REFLECTION_ENV_CUBE_EDGE, REFLECTION_ENV_MIP_COUNT,
    REFLECTION_IRRADIANCE_EDGE, REFLECTION_UNIFORM_BYTES,
};

/// The five resource ids that make up the reflection bindings of static group 0.
///
/// `Copy` so a [`crate::lighting_gpu::LightingGpuPass`] can hold it directly;
/// the ids are stable for the lifetime of one bundle and are recreated only when
/// the device generation changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReflectionBindings {
    /// `@binding(2)` prefiltered radiance cube, `Rgba16Float`, 8 mips.
    pub environment: TextureViewId,
    /// `@binding(3)` cosine-convolved irradiance cube, `Rgba16Float`.
    pub irradiance: TextureViewId,
    /// `@binding(7)` filtering sampler shared by both cubes.
    pub sampler: SamplerId,
    /// `@binding(8)` `DFG` lattice, `Rg16Float`.
    pub dfg: TextureViewId,
    /// `@binding(9)` [`ReflectionUniforms`].
    pub uniforms: BufferId,
}

/// Why the reflection lane is not showing a resident environment.
///
/// `None` fallback means a baked environment is uploaded and the lane is live.
/// Every variant is *display* degradation only: the composite still runs, the
/// direct channel is untouched, and the reflection lane reads zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflectionFallback {
    /// No environment was authored for this frame; the lane adds nothing.
    NotAuthored,
    /// A bake arrived at a resolution the production upload allocation does not
    /// match (`128`/`8`/`16`/`32`); the previous environment stays resident.
    GeometryMismatch,
    /// The bundle was rebuilt on a new device generation and the resident
    /// environment has not been re-uploaded yet.
    AwaitingDeviceUpload,
}

impl ReflectionFallback {
    /// A stable lowercase identifier for logs and diagnostics snapshots.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotAuthored => "not-authored",
            Self::GeometryMismatch => "geometry-mismatch",
            Self::AwaitingDeviceUpload => "awaiting-device-upload",
        }
    }
}

impl core::fmt::Display for ReflectionFallback {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Snapshot of the reflection provider state for logs and acceptance output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionDiagnostics {
    /// Whether a baked environment is resident *and* uploaded.
    pub environment_resident: bool,
    /// Monotonic environment revision; changes force a camera-group rebuild.
    pub revision: u64,
    /// Mip count declared to the shader (`reflection_uniforms.mip_count`).
    pub mip_count: u32,
    /// Irradiance cube edge declared to the shader.
    pub irradiance_edge: u32,
    /// `DFG` lattice edge.
    pub dfg_size: u32,
    /// Why the lane is dark, or `None` when it is live.
    pub fallback: Option<ReflectionFallback>,
    /// Last rejected bake, if any; kept after a successful upload so a one-off
    /// rejection is not lost.
    pub last_error: Option<EnvironmentBakeError>,
}

impl ReflectionDiagnostics {
    /// One human-readable line, used by the `D2` acceptance test output.
    #[must_use]
    pub fn summary(&self) -> String {
        let status = match self.fallback {
            None => "resident".to_string(),
            Some(reason) => format!("fallback={reason}"),
        };
        let error = match self.last_error {
            None => String::new(),
            Some(error) => format!(", last_error={error}"),
        };
        format!(
            "reflection env={} revision={} mips={} irradiance={} dfg={} {status}{error}",
            self.environment_resident,
            self.revision,
            self.mip_count,
            self.irradiance_edge,
            self.dfg_size
        )
    }
}

/// The `GPU` allocations a bundle owns for the reflection lane.
///
/// Created once per bundle with the production geometry and zero contents, so
/// the static bind group can always be created before an environment exists.
#[derive(Clone, Copy, Debug)]
pub struct ReflectionTargets {
    /// The five ids wired into static group 0.
    pub bindings: ReflectionBindings,
    /// Prefiltered radiance cube texture (writes go through `bindings`' view).
    pub environment: TextureId,
    /// Irradiance cube texture.
    pub irradiance: TextureId,
    /// `DFG` lattice texture.
    pub dfg: TextureId,
    /// The 16-byte uniform buffer.
    pub uniforms: BufferId,
}

impl ReflectionTargets {
    /// Allocates the production reflection resources and writes the absent
    /// uniform.
    ///
    /// Textures are created with [`TextureUsages::TEXTURE_BINDING`] |
    /// [`TextureUsages::COPY_DST`] and a matching cube/2D view. `wgpu` (and the
    /// driver's null backend) zero-initialise new textures, so the initial state
    /// is a valid black environment that the absent `flags` never samples.
    #[must_use]
    pub fn create<D: RenderDevice, Q: RenderQueue>(device: &D, queue: &Q) -> Self {
        let environment = device.create_texture(&TextureDescriptor {
            label: Some("reflection-environment-cube".into()),
            size: Extent3d {
                width: REFLECTION_ENV_CUBE_EDGE,
                height: REFLECTION_ENV_CUBE_EDGE,
                depth_or_array_layers: 6,
            },
            mip_level_count: REFLECTION_ENV_MIP_COUNT,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        });
        let environment_view = device.create_texture_view(
            environment,
            &TextureViewDescriptor {
                label: Some("reflection-environment-cube-view".into()),
                dimension: TextureViewDimension::Cube,
                ..TextureViewDescriptor::default()
            },
        );
        let irradiance = device.create_texture(&TextureDescriptor {
            label: Some("reflection-irradiance-cube".into()),
            size: Extent3d {
                width: REFLECTION_IRRADIANCE_EDGE,
                height: REFLECTION_IRRADIANCE_EDGE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        });
        let irradiance_view = device.create_texture_view(
            irradiance,
            &TextureViewDescriptor {
                label: Some("reflection-irradiance-cube-view".into()),
                dimension: TextureViewDimension::Cube,
                ..TextureViewDescriptor::default()
            },
        );
        let dfg = device.create_texture(&TextureDescriptor {
            label: Some("reflection-dfg-lut".into()),
            size: Extent3d::new_2d(REFLECTION_DFG_SIZE, REFLECTION_DFG_SIZE),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rg16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        });
        let dfg_view = device.create_texture_view(dfg, &TextureViewDescriptor::default());
        let sampler = device.create_sampler(&prism_render_driver::SamplerDescriptor {
            label: Some("reflection-environment-sampler".into()),
            mag_filter: prism_render_driver::FilterMode::Linear,
            min_filter: prism_render_driver::FilterMode::Linear,
            mipmap_filter: prism_render_driver::FilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: (REFLECTION_ENV_MIP_COUNT - 1) as f32,
            ..prism_render_driver::SamplerDescriptor::default()
        });
        let uniforms = device.create_buffer(&BufferDescriptor {
            label: Some("reflection-uniforms".into()),
            size: REFLECTION_UNIFORM_BYTES,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(uniforms, 0, &ReflectionUniforms::absent().to_bytes());
        Self {
            bindings: ReflectionBindings {
                environment: environment_view,
                irradiance: irradiance_view,
                sampler,
                dfg: dfg_view,
                uniforms,
            },
            environment,
            irradiance,
            dfg,
            uniforms,
        }
    }

    /// Writes the absent uniform so the provider returns exactly zero.
    pub fn write_absent<Q: RenderQueue>(&self, queue: &Q) {
        queue.write_buffer(self.uniforms, 0, &ReflectionUniforms::absent().to_bytes());
    }

    /// Uploads one baked environment: every mip and face, the irradiance cube and
    /// the `DFG` lattice, then flips the uniform flags on.
    ///
    /// All writes go through `Queue::write_texture`/`write_buffer` before the
    /// next submit, so a single dispatch never observes a half-written cube.
    pub fn upload<Q: RenderQueue>(&self, queue: &Q, environment: &BakedEnvironment) {
        for (mip, level) in environment.levels().iter().enumerate() {
            let edge = level.edge();
            for (face, texels) in level.faces().iter().enumerate() {
                let bytes = rgba16f_bytes(texels);
                queue.write_texture(
                    TextureWrite {
                        texture: self.environment,
                        mip_level: mip as u32,
                        origin: [0, 0, face as u32],
                        size: Extent3d::new_2d(edge, edge),
                    },
                    &bytes,
                    ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(edge * 8),
                        rows_per_image: Some(edge),
                    },
                );
            }
        }
        let irradiance = environment.irradiance();
        for (face, texels) in irradiance.faces().iter().enumerate() {
            let bytes = rgba16f_bytes(texels);
            queue.write_texture(
                TextureWrite {
                    texture: self.irradiance,
                    mip_level: 0,
                    origin: [0, 0, face as u32],
                    size: Extent3d::new_2d(irradiance.edge(), irradiance.edge()),
                },
                &bytes,
                ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(irradiance.edge() * 8),
                    rows_per_image: Some(irradiance.edge()),
                },
            );
        }
        let dfg = environment.dfg();
        queue.write_texture(
            TextureWrite {
                texture: self.dfg,
                mip_level: 0,
                origin: [0, 0, 0],
                size: Extent3d::new_2d(dfg.size(), dfg.size()),
            },
            &dfg.to_rg16f_bytes(),
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(dfg.size() * 4),
                rows_per_image: Some(dfg.size()),
            },
        );
        let uniforms = ReflectionUniforms::uploaded(environment.mip_count(), irradiance.edge());
        queue.write_buffer(self.uniforms, 0, &uniforms.to_bytes());
    }
}

/// Packs RGB radiance texels as tightly packed `Rgba16Float`, `alpha = 1`.
fn rgba16f_bytes(texels: &[[f32; 3]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(texels.len() * 8);
    for texel in texels {
        for channel in texel {
            bytes.extend_from_slice(
                &prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(*channel)
                    .to_le_bytes(),
            );
        }
        bytes.extend_from_slice(
            &prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(1.0)
                .to_le_bytes(),
        );
    }
    bytes
}

/// Mutex-protected bookkeeping shared by all frames of one lighting state.
#[derive(Debug, Default)]
struct ReflectionUploadState {
    environment: Option<Arc<BakedEnvironment>>,
    revision: u64,
    uploaded_revision: Option<u64>,
    uploaded_target: Option<TextureId>,
    fallback: Option<ReflectionFallback>,
    last_error: Option<EnvironmentBakeError>,
}

/// Owns the baked environment and decides when a bundle needs an upload.
///
/// The environment is scene-level state, like the shadow planner inputs, so it
/// lives beside the replay handle rather than inside the bundle: a bundle can be
/// replayed or rebuilt without losing the authored environment, and the next
/// [`Self::sync`] re-uploads into whatever targets that bundle owns.
#[derive(Debug, Default)]
pub struct ReflectionGpuState {
    inner: Mutex<ReflectionUploadState>,
}

impl ReflectionGpuState {
    /// Creates state with no environment, which reads as
    /// [`ReflectionFallback::NotAuthored`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs (or clears) the baked environment for subsequent frames.
    ///
    /// `None` reverts to the absent uniform, so the lane returns exactly zero.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentBakeError::Upload`] with an
    /// [`super::env::EnvironmentUploadError::InvalidEdge`] carrying
    /// [`super::REFLECTION_ENV_CUBE_EDGE`] when the bake does not match the
    /// production upload allocation. The previous environment stays resident and
    /// [`ReflectionDiagnostics::fallback`] becomes
    /// [`ReflectionFallback::GeometryMismatch`]; the lane keeps the *old*
    /// radiance rather than sampling a resized texture.
    pub fn set_environment(
        &self,
        environment: Option<BakedEnvironment>,
    ) -> Result<(), EnvironmentBakeError> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match environment {
            None => {
                inner.environment = None;
                inner.revision = inner.revision.wrapping_add(1);
                inner.uploaded_revision = None;
                inner.fallback = Some(ReflectionFallback::NotAuthored);
                Ok(())
            }
            Some(environment) => {
                if !environment.matches_upload_geometry() {
                    let error = EnvironmentBakeError::Upload(
                        super::env::EnvironmentUploadError::InvalidEdge {
                            edge: REFLECTION_ENV_CUBE_EDGE,
                        },
                    );
                    inner.last_error = Some(error);
                    inner.fallback = Some(ReflectionFallback::GeometryMismatch);
                    return Err(error);
                }
                inner.environment = Some(Arc::new(environment));
                inner.revision = inner.revision.wrapping_add(1);
                inner.last_error = None;
                Ok(())
            }
        }
    }

    /// The current environment revision; a camera bind group is only valid for
    /// one revision because it embeds the uniform buffer and cube views.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .revision
    }

    /// Uploads the resident environment into `targets` when they are new or the
    /// revision changed, and returns the bindings a pass should use.
    ///
    /// Cheap on the steady-state path: one mutex lock, two integer comparisons.
    pub fn sync<Q: RenderQueue>(
        &self,
        queue: &Q,
        targets: &ReflectionTargets,
    ) -> (ReflectionBindings, Option<ReflectionFallback>) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let targets_changed = inner.uploaded_target != Some(targets.environment);
        if targets_changed {
            inner.uploaded_target = Some(targets.environment);
            inner.uploaded_revision = None;
        }
        let environment = inner.environment.clone();
        match environment {
            None => {
                if targets_changed {
                    targets.write_absent(queue);
                }
                inner.fallback = Some(ReflectionFallback::NotAuthored);
            }
            Some(environment) => {
                if inner.uploaded_revision != Some(inner.revision) {
                    targets.upload(queue, &environment);
                    inner.uploaded_revision = Some(inner.revision);
                }
                inner.fallback = None;
            }
        }
        (targets.bindings, inner.fallback)
    }

    /// Snapshot for logs and the `D2` acceptance output.
    #[must_use]
    pub fn diagnostics(&self) -> ReflectionDiagnostics {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let resident = inner.environment.is_some()
            && inner.uploaded_revision == Some(inner.revision)
            && inner.fallback.is_none();
        ReflectionDiagnostics {
            environment_resident: resident,
            revision: inner.revision,
            mip_count: inner
                .environment
                .as_ref()
                .map_or(REFLECTION_ENV_MIP_COUNT, |environment| {
                    environment.mip_count()
                }),
            irradiance_edge: inner
                .environment
                .as_ref()
                .map_or(REFLECTION_IRRADIANCE_EDGE, |environment| {
                    environment.irradiance().edge()
                }),
            dfg_size: inner
                .environment
                .as_ref()
                .map_or(REFLECTION_DFG_SIZE, |environment| environment.dfg().size()),
            fallback: inner.fallback,
            last_error: inner.last_error,
        }
    }
}
