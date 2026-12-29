//! Production AOV capture: the frame-path switch, target lifetime, and export.
//!
//! [`AovTarget`](crate::aov::AovTarget) and [`AovSet`] are the pieces; this
//! module is the wiring that makes a *real* frame produce a file. It owns four
//! responsibilities, and they are deliberately in one place so a caller cannot
//! enable capture without also getting the lifetime and degradation rules:
//!
//! 1. **The switch.** Capture is off unless
//!    [`PrismRenderPlugin::with_aov_output`](crate::plugin::PrismRenderPlugin::with_aov_output)
//!    named an output path. With the switch off the composite runs its
//!    historical pipeline and no AOV texture, staging buffer, or readback object
//!    is ever created, so the frame is bit-for-bit what it was before this
//!    module existed.
//! 2. **Target lifetime.** The plane stack is created lazily for the extent of
//!    the composite that is being captured, and recreated when that extent or
//!    the device generation changes. Nothing is allocated while the switch is
//!    off, and a stale stack is never bound to a new device.
//! 3. **One capture per frame.** [`AovCapture::composite_pass`] is the single
//!    decision point every production `target_pass` call site goes through. The
//!    first admitted composite of a frame carries the planes; later composites
//!    in the same frame (extra views) run the plain pipeline, because a second
//!    write into the same stack would overwrite the capture.
//! 4. **Non-blocking export.** The copy is submitted after the frame's own work
//!    and read back through [`RenderQueue::request_buffer_readback`], which is
//!    polled once per frame. A capture therefore completes on a later frame; the
//!    render thread never waits for a map, and every failure becomes a status
//!    value ([`AovStatus`]) instead of a panic.
//!
//! ## Capture geometry
//!
//! The stack is one `(width, 7 * height)` `Rgba16Float` texture, so the copy is a
//! single `copy_texture_to_buffer` of the whole image. Rows are padded to the
//! 256-byte copy alignment and unpadded here; because the seven layers are row
//! bands, unpadding row by row also de-interleaves them.

use std::path::{Path, PathBuf};

use prism_ecs::prelude::Resource;
use prism_render_architecture::lighting::contract::LightingPlan;
use prism_render_driver::{
    BufferDescriptor, BufferId, BufferReadback, BufferReadbackRange, BufferUsages, CommandEncoder,
    CopyCommand, Extent3d, Instance, RenderDevice, RenderQueue,
};
use prism_render_runtime::RenderRuntime;

use crate::aov::gpu::AovTarget;
use crate::aov::{AovChannel, AovError, AovSet};
use crate::lighting_gpu::{LightingCompositeMaterialBuffers, LightingGpuPass, LightingGpuState};
use crate::target::RenderTarget;

/// `copy_texture_to_buffer` requires each row to start on this boundary.
const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// Bytes one `Rgba16Float` texel occupies, which is also the row stride unit.
const BYTES_PER_TEXEL: u32 = 8;

/// What the last capture attempt did.
///
/// The render path never panics on a capture problem, so this value is the whole
/// diagnostic surface: read it through [`AovCapture::status`] to find out whether
/// a file was written, why it could not be, or that a capture is still in flight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AovStatus {
    /// Capture is enabled and no capture has been requested yet.
    Idle,
    /// A capture was submitted on `frame` and is waiting for its readback.
    Pending {
        /// Frame that requested the capture.
        frame: u64,
    },
    /// The most recent capture was written to `path` from `frame`.
    Written {
        /// File the channels were exported to.
        path: PathBuf,
        /// Frame the capture was taken from.
        frame: u64,
    },
    /// Capture is configured but cannot run, for a reason that is not transient.
    ///
    /// The usual cause is a frame too large for the plane stack (see
    /// [`AovTarget::new`]) or a color target the composite does not write. The
    /// frame still renders; only the export is missing.
    Unavailable {
        /// Human-readable cause, stable enough to assert on in a test.
        reason: String,
    },
    /// A capture was taken but writing it to disk failed.
    WriteFailed {
        /// Human-readable cause, including the operating system error.
        reason: String,
    },
}

/// The production AOV capture state for one renderer.
///
/// Created by
/// [`PrismRenderPlugin::with_aov_output`](crate::plugin::PrismRenderPlugin::with_aov_output)
/// and stored in the render world. When it is absent — the default — no call
/// site can capture, which is what keeps an AOV-free build identical to the
/// historical renderer.
pub struct AovCapture {
    output: PathBuf,
    status: AovStatus,
    /// Device generation the held GPU handles belong to.
    generation: u64,
    target: Option<AovTarget>,
    staged: Option<StagedBuffer>,
    pending: Option<PendingCapture>,
    /// Whether the composite admitted during this frame carried the planes.
    planes_live: bool,
    /// Whether this frame already gave its one capture to a composite.
    claimed: bool,
    frame: u64,
    captures: u64,
    write_failures: u64,
    last_skip: Option<String>,
}

impl Resource for AovCapture {}

impl core::fmt::Debug for AovCapture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AovCapture")
            .field("output", &self.output)
            .field("status", &self.status)
            .field("captures", &self.captures)
            .field("pending", &self.pending.is_some())
            .finish_non_exhaustive()
    }
}

/// The staging buffer one capture copies through.
#[derive(Clone, Copy, Debug)]
struct StagedBuffer {
    buffer: BufferId,
    bytes: u64,
}

/// A submitted capture whose readback has not completed yet.
struct PendingCapture {
    readback: Box<dyn BufferReadback>,
    width: u32,
    height: u32,
    /// Row stride of the captured image, in bytes, without copy padding.
    row_bytes: u32,
    /// Row stride the copy actually used, padded for `copy_texture_to_buffer`.
    padded_row_bytes: u32,
    /// Rows across all seven bands.
    rows: u32,
    frame: u64,
}

impl AovCapture {
    /// Creates capture state that exports to `output`.
    ///
    /// The parent directory is created if it does not exist, so a capture cannot
    /// fail late because the path was not prepared. A path that cannot be
    /// prepared is a startup error, reported by the plugin rather than silently
    /// dropped at frame time.
    pub fn new(output: impl Into<PathBuf>) -> Result<Self, AovError> {
        let output = output.into();
        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(AovError::Io)?;
            }
        }
        Ok(Self {
            output,
            status: AovStatus::Idle,
            generation: 0,
            target: None,
            staged: None,
            pending: None,
            planes_live: false,
            claimed: false,
            frame: 0,
            captures: 0,
            write_failures: 0,
            last_skip: None,
        })
    }

    /// The file this capture exports to.
    #[must_use]
    pub fn output(&self) -> &Path {
        &self.output
    }

    /// What the last capture attempt did.
    #[must_use]
    pub fn status(&self) -> &AovStatus {
        &self.status
    }

    /// How many captures have been written to disk.
    #[must_use]
    pub fn captures(&self) -> u64 {
        self.captures
    }

    /// How many captures were taken but could not be written.
    #[must_use]
    pub fn write_failures(&self) -> u64 {
        self.write_failures
    }

    /// Whether a capture is currently waiting for its readback.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Why the most recent frame did not capture, when it decided not to.
    ///
    /// A skip is not a failure: a frame with a registered response shader, an
    /// extra camera view, or a capture already in flight keeps rendering and
    /// simply does not claim the planes. `None` means the last frame either
    /// captured or never reached a composite.
    #[must_use]
    pub fn last_skip(&self) -> Option<&str> {
        self.last_skip.as_deref()
    }

    /// Starts a frame: clears the per-frame capture claim.
    pub(crate) fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        self.claimed = false;
        self.planes_live = false;
    }

    /// Forgets GPU handles that belong to a replaced device.
    ///
    /// A lost device invalidates every id it handed out, so the handles are
    /// dropped rather than destroyed — destroying them would target the new
    /// device, which never owned them.
    pub(crate) fn observe_generation(&mut self, generation: u64) {
        if self.generation != generation {
            self.generation = generation;
            self.target = None;
            self.staged = None;
            self.pending = None;
        }
    }

    /// Returns the plane stack for `width`×`height`, creating or resizing it.
    fn stack<D>(&mut self, device: &D, width: u32, height: u32) -> Option<AovTarget>
    where
        D: RenderDevice,
    {
        if let Some(target) = self.target {
            if target.width() == width && target.height() == height {
                return Some(target);
            }
            target.destroy(device);
            self.target = None;
        }
        match AovTarget::new(device, width, height) {
            Some(target) => {
                self.target = Some(target);
                if matches!(self.status, AovStatus::Unavailable { .. }) {
                    self.status = AovStatus::Idle;
                }
                Some(target)
            }
            None => {
                self.status = AovStatus::Unavailable {
                    reason: format!(
                        "a {width}x{height} frame needs a {}-row plane stack, which exceeds \
                         the device's 2D texture limit",
                        height.saturating_mul(AovChannel::COUNT as u32),
                    ),
                };
                None
            }
        }
    }

    /// Produces the composite pass for one call site — the single capture decision.
    ///
    /// Every production `target_pass` call site funnels through here so the
    /// switch, the lifetime, and the one-capture-per-frame rule live in exactly
    /// one place. With `capture` at `None` (the switch is off) this is exactly
    /// [`LightingGpuState::target_pass`], which is why an AOV-free frame is
    /// unchanged rather than merely equivalent.
    ///
    /// `registered_response_wgsl` names a runtime-registered composite program;
    /// the AOV pipeline is built from the built-in composite, so a registered
    /// frame is skipped with [`Self::last_skip`] set.
    pub(crate) fn composite_pass<I>(
        lighting: &LightingGpuState<I>,
        plan: &LightingPlan,
        target: &RenderTarget,
        runtime: &RenderRuntime<I>,
        camera_view_position: [f32; 3],
        buffers: LightingCompositeMaterialBuffers,
        registered_response_wgsl: Option<&str>,
        capture: Option<&mut AovCapture>,
    ) -> Option<LightingGpuPass>
    where
        I: Instance + 'static,
        I::Device: RenderDevice + Send + Sync + 'static,
        I::Queue: prism_render_driver::FrameSync,
    {
        let Some(capture) = capture else {
            return lighting.target_pass(
                plan,
                target,
                runtime,
                camera_view_position,
                buffers,
                registered_response_wgsl,
            );
        };
        capture.observe_generation(runtime.device_generation());

        let viewport = target.viewport();
        let admissible = match capture.admit(viewport.width, viewport.height, registered_response_wgsl) {
            Ok(extent) => extent,
            Err(skip) => {
                capture.last_skip = Some(skip);
                return lighting.target_pass(
                    plan,
                    target,
                    runtime,
                    camera_view_position,
                    buffers,
                    registered_response_wgsl,
                );
            }
        };

        let Some(stack) = capture.stack(runtime.device(), admissible.0, admissible.1) else {
            return lighting.target_pass(
                plan,
                target,
                runtime,
                camera_view_position,
                buffers,
                registered_response_wgsl,
            );
        };
        let Some(pass) =
            lighting.target_pass_with_aov(plan, target, runtime, camera_view_position, buffers, &stack)
        else {
            capture.status = AovStatus::Unavailable {
                reason: "the lighting state was built without an AOV composite pipeline"
                    .to_owned(),
            };
            return lighting.target_pass(
                plan,
                target,
                runtime,
                camera_view_position,
                buffers,
                registered_response_wgsl,
            );
        };
        capture.planes_live = true;
        capture.last_skip = None;
        Some(pass)
    }

    /// Decides whether this composite may carry the planes.
    ///
    /// Returns the extent to capture, or the reason this composite runs plain.
    fn admit(
        &mut self,
        width: u32,
        height: u32,
        registered_response_wgsl: Option<&str>,
    ) -> Result<(u32, u32), String> {
        if width == 0 || height == 0 {
            return Err("the composite target has no extent".to_owned());
        }
        // The production frame path always passes a source string: an empty one
        // is how it says "the built-in composite evaluates the response". A
        // non-empty source replaces the composite program with one keyed by the
        // link *and* the AOV variant
        // (`lighting_gpu::ensure_registered_composite_pipeline(.., aov)`), so the
        // program shape is no longer what blocks a capture. Frame shape is: the
        // surface-view graph requires every pass of a frame to composite with the
        // same pipeline, and per-view passes are built without an AOV target, so
        // a frame that renders views would mix the AOV and plain variants.
        if registered_response_wgsl.is_some_and(|source| !source.trim().is_empty()) {
            return Err(
                "a registered composite response program owns this frame, and AOV planes are \
                 only produced by the built-in composite"
                    .to_owned(),
            );
        }
        if self.claimed {
            return Err("an earlier composite in this frame already claimed the capture".to_owned());
        }
        if self.pending.is_some() {
            return Err("the previous capture is still waiting for its readback".to_owned());
        }
        self.claimed = true;
        Ok((width, height))
    }

    /// Copies the captured planes out and starts their readback.
    ///
    /// Call once per frame *after* the frame's own submission, so the composite
    /// that wrote the planes has executed in submission order. Does nothing when
    /// the frame did not capture.
    pub(crate) fn after_submit<D, Q>(&mut self, device: &D, queue: &Q)
    where
        D: RenderDevice,
        Q: RenderQueue,
    {
        if !self.planes_live {
            return;
        }
        self.planes_live = false;
        let Some(target) = self.target else {
            return;
        };
        let (width, height) = (target.width(), target.height());
        let row_bytes = match width.checked_mul(BYTES_PER_TEXEL) {
            Some(bytes) => bytes,
            None => {
                self.status = AovStatus::Unavailable {
                    reason: format!("a {width}-texel row overflows the copy layout"),
                };
                return;
            }
        };
        let padded_row_bytes = align_to(row_bytes, COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = height.saturating_mul(AovChannel::COUNT as u32);
        let bytes = u64::from(padded_row_bytes) * u64::from(rows);
        if bytes == 0 {
            return;
        }

        if self.staged.map(|staged| staged.bytes) != Some(bytes) {
            if let Some(staged) = self.staged.take() {
                device.destroy_buffer(staged.buffer);
            }
            let buffer = device.create_buffer(&BufferDescriptor {
                label: Some("aov-capture-staging".to_owned()),
                size: bytes,
                usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.staged = Some(StagedBuffer { buffer, bytes });
        }
        let Some(staged) = self.staged else {
            return;
        };

        let mut encoder = CommandEncoder::labeled("aov-capture-copy");
        encoder.push_transfer_pass(
            Some("aov-capture-planes".to_owned()),
            vec![CopyCommand::CopyTextureToBuffer {
                src: target.texture(),
                src_mip_level: 0,
                src_origin: [0, 0, 0],
                dst: staged.buffer,
                dst_offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(rows),
                size: Extent3d::new_2d(width, rows),
            }],
        );
        queue.submit(&[encoder.finish()]);

        let range = BufferReadbackRange {
            buffer: staged.buffer,
            offset: 0,
            size: bytes,
        };
        match queue.request_buffer_readback(&[range], bytes) {
            Ok(readback) => {
                let frame = self.frame;
                self.pending = Some(PendingCapture {
                    readback,
                    width,
                    height,
                    row_bytes,
                    padded_row_bytes,
                    rows,
                    frame,
                });
                self.status = AovStatus::Pending { frame };
            }
            Err(error) => {
                self.status = AovStatus::Unavailable {
                    reason: format!("the queue refused the capture readback: {error:?}"),
                };
            }
        }
    }

    /// Advances a pending capture and writes the file when its bytes arrive.
    ///
    /// Returns the path that was written, so a caller that wants to wait (a test,
    /// or a capture-once helper) can drive it to completion; the frame path calls
    /// this and ignores the result. The device must have been polled for the
    /// readback to make progress, which the renderer does every frame.
    pub(crate) fn poll(&mut self) -> Option<&Path> {
        let pending = self.pending.as_mut()?;
        let mut ranges = match pending.readback.try_complete() {
            Ok(None) => return None,
            Ok(Some(ranges)) => ranges,
            Err(error) => {
                self.pending = None;
                self.status = AovStatus::Unavailable {
                    reason: format!("the capture readback failed: {error:?}"),
                };
                return None;
            }
        };
        let Some(pending) = self.pending.take() else {
            return None;
        };
        let Some(bytes) = ranges.pop() else {
            self.status = AovStatus::Unavailable {
                reason: "the capture readback returned no range".to_owned(),
            };
            return None;
        };
        match self.write_capture(&pending, &bytes) {
            Ok(()) => Some(&self.output),
            Err(error) => {
                self.write_failures += 1;
                self.status = AovStatus::WriteFailed {
                    reason: error.to_string(),
                };
                None
            }
        }
    }

    /// Turns the raw rows into an [`AovSet`] and writes the EXR file.
    fn write_capture(&mut self, pending: &PendingCapture, bytes: &[u8]) -> Result<(), AovError> {
        let Some(staged) = self.staged else {
            return Err(AovError::Capture("the staging buffer was released"));
        };
        if bytes.len() < staged.bytes as usize {
            return Err(AovError::Capture("the capture readback is short"));
        }
        let planes = unstack_rows(
            bytes,
            pending.width,
            pending.height,
            pending.row_bytes,
            pending.padded_row_bytes,
        )?;
        let set = AovSet::from_stacked_planes(pending.width, pending.height, &planes)
            .ok_or(AovError::Capture("the capture does not describe a full channel stack"))?;
        set.write_exr(&self.output)?;
        self.captures = self.captures.saturating_add(1);
        self.status = AovStatus::Written {
            path: self.output.clone(),
            frame: pending.frame,
        };
        Ok(())
    }

    /// Releases every GPU handle. Call before dropping a device.
    pub(crate) fn destroy<D>(&mut self, device: &D)
    where
        D: RenderDevice,
    {
        if let Some(target) = self.target.take() {
            target.destroy(device);
        }
        if let Some(staged) = self.staged.take() {
            device.destroy_buffer(staged.buffer);
        }
        self.pending = None;
    }
}

/// Rounds `value` up to the next multiple of `align` (a power of two).
const fn align_to(value: u32, align: u32) -> u32 {
    (value + align - 1) & !(align - 1)
}

/// Unpads and de-interleaves the captured rows into stacked RGBA planes.
///
/// The plane stack is row bands, so walking rows in order already yields the
/// channels in [`AovChannel::layer_index`] order; only the padding and the
/// half-float decoding have to be undone.
fn unstack_rows(
    bytes: &[u8],
    width: u32,
    height: u32,
    row_bytes: u32,
    padded_row_bytes: u32,
) -> Result<Vec<[f32; 4]>, AovError> {
    let rows = height
        .checked_mul(AovChannel::COUNT as u32)
        .ok_or(AovError::Capture("the plane stack height overflows"))?;
    let expected = (rows as usize)
        .checked_mul(padded_row_bytes as usize)
        .ok_or(AovError::Capture("the capture size overflows"))?;
    if bytes.len() < expected {
        return Err(AovError::Capture("the capture readback is shorter than its layout"));
    }
    let mut planes = Vec::with_capacity((width as usize) * (height as usize) * AovChannel::COUNT);
    for row in 0..rows as usize {
        let start = row * padded_row_bytes as usize;
        let line = &bytes[start..start + row_bytes as usize];
        for texel in line.chunks_exact(BYTES_PER_TEXEL as usize) {
            let mut rgba = [0.0_f32; 4];
            for (lane, sample) in rgba.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([texel[lane * 2], texel[lane * 2 + 1]]);
                *sample = prism_render_architecture::particle::half_float_f16::f16_bits_to_f32(bits);
            }
            planes.push(rgba);
        }
    }
    Ok(planes)
}

#[cfg(test)]
#[path = "../../text/unit/aov_capture.rs"]
mod aov_capture_tests;
