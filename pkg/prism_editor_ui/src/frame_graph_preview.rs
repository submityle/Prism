//! Exact-capture texture inspection, retained Loom controls and real pixels.
//! Upload the image through the viewport compositor using actual keyed layout,
//! effective dock clip and DPI; custom nodes alone do not paint image pixels.

use crate::{UiEvent, UiTrigger};
use prism_editor_profiler::{
    capture::CaptureHandle,
    gpu_preview::{
        TexturePreview, TexturePreviewBinding, TexturePreviewDisplay, TexturePreviewError,
        TexturePreviewLimits, TexturePreviewProducer, TexturePreviewResult,
    },
    runtime_preview::RuntimePreviewSubmission,
    CapturedResourceLayout,
};
use prism_editor_viewport::image::{ImageError, ImageHandle, ImageQuad, ImageRenderer};
use prism_ui::{
    style::{Keyword, StyleProp, StyleValue},
    Element,
};
use std::{collections::BTreeMap, sync::Arc};

/// Hard ceiling on full-resolution displayed texels, checked before conversion.
pub const MAX_FRAME_GRAPH_PREVIEW_PIXELS: u64 = 4 * 1024 * 1024;

/// CPU publication and aggregate cross-producer GPU request admission bounds.
#[derive(Clone, Copy, Debug)]
pub struct FrameGraphPreviewLimits {
    /// Full-resolution pixels; never substitute a mock image or thumbnail.
    pub max_pixels: u64,
    /// Combined native texel and converted RGBA8 bytes retained by the slot.
    pub max_bytes: u64,
    /// Maximum source width or height.
    pub max_edge: u32,
    /// Maximum logical edge of the aspect-preserving Loom image anchor.
    pub display_edge: u32,
    /// All reserved, running and cancelled-but-undrained requests together.
    pub max_requests: usize,
    /// Sum of reserved padded staging ceilings, across all runtime frames.
    pub max_staging_bytes: u64,
}
impl Default for FrameGraphPreviewLimits {
    fn default() -> Self {
        Self {
            max_pixels: 1024 * 1024,
            max_bytes: 32 * 1024 * 1024,
            max_edge: 4096,
            display_edge: 512,
            max_requests: 3,
            max_staging_bytes: 128 * 1024 * 1024,
        }
    }
}
/// Real publication state; absence/errors never masquerade as captured pixels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameGraphPreviewState {
    /// No pass/resource pair selected.
    Empty,
    /// A valid subresource is selected, awaiting host capture.
    Selected,
    /// Admission is reserved, or an actual capture is awaiting readback.
    Pending,
    /// Real producer pixels have been published.
    Ready,
    /// Current request failed; an earlier valid image may remain.
    Failed(TexturePreviewError),
}
/// Rejections preserve prior pixels; producer failures update the status only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameGraphPreviewError {
    /// Zero or excessive configuration.
    InvalidLimits,
    /// Resource is not a single-sample D2 texture or subresource is absent.
    InvalidSelection,
    /// Raw plus display pixels exceed independent UI bounds.
    Capacity,
    /// Another controller/publication/selection/request owns the result.
    StaleRequest,
    /// Event belongs to an older retained subtree.
    StaleView,
    /// No selection or an existing capture is pending.
    InvalidState,
    /// Target/event is absent from the displayed subtree.
    UnboundEvent,
    /// Invalid channel, finite range, exposure or display policy.
    InvalidDisplay,
    /// Nonfinite or out-of-bounds canvas zoom, pan, pointer or geometry.
    InvalidTransform,
    /// Producer rejected recording or reported a GPU failure.
    Capture(TexturePreviewError),
}
impl std::fmt::Display for FrameGraphPreviewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "frame graph preview: {self:?}")
    }
}
impl std::error::Error for FrameGraphPreviewError {}

/// Opaque request fence and actual producer handle. Keep until completion, even
/// after a selection change. Cancellation retains its ledger charge until drain.
#[derive(Clone, Debug)]
pub struct FrameGraphPreviewRequest {
    stamp: Arc<()>,
    handle: CaptureHandle,
    binding: TexturePreviewBinding,
    mip: u32,
    layer: u32,
}
impl FrameGraphPreviewRequest {
    /// Actual manual-producer or owned-runtime capture handle.
    pub const fn handle(&self) -> CaptureHandle {
        self.handle
    }
    /// Exact report Arc and pass/resource pair at the selected copy point.
    pub fn binding(&self) -> &TexturePreviewBinding {
        &self.binding
    }
    /// Selected mip.
    pub const fn mip(&self) -> u32 {
        self.mip
    }
    /// Selected array layer.
    pub const fn layer(&self) -> u32 {
        self.layer
    }
}
/// Admission acquired before the host submits GPU work. Selection changes do
/// not release it. Submit with exactly capture_limits(), then bind the actual
/// submission, or explicitly abandon it if submission failed before publication.
pub struct FrameGraphPreviewReservation {
    stamp: Arc<()>,
    binding: TexturePreviewBinding,
    mip: u32,
    layer: u32,
    limits: TexturePreviewLimits,
}
impl FrameGraphPreviewReservation {
    /// Exact selected capture identity.
    pub fn binding(&self) -> &TexturePreviewBinding {
        &self.binding
    }
    /// Selected mip and array layer.
    pub const fn subresource(&self) -> [u32; 2] {
        [self.mip, self.layer]
    }
    /// Authoritative single-request limits to pass to RuntimePreviewFrame::submit.
    /// The reserved ceiling includes row padding; no format rules are duplicated.
    pub const fn capture_limits(&self) -> TexturePreviewLimits {
        self.limits
    }
}
struct PreviewFlight {
    stamp: Arc<()>,
    bytes: u64,
    request: Option<FrameGraphPreviewRequest>,
    submission: Option<RuntimePreviewSubmission>,
    cancelled: bool,
}
/// Real sRGB RGBA8 data tied to a Loom layout anchor. This is not itself a draw
/// command. Upload, then prepare/encode the shared viewport compositor.
#[derive(Clone, Debug)]
pub struct FrameGraphPreviewImage {
    pixels: Arc<[u8]>,
    source: Arc<TexturePreview>,
}
impl FrameGraphPreviewImage {
    /// Exact keyed image node in the bound tree.
    pub const fn visual_key(&self) -> &'static str {
        "frame-graph:preview:image"
    }
    /// Immutable native numeric source, including precise pixel inspection.
    pub fn source(&self) -> &Arc<TexturePreview> {
        &self.source
    }
    /// Actual full-resolution, tightly packed sRGB straight-alpha pixels.
    pub fn rgba8(&self) -> &[u8] {
        &self.pixels
    }
    /// Register actual pixels through the same renderer used for content images.
    /// Retain this handle while this image Arc remains current.
    pub fn upload(&self, renderer: &mut ImageRenderer) -> Result<ImageHandle, ImageError> {
        renderer.upload(self.source.width(), self.source.height(), &self.pixels)
    }
}
/// Real display controls; capture is an explicit asynchronous host action.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrameGraphPreviewAction {
    /// Host reserves and submits the selected runtime frame, or begins a manual capture.
    Capture,
    /// RGBA color or a single numeric component.
    Channel(Option<usize>),
    /// Exposure in stops.
    Exposure(f32),
    /// Explicit Reinhard tone mapping.
    Reinhard(bool),
    /// Explicit linear diagnostic range.
    Range([f64; 2]),
    /// Absolute canvas magnification relative to its fitted image.
    Zoom(f32),
    /// Absolute canvas translation in logical pixels.
    Pan([f32; 2]),
    /// Restore fitted scale and centered image.
    ResetView,
    /// Change subresource, invalidating the old image and request.
    Subresource {
        /// Requested mip.
        mip: u32,
        /// Requested array layer.
        layer: u32,
    },
}
/// Real keyed controls and optional real image publication.
#[derive(Clone, Debug)]
pub struct BoundFrameGraphPreview {
    element: Element,
    bindings: BTreeMap<String, FrameGraphPreviewAction>,
    image: Option<Arc<FrameGraphPreviewImage>>,
    stamp: Arc<()>,
    zoom: f32,
    pan: [f32; 2],
}
impl BoundFrameGraphPreview {
    /// Mount/reconcile as part of the frame-graph panel.
    pub fn element(&self) -> &Element {
        &self.element
    }
    /// Real image and keyed layout anchor, if published.
    pub fn image(&self) -> Option<&Arc<FrameGraphPreviewImage>> {
        self.image.as_ref()
    }
    /// Register these controls using actual retained hit rectangles.
    pub fn bindings(&self) -> impl Iterator<Item = (&str, UiTrigger)> {
        self.bindings
            .keys()
            .map(|k| (k.as_str(), UiTrigger::Activate))
    }
    /// Synchronize the actual display-image revision, including channel/exposure
    /// conversions. Zoom/pan reuse the same upload. Keep this residency tuple
    /// with its renderer and reset it when clearing/replacing that renderer.
    /// Replacement uploads before eviction: budget for two images temporarily;
    /// any rejected upload preserves the old resident image and prepared frame.
    pub fn sync_image(
        &self,
        renderer: &mut ImageRenderer,
        resident: &mut Option<(Arc<FrameGraphPreviewImage>, ImageHandle)>,
    ) -> Result<Option<ImageHandle>, ImageError> {
        let Some(image) = &self.image else {
            if let Some((_, handle)) = resident.as_ref() {
                renderer.remove(handle)?;
            }
            *resident = None;
            return Ok(None);
        };
        if let Some((previous, handle)) = resident.as_ref()
            && Arc::ptr_eq(previous, image)
        {
            return Ok(Some(handle.clone()));
        }
        let handle = image.upload(renderer)?;
        if let Some((_, old_handle)) = resident.as_ref()
            && let Err(error) = renderer.remove(old_handle)
        {
            renderer.remove(&handle)?;
            return Err(error);
        }
        *resident = Some((image.clone(), handle.clone()));
        Ok(Some(handle))
    }
    /// Actual physical compositor geometry from the retained image-anchor rect
    /// and effective dock clip, both in logical pixels. Zoom/pan alter the quad
    /// while its clipping rectangle stays fixed. Apply DPI exactly once here.
    pub fn image_quad(
        &self,
        image: ImageHandle,
        viewport: [f32; 4],
        clip: [f32; 4],
        dpi: f32,
    ) -> Result<ImageQuad, FrameGraphPreviewError> {
        validate_rect(viewport, false)?;
        validate_rect(clip, true)?;
        if !dpi.is_finite() || !(0.125..=16.).contains(&dpi) {
            return Err(FrameGraphPreviewError::InvalidTransform);
        }
        let source = self
            .image
            .as_ref()
            .ok_or(FrameGraphPreviewError::InvalidState)?
            .source();
        let fit = (viewport[2] / source.width() as f32).min(viewport[3] / source.height() as f32);
        let width = source.width() as f32 * fit * self.zoom;
        let height = source.height() as f32 * fit * self.zoom;
        let left = viewport[0] + (viewport[2] - width) * 0.5 + self.pan[0];
        let top = viewport[1] + (viewport[3] - height) * 0.5 + self.pan[1];
        let clip_left = viewport[0].max(clip[0]);
        let clip_top = viewport[1].max(clip[1]);
        let clip_right = (viewport[0] + viewport[2]).min(clip[0] + clip[2]);
        let clip_bottom = (viewport[1] + viewport[3]).min(clip[1] + clip[3]);
        Ok(ImageQuad {
            image,
            rect: [left * dpi, top * dpi, width * dpi, height * dpi],
            clip: [
                clip_left * dpi,
                clip_top * dpi,
                (clip_right - clip_left).max(0.) * dpi,
                (clip_bottom - clip_top).max(0.) * dpi,
            ],
            opacity: 1.,
        })
    }
}
/// One CPU image slot and a bounded cross-frame request ledger. Runtime
/// submissions stay owned until real readback drainage, including cancellation.
pub struct FrameGraphPreviewController {
    limits: FrameGraphPreviewLimits,
    binding: Option<TexturePreviewBinding>,
    mip: u32,
    layer: u32,
    display: TexturePreviewDisplay,
    zoom: f32,
    pan: [f32; 2],
    image: Option<Arc<FrameGraphPreviewImage>>,
    state: FrameGraphPreviewState,
    request_stamp: Arc<()>,
    view_stamp: Arc<()>,
    flights: Vec<PreviewFlight>,
}
impl Default for FrameGraphPreviewController {
    fn default() -> Self {
        Self::new(FrameGraphPreviewLimits::default()).expect("valid preview limits")
    }
}
impl FrameGraphPreviewController {
    /// Create an empty bounded inspection slot.
    pub fn new(limits: FrameGraphPreviewLimits) -> Result<Self, FrameGraphPreviewError> {
        if limits.max_pixels == 0
            || limits.max_pixels > MAX_FRAME_GRAPH_PREVIEW_PIXELS
            || limits.max_bytes == 0
            || limits.max_bytes > 128 * 1024 * 1024
            || limits.max_edge == 0
            || limits.max_edge > 16384
            || !(32..=1024).contains(&limits.display_edge)
            || limits.max_requests == 0
            || limits.max_requests > 64
            || limits.max_staging_bytes == 0
            || limits.max_staging_bytes > 512 * 1024 * 1024
        {
            return Err(FrameGraphPreviewError::InvalidLimits);
        }
        Ok(Self {
            limits,
            binding: None,
            mip: 0,
            layer: 0,
            display: TexturePreviewDisplay::default(),
            zoom: 1.,
            pan: [0.; 2],
            image: None,
            state: FrameGraphPreviewState::Empty,
            request_stamp: Arc::new(()),
            view_stamp: Arc::new(()),
            flights: Vec::new(),
        })
    }
    /// Exact selected report and pass/resource pair.
    pub fn binding(&self) -> Option<&TexturePreviewBinding> {
        self.binding.as_ref()
    }
    /// Current mip/layer for a host-owned runtime submission, if selected.
    pub fn subresource(&self) -> Option<[u32; 2]> {
        self.binding.as_ref().map(|_| [self.mip, self.layer])
    }
    /// Current publication/capture state.
    pub const fn state(&self) -> FrameGraphPreviewState {
        self.state
    }
    /// Explicit current display policy.
    pub const fn display(&self) -> TexturePreviewDisplay {
        self.display
    }
    /// Magnification relative to the fitted image and logical-pixel translation.
    pub const fn transform(&self) -> (f32, [f32; 2]) {
        (self.zoom, self.pan)
    }
    /// Update canvas geometry only; source/display pixels and GPU captures stay
    /// intact. Magnification is 1/64..64 and each pan coordinate is at most 1e6.
    pub fn set_transform(
        &mut self,
        zoom: f32,
        pan: [f32; 2],
    ) -> Result<(), FrameGraphPreviewError> {
        if !zoom.is_finite()
            || !(1. / 64. ..=64.).contains(&zoom)
            || pan.iter().any(|v| !v.is_finite() || v.abs() > 1_000_000.)
        {
            return Err(FrameGraphPreviewError::InvalidTransform);
        }
        self.zoom = zoom;
        self.pan = pan;
        self.view_stamp = Arc::new(());
        Ok(())
    }
    /// Native drag adapter, after hit-testing the current canvas. Delta is in
    /// logical pixels; stale retained views and invalid moves preserve state.
    pub fn pan_by(
        &mut self,
        view: &BoundFrameGraphPreview,
        delta: [f32; 2],
    ) -> Result<(), FrameGraphPreviewError> {
        self.check_view(view)?;
        if delta.iter().any(|v| !v.is_finite()) {
            return Err(FrameGraphPreviewError::InvalidTransform);
        }
        self.set_transform(self.zoom, [self.pan[0] + delta[0], self.pan[1] + delta[1]])
    }
    /// Native wheel adapter. Anchor and actual canvas rect are logical pixels
    /// in the same coordinate space. The texel under the pointer stays fixed.
    pub fn zoom_at(
        &mut self,
        view: &BoundFrameGraphPreview,
        factor: f32,
        anchor: [f32; 2],
        viewport: [f32; 4],
    ) -> Result<(), FrameGraphPreviewError> {
        self.check_view(view)?;
        validate_rect(viewport, false)?;
        if !factor.is_finite()
            || factor <= 0.
            || anchor.iter().any(|v| !v.is_finite())
            || anchor[0] < viewport[0]
            || anchor[0] > viewport[0] + viewport[2]
            || anchor[1] < viewport[1]
            || anchor[1] > viewport[1] + viewport[3]
        {
            return Err(FrameGraphPreviewError::InvalidTransform);
        }
        let zoom = (self.zoom * factor).clamp(1. / 64., 64.);
        let ratio = zoom / self.zoom;
        let offset = [
            anchor[0] - viewport[0] - viewport[2] * 0.5,
            anchor[1] - viewport[1] - viewport[3] * 0.5,
        ];
        self.set_transform(
            zoom,
            [
                offset[0] + (self.pan[0] - offset[0]) * ratio,
                offset[1] + (self.pan[1] - offset[1]) * ratio,
            ],
        )
    }
    fn check_view(&self, view: &BoundFrameGraphPreview) -> Result<(), FrameGraphPreviewError> {
        if !Arc::ptr_eq(&self.view_stamp, &view.stamp) {
            return Err(FrameGraphPreviewError::StaleView);
        }
        if self.binding.is_none() {
            return Err(FrameGraphPreviewError::InvalidState);
        }
        Ok(())
    }
    /// Real current image; selection changes always remove it.
    pub fn image(&self) -> Option<&Arc<FrameGraphPreviewImage>> {
        self.image.as_ref()
    }
    /// Reserved, running and cancelled-but-undrained requests across frames.
    pub fn occupied_requests(&self) -> usize {
        self.flights.len()
    }
    /// Cancelled requests whose actual staging drainage is still outstanding.
    pub fn quarantined_requests(&self) -> usize {
        self.flights
            .iter()
            .filter(|flight| flight.cancelled)
            .count()
    }
    /// Conservative padded staging charge; reservations are never discounted
    /// just because a selection changes or cancellation was requested.
    pub fn reserved_staging_bytes(&self) -> u64 {
        self.flights.iter().map(|flight| flight.bytes).sum()
    }
    /// Reserve before submission. The single-texture ceiling is charged in full
    /// until actual readback drainage. Runtime gets only one slot per reservation.
    pub fn reserve(
        &mut self,
        mut limits: TexturePreviewLimits,
    ) -> Result<FrameGraphPreviewReservation, FrameGraphPreviewError> {
        if self.state == FrameGraphPreviewState::Pending {
            return Err(FrameGraphPreviewError::InvalidState);
        }
        let binding = self
            .binding
            .clone()
            .ok_or(FrameGraphPreviewError::InvalidState)?;
        if limits.max_in_flight == 0
            || limits.max_bytes_per_texture == 0
            || limits.max_total_bytes < limits.max_bytes_per_texture
            || limits.max_pixels == 0
        {
            return Err(FrameGraphPreviewError::InvalidLimits);
        }
        if self.flights.len() >= self.limits.max_requests
            || self
                .reserved_staging_bytes()
                .checked_add(limits.max_bytes_per_texture)
                .is_none_or(|bytes| bytes > self.limits.max_staging_bytes)
        {
            return Err(FrameGraphPreviewError::Capacity);
        }
        limits.max_in_flight = 1;
        limits.max_total_bytes = limits.max_bytes_per_texture;
        limits.max_pixels = limits.max_pixels.min(self.limits.max_pixels);
        self.request_stamp = Arc::new(());
        self.view_stamp = Arc::new(());
        self.state = FrameGraphPreviewState::Pending;
        let reservation = FrameGraphPreviewReservation {
            stamp: self.request_stamp.clone(),
            binding,
            mip: self.mip,
            layer: self.layer,
            limits,
        };
        self.flights.push(PreviewFlight {
            stamp: reservation.stamp.clone(),
            bytes: limits.max_bytes_per_texture,
            request: None,
            submission: None,
            cancelled: false,
        });
        Ok(reservation)
    }
    /// Release a reservation only when no GPU submission was made. A bound
    /// request must instead be cancelled and drained; stale reservations can
    /// only release their own ledger entry, never a newer request.
    pub fn abandon(
        &mut self,
        reservation: &FrameGraphPreviewReservation,
    ) -> Result<(), FrameGraphPreviewError> {
        let index = self.flight_index(&reservation.stamp)?;
        if self.flights[index].request.is_some() {
            return Err(FrameGraphPreviewError::InvalidState);
        }
        self.flights.remove(index);
        self.end_pending(&reservation.stamp);
        Ok(())
    }
    /// Take ownership of the actual runtime submission, without allocating an
    /// unrelated producer. On rejection return it intact in a boxed error pair;
    /// the reservation stays charged. A selection replaced after submission is
    /// automatically cancelled and quarantined, so an old frame cannot publish
    /// into the new selection.
    pub fn bind_submission(
        &mut self,
        reservation: &FrameGraphPreviewReservation,
        mut submission: RuntimePreviewSubmission,
    ) -> Result<FrameGraphPreviewRequest, Box<(FrameGraphPreviewError, RuntimePreviewSubmission)>>
    {
        let index = match self.flight_index(&reservation.stamp) {
            Ok(index) => index,
            Err(error) => return Err(Box::new((error, submission))),
        };
        if self.flights[index].request.is_some()
            || !submission.binding().matches(
                reservation.binding.report(),
                reservation.binding.pass(),
                reservation.binding.resource(),
            )
            || submission.occupied_slots() != 1
            || submission.mip() != reservation.mip
            || submission.layer() != reservation.layer
            || submission.allocated_bytes() > self.flights[index].bytes
        {
            return Err(Box::new((FrameGraphPreviewError::StaleRequest, submission)));
        }
        let request = FrameGraphPreviewRequest {
            stamp: reservation.stamp.clone(),
            handle: submission.handle(),
            binding: reservation.binding.clone(),
            mip: reservation.mip,
            layer: reservation.layer,
        };
        let cancelled = !Arc::ptr_eq(&self.request_stamp, &reservation.stamp);
        if cancelled && let Err(error) = submission.cancel() {
            return Err(Box::new((
                FrameGraphPreviewError::Capture(error),
                submission,
            )));
        }
        self.flights[index].request = Some(request.clone());
        self.flights[index].submission = Some(submission);
        self.flights[index].cancelled = cancelled;
        Ok(request)
    }
    /// Cancel actual runtime work for any still-owned request, including old
    /// selections. Capacity stays charged until poll_submission observes drainage.
    pub fn cancel_submission(
        &mut self,
        request: &FrameGraphPreviewRequest,
    ) -> Result<(), FrameGraphPreviewError> {
        let index = self.flight_index(&request.stamp)?;
        let flight = &mut self.flights[index];
        if flight.cancelled {
            return Err(FrameGraphPreviewError::StaleRequest);
        }
        flight
            .submission
            .as_mut()
            .ok_or(FrameGraphPreviewError::InvalidState)?
            .cancel()
            .map_err(FrameGraphPreviewError::Capture)?;
        flight.cancelled = true;
        self.end_pending(&request.stamp);
        Ok(())
    }
    /// Nonblocking real readback progress. Poll failures retain the submission
    /// and its full charge. Return the drained submission and exact publication
    /// outcome to its host. Graph completion may still require further host
    /// polling; imported resources retain their original host ownership.
    pub fn poll_submission(
        &mut self,
        request: &FrameGraphPreviewRequest,
    ) -> Result<
        Option<(RuntimePreviewSubmission, Result<(), FrameGraphPreviewError>)>,
        FrameGraphPreviewError,
    > {
        let index = self.flight_index(&request.stamp)?;
        let flight = &mut self.flights[index];
        let submission = flight
            .submission
            .as_mut()
            .ok_or(FrameGraphPreviewError::InvalidState)?;
        let result = submission.poll().map_err(FrameGraphPreviewError::Capture)?;
        if submission.occupied_slots() != 0 || submission.allocated_bytes() != 0 {
            return Ok(None);
        }
        let mut flight = self.flights.remove(index);
        let outcome = if flight.cancelled {
            Ok(())
        } else if let Some(result) = result {
            self.publish(request, result)
        } else {
            self.end_pending(&request.stamp);
            Err(FrameGraphPreviewError::InvalidState)
        };
        Ok(Some((
            flight.submission.take().expect("owned runtime submission"),
            outcome,
        )))
    }
    fn flight_index(&self, stamp: &Arc<()>) -> Result<usize, FrameGraphPreviewError> {
        self.flights
            .iter()
            .position(|flight| Arc::ptr_eq(&flight.stamp, stamp))
            .ok_or(FrameGraphPreviewError::StaleRequest)
    }
    fn end_pending(&mut self, stamp: &Arc<()>) {
        if Arc::ptr_eq(&self.request_stamp, stamp) {
            self.request_stamp = Arc::new(());
            self.view_stamp = Arc::new(());
            self.state = if self.image.is_some() {
                FrameGraphPreviewState::Ready
            } else if self.binding.is_some() {
                FrameGraphPreviewState::Selected
            } else {
                FrameGraphPreviewState::Empty
            };
        }
    }
    /// Release CPU pixels and fence all outstanding results/events. Hosts cancel
    /// previously returned handles on their producer to release GPU staging.
    pub fn clear(&mut self) {
        self.zoom = 1.;
        self.pan = [0.; 2];
        self.binding = None;
        self.image = None;
        self.state = FrameGraphPreviewState::Empty;
        self.request_stamp = Arc::new(());
        self.view_stamp = Arc::new(());
    }
    /// Select a real access/subresource. Reselecting even the same Arc and pair
    /// invalidates old requests. Failure preserves the prior selection/image.
    pub fn select(
        &mut self,
        binding: TexturePreviewBinding,
        mip: u32,
        layer: u32,
    ) -> Result<(), FrameGraphPreviewError> {
        let [width, height] = geometry(&binding, mip, layer)?;
        self.admit(width, height, 0)?;
        self.binding = Some(binding);
        self.mip = mip;
        self.layer = layer;
        self.zoom = 1.;
        self.pan = [0.; 2];
        self.image = None;
        self.state = FrameGraphPreviewState::Selected;
        self.request_stamp = Arc::new(());
        self.view_stamp = Arc::new(());
        Ok(())
    }
    /// Allocate a real producer recording without synchronous map/readback.
    /// Host copy must occur after the selected pass before aliasing overwrites.
    pub fn begin(
        &mut self,
        producer: &mut TexturePreviewProducer,
    ) -> Result<FrameGraphPreviewRequest, FrameGraphPreviewError> {
        let reservation = self.reserve(producer.limits())?;
        let handle = match producer.begin(reservation.binding.clone()) {
            Ok(handle) => handle,
            Err(error) => {
                self.abandon(&reservation)?;
                return Err(FrameGraphPreviewError::Capture(error));
            }
        };
        self.track_capture(
            &reservation,
            &reservation.binding,
            handle,
            reservation.mip,
            reservation.layer,
        )
    }
    /// Bind a manually recorded capture to its pre-submission admission. The
    /// producer must use reservation.capture_limits(); host owns its polling.
    /// Runtime captures should use bind_submission so drainage is verified here.
    pub fn track_capture(
        &mut self,
        reservation: &FrameGraphPreviewReservation,
        binding: &TexturePreviewBinding,
        handle: CaptureHandle,
        mip: u32,
        layer: u32,
    ) -> Result<FrameGraphPreviewRequest, FrameGraphPreviewError> {
        let index = self.flight_index(&reservation.stamp)?;
        if self.flights[index].request.is_some() {
            return Err(FrameGraphPreviewError::InvalidState);
        }
        if !reservation
            .binding
            .matches(binding.report(), binding.pass(), binding.resource())
            || reservation.mip != mip
            || reservation.layer != layer
            || self
                .flights
                .iter()
                .any(|flight| flight.request.as_ref().is_some_and(|r| r.handle == handle))
        {
            return Err(FrameGraphPreviewError::StaleRequest);
        }
        let request = FrameGraphPreviewRequest {
            stamp: reservation.stamp.clone(),
            handle,
            binding: binding.clone(),
            mip,
            layer,
        };
        self.flights[index].request = Some(request.clone());
        Ok(request)
    }
    /// Cancel a current request and invalidate any already-delivered result.
    pub fn cancel(
        &mut self,
        producer: &mut TexturePreviewProducer,
        request: &FrameGraphPreviewRequest,
    ) -> Result<(), FrameGraphPreviewError> {
        let index = self.flight_index(&request.stamp)?;
        if self.flights[index].submission.is_some() || self.flights[index].cancelled {
            return Err(FrameGraphPreviewError::InvalidState);
        }
        producer
            .cancel(request.handle)
            .map_err(FrameGraphPreviewError::Capture)?;
        self.finish_cancel(request)?;
        self.reap_cancelled(producer, request)?;
        Ok(())
    }
    /// End the UI request after its external owner has cancelled the capture.
    /// This marks quarantine, and does not release the request's budget. Use
    /// reap_cancelled with the original producer after its real poll drains it.
    pub fn finish_cancel(
        &mut self,
        request: &FrameGraphPreviewRequest,
    ) -> Result<(), FrameGraphPreviewError> {
        let index = self.flight_index(&request.stamp)?;
        if self.flights[index].cancelled || self.flights[index].submission.is_some() {
            return Err(FrameGraphPreviewError::StaleRequest);
        }
        self.flights[index].cancelled = true;
        self.end_pending(&request.stamp);
        Ok(())
    }
    /// Manual-producer adapter: pass the original producer and keep polling it.
    /// Conservatively wait for ALL its slots to drain. Runtime ownership uses
    /// poll_submission instead and never accepts a caller-asserted completion.
    pub fn reap_cancelled(
        &mut self,
        producer: &TexturePreviewProducer,
        request: &FrameGraphPreviewRequest,
    ) -> Result<bool, FrameGraphPreviewError> {
        let index = self.flight_index(&request.stamp)?;
        if !self.flights[index].cancelled || self.flights[index].submission.is_some() {
            return Err(FrameGraphPreviewError::InvalidState);
        }
        if producer.occupied_slots() != 0 || producer.allocated_bytes() != 0 {
            return Ok(false);
        }
        self.flights.remove(index);
        Ok(true)
    }
    /// Accept only the current token, producer handle, report Arc, pair and
    /// subresource. Bounds precede RGBA allocation. Old images survive errors.
    pub fn publish(
        &mut self,
        request: &FrameGraphPreviewRequest,
        result: TexturePreviewResult,
    ) -> Result<(), FrameGraphPreviewError> {
        if result.handle != request.handle {
            return Err(FrameGraphPreviewError::StaleRequest);
        }
        // Owned runtime work can only be completed by its actual poll path.
        if let Ok(index) = self.flight_index(&request.stamp) {
            if self.flights[index].submission.is_some() {
                return Err(FrameGraphPreviewError::InvalidState);
            }
            if self.flights[index].cancelled {
                return Err(FrameGraphPreviewError::StaleRequest);
            }
            self.flights.remove(index);
        }
        self.check_request(request)?;
        let source = match result.preview {
            Ok(source) => source,
            Err(error) => {
                self.state = FrameGraphPreviewState::Failed(error);
                self.request_stamp = Arc::new(());
                self.view_stamp = Arc::new(());
                return Err(FrameGraphPreviewError::Capture(error));
            }
        };
        if !source.binding().matches(
            request.binding.report(),
            request.binding.pass(),
            request.binding.resource(),
        ) || source.mip() != request.mip
            || source.layer() != request.layer
        {
            self.end_pending(&request.stamp);
            return Err(FrameGraphPreviewError::StaleRequest);
        }
        if let Err(error) = self.admit(source.width(), source.height(), source.bytes().len() as u64)
        {
            self.state = FrameGraphPreviewState::Failed(TexturePreviewError::AtCapacity);
            self.request_stamp = Arc::new(());
            self.view_stamp = Arc::new(());
            return Err(error);
        }
        let pixels = match source.rgba8(self.display) {
            Ok(pixels) => pixels,
            Err(error) => {
                self.state = FrameGraphPreviewState::Failed(error);
                self.request_stamp = Arc::new(());
                self.view_stamp = Arc::new(());
                return Err(FrameGraphPreviewError::Capture(error));
            }
        };
        self.image = Some(Arc::new(FrameGraphPreviewImage {
            pixels: pixels.into(),
            source: Arc::new(source),
        }));
        self.state = FrameGraphPreviewState::Ready;
        self.request_stamp = Arc::new(());
        self.view_stamp = Arc::new(());
        Ok(())
    }
    /// Transactionally convert display pixels; native numeric data stays intact.
    /// Reconciliation should drop old bound views. During conversion both old
    /// and new RGBA buffers exist; external retained Arcs are host-owned memory.
    pub fn set_display(
        &mut self,
        display: TexturePreviewDisplay,
    ) -> Result<(), FrameGraphPreviewError> {
        if display.channel.is_some_and(|c| c > 3)
            || !display.exposure_ev.is_finite()
            || display.exposure_ev.abs() > 24.
            || !display.range[0].is_finite()
            || !display.range[1].is_finite()
            || display.range[0] >= display.range[1]
            || !(display.range[1] - display.range[0]).is_finite()
        {
            return Err(FrameGraphPreviewError::InvalidDisplay);
        }
        if let Some(image) = &self.image {
            let pixels = image
                .source
                .rgba8(display)
                .map_err(FrameGraphPreviewError::Capture)?;
            self.image = Some(Arc::new(FrameGraphPreviewImage {
                pixels: pixels.into(),
                source: image.source.clone(),
            }));
        }
        self.display = display;
        self.view_stamp = Arc::new(());
        Ok(())
    }
    /// Execute a current real control. Capture returns host intent; reserve and
    /// bind an actual runtime submission, or begin/copy/submit a manual capture.
    pub fn handle_event(
        &mut self,
        view: &BoundFrameGraphPreview,
        target: &str,
        event: &UiEvent,
    ) -> Result<FrameGraphPreviewAction, FrameGraphPreviewError> {
        if !Arc::ptr_eq(&self.view_stamp, &view.stamp) {
            return Err(FrameGraphPreviewError::StaleView);
        }
        if *event != UiEvent::Activate {
            return Err(FrameGraphPreviewError::UnboundEvent);
        }
        let action = view
            .bindings
            .get(target)
            .copied()
            .ok_or(FrameGraphPreviewError::UnboundEvent)?;
        let mut display = self.display;
        match action {
            FrameGraphPreviewAction::Capture => {}
            FrameGraphPreviewAction::Zoom(zoom) => {
                self.set_transform(zoom, self.pan)?;
                return Ok(action);
            }
            FrameGraphPreviewAction::Pan(pan) => {
                self.set_transform(self.zoom, pan)?;
                return Ok(action);
            }
            FrameGraphPreviewAction::ResetView => {
                self.set_transform(1., [0.; 2])?;
                return Ok(action);
            }
            FrameGraphPreviewAction::Channel(c) => display.channel = c,
            FrameGraphPreviewAction::Exposure(ev) => display.exposure_ev = ev,
            FrameGraphPreviewAction::Reinhard(v) => display.reinhard = v,
            FrameGraphPreviewAction::Range(range) => display.range = range,
            FrameGraphPreviewAction::Subresource { mip, layer } => {
                let binding = self
                    .binding
                    .clone()
                    .ok_or(FrameGraphPreviewError::InvalidState)?;
                self.select(binding, mip, layer)?;
                return Ok(action);
            }
        }
        if action != FrameGraphPreviewAction::Capture {
            self.set_display(display)?;
        }
        Ok(action)
    }
    /// Materialize a constant-size real Loom inspector and at most one image.
    pub fn build(&self) -> BoundFrameGraphPreview {
        let mut view = BoundFrameGraphPreview {
            element: Element::box_(),
            bindings: BTreeMap::new(),
            image: self.image.clone(),
            stamp: self.view_stamp.clone(),
            zoom: self.zoom,
            pan: self.pan,
        };
        let mut root = column().key_str("frame-graph:preview");
        let Some(binding) = &self.binding else {
            view.element = root.child(Element::text("Select a texture access to preview"));
            return view;
        };
        root = root.child(
            Element::text(format!(
                "Texture P{} / R{} · mip {} layer {} · {:?}",
                binding.pass(),
                binding.resource(),
                self.mip,
                self.layer,
                self.state
            ))
            .key_str("frame-graph:preview:status"),
        );
        let mut tools = row();
        if self.state != FrameGraphPreviewState::Pending {
            tools = tools.child(control(
                &mut view,
                "capture",
                "Capture pass texture",
                FrameGraphPreviewAction::Capture,
            ));
        }
        for (key, label, channel) in [
            ("color", "RGBA", None),
            ("red", "R", Some(0)),
            ("green", "G", Some(1)),
            ("blue", "B", Some(2)),
            ("alpha", "A", Some(3)),
        ] {
            tools = tools.child(control(
                &mut view,
                key,
                label,
                FrameGraphPreviewAction::Channel(channel),
            ));
        }
        root = root.child(tools);
        let display_controls = if self.display.channel.is_none() {
            row()
                .child(control(
                    &mut view,
                    "ev-down",
                    "EV -1",
                    FrameGraphPreviewAction::Exposure((self.display.exposure_ev - 1.).max(-24.)),
                ))
                .child(control(
                    &mut view,
                    "ev-up",
                    "EV +1",
                    FrameGraphPreviewAction::Exposure((self.display.exposure_ev + 1.).min(24.)),
                ))
                .child(control(
                    &mut view,
                    "reinhard",
                    "Toggle Reinhard",
                    FrameGraphPreviewAction::Reinhard(!self.display.reinhard),
                ))
        } else {
            row()
                .child(control(
                    &mut view,
                    "range-unit",
                    "Range 0..1",
                    FrameGraphPreviewAction::Range([0., 1.]),
                ))
                .child(control(
                    &mut view,
                    "range-byte",
                    "Range 0..255",
                    FrameGraphPreviewAction::Range([0., 255.]),
                ))
        };
        root = root.child(display_controls);
        let mut navigation = row();
        for (key, label, action) in [
            (
                "zoom-out",
                "Zoom -",
                FrameGraphPreviewAction::Zoom((self.zoom * 0.5).max(1. / 64.)),
            ),
            (
                "zoom-in",
                "Zoom +",
                FrameGraphPreviewAction::Zoom((self.zoom * 2.).min(64.)),
            ),
            ("fit", "Fit / center", FrameGraphPreviewAction::ResetView),
            (
                "pan-left",
                "Left",
                FrameGraphPreviewAction::Pan([(self.pan[0] - 32.).max(-1_000_000.), self.pan[1]]),
            ),
            (
                "pan-right",
                "Right",
                FrameGraphPreviewAction::Pan([(self.pan[0] + 32.).min(1_000_000.), self.pan[1]]),
            ),
            (
                "pan-up",
                "Up",
                FrameGraphPreviewAction::Pan([self.pan[0], (self.pan[1] - 32.).max(-1_000_000.)]),
            ),
            (
                "pan-down",
                "Down",
                FrameGraphPreviewAction::Pan([self.pan[0], (self.pan[1] + 32.).min(1_000_000.)]),
            ),
        ] {
            navigation = navigation.child(control(&mut view, key, label, action));
        }
        root = root.child(navigation);
        if let CapturedResourceLayout::Texture {
            mip_levels, extent, ..
        } = &binding.report().resources()[binding.resource() as usize].layout
        {
            let mut sub = row();
            for (key, label, mip, layer, enabled) in [
                (
                    "mip-prev",
                    "Mip -",
                    self.mip.saturating_sub(1),
                    self.layer,
                    self.mip > 0,
                ),
                (
                    "mip-next",
                    "Mip +",
                    self.mip.saturating_add(1),
                    self.layer,
                    self.mip.saturating_add(1) < *mip_levels,
                ),
                (
                    "layer-prev",
                    "Layer -",
                    self.mip,
                    self.layer.saturating_sub(1),
                    self.layer > 0,
                ),
                (
                    "layer-next",
                    "Layer +",
                    self.mip,
                    self.layer.saturating_add(1),
                    self.layer.saturating_add(1) < extent[2],
                ),
            ] {
                if enabled {
                    sub = sub.child(control(
                        &mut view,
                        key,
                        label,
                        FrameGraphPreviewAction::Subresource { mip, layer },
                    ));
                }
            }
            root = root.child(sub);
        }
        if let Some(image) = &self.image {
            let source = image.source();
            let scale = (self.limits.display_edge as f32
                / source.width().max(source.height()) as f32)
                .min(1.);
            root = root.child(Element::text(format!(
                "{}×{} {:?} · {} raw B · RGBA8 display · EV {} · range {:?}",
                source.width(),
                source.height(),
                source.format(),
                source.bytes().len(),
                self.display.exposure_ev,
                self.display.range
            )));
            root = root.child(
                Element::custom("prism-editor-frame-graph-image")
                    .key_str(image.visual_key())
                    .style(
                        StyleProp::Width,
                        StyleValue::px(source.width() as f32 * scale),
                    )
                    .style(
                        StyleProp::Height,
                        StyleValue::px(source.height() as f32 * scale),
                    )
                    .style(StyleProp::FlexShrink, StyleValue::Number(0.)),
            );
        }
        view.element = root;
        view
    }
    fn check_request(
        &self,
        request: &FrameGraphPreviewRequest,
    ) -> Result<(), FrameGraphPreviewError> {
        if self.state != FrameGraphPreviewState::Pending
            || !Arc::ptr_eq(&self.request_stamp, &request.stamp)
            || !self.binding.as_ref().is_some_and(|b| {
                b.matches(
                    request.binding.report(),
                    request.binding.pass(),
                    request.binding.resource(),
                )
            })
            || self.mip != request.mip
            || self.layer != request.layer
        {
            return Err(FrameGraphPreviewError::StaleRequest);
        }
        Ok(())
    }
    fn admit(&self, width: u32, height: u32, raw_bytes: u64) -> Result<(), FrameGraphPreviewError> {
        let pixels = u64::from(width) * u64::from(height);
        if width == 0
            || height == 0
            || width > self.limits.max_edge
            || height > self.limits.max_edge
            || pixels > self.limits.max_pixels
            || pixels
                .checked_mul(4)
                .and_then(|n| n.checked_add(raw_bytes))
                .is_none_or(|n| n > self.limits.max_bytes)
        {
            return Err(FrameGraphPreviewError::Capacity);
        }
        Ok(())
    }
}
fn geometry(
    binding: &TexturePreviewBinding,
    mip: u32,
    layer: u32,
) -> Result<[u32; 2], FrameGraphPreviewError> {
    let CapturedResourceLayout::Texture {
        extent,
        dimension,
        mip_levels,
        samples,
        ..
    } = &binding.report().resources()[binding.resource() as usize].layout
    else {
        return Err(FrameGraphPreviewError::InvalidSelection);
    };
    if *dimension != 2
        || *samples != 1
        || extent.contains(&0)
        || mip >= *mip_levels
        || layer >= extent[2]
        || mip >= 32
    {
        return Err(FrameGraphPreviewError::InvalidSelection);
    }
    Ok([(extent[0] >> mip).max(1), (extent[1] >> mip).max(1)])
}
fn validate_rect(rect: [f32; 4], allow_empty: bool) -> Result<(), FrameGraphPreviewError> {
    if rect.iter().any(|v| !v.is_finite() || v.abs() > 1_000_000.)
        || rect[2] < 0.
        || rect[3] < 0.
        || (!allow_empty && (rect[2] == 0. || rect[3] == 0.))
    {
        return Err(FrameGraphPreviewError::InvalidTransform);
    }
    Ok(())
}
fn column() -> Element {
    Element::box_().style(
        StyleProp::FlexDirection,
        StyleValue::Keyword(Keyword::Column),
    )
}
fn row() -> Element {
    Element::box_().style(StyleProp::FlexDirection, StyleValue::Keyword(Keyword::Row))
}
fn control(
    view: &mut BoundFrameGraphPreview,
    key: &str,
    label: &str,
    action: FrameGraphPreviewAction,
) -> Element {
    let key = format!("frame-graph:preview:{key}");
    view.bindings.insert(key.clone(), action);
    Element::text(label)
        .key_str(key)
        .style(StyleProp::PaddingLeft, StyleValue::px(6.))
        .style(StyleProp::PaddingRight, StyleValue::px(6.))
        .style(StyleProp::MinHeight, StyleValue::px(24.))
}

impl crate::frame_graph::FrameGraphPanelController {
    /// Texture slot belonging to this exact frame-graph publication/selection.
    pub fn preview(&self) -> &FrameGraphPreviewController {
        &self.preview
    }
    /// Admission, actual runtime submission binding, cancellation and drainage.
    /// Selection still follows the exact published frame-graph report.
    pub fn preview_mut(&mut self) -> &mut FrameGraphPreviewController {
        &mut self.preview
    }

    /// Start one host-owned producer capture of the selected access.
    pub fn begin_preview(
        &mut self,
        producer: &mut TexturePreviewProducer,
    ) -> Result<FrameGraphPreviewRequest, FrameGraphPreviewError> {
        self.preview.begin(producer)
    }

    /// Associate a manually recorded capture with its pre-submission admission.
    pub fn track_preview(
        &mut self,
        reservation: &FrameGraphPreviewReservation,
        binding: &TexturePreviewBinding,
        handle: CaptureHandle,
        mip: u32,
        layer: u32,
    ) -> Result<FrameGraphPreviewRequest, FrameGraphPreviewError> {
        self.preview
            .track_capture(reservation, binding, handle, mip, layer)
    }

    /// Publish one asynchronously polled result into this exact panel selection.
    pub fn publish_preview(
        &mut self,
        request: &FrameGraphPreviewRequest,
        result: TexturePreviewResult,
    ) -> Result<(), FrameGraphPreviewError> {
        self.preview.publish(request, result)
    }

    /// Cancel a manual-producer capture, including an older selection. Runtime
    /// ownership uses preview_mut().cancel_submission() and poll_submission().
    pub fn cancel_preview(
        &mut self,
        producer: &mut TexturePreviewProducer,
        request: &FrameGraphPreviewRequest,
    ) -> Result<(), FrameGraphPreviewError> {
        self.preview.cancel(producer, request)
    }

    /// Finish UI cancellation after the host cancels an external submission.
    pub fn finish_preview_cancel(
        &mut self,
        request: &FrameGraphPreviewRequest,
    ) -> Result<(), FrameGraphPreviewError> {
        self.preview.finish_cancel(request)
    }

    /// Route a preview control only through this exact report/navigation tree
    /// and the inspector's current display/request revision.
    pub fn handle_preview_event(
        &mut self,
        view: &crate::frame_graph_view::BoundFrameGraphPanel,
        target: &str,
        event: &UiEvent,
    ) -> Result<FrameGraphPreviewAction, FrameGraphPreviewError> {
        if !Arc::ptr_eq(&self.stamp, &view.stamp)
            || !self
                .report
                .as_ref()
                .zip(view.report.as_ref())
                .is_some_and(|(a, b)| Arc::ptr_eq(a, b))
        {
            return Err(FrameGraphPreviewError::StaleView);
        }
        self.preview.handle_event(
            view.preview().ok_or(FrameGraphPreviewError::UnboundEvent)?,
            target,
            event,
        )
    }
}
