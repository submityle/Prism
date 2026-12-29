//! Business-neutral ECS control plane for audio input devices.
//!
//! Real-time capture remains owned by prism_audio_device. This module performs
//! only control-thread work: catalog polling, selection, start/stop,
//! explicit recovery, lifecycle projection, and capture-ring access.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use prism_app::prelude::{App, Last, Plugin};
use prism_audio_core::buffer::AudioBuffer;
#[cfg(feature = "cpal-backend")]
use prism_audio_device::{CaptureEvent, CpalInput, CpalInputCatalog, DeviceError};
use prism_audio_device::{CaptureSink, DeviceState};
use prism_ecs::prelude::*;

/// Input route selected by the control plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioInputSelection {
    /// Follow the platform default when opening or recovering.
    Default,
    /// Select a stable backend endpoint ID.
    Device(String),
}

impl Default for AudioInputSelection {
    fn default() -> Self {
        Self::Default
    }
}

/// One input endpoint in the last successful catalog snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInputDevice {
    /// Stable backend endpoint identifier.
    pub id: String,
    /// Human-readable endpoint name.
    pub name: String,
    /// Whether this endpoint was the default at enumeration time.
    pub is_default: bool,
}

/// Default route transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInputDefaultChanged {
    /// Previous default endpoint ID.
    pub previous: Option<String>,
    /// Current default endpoint ID.
    pub current: Option<String>,
}

/// Catalog delta exposed to ECS consumers.
#[derive(Debug, Clone, PartialEq, Eq, Event)]
pub struct AudioInputCatalogChanged {
    /// Newly visible endpoints.
    pub added: Vec<AudioInputDevice>,
    /// Removed endpoints.
    pub removed: Vec<AudioInputDevice>,
    /// Default route transition, if any.
    pub default: Option<AudioInputDefaultChanged>,
}

/// Backend-neutral input lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Resource)]
pub enum AudioInputState {
    /// No stream is open.
    Closed,
    /// A stream is open but callback delivery is paused.
    Stopped,
    /// Callback delivery is active.
    Running,
    /// A stream fault was observed and recovery is available.
    Recovering,
    /// The bounded recovery budget was exhausted.
    Failed,
}

impl From<DeviceState> for AudioInputState {
    fn from(value: DeviceState) -> Self {
        match value {
            DeviceState::Closed => Self::Closed,
            DeviceState::Stopped => Self::Stopped,
            DeviceState::Running | DeviceState::Degraded => Self::Running,
            DeviceState::Recovering => Self::Recovering,
            DeviceState::Failed => Self::Failed,
        }
    }
}

/// Negotiated current stream information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInputStreamInfo {
    /// Stable endpoint ID.
    pub device_id: String,
    /// Human-readable endpoint name.
    pub device_name: String,
    /// Frames per second.
    pub sample_rate: u32,
    /// Interleaved input channels.
    pub channels: usize,
    /// Backend sample representation.
    pub sample_format: String,
}

/// Latest input control-plane state.
#[derive(Debug, Clone, Resource)]
pub struct AudioInputStatus {
    /// Current lifecycle state.
    pub state: AudioInputState,
    /// Requested route.
    pub selection: AudioInputSelection,
    /// Last negotiated stream.
    pub stream: Option<AudioInputStreamInfo>,
    /// Backend generation within the current selection; resets on selection.
    pub generation: u64,
    /// Failed recovery attempts in this incident.
    pub recovery_attempts: u32,
    /// Samples discarded by capture-ring overflow.
    pub dropped_samples: u64,
    /// Whole frames currently buffered.
    pub buffered_frames: usize,
    /// Last lifecycle event.
    pub last_event: Option<AudioInputEvent>,
    /// Last control-plane error.
    pub last_error: Option<AudioInputError>,
}

impl Default for AudioInputStatus {
    fn default() -> Self {
        Self {
            state: AudioInputState::Closed,
            selection: AudioInputSelection::Default,
            stream: None,
            generation: 0,
            recovery_attempts: 0,
            dropped_samples: 0,
            buffered_frames: 0,
            last_event: None,
            last_error: None,
        }
    }
}

/// Input lifecycle event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioInputEvent {
    /// Callback delivery started.
    Started,
    /// Callback delivery stopped.
    Stopped,
    /// Endpoint disappeared or was invalidated.
    Disconnected,
    /// A non-disconnect stream error occurred.
    StreamError,
    /// Samples were discarded by the bounded ring.
    Overflow {
        /// Number of samples dropped since the previous report.
        dropped_samples: u64,
    },
    /// A replacement stream opened.
    Reconnected,
    /// One bounded recovery attempt failed.
    RecoveryFailed {
        /// Attempts used in this incident.
        attempts: u32,
    },
    /// Recovery budget was exhausted.
    RecoveryExhausted {
        /// Attempts used in the terminal incident.
        attempts: u32,
    },
}

/// Sequenced lifecycle event projected to ECS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Event)]
pub struct AudioInputEventRecord {
    /// Backend-issued sequence ticket, scoped to one successful selection.
    pub sequence: u64,
    /// Stream generation.
    pub generation: u64,
    /// Event payload.
    pub event: AudioInputEvent,
}

/// Control-plane failure projected to ECS.
#[derive(Debug, Clone, PartialEq, Eq, Event)]
pub struct AudioInputError {
    /// Failed operation.
    pub operation: String,
    /// Backend message.
    pub message: String,
}

/// Input ring and catalog settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Resource)]
pub struct AudioInputConfig {
    /// Expected interleaved device channels.
    pub capture_channels: usize,
    /// Reserved capture frames.
    pub capture_capacity_frames: usize,
    /// Catalog poll interval in app frames; zero disables automatic polling.
    pub catalog_poll_interval_frames: u32,
}

impl Default for AudioInputConfig {
    fn default() -> Self {
        Self {
            capture_channels: 2,
            capture_capacity_frames: 4096,
            catalog_poll_interval_frames: 30,
        }
    }
}

/// Commands consumed by the input system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioInputCommand {
    /// Poll the catalog now.
    PollCatalog,
    /// Select a route and open a paused stream.
    Select(AudioInputSelection),
    /// Start callback delivery.
    Start,
    /// Stop callback delivery.
    Stop,
    /// Perform one bounded recovery attempt.
    Recover,
}

/// FIFO command resource.
#[derive(Debug, Default, Resource)]
pub struct AudioInputCommands {
    queue: VecDeque<AudioInputCommand>,
}

impl AudioInputCommands {
    /// Enqueues a command.
    pub fn send(&mut self, command: AudioInputCommand) {
        self.queue.push_back(command);
    }
    /// Number of pending commands.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }
    /// Whether the queue is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
    fn drain(&mut self) -> impl Iterator<Item = AudioInputCommand> + '_ {
        self.queue.drain(..)
    }
}

/// ECS-owned control-side view of the bounded capture ring.
#[derive(Debug, Resource)]
pub struct AudioInputCapture {
    consumer: Option<prism_audio_device::CaptureConsumer>,
    channels: usize,
}

impl Default for AudioInputCapture {
    fn default() -> Self {
        Self {
            consumer: None,
            channels: 0,
        }
    }
}

impl AudioInputCapture {
    /// Number of channels in the active ring.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }
    /// Drains complete frames into an engine buffer without allocating.
    pub fn drain_into(&mut self, buffer: &mut AudioBuffer) -> usize {
        if let Some(consumer) = self.consumer.as_mut() {
            consumer.drain_into(buffer)
        } else {
            buffer.set_active_frames(0);
            0
        }
    }
    /// Number of complete frames ready for consumers.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.consumer
            .as_ref()
            .map_or(0, prism_audio_device::CaptureConsumer::buffered_frames)
    }
    fn install(&mut self, consumer: prism_audio_device::CaptureConsumer, channels: usize) {
        self.consumer = Some(consumer);
        self.channels = channels;
    }
}

/// Backend error crossing into ECS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInputBackendError {
    /// Operation that failed.
    pub operation: &'static str,
    /// Human-readable detail.
    pub message: String,
}

impl AudioInputBackendError {
    /// Creates an error.
    pub fn new(operation: &'static str, message: impl Into<String>) -> Self {
        Self {
            operation,
            message: message.into(),
        }
    }
}

/// One complete, internally consistent successful catalog enumeration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInputCatalogSnapshot {
    /// Complete endpoint snapshot.
    pub devices: Vec<AudioInputDevice>,
    /// Current default endpoint ID.
    pub default_device_id: Option<String>,
}

/// Control-side stream interface implemented by physical and test backends.
pub trait AudioInputStream {
    /// Current stream info.
    fn info(&self) -> AudioInputStreamInfo;
    /// Current state.
    fn state(&self) -> AudioInputState;
    /// Current generation.
    fn generation(&self) -> u64;
    /// Failed attempts in this incident.
    fn recovery_attempts(&self) -> u32;
    /// Dropped capture samples.
    fn dropped_samples(&self) -> u64;
    /// Starts delivery.
    fn start(&mut self) -> Result<(), AudioInputBackendError>;
    /// Stops delivery.
    fn stop(&mut self) -> Result<(), AudioInputBackendError>;
    /// Attempts one bounded recovery.
    fn recover(&mut self) -> Result<(), AudioInputBackendError>;
    /// Drains one lifecycle record.
    fn poll_event(&mut self) -> Option<AudioInputEventRecord>;
}

/// Control-side backend seam.
pub trait AudioInputBackend {
    /// Enumerates endpoints once. ECS owns the baseline and delta calculation.
    fn poll_catalog(&mut self) -> Result<AudioInputCatalogSnapshot, AudioInputBackendError>;
    /// Opens a paused stream and takes ownership of the sink producer.
    fn open(
        &mut self,
        selection: &AudioInputSelection,
        sink: CaptureSink,
    ) -> Result<Box<dyn AudioInputStream>, AudioInputBackendError>;
}

/// Factory for a physical or test backend.
pub trait AudioInputBackendFactory: Clone + Send + Sync + 'static {
    /// Creates a backend for one world.
    fn create(&self) -> Box<dyn AudioInputBackend>;
}

/// Non-send owner of backend and stream.
pub struct AudioInputRuntimeHost {
    backend: Box<dyn AudioInputBackend>,
    stream: Option<Box<dyn AudioInputStream>>,
    frame: u32,
}

impl AudioInputRuntimeHost {
    fn new(backend: Box<dyn AudioInputBackend>) -> Self {
        Self {
            backend,
            stream: None,
            frame: 0,
        }
    }
}

/// Last successful catalog state.
#[derive(Debug, Default, Resource)]
pub struct AudioInputCatalog {
    /// Endpoints in stable order.
    pub devices: Vec<AudioInputDevice>,
    /// Current default endpoint ID.
    pub default_device_id: Option<String>,
    /// Whether a successful baseline exists.
    pub initialized: bool,
}

fn report_error(world: &mut World, error: AudioInputBackendError) {
    let event = AudioInputError {
        operation: error.operation.to_string(),
        message: error.message,
    };
    world.resource_mut::<AudioInputStatus>().last_error = Some(event.clone());
    world.resource_mut::<Events<AudioInputError>>().send(event);
}

fn poll_catalog(world: &mut World, host: &mut AudioInputRuntimeHost) {
    match host.backend.poll_catalog() {
        Ok(mut snapshot) => {
            snapshot
                .devices
                .sort_by(|left, right| left.id.cmp(&right.id));
            let catalog = world.resource_mut::<AudioInputCatalog>();
            let change = catalog.initialized.then(|| AudioInputCatalogChanged {
                added: snapshot
                    .devices
                    .iter()
                    .filter(|device| !catalog.devices.iter().any(|old| old.id == device.id))
                    .cloned()
                    .collect(),
                removed: catalog
                    .devices
                    .iter()
                    .filter(|device| !snapshot.devices.iter().any(|new| new.id == device.id))
                    .cloned()
                    .collect(),
                default: (catalog.default_device_id != snapshot.default_device_id).then(|| {
                    AudioInputDefaultChanged {
                        previous: catalog.default_device_id.clone(),
                        current: snapshot.default_device_id.clone(),
                    }
                }),
            });
            catalog.devices = snapshot.devices;
            catalog.default_device_id = snapshot.default_device_id;
            catalog.initialized = true;
            if let Some(change) = change.filter(|change| {
                !change.added.is_empty() || !change.removed.is_empty() || change.default.is_some()
            }) {
                world
                    .resource_mut::<Events<AudioInputCatalogChanged>>()
                    .send(change);
            }
        }
        Err(error) => report_error(world, error),
    }
}

fn open_stream(
    world: &mut World,
    host: &mut AudioInputRuntimeHost,
    selection: AudioInputSelection,
) {
    let config = *world.resource::<AudioInputConfig>();
    let channels = config.capture_channels;
    if channels == 0
        || config
            .capture_capacity_frames
            .max(1)
            .checked_mul(channels)
            .and_then(|samples| samples.checked_mul(size_of::<f32>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        report_error(
            world,
            AudioInputBackendError::new(
                "configure input capture",
                "invalid capture ring dimensions",
            ),
        );
        return;
    }
    let (sink, consumer) =
        prism_audio_device::capture_ring(channels, config.capture_capacity_frames.max(1));
    match host.backend.open(&selection, sink) {
        Ok(stream) => {
            world
                .resource_mut::<AudioInputCapture>()
                .install(consumer, channels);
            let status = world.resource_mut::<AudioInputStatus>();
            status.selection = selection;
            status.last_error = None;
            status.last_event = None;
            host.stream = Some(stream);
        }
        Err(error) => report_error(world, error),
    }
}

fn process_command(
    world: &mut World,
    host: &mut AudioInputRuntimeHost,
    command: AudioInputCommand,
) {
    match command {
        AudioInputCommand::PollCatalog => poll_catalog(world, host),
        AudioInputCommand::Select(selection) => open_stream(world, host, selection),
        AudioInputCommand::Start => {
            let Some(stream) = host.stream.as_mut() else {
                report_error(
                    world,
                    AudioInputBackendError::new("start input", "no input stream is open"),
                );
                return;
            };
            if let Err(error) = stream.start() {
                report_error(world, error);
            }
        }
        AudioInputCommand::Stop => {
            let Some(stream) = host.stream.as_mut() else {
                report_error(
                    world,
                    AudioInputBackendError::new("stop input", "no input stream is open"),
                );
                return;
            };
            if let Err(error) = stream.stop() {
                report_error(world, error);
            }
        }
        AudioInputCommand::Recover => {
            let Some(stream) = host.stream.as_mut() else {
                report_error(
                    world,
                    AudioInputBackendError::new("recover input", "no input stream is open"),
                );
                return;
            };
            if let Err(error) = stream.recover() {
                report_error(world, error);
            }
        }
    }
}

fn project_events(world: &mut World, host: &mut AudioInputRuntimeHost) {
    // A concurrently producing callback must not keep this ECS tick alive.
    for _ in 0..64 {
        let record = host.stream.as_mut().and_then(|stream| stream.poll_event());
        let Some(record) = record else { break };
        world.resource_mut::<AudioInputStatus>().last_event = Some(record.event);
        world
            .resource_mut::<Events<AudioInputEventRecord>>()
            .send(record);
    }
}

fn refresh_status(world: &mut World, host: &AudioInputRuntimeHost) {
    let buffered = world.resource::<AudioInputCapture>().buffered_frames();
    let status = world.resource_mut::<AudioInputStatus>();
    if let Some(stream) = host.stream.as_ref() {
        status.state = stream.state();
        status.stream = Some(stream.info());
        status.generation = stream.generation();
        status.recovery_attempts = stream.recovery_attempts();
        status.dropped_samples = stream.dropped_samples();
        status.buffered_frames = buffered;
    } else {
        status.state = AudioInputState::Closed;
        status.stream = None;
        status.buffered_frames = 0;
    }
}

/// Runs one input control-plane tick, projecting at most 64 lifecycle records.
///
/// Catalog enumeration and stream operations may block in the native backend;
/// this system must never run on the audio callback thread.
pub fn audio_input_frame(world: &mut World) {
    let Some(mut host) = world.remove_non_send::<AudioInputRuntimeHost>() else {
        return;
    };
    let config = *world.resource::<AudioInputConfig>();
    if config.catalog_poll_interval_frames != 0 {
        host.frame = host.frame.saturating_add(1);
        if host.frame >= config.catalog_poll_interval_frames {
            host.frame = 0;
            poll_catalog(world, &mut host);
        }
    } else {
        host.frame = 0;
    }
    let commands: Vec<_> = world.resource_mut::<AudioInputCommands>().drain().collect();
    for command in commands {
        process_command(world, &mut host, command);
    }
    project_events(world, &mut host);
    refresh_status(world, &host);
    world.insert_non_send(host);
}

/// ECS plugin for the input control plane.
#[derive(Clone)]
pub struct AudioInputPlugin<F> {
    /// Ring and catalog configuration.
    pub config: AudioInputConfig,
    /// Injectable backend factory.
    pub factory: F,
}

impl<F> AudioInputPlugin<F> {
    /// Creates the plugin.
    #[must_use]
    pub const fn new(config: AudioInputConfig, factory: F) -> Self {
        Self { config, factory }
    }
}

impl<F> Plugin for AudioInputPlugin<F>
where
    F: AudioInputBackendFactory,
{
    fn build(&self, app: &mut App) {
        app.insert_resource(self.config)
            .init_resource::<AudioInputCommands>()
            .init_resource::<AudioInputCatalog>()
            .init_resource::<AudioInputStatus>()
            .init_resource::<AudioInputCapture>()
            .add_event::<AudioInputCatalogChanged>()
            .add_event::<AudioInputEventRecord>()
            .add_event::<AudioInputError>();
        app.world_mut()
            .insert_non_send(AudioInputRuntimeHost::new(self.factory.create()));
        app.add_systems(Last, audio_input_frame);
    }

    fn shutdown(&self, app: &mut App) {
        let world = app.world_mut();
        world.remove_non_send::<AudioInputRuntimeHost>();
        world.insert_resource(AudioInputCapture::default());
        world.insert_resource(AudioInputStatus::default());
        world.insert_resource(AudioInputCommands::default());
    }
}

#[cfg(feature = "cpal-backend")]
fn cpal_error(operation: &'static str, error: DeviceError) -> AudioInputBackendError {
    AudioInputBackendError::new(operation, error.to_string())
}

#[cfg(feature = "cpal-backend")]
fn cpal_catalog_snapshot(
    catalog: &CpalInputCatalog,
) -> Result<AudioInputCatalogSnapshot, AudioInputBackendError> {
    // Do not call poll_changes() followed by devices(): that would enumerate
    // twice, allowing the ECS snapshot and route delta to describe different
    // physical instants. ECS derives both from this one successful snapshot.
    let devices = catalog
        .devices()
        .map_err(|error| cpal_error("read input catalog", error))?
        .into_iter()
        .map(|device| AudioInputDevice {
            id: device.id,
            name: device.name,
            is_default: device.is_default,
        })
        .collect::<Vec<_>>();
    let default_device_id = devices
        .iter()
        .find(|device| device.is_default)
        .map(|device| device.id.clone());
    Ok(AudioInputCatalogSnapshot {
        devices,
        default_device_id,
    })
}

#[cfg(feature = "cpal-backend")]
struct CpalAudioInputStream {
    stream: CpalInput,
}

#[cfg(feature = "cpal-backend")]
impl AudioInputStream for CpalAudioInputStream {
    fn info(&self) -> AudioInputStreamInfo {
        let info = self.stream.info();
        AudioInputStreamInfo {
            device_id: info.device_id.clone(),
            device_name: info.device_name.clone(),
            sample_rate: info.sample_rate,
            channels: info.channels,
            sample_format: alloc::format!("{:?}", info.sample_format),
        }
    }

    fn state(&self) -> AudioInputState {
        self.stream.state().into()
    }

    fn generation(&self) -> u64 {
        self.stream.generation()
    }

    fn recovery_attempts(&self) -> u32 {
        self.stream.recovery().attempts()
    }

    fn dropped_samples(&self) -> u64 {
        self.stream.dropped_samples()
    }

    fn start(&mut self) -> Result<(), AudioInputBackendError> {
        self.stream
            .start()
            .map_err(|error| cpal_error("start input", error))
    }

    fn stop(&mut self) -> Result<(), AudioInputBackendError> {
        self.stream
            .stop()
            .map_err(|error| cpal_error("stop input", error))
    }

    fn recover(&mut self) -> Result<(), AudioInputBackendError> {
        self.stream
            .recover()
            .map_err(|error| cpal_error("recover input", error))
    }

    fn poll_event(&mut self) -> Option<AudioInputEventRecord> {
        self.stream
            .poll_event_record()
            .map(|record| AudioInputEventRecord {
                sequence: record.sequence,
                generation: record.generation,
                event: match record.event {
                    CaptureEvent::Started => AudioInputEvent::Started,
                    CaptureEvent::Stopped => AudioInputEvent::Stopped,
                    CaptureEvent::Disconnected => AudioInputEvent::Disconnected,
                    CaptureEvent::StreamError => AudioInputEvent::StreamError,
                    CaptureEvent::Overflow { dropped_samples } => {
                        AudioInputEvent::Overflow { dropped_samples }
                    }
                    CaptureEvent::Reconnected => AudioInputEvent::Reconnected,
                    CaptureEvent::RecoveryFailed { attempts } => {
                        AudioInputEvent::RecoveryFailed { attempts }
                    }
                    CaptureEvent::RecoveryExhausted { attempts } => {
                        AudioInputEvent::RecoveryExhausted { attempts }
                    }
                },
            })
    }
}

#[cfg(feature = "cpal-backend")]
#[derive(Clone, Default)]
/// Factory for the native CPAL input backend.
pub struct CpalAudioInputBackendFactory;

#[cfg(feature = "cpal-backend")]
/// Native CPAL input backend used by [`CpalAudioInputPlugin`].
pub struct CpalAudioInputBackend {
    catalog: CpalInputCatalog,
}

#[cfg(feature = "cpal-backend")]
impl AudioInputBackendFactory for CpalAudioInputBackendFactory {
    fn create(&self) -> Box<dyn AudioInputBackend> {
        Box::new(CpalAudioInputBackend {
            catalog: CpalInputCatalog::new(),
        })
    }
}

#[cfg(feature = "cpal-backend")]
impl AudioInputBackend for CpalAudioInputBackend {
    fn poll_catalog(&mut self) -> Result<AudioInputCatalogSnapshot, AudioInputBackendError> {
        cpal_catalog_snapshot(&self.catalog)
    }

    fn open(
        &mut self,
        selection: &AudioInputSelection,
        sink: CaptureSink,
    ) -> Result<Box<dyn AudioInputStream>, AudioInputBackendError> {
        let stream = match selection {
            AudioInputSelection::Default => prism_audio_device::open_default_input_paused(sink)
                .map_err(|error| cpal_error("open default input", error))?,
            AudioInputSelection::Device(id) => {
                prism_audio_device::open_input_device_paused(id, sink)
                    .map_err(|error| cpal_error("open selected input", error))?
            }
        };
        Ok(Box::new(CpalAudioInputStream { stream }))
    }
}

#[cfg(feature = "cpal-backend")]
/// ECS input plugin backed by the platform's CPAL input implementation.
pub type CpalAudioInputPlugin = AudioInputPlugin<CpalAudioInputBackendFactory>;

#[cfg(feature = "cpal-backend")]
impl Default for CpalAudioInputPlugin {
    fn default() -> Self {
        Self::new(AudioInputConfig::default(), CpalAudioInputBackendFactory)
    }
}
