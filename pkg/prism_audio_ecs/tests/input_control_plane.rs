//! Deterministic coverage for the business-neutral audio input control plane.
//!
//! These tests exercise the ECS seam with a fake backend. They deliberately do
//! not claim to validate CPAL callbacks, device hot-plug, or a physical route.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use prism_app::{App, Plugin};
use prism_audio_core::buffer::{AudioBuffer, ChannelLayout};
use prism_audio_device::CaptureSink;
use prism_audio_ecs::prelude::*;
use prism_ecs::prelude::Events;

#[derive(Default)]
struct Shared {
    catalogs: VecDeque<Result<AudioInputCatalogSnapshot, AudioInputBackendError>>,
    sink: Option<CaptureSink>,
    fault_pending: bool,
    default_device_id: Option<String>,
    recovery_failures: u32,
    retired_streams: u32,
}

#[derive(Clone)]
struct FakeFactory {
    shared: Arc<Mutex<Shared>>,
}

impl FakeFactory {
    fn new(
        catalogs: impl IntoIterator<Item = Result<AudioInputCatalogSnapshot, AudioInputBackendError>>,
    ) -> Self {
        Self {
            shared: Arc::new(Mutex::new(Shared {
                catalogs: catalogs.into_iter().collect(),
                ..Shared::default()
            })),
        }
    }

    fn sink(&self) -> CaptureSink {
        self.shared
            .lock()
            .expect("fake backend mutex should not be poisoned")
            .sink
            .clone()
            .expect("a stream must be selected before reading its sink")
    }

    fn inject_fault(&self) {
        self.shared
            .lock()
            .expect("fake backend mutex should not be poisoned")
            .fault_pending = true;
    }
}

struct FakeBackend {
    shared: Arc<Mutex<Shared>>,
}

struct FakeStream {
    shared: Arc<Mutex<Shared>>,
    sink: CaptureSink,
    selection: AudioInputSelection,
    device_id: String,
    state: AudioInputState,
    generation: u64,
    attempts: u32,
    sequence: u64,
    events: VecDeque<AudioInputEventRecord>,
}

impl AudioInputBackendFactory for FakeFactory {
    fn create(&self) -> Box<dyn AudioInputBackend> {
        Box::new(FakeBackend {
            shared: self.shared.clone(),
        })
    }
}

impl AudioInputBackend for FakeBackend {
    fn poll_catalog(&mut self) -> Result<AudioInputCatalogSnapshot, AudioInputBackendError> {
        let mut shared = self
            .shared
            .lock()
            .expect("fake backend mutex should not be poisoned");
        let snapshot = shared.catalogs.pop_front().unwrap_or_else(|| {
            Err(AudioInputBackendError::new(
                "poll catalog",
                "no fake snapshot",
            ))
        })?;
        shared.default_device_id = snapshot.default_device_id.clone();
        Ok(snapshot)
    }

    fn open(
        &mut self,
        selection: &AudioInputSelection,
        sink: CaptureSink,
    ) -> Result<Box<dyn AudioInputStream>, AudioInputBackendError> {
        if matches!(selection, AudioInputSelection::Device(id) if id == "missing") {
            return Err(AudioInputBackendError::new(
                "open selected input",
                "missing fake device",
            ));
        }
        self.shared
            .lock()
            .expect("fake backend mutex should not be poisoned")
            .sink = Some(sink.clone());
        let device_id = match selection {
            AudioInputSelection::Device(id) => id.clone(),
            AudioInputSelection::Default => self
                .shared
                .lock()
                .unwrap()
                .default_device_id
                .clone()
                .unwrap_or_else(|| "fake-device".to_string()),
        };
        Ok(Box::new(FakeStream {
            shared: self.shared.clone(),
            sink,
            selection: selection.clone(),
            device_id,
            state: AudioInputState::Stopped,
            generation: 1,
            attempts: 0,
            sequence: 1,
            events: VecDeque::new(),
        }))
    }
}

impl FakeStream {
    fn record(&mut self, event: AudioInputEvent) -> AudioInputEventRecord {
        let record = AudioInputEventRecord {
            sequence: self.sequence,
            generation: self.generation,
            event,
        };
        self.sequence += 1;
        record
    }
}

impl AudioInputStream for FakeStream {
    fn info(&self) -> AudioInputStreamInfo {
        AudioInputStreamInfo {
            device_id: self.device_id.clone(),
            device_name: "Fake Input".to_string(),
            sample_rate: 48_000,
            channels: self.sink.channels(),
            sample_format: "f32".to_string(),
        }
    }

    fn state(&self) -> AudioInputState {
        self.state
    }

    fn generation(&self) -> u64 {
        self.generation
    }

    fn recovery_attempts(&self) -> u32 {
        self.attempts
    }

    fn dropped_samples(&self) -> u64 {
        self.sink.dropped_samples()
    }

    fn start(&mut self) -> Result<(), AudioInputBackendError> {
        if self.state != AudioInputState::Stopped {
            return Err(AudioInputBackendError::new(
                "start input",
                "fake stream is not stopped",
            ));
        }
        self.state = AudioInputState::Running;
        let record = self.record(AudioInputEvent::Started);
        self.events.push_back(record);
        Ok(())
    }

    fn stop(&mut self) -> Result<(), AudioInputBackendError> {
        if !matches!(
            self.state,
            AudioInputState::Running | AudioInputState::Recovering
        ) {
            return Err(AudioInputBackendError::new(
                "stop input",
                "fake stream is not running",
            ));
        }
        self.state = AudioInputState::Stopped;
        self.attempts = 0;
        let record = self.record(AudioInputEvent::Stopped);
        self.events.push_back(record);
        Ok(())
    }

    fn recover(&mut self) -> Result<(), AudioInputBackendError> {
        if self.state != AudioInputState::Recovering {
            return Err(AudioInputBackendError::new(
                "recover input",
                "fake stream is not recovering",
            ));
        }
        self.generation += 1;
        let should_fail = {
            let mut shared = self.shared.lock().unwrap();
            let fail = shared.recovery_failures > 0;
            shared.recovery_failures = shared.recovery_failures.saturating_sub(1);
            fail
        };
        if should_fail {
            self.attempts += 1;
            let record = self.record(AudioInputEvent::RecoveryFailed {
                attempts: self.attempts,
            });
            self.events.push_back(record);
            if self.attempts >= 3 {
                self.state = AudioInputState::Failed;
                let record = self.record(AudioInputEvent::RecoveryExhausted {
                    attempts: self.attempts,
                });
                self.events.push_back(record);
            }
            return Err(AudioInputBackendError::new(
                "recover input",
                "fake reopen failed",
            ));
        }
        if self.selection == AudioInputSelection::Default {
            self.device_id = self
                .shared
                .lock()
                .unwrap()
                .default_device_id
                .clone()
                .unwrap_or_else(|| "fake-device".to_string());
        }
        self.state = AudioInputState::Running;
        self.attempts = 0;
        let record = self.record(AudioInputEvent::Reconnected);
        self.events.push_back(record);
        Ok(())
    }

    fn poll_event(&mut self) -> Option<AudioInputEventRecord> {
        if self
            .shared
            .lock()
            .expect("fake backend mutex should not be poisoned")
            .fault_pending
        {
            self.shared
                .lock()
                .expect("fake backend mutex should not be poisoned")
                .fault_pending = false;
            self.state = AudioInputState::Recovering;
            let record = self.record(AudioInputEvent::StreamError);
            self.events.push_back(record);
        }
        self.events.pop_front()
    }
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        self.shared.lock().unwrap().retired_streams += 1;
    }
}

fn snapshot(
    devices: Vec<AudioInputDevice>,
    default_device_id: Option<&str>,
) -> AudioInputCatalogSnapshot {
    AudioInputCatalogSnapshot {
        devices,
        default_device_id: default_device_id.map(str::to_string),
    }
}

fn device(id: &str, is_default: bool) -> AudioInputDevice {
    AudioInputDevice {
        id: id.to_string(),
        name: format!("Fake {id}"),
        is_default,
    }
}

fn events<T: prism_ecs::prelude::Event>(app: &mut App) -> Vec<T> {
    app.world_mut()
        .resource_mut::<Events<T>>()
        .drain()
        .collect()
}

#[test]
fn catalog_baseline_then_delta_is_projected_without_first_poll_event() {
    let first = snapshot(vec![device("a", true)], Some("a"));
    let second = AudioInputCatalogSnapshot {
        devices: vec![device("b", true)],
        default_device_id: Some("b".to_string()),
    };
    let factory = FakeFactory::new([Ok(first), Ok(second)]);
    let mut app = App::new();
    app.add_plugins(AudioInputPlugin::new(
        AudioInputConfig {
            catalog_poll_interval_frames: 0,
            ..AudioInputConfig::default()
        },
        factory,
    ));

    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::PollCatalog);
    app.update();
    assert!(events::<AudioInputCatalogChanged>(&mut app).is_empty());
    assert_eq!(
        app.world()
            .resource::<AudioInputCatalog>()
            .default_device_id
            .as_deref(),
        Some("a")
    );

    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::PollCatalog);
    app.update();
    let changes = events::<AudioInputCatalogChanged>(&mut app);
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].added, vec![device("b", true)]);
    assert_eq!(changes[0].removed, vec![device("a", true)]);
    assert_eq!(
        changes[0]
            .default
            .as_ref()
            .and_then(|change| change.current.as_deref()),
        Some("b")
    );
}

#[test]
fn selection_start_stop_and_capture_ring_are_exposed_as_resources_and_events() {
    let factory = FakeFactory::new([]);
    let mut app = App::new();
    app.add_plugins(AudioInputPlugin::new(
        AudioInputConfig {
            capture_capacity_frames: 4,
            catalog_poll_interval_frames: 0,
            ..AudioInputConfig::default()
        },
        factory.clone(),
    ));

    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Select(AudioInputSelection::Device(
            "fake-device".to_string(),
        )));
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Stopped
    );

    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Start);
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Running
    );
    assert!(events::<AudioInputEventRecord>(&mut app)
        .iter()
        .any(|record| record.event == AudioInputEvent::Started));

    factory.sink().push_interleaved(&[0.1, -0.1, 0.2, -0.2]);
    assert_eq!(
        app.world()
            .resource::<AudioInputCapture>()
            .buffered_frames(),
        2
    );
    let mut buffer = AudioBuffer::new(ChannelLayout::Stereo, 4);
    assert_eq!(
        app.world_mut()
            .resource_mut::<AudioInputCapture>()
            .drain_into(&mut buffer),
        2
    );
    assert_eq!(buffer.channel(0), &[0.1, 0.2]);
    assert_eq!(buffer.channel(1), &[-0.1, -0.2]);

    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Stop);
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Stopped
    );
    assert!(events::<AudioInputEventRecord>(&mut app)
        .iter()
        .any(|record| record.event == AudioInputEvent::Stopped));
}

#[test]
fn fault_recovery_projects_recovering_state_and_new_generation() {
    let factory = FakeFactory::new([]);
    let mut app = App::new();
    app.add_plugins(AudioInputPlugin::new(
        AudioInputConfig {
            catalog_poll_interval_frames: 0,
            ..AudioInputConfig::default()
        },
        factory.clone(),
    ));
    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Select(AudioInputSelection::Default));
    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Start);
    app.update();
    assert_eq!(app.world().resource::<AudioInputStatus>().generation, 1);

    factory.inject_fault();
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Recovering
    );
    assert!(events::<AudioInputEventRecord>(&mut app)
        .iter()
        .any(|record| record.event == AudioInputEvent::StreamError));

    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Recover);
    app.update();
    let status = app.world().resource::<AudioInputStatus>();
    assert_eq!(status.state, AudioInputState::Running);
    assert_eq!(status.generation, 2);
    assert!(events::<AudioInputEventRecord>(&mut app)
        .iter()
        .any(|record| record.event == AudioInputEvent::Reconnected));
}

#[test]
fn invalid_lifecycle_command_is_an_ecs_error_and_updates_status() {
    let factory = FakeFactory::new([]);
    let mut app = App::new();
    app.add_plugins(AudioInputPlugin::new(
        AudioInputConfig {
            catalog_poll_interval_frames: 0,
            ..AudioInputConfig::default()
        },
        factory,
    ));
    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(AudioInputCommand::Start);
    app.update();
    let errors = events::<AudioInputError>(&mut app);
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].operation, "start input");
    assert_eq!(
        app.world()
            .resource::<AudioInputStatus>()
            .last_error
            .as_ref(),
        Some(&errors[0])
    );
}

fn manual_app(factory: &FakeFactory) -> App {
    let mut app = App::new();
    app.add_plugins(AudioInputPlugin::new(
        AudioInputConfig {
            catalog_poll_interval_frames: 0,
            ..AudioInputConfig::default()
        },
        factory.clone(),
    ));
    app
}

fn send(app: &mut App, command: AudioInputCommand) {
    app.world_mut()
        .resource_mut::<AudioInputCommands>()
        .send(command);
}

#[test]
fn periodic_poll_failure_preserves_baseline_and_unchanged_poll_has_no_event() {
    let first = snapshot(vec![device("b", false), device("a", true)], Some("a"));
    let factory = FakeFactory::new([
        Err(AudioInputBackendError::new(
            "poll catalog",
            "initial failure",
        )),
        Ok(first.clone()),
        Err(AudioInputBackendError::new(
            "poll catalog",
            "transient failure",
        )),
        Ok(first),
        Ok(snapshot(Vec::new(), None)),
    ]);
    let mut app = manual_app(&factory);
    app.world_mut()
        .resource_mut::<AudioInputConfig>()
        .catalog_poll_interval_frames = 2;
    for poll in 0..5 {
        app.update();
        assert!(events::<AudioInputCatalogChanged>(&mut app).is_empty());
        app.update();
        let catalog = app.world().resource::<AudioInputCatalog>();
        if poll == 0 {
            assert!(!catalog.initialized);
        } else if poll < 4 {
            assert!(catalog.initialized);
            assert_eq!(catalog.devices, vec![device("a", true), device("b", false)]);
        }
        let changes = events::<AudioInputCatalogChanged>(&mut app);
        if poll == 4 {
            assert_eq!(changes.len(), 1);
            assert_eq!(
                changes[0].removed,
                vec![device("a", true), device("b", false)]
            );
            assert_eq!(
                changes[0].default,
                Some(AudioInputDefaultChanged {
                    previous: Some("a".to_string()),
                    current: None,
                })
            );
        } else {
            assert!(changes.is_empty());
        }
    }
}

#[test]
fn failed_selection_keeps_running_stream_and_ring_success_replaces_them() {
    let factory = FakeFactory::new([]);
    let mut app = manual_app(&factory);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Default),
    );
    send(&mut app, AudioInputCommand::Start);
    app.update();
    factory.sink().push_interleaved(&[0.5, -0.5]);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Device("missing".into())),
    );
    app.update();
    let status = app.world().resource::<AudioInputStatus>();
    assert_eq!(status.state, AudioInputState::Running);
    assert_eq!(status.selection, AudioInputSelection::Default);
    assert_eq!(status.buffered_frames, 1);
    assert_eq!(factory.shared.lock().unwrap().retired_streams, 0);
    assert_eq!(events::<AudioInputError>(&mut app).len(), 1);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Device("new".into())),
    );
    app.update();
    let status = app.world().resource::<AudioInputStatus>();
    assert_eq!(status.state, AudioInputState::Stopped);
    assert_eq!(status.stream.as_ref().unwrap().device_id, "new");
    assert_eq!(status.buffered_frames, 0);
    assert!(status.last_error.is_none());
    assert!(status.last_event.is_none());
    assert_eq!(factory.shared.lock().unwrap().retired_streams, 1);
}

#[test]
fn catalog_route_change_does_not_migrate_healthy_default_stream_but_recovery_does() {
    let factory = FakeFactory::new([
        Ok(snapshot(vec![device("a", true)], Some("a"))),
        Ok(snapshot(
            vec![device("a", false), device("b", true)],
            Some("b"),
        )),
    ]);
    let mut app = manual_app(&factory);
    send(&mut app, AudioInputCommand::PollCatalog);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Default),
    );
    send(&mut app, AudioInputCommand::Start);
    app.update();
    factory.sink().push_interleaved(&[0.5, -0.5]);
    send(&mut app, AudioInputCommand::PollCatalog);
    app.update();
    assert_eq!(
        app.world()
            .resource::<AudioInputStatus>()
            .stream
            .as_ref()
            .unwrap()
            .device_id,
        "a"
    );
    assert_eq!(events::<AudioInputCatalogChanged>(&mut app).len(), 1);
    factory.inject_fault();
    app.update();
    // Recovery is never attempted by an ordinary tick.
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Recovering
    );
    send(&mut app, AudioInputCommand::Recover);
    app.update();
    let status = app.world().resource::<AudioInputStatus>();
    assert_eq!(status.stream.as_ref().unwrap().device_id, "b");
    assert_eq!(status.generation, 2);
    assert_eq!(
        status.buffered_frames, 1,
        "recovery retains old ring samples"
    );
}

#[test]
fn failed_recovery_budget_and_terminal_state_are_projected_without_automatic_retry() {
    let factory = FakeFactory::new([]);
    factory.shared.lock().unwrap().recovery_failures = 3;
    let mut app = manual_app(&factory);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Device("fixed".into())),
    );
    send(&mut app, AudioInputCommand::Start);
    app.update();
    factory.inject_fault();
    app.update();
    for attempts in 1..=3 {
        send(&mut app, AudioInputCommand::Recover);
        app.update();
        let status = app.world().resource::<AudioInputStatus>();
        assert_eq!(status.recovery_attempts, attempts);
        assert_eq!(status.generation, u64::from(attempts) + 1);
        assert_eq!(
            status.state,
            if attempts == 3 {
                AudioInputState::Failed
            } else {
                AudioInputState::Recovering
            }
        );
        assert_eq!(events::<AudioInputError>(&mut app).len(), 1);
        assert!(events::<AudioInputEventRecord>(&mut app)
            .iter()
            .any(|record| { record.event == AudioInputEvent::RecoveryFailed { attempts } }));
    }
    assert_eq!(
        app.world().resource::<AudioInputStatus>().last_event,
        Some(AudioInputEvent::RecoveryExhausted { attempts: 3 })
    );
    app.update();
    assert_eq!(app.world().resource::<AudioInputStatus>().generation, 4);
    send(&mut app, AudioInputCommand::Recover);
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Failed
    );
    assert_eq!(app.world().resource::<AudioInputStatus>().generation, 4);
    assert_eq!(events::<AudioInputError>(&mut app).len(), 1);
}

#[test]
fn overflow_counts_and_buffered_frames_reach_status_without_draining_capture() {
    let factory = FakeFactory::new([]);
    let mut app = manual_app(&factory);
    app.world_mut()
        .resource_mut::<AudioInputConfig>()
        .capture_capacity_frames = 2;
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Default),
    );
    send(&mut app, AudioInputCommand::Start);
    app.update();
    assert_eq!(
        factory
            .sink()
            .push_interleaved(&[1.0, -1.0, 0.5, -0.5, 0.25, -0.25]),
        4
    );
    app.update();
    let status = app.world().resource::<AudioInputStatus>();
    assert_eq!(status.dropped_samples, 2);
    assert_eq!(status.buffered_frames, 2);
    assert_eq!(app.world().resource::<AudioInputCapture>().channels(), 2);
    let mut buffer = AudioBuffer::new(ChannelLayout::Mono, 4);
    assert_eq!(
        app.world_mut()
            .resource_mut::<AudioInputCapture>()
            .drain_into(&mut buffer),
        2
    );
    assert_eq!(buffer.channel(0), &[1.0, 0.5]);
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().buffered_frames,
        0
    );
}

#[test]
fn commands_are_fifo_and_stop_cancels_recovery_without_implicit_restart() {
    let factory = FakeFactory::new([]);
    let mut app = manual_app(&factory);
    send(&mut app, AudioInputCommand::Stop);
    send(&mut app, AudioInputCommand::Recover);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Default),
    );
    send(&mut app, AudioInputCommand::Start);
    send(&mut app, AudioInputCommand::Stop);
    assert_eq!(app.world().resource::<AudioInputCommands>().len(), 5);
    app.update();
    assert!(app.world().resource::<AudioInputCommands>().is_empty());
    assert_eq!(
        events::<AudioInputError>(&mut app)
            .iter()
            .map(|error| error.operation.as_str())
            .collect::<Vec<_>>(),
        vec!["stop input", "recover input"]
    );
    let records = events::<AudioInputEventRecord>(&mut app);
    assert_eq!(
        records
            .iter()
            .map(|record| record.event)
            .collect::<Vec<_>>(),
        vec![AudioInputEvent::Started, AudioInputEvent::Stopped]
    );
    assert!(records[0].sequence < records[1].sequence);
    send(&mut app, AudioInputCommand::Start);
    app.update();
    factory.inject_fault();
    app.update();
    send(&mut app, AudioInputCommand::Stop);
    send(&mut app, AudioInputCommand::Recover);
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Stopped
    );
    assert_eq!(app.world().resource::<AudioInputStatus>().generation, 1);
    assert_eq!(events::<AudioInputError>(&mut app).len(), 1);
}

#[test]
fn invalid_ring_dimensions_report_error_without_opening_or_panicking() {
    let factory = FakeFactory::new([]);
    let mut app = manual_app(&factory);
    for (channels, capacity) in [(0, 4), (2, usize::MAX)] {
        let config = app.world_mut().resource_mut::<AudioInputConfig>();
        config.capture_channels = channels;
        config.capture_capacity_frames = capacity;
        send(
            &mut app,
            AudioInputCommand::Select(AudioInputSelection::Default),
        );
        app.update();
        assert_eq!(
            app.world().resource::<AudioInputStatus>().state,
            AudioInputState::Closed
        );
        assert_eq!(
            events::<AudioInputError>(&mut app)[0].operation,
            "configure input capture"
        );
        assert!(factory.shared.lock().unwrap().sink.is_none());
    }
}

#[test]
fn plugin_shutdown_drops_stream_and_clears_capture_status_and_pending_commands() {
    let factory = FakeFactory::new([]);
    let mut app = manual_app(&factory);
    send(
        &mut app,
        AudioInputCommand::Select(AudioInputSelection::Default),
    );
    send(&mut app, AudioInputCommand::Start);
    app.update();
    factory.sink().push_interleaved(&[0.5, -0.5]);
    send(&mut app, AudioInputCommand::Recover);
    AudioInputPlugin::new(AudioInputConfig::default(), factory.clone()).shutdown(&mut app);
    assert!(app
        .world_mut()
        .remove_non_send::<AudioInputRuntimeHost>()
        .is_none());
    assert_eq!(factory.shared.lock().unwrap().retired_streams, 1);
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Closed
    );
    assert!(app.world().resource::<AudioInputCommands>().is_empty());
    let mut buffer = AudioBuffer::new(ChannelLayout::Stereo, 4);
    assert_eq!(
        app.world_mut()
            .resource_mut::<AudioInputCapture>()
            .drain_into(&mut buffer),
        0
    );
    assert_eq!(buffer.active_frames(), 0);
    app.update();
    assert_eq!(
        app.world().resource::<AudioInputStatus>().state,
        AudioInputState::Closed
    );
}
