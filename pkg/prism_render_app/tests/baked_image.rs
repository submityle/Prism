//! Worker-backed bake -> exact ECS attempt -> runtime Image -> render asset.
#![cfg(feature = "baked-image")]

use prism_app::App;
use prism_asset::{AssetEvent, AssetServer};
use prism_asset_build_core::{
    import::IMAGE_ARTIFACT_KIND, BakeEcsConfig, BakeEcsPlugin, BakeOutput, BakeRequest,
    BakeRequestComponent, BakeRequestId, BakeRevision, BakeRuntime, BakeService, BakeState,
    BakeStatus, CancellationToken, KernelError, RuntimeCacheConfig, StableInputKey,
};
use prism_ecs::prelude::Entity;
use prism_image::{
    Image, ImageMipArtifact, ImageMipChain, MipGenerationSettings, IMAGE_MIP_ARTIFACT_SCHEMA,
};
use prism_render_app::{
    BakedImage, BakedImageBindError, BakedImageConfig, BakedImageConfigError, BakedImageError,
    BakedImageFrame, BakedImagePlugin, BakedImageRuntime, BakedImageState, GpuImage,
    PrismRenderPlugin, RenderApp, RenderAppConfig, RenderAssets,
};
use prism_render_driver::Extent3d;
use prism_render_driver_null::NullInstance;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

fn config() -> BakedImageConfig {
    BakedImageConfig {
        max_bindings: 8,
        max_checks_per_frame: 8,
        max_publications_per_frame: 8,
        max_bytes_per_frame: 8192,
        max_artifact_bytes: 4096,
    }
}
fn artifact(color: u8) -> ImageMipArtifact {
    let pixels: Vec<_> = (0..8).flat_map(|_| [color, color / 2, 73, 255]).collect();
    ImageMipArtifact::from_chain(
        &ImageMipChain::generate(4, 2, &pixels, MipGenerationSettings::default()).unwrap(),
    )
    .unwrap()
}
fn request(bytes: &[u8]) -> BakeRequest {
    BakeRequest::new(
        StableInputKey::from_bytes(bytes),
        bytes.to_vec(),
        91,
        92,
        1,
        vec![],
        IMAGE_ARTIFACT_KIND,
        IMAGE_MIP_ARTIFACT_SCHEMA,
        16,
    )
}
fn until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "controlled worker did not progress"
        );
        std::thread::yield_now();
    }
}
fn update_until(app: &mut App, condition: impl Fn(&App) -> bool) {
    until(|| {
        app.update();
        condition(app)
    });
}
#[derive(Default)]
struct Gate {
    released: Mutex<bool>,
    wake: Condvar,
    entered: AtomicBool,
}
impl Gate {
    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.wake.notify_all();
    }
}
struct Controlled {
    service: BakeService,
    gate: Arc<Gate>,
}
impl Controlled {
    fn new() -> Self {
        let gate = Arc::new(Gate::default());
        let worker = gate.clone();
        let service = BakeService::new_with_cache(
            2,
            RuntimeCacheConfig::new(16, 65536),
            Arc::new(move |request: &BakeRequest, _: &CancellationToken| {
                if request.input_bytes == b"slow" {
                    worker.entered.store(true, Ordering::Release);
                    let (released, timeout) = worker
                        .wake
                        .wait_timeout_while(
                            worker.released.lock().unwrap(),
                            Duration::from_secs(5),
                            |released| !*released,
                        )
                        .unwrap();
                    if !*released || timeout.timed_out() {
                        return Err(KernelError::new("gate timeout"));
                    }
                    return Ok(artifact(9).encode().unwrap());
                }
                if request.input_bytes == b"fail" {
                    return Err(KernelError::new("controlled failure"));
                }
                if request.input_bytes == b"bad" {
                    return Ok(vec![0; 28]);
                }
                if request.input_bytes == b"large" {
                    let pixels = vec![91; 8 * 8 * 4];
                    let chain =
                        ImageMipChain::generate(8, 8, &pixels, MipGenerationSettings::default())
                            .unwrap();
                    return Ok(ImageMipArtifact::from_chain(&chain)
                        .unwrap()
                        .encode()
                        .unwrap());
                }
                let mut bytes = artifact(request.input_bytes[0]).encode().unwrap();
                if request.input_bytes == b"trailing" {
                    bytes.push(0);
                }
                Ok(bytes)
            }),
        )
        .unwrap();
        Self { service, gate }
    }
    fn seed(&self, bytes: &[u8]) {
        self.service.submit(request(bytes)).unwrap().wait().unwrap();
    }
    fn app(&self, bounds: BakedImageConfig) -> App {
        let mut app = App::new();
        app.world_mut().insert_resource(AssetServer::new());
        app.add_plugins(
            BakeEcsPlugin::new(
                self.service.clone(),
                BakeEcsConfig {
                    max_queued: 16,
                    max_pending: 16,
                    max_admissions_per_frame: 16,
                    max_completions_per_frame: 16,
                },
            )
            .unwrap(),
        );
        app.add_plugins(BakedImagePlugin::new(bounds).unwrap());
        app
    }
}
impl Drop for Controlled {
    fn drop(&mut self) {
        self.gate.release();
    }
}
fn put(app: &mut App, entity: Entity, bytes: &[u8]) -> BakeRequestId {
    let request = BakeRequestComponent::new(BakeRevision(7), request(bytes));
    let id = request.request_id();
    assert!(BakeRuntime::insert_request(
        app.world_mut(),
        entity,
        request
    ));
    id
}
fn spawn(app: &mut App, bytes: &[u8]) -> Entity {
    let entity = app.world_mut().spawn(());
    put(app, entity, bytes);
    BakedImageRuntime::bind(app.world_mut(), entity).unwrap();
    entity
}
fn image(app: &App, entity: Entity) -> &BakedImage {
    BakedImageRuntime::image(app.world(), entity).unwrap()
}
fn published(app: &App, entity: Entity) -> bool {
    matches!(image(app, entity).state(), BakedImageState::Published)
}
fn failed(app: &App, entity: Entity) -> bool {
    matches!(image(app, entity).state(), BakedImageState::Failed(_))
}
fn frame(app: &App) -> BakedImageFrame {
    app.world().resource::<BakedImageRuntime>().frame()
}
fn assert_color(app: &App, entity: Entity, color: u8) {
    let handle = image(app, entity).handle().unwrap();
    let expected = artifact(color).to_image().unwrap();
    assert_eq!(
        app.world()
            .resource::<AssetServer>()
            .with_asset(handle.id(), |image| image.clone()),
        Some(expected)
    );
}

#[test]
fn real_updates_publish_complete_mips_then_replace_same_handle_and_gpu_texture() {
    let controlled = Controlled::new();
    controlled.seed(&[30]);
    controlled.seed(&[60]);
    let mut app = controlled.app(config());
    app.add_plugins(PrismRenderPlugin::with_config(
        NullInstance::new(),
        RenderAppConfig::new(Extent3d::new_2d(8, 8)),
    ));
    let entity = spawn(&mut app, &[30]);
    app.update();
    assert!(image(&app, entity).handle().is_none());
    app.update();
    assert!(published(&app, entity));
    assert_color(&app, entity, 30);
    let handle = image(&app, entity).handle().unwrap().clone();
    let prepared = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderAssets<GpuImage>>()
        .get(handle.id())
        .unwrap();
    assert_eq!(prepared.mip_level_count, 3);
    assert_eq!(prepared.extent, Extent3d::new_2d(4, 2));
    let texture = prepared.texture;
    let next = put(&mut app, entity, &[60]);
    app.update();
    assert_color(&app, entity, 30);
    app.update();
    assert_color(&app, entity, 60);
    assert_eq!(
        image(&app, entity).handle().unwrap().handle_id(),
        handle.handle_id()
    );
    assert_eq!(image(&app, entity).published_request_id(), Some(&next));
    assert_ne!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderAssets<GpuImage>>()
            .get(handle.id())
            .unwrap()
            .texture,
        texture
    );
    for _ in 0..3 {
        app.update();
        assert_eq!(frame(&app).applied, 0);
    }
    drop(handle);
    assert!(BakedImageRuntime::unbind(app.world_mut(), entity));
    assert_eq!(app.world().resource::<AssetServer>().collect_releases(), 1);
    app.update();
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderAssets<GpuImage>>()
            .len(),
        0
    );
}

#[test]
fn identical_revision_and_key_replacement_rejects_deferred_old_output() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    let mut app = controlled.app(config());
    let entity = app.world_mut().spawn(());
    let old = put(&mut app, entity, &[20]);
    app.update();
    app.update();
    assert_eq!(
        app.world().get::<BakeOutput>(entity).unwrap().request_id(),
        old
    );
    let new = put(&mut app, entity, &[20]);
    assert_ne!(old, new);
    BakedImageRuntime::bind(app.world_mut(), entity).unwrap();
    app.update();
    assert!(
        image(&app, entity).handle().is_none(),
        "same key/revision cannot identify an attempt"
    );
    assert_eq!(image(&app, entity).request_id(), Some(&new));
    app.update();
    assert!(published(&app, entity));
    assert_eq!(image(&app, entity).published_request_id(), Some(&new));
    assert_eq!(
        app.world().get::<BakeStatus>(entity).unwrap().request_id(),
        new
    );
}

#[test]
fn cancellation_and_removed_request_never_publish_retained_output() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    let mut app = controlled.app(config());
    for remove in [false, true] {
        let entity = app.world_mut().spawn(());
        put(&mut app, entity, &[20]);
        app.update();
        app.update();
        assert!(app.world().get::<BakeOutput>(entity).is_some());
        if remove {
            assert!(BakeRuntime::remove_request(app.world_mut(), entity));
        } else {
            BakeRuntime::request(app.world(), entity).unwrap().cancel();
        }
        BakedImageRuntime::bind(app.world_mut(), entity).unwrap();
        app.update();
        assert!(image(&app, entity).handle().is_none());
        if !remove {
            assert!(matches!(
                image(&app, entity).state(),
                BakedImageState::Cancelled
            ));
        }
        assert_eq!(frame(&app).publications, 0);
    }
}

#[test]
fn cancelled_or_removed_replacements_keep_the_existing_image_until_unbind() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(&[40]);
    let mut app = controlled.app(config());
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    let original = image(&app, entity).published_request_id().unwrap().clone();
    let handle = image(&app, entity).handle().unwrap().handle_id();
    put(&mut app, entity, &[40]);
    BakeRuntime::request(app.world(), entity).unwrap().cancel();
    app.update();
    assert!(matches!(
        image(&app, entity).state(),
        BakedImageState::Cancelled
    ));
    assert_eq!(image(&app, entity).published_request_id(), Some(&original));
    assert_color(&app, entity, 20);
    put(&mut app, entity, &[40]);
    assert!(BakeRuntime::remove_request(app.world_mut(), entity));
    app.update();
    assert_color(&app, entity, 20);
    assert_eq!(image(&app, entity).handle().unwrap().handle_id(), handle);
    assert_eq!(frame(&app).publications, 0);
    assert!(BakedImageRuntime::unbind(app.world_mut(), entity));
    assert_eq!(app.world().resource::<AssetServer>().collect_releases(), 1);
}

#[test]
fn blocked_worker_supersession_is_nonblocking_and_preserves_last_good() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(&[40]);
    // Controlled retains a service reference and releases the gate before
    // the final service drop, including assertion unwinds.
    let mut app = controlled.app(config());
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    let first = image(&app, entity).handle().unwrap().handle_id();
    put(&mut app, entity, b"slow");
    app.update();
    until(|| controlled.gate.entered.load(Ordering::Acquire));
    for _ in 0..4 {
        app.update();
        assert_color(&app, entity, 20);
        assert!(!*controlled.gate.released.lock().unwrap());
        assert_eq!(frame(&app).publications, 0);
    }
    let newest = put(&mut app, entity, &[40]);
    app.update();
    app.update();
    assert_color(&app, entity, 40);
    controlled.gate.release();
    update_until(&mut app, |app| {
        app.world().resource::<BakeRuntime>().pending() == 0
    });
    assert_eq!(image(&app, entity).published_request_id(), Some(&newest));
    assert_eq!(image(&app, entity).handle().unwrap().handle_id(), first);
    assert_color(&app, entity, 40);
}

#[test]
fn kernel_and_strict_artifact_failures_leave_value_identity_and_events_unchanged() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(b"bad");
    controlled.seed(b"trailing");
    let mut app = controlled.app(config());
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    let handle_id = image(&app, entity).handle().unwrap().handle_id();
    let published_id = image(&app, entity).published_request_id().unwrap().clone();
    drop(
        app.world()
            .resource::<AssetServer>()
            .drain_events_with_snapshots::<Image>(),
    );
    for bytes in [b"fail".as_slice(), b"bad", b"trailing"] {
        let attempt = put(&mut app, entity, bytes);
        update_until(&mut app, |app| failed(app, entity));
        assert_eq!(image(&app, entity).request_id(), Some(&attempt));
        assert_eq!(
            image(&app, entity).published_request_id(),
            Some(&published_id)
        );
        assert_eq!(image(&app, entity).handle().unwrap().handle_id(), handle_id);
        assert_color(&app, entity, 20);
        assert!(app
            .world()
            .resource::<AssetServer>()
            .drain_events_with_snapshots::<Image>()
            .unwrap()
            .0
            .is_empty());
        app.update();
        assert_eq!(frame(&app).bytes, 0, "failed attempt is not decoded again");
    }
}

#[test]
fn binding_capacity_check_budget_and_despawn_cleanup_are_bounded() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    let mut bounds = config();
    bounds.max_bindings = 2;
    bounds.max_checks_per_frame = 1;
    let mut app = controlled.app(bounds);
    for _ in 0..512 {
        app.world_mut().spawn(());
    }
    let a = spawn(&mut app, &[20]);
    let b = spawn(&mut app, &[20]);
    let extra = app.world_mut().spawn(());
    assert_eq!(
        BakedImageRuntime::bind(app.world_mut(), extra),
        Err(BakedImageBindError::AtCapacity)
    );
    BakedImageRuntime::bind(app.world_mut(), a).unwrap();
    for _ in 0..4 {
        app.update();
        assert_eq!(frame(&app).checks, 1);
    }
    assert!(published(&app, a) && published(&app, b));
    assert_eq!(app.world().resource::<BakedImageRuntime>().bindings(), 2);
    let held = image(&app, a).handle().unwrap().clone();
    assert!(app.world_mut().despawn(a));
    assert_eq!(app.world().resource::<BakedImageRuntime>().bindings(), 1);
    assert_eq!(app.world().resource::<AssetServer>().collect_releases(), 0);
    drop(held);
    assert_eq!(app.world().resource::<AssetServer>().collect_releases(), 1);
    BakedImageRuntime::bind(app.world_mut(), extra).unwrap();
    assert!(BakedImageRuntime::unbind(app.world_mut(), b));
    assert_eq!(app.world().resource::<AssetServer>().collect_releases(), 1);
}

#[test]
fn publication_and_encoded_byte_budgets_defer_fairly_without_losing_results() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    let len = artifact(20).encode().unwrap().len();
    for byte_limited in [false, true] {
        let mut bounds = config();
        if byte_limited {
            bounds.max_bytes_per_frame = len;
            bounds.max_artifact_bytes = len;
        } else {
            bounds.max_publications_per_frame = 1;
        }
        let mut app = controlled.app(bounds);
        let entities: Vec<_> = (0..3).map(|_| spawn(&mut app, &[20])).collect();
        app.update();
        for expected in 1..=3 {
            app.update();
            assert!(frame(&app).checks <= 3);
            assert_eq!(frame(&app).publications, 1);
            assert_eq!(frame(&app).applied, 1);
            assert_eq!(frame(&app).bytes, len);
            assert_eq!(
                entities
                    .iter()
                    .filter(|&&entity| published(&app, entity))
                    .count(),
                expected
            );
        }
        app.update();
        assert_eq!(frame(&app).publications, 0);
        assert_eq!(frame(&app).bytes, 0);
    }
}

#[test]
fn oversized_artifacts_are_terminal_without_spending_decode_budget() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    let len = artifact(20).encode().unwrap().len();
    let mut bounds = config();
    bounds.max_artifact_bytes = len - 1;
    let mut app = controlled.app(bounds);
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    assert!(
        matches!(image(&app, entity).state(), BakedImageState::Failed(BakedImageError::ArtifactTooLarge { bytes, limit }) if *bytes == len && *limit == len - 1)
    );
    assert_eq!(frame(&app).bytes, 0);
    assert_eq!(frame(&app).publications, 0);
    assert!(image(&app, entity).handle().is_none());
}

#[test]
fn oversized_replacement_keeps_last_good_without_decode_or_publication() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(b"large");
    let mut bounds = config();
    bounds.max_artifact_bytes = artifact(20).encode().unwrap().len();
    let mut app = controlled.app(bounds);
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    let original = image(&app, entity).handle().unwrap().handle_id();
    let published = image(&app, entity).published_request_id().unwrap().clone();
    put(&mut app, entity, b"large");
    app.update();
    app.update();
    assert!(matches!(
        image(&app, entity).state(),
        BakedImageState::Failed(BakedImageError::ArtifactTooLarge { .. })
    ));
    assert_eq!(image(&app, entity).handle().unwrap().handle_id(), original);
    assert_eq!(image(&app, entity).published_request_id(), Some(&published));
    assert_color(&app, entity, 20);
    assert_eq!(frame(&app).bytes, 0);
    assert_eq!(frame(&app).publications, 0);
}

#[test]
fn fresh_frame_priority_prevents_large_artifact_starvation_by_small_replacements() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(b"large");
    let large_len = controlled
        .service
        .submit(request(b"large"))
        .unwrap()
        .wait()
        .unwrap()
        .output_bytes
        .len();
    let mut bounds = config();
    bounds.max_bytes_per_frame = large_len;
    bounds.max_artifact_bytes = large_len;
    let mut app = controlled.app(bounds);
    let small = spawn(&mut app, &[20]);
    let large = spawn(&mut app, b"large");
    app.update();
    app.update();
    assert!(published(&app, small));
    assert!(image(&app, large).handle().is_none());
    // A new same-key small attempt is already ready next frame. It cannot
    // consume bytes ahead of the large artifact that was deferred.
    let runtime = app
        .world_mut()
        .remove_resource::<BakedImageRuntime>()
        .unwrap();
    put(&mut app, small, &[20]);
    app.update();
    app.update();
    app.world_mut().insert_resource(runtime);
    app.update();
    assert!(published(&app, large));
    assert_eq!(frame(&app).bytes, large_len);
    assert_eq!(frame(&app).applied, 1);
    let id = image(&app, large).handle().unwrap().id();
    assert_eq!(
        app.world()
            .resource::<AssetServer>()
            .with_asset(id, Image::mip_level_count),
        Some(4)
    );
}

#[test]
fn foreign_server_replacement_is_observable_and_preserves_original_server_value() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(&[40]);
    let mut app = controlled.app(config());
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    let handle = image(&app, entity).handle().unwrap().clone();
    let original = app.world_mut().remove_resource::<AssetServer>().unwrap();
    app.world_mut().insert_resource(AssetServer::new());
    let attempted = put(&mut app, entity, &[40]);
    app.update();
    app.update();
    assert!(matches!(
        image(&app, entity).state(),
        BakedImageState::Failed(BakedImageError::Publication(
            prism_asset::RuntimePublicationError::ForeignHandle { .. }
        ))
    ));
    assert_eq!(image(&app, entity).request_id(), Some(&attempted));
    assert_eq!(
        image(&app, entity).handle().unwrap().handle_id(),
        handle.handle_id()
    );
    assert_eq!(
        original.with_asset(handle.id(), |image| image.data()[0]),
        Some(20)
    );
    assert_eq!(app.world().resource::<AssetServer>().total_assets(), 0);
    assert_eq!(frame(&app).applied, 0);
    app.update();
    assert_eq!(frame(&app).publications, 0);
}

#[test]
fn descriptor_tampering_is_checked_before_publication_and_keeps_last_good() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    controlled.seed(&[40]);
    for corruption in 0..8 {
        let mut app = controlled.app(config());
        let entity = spawn(&mut app, &[20]);
        app.update();
        app.update();
        let first = image(&app, entity).handle().unwrap().clone();
        // Pause consumption while generic BakeRuntime receives a real result,
        // retaining the private binding and its previous image handle.
        let runtime = app
            .world_mut()
            .remove_resource::<BakedImageRuntime>()
            .unwrap();
        put(&mut app, entity, &[40]);
        app.update();
        app.update();
        let mut output = app.world_mut().get_mut::<BakeOutput>(entity).unwrap();
        match corruption {
            0 => output.result.descriptor.kind = 0,
            1 => output.result.descriptor.schema = 0,
            2 => output.result.descriptor.byte_len += 1,
            3 => output.result.output_bytes[0] ^= 1,
            4 => output.result.descriptor.key = request(b"other").request_key(),
            5 => {
                let foreign = request(b"other").request_key();
                output.result.key = foreign;
                output.result.descriptor.key = foreign;
            }
            6 => output.result.descriptor.alignment = 1,
            _ => output.revision = BakeRevision(8),
        }
        drop(output);
        app.world_mut().insert_resource(runtime);
        app.update();
        assert!(matches!(
            image(&app, entity).state(),
            BakedImageState::Failed(BakedImageError::InvalidDescriptor)
        ));
        assert_eq!(
            image(&app, entity).handle().unwrap().handle_id(),
            first.handle_id()
        );
        assert_eq!(
            app.world()
                .resource::<AssetServer>()
                .with_asset(first.id(), |value| value.data()[0]),
            Some(20)
        );
    }
}

#[test]
fn shutdown_releases_handles_and_permanently_stops_admission_and_publication() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    let mut app = controlled.app(config());
    let entity = spawn(&mut app, &[20]);
    app.update();
    app.update();
    let id = image(&app, entity).handle().unwrap().id();
    drop(
        app.world()
            .resource::<AssetServer>()
            .drain_events_with_snapshots::<Image>(),
    );
    app.run_shutdown();
    assert!(BakedImageRuntime::image(app.world(), entity).is_none());
    assert_eq!(app.world().resource::<BakedImageRuntime>().bindings(), 0);
    assert_eq!(app.world().resource::<AssetServer>().collect_releases(), 1);
    let events = app
        .world()
        .resource::<AssetServer>()
        .drain_events_with_snapshots::<Image>()
        .unwrap()
        .0;
    assert!(events
        .iter()
        .any(|event| matches!(event, AssetEvent::Removed { id: removed } if *removed == id)));
    assert_eq!(
        BakedImageRuntime::bind(app.world_mut(), entity),
        Err(BakedImageBindError::Stopped)
    );
    put(&mut app, entity, &[20]);
    for _ in 0..3 {
        app.update();
        assert_eq!(frame(&app), BakedImageFrame::default());
    }
    assert_eq!(app.world().resource::<AssetServer>().total_assets(), 0);
}

#[test]
fn invalid_bounds_missing_server_and_dead_entities_have_observable_errors() {
    let controlled = Controlled::new();
    controlled.seed(&[20]);
    for field in 0..5 {
        let mut bounds = config();
        match field {
            0 => bounds.max_bindings = 0,
            1 => bounds.max_checks_per_frame = 0,
            2 => bounds.max_publications_per_frame = 0,
            3 => bounds.max_bytes_per_frame = 0,
            _ => bounds.max_artifact_bytes = 0,
        }
        assert!(matches!(
            BakedImagePlugin::new(bounds),
            Err(BakedImageConfigError::ZeroBudget)
        ));
    }
    let mut bounds = config();
    bounds.max_artifact_bytes = bounds.max_bytes_per_frame + 1;
    assert!(matches!(
        BakedImagePlugin::new(bounds),
        Err(BakedImageConfigError::ArtifactExceedsFrameBudget)
    ));
    let mut bare = App::new();
    let entity = bare.world_mut().spawn(());
    assert_eq!(
        BakedImageRuntime::bind(bare.world_mut(), entity),
        Err(BakedImageBindError::NotInstalled)
    );
    let mut app = controlled.app(config());
    let dead = app.world_mut().spawn(());
    app.world_mut().despawn(dead);
    assert_eq!(
        BakedImageRuntime::bind(app.world_mut(), dead),
        Err(BakedImageBindError::MissingEntity)
    );
    let entity = spawn(&mut app, &[20]);
    drop(app.world_mut().remove_resource::<AssetServer>());
    app.update();
    app.update();
    assert!(matches!(
        image(&app, entity).state(),
        BakedImageState::Failed(BakedImageError::MissingAssetServer)
    ));
    assert!(matches!(
        app.world().get::<BakeStatus>(entity).unwrap().state,
        BakeState::Ready
    ));
}
