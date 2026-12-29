//! Bounded consumption of exact ECS bake attempts into runtime Image assets.
//! Register the normal `GpuImage` render-asset family to upload published mips.

use prism_app::{App, Plugin, PostUpdate};
use prism_asset::{AssetServer, Handle, RuntimePublicationError};
use prism_asset_build_core::{
    import::IMAGE_ARTIFACT_KIND, BakeEcsError, BakeOutput, BakeRequestId, BakeRuntime, BakeState,
    BakeStatus, ContentHash,
};
use prism_ecs::prelude::{Component, ComponentHooks, Entity, HookContext, Resource, World};
use prism_image::{Image, ImageArtifactError, ImageMipArtifact, IMAGE_MIP_ARTIFACT_SCHEMA};
use std::collections::VecDeque;
use std::fmt;

/// Nonzero bounds on retained bindings and frame work. Encoded byte bounds are
/// checked before hashing, decoding or copying an artifact. Temporary decoded
/// storage is proportional to these bounds; no result history is retained.
#[derive(Clone, Copy, Debug)]
pub struct BakedImageConfig {
    /// Maximum explicitly bound entities, independent of total world size.
    pub max_bindings: usize,
    /// Maximum bindings inspected per frame, with fair rotating admission.
    pub max_checks_per_frame: usize,
    /// Maximum AssetServer publication attempts per frame.
    pub max_publications_per_frame: usize,
    /// Maximum total encoded bytes hashed/decoded per frame, including failures.
    pub max_bytes_per_frame: usize,
    /// Maximum encoded bytes in one accepted mip artifact.
    pub max_artifact_bytes: usize,
}

/// Invalid consumer bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedImageConfigError {
    /// All bounds must be nonzero.
    ZeroBudget,
    /// Every individually accepted artifact must fit in a fresh frame.
    ArtifactExceedsFrameBudget,
}
impl fmt::Display for BakedImageConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroBudget => "baked image bounds must be nonzero",
            Self::ArtifactExceedsFrameBudget => "baked image artifact bound exceeds frame budget",
        })
    }
}
impl std::error::Error for BakedImageConfigError {}

/// Binding is explicit and never creates an unbounded retry queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakedImageBindError {
    /// Install BakedImagePlugin first.
    NotInstalled,
    /// Plugin shutdown permanently closed admission.
    Stopped,
    /// The entity has been despawned.
    MissingEntity,
    /// Remove a binding before admitting another entity.
    AtCapacity,
}
impl fmt::Display for BakedImageBindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "baked image binding refused: {self:?}")
    }
}
impl std::error::Error for BakedImageBindError {}

/// Failure of the current attempt. The previous image and handle survive.
#[derive(Clone, Debug)]
pub enum BakedImageError {
    /// The generic bake bridge rejected or failed this exact attempt.
    Bake(BakeEcsError),
    /// Result kind/schema/key/revision/length/hash disagreed with its contract.
    InvalidDescriptor,
    /// Encoded artifact exceeds the configured per-artifact limit.
    ArtifactTooLarge {
        /// Actual encoded byte count.
        bytes: usize,
        /// Configured limit.
        limit: usize,
    },
    /// Strict mip-chain decoding failed.
    Artifact(ImageArtifactError),
    /// The decoded chain could not be represented as an Image.
    InvalidImage,
    /// The authoritative AssetServer resource is unavailable.
    MissingAssetServer,
    /// Transactional asset publication refused this operation.
    Publication(RuntimePublicationError),
}
impl fmt::Display for BakedImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "baked image attempt failed: {self:?}")
    }
}
impl std::error::Error for BakedImageError {}

/// Latest consumer state, without an accumulating event history.
#[derive(Clone, Debug)]
pub enum BakedImageState {
    /// No current successful output, or frame work was deferred by a budget.
    Waiting,
    /// This exact attempt was published.
    Published,
    /// Current request was cancelled; its last-good image remains available.
    Cancelled,
    /// Current attempt failed; its last-good image remains available.
    Failed(BakedImageError),
}

/// Read-only binding view. The internal ECS component is private, so mutable
/// queries cannot replace its handle or bypass binding lifetime accounting.
pub struct BakedImage {
    handle: Option<Handle<Image>>,
    observed: Option<BakeRequestId>,
    published: Option<BakeRequestId>,
    state: BakedImageState,
}
impl BakedImage {
    /// Stable runtime-created image identity. Clone to retain it after unbind.
    pub fn handle(&self) -> Option<&Handle<Image>> {
        self.handle.as_ref()
    }
    /// Exact attempt associated with the current state.
    pub fn request_id(&self) -> Option<&BakeRequestId> {
        self.observed.as_ref()
    }
    /// Exact attempt that supplied the last-good image.
    pub fn published_request_id(&self) -> Option<&BakeRequestId> {
        self.published.as_ref()
    }
    /// Latest state; consult the handle separately for the last-good image.
    pub fn state(&self) -> &BakedImageState {
        &self.state
    }
}
struct ImageSlot(BakedImage);
impl Component for ImageSlot {}

/// Counters reset each update, including frames after shutdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BakedImageFrame {
    /// Bindings examined, including waiting and cancelled requests.
    pub checks: usize,
    /// Calls into AssetServer, including rejected publications.
    pub publications: usize,
    /// Successful insertions or replacements.
    pub applied: usize,
    /// Encoded bytes hashed and decoded, including rejected artifacts.
    pub bytes: usize,
}

/// World-local bounded round-robin consumer. Binding does not submit a bake;
/// use BakeRuntime for submissions. Unbinding releases only the consumer's
/// image handle and leaves the caller's bake request/output untouched.
pub struct BakedImageRuntime {
    config: BakedImageConfig,
    bindings: VecDeque<Entity>,
    frame: BakedImageFrame,
    stopped: bool,
}
impl Resource for BakedImageRuntime {}
impl BakedImageRuntime {
    /// Bind once, then follow every future exact request instance on this
    /// entity. Rebinding an existing entity is idempotent.
    pub fn bind(world: &mut World, entity: Entity) -> Result<(), BakedImageBindError> {
        let runtime = world
            .get_resource::<Self>()
            .ok_or(BakedImageBindError::NotInstalled)?;
        if runtime.stopped {
            return Err(BakedImageBindError::Stopped);
        }
        if !world.contains(entity) {
            return Err(BakedImageBindError::MissingEntity);
        }
        if world.get::<ImageSlot>(entity).is_some() {
            return Ok(());
        }
        if runtime.bindings.len() >= runtime.config.max_bindings {
            return Err(BakedImageBindError::AtCapacity);
        }
        world.insert(
            entity,
            (ImageSlot(BakedImage {
                handle: None,
                observed: None,
                published: None,
                state: BakedImageState::Waiting,
            }),),
        );
        world.resource_mut::<Self>().bindings.push_back(entity);
        Ok(())
    }
    /// Releases the bridge-owned image handle immediately. Other handle clones
    /// retain the asset; AssetServer reclamation drives normal GPU unloading.
    pub fn unbind(world: &mut World, entity: Entity) -> bool {
        world.remove::<(ImageSlot,)>(entity)
    }
    /// Read the private component without allowing mutable replacement.
    pub fn image(world: &World, entity: Entity) -> Option<&BakedImage> {
        world.get::<ImageSlot>(entity).map(|slot| &slot.0)
    }
    /// Retained bindings, bounded independently of world size.
    pub fn bindings(&self) -> usize {
        self.bindings.len()
    }
    /// Most recent frame's bounded work.
    pub fn frame(&self) -> BakedImageFrame {
        self.frame
    }
}

/// Opt-in consumer. Install BakeEcsPlugin and an AssetServer resource as well.
/// Runs in PostUpdate, after the generic bridge's PreUpdate completions and
/// before render-subapp extraction; no kernel waits occur on the frame thread.
pub struct BakedImagePlugin {
    config: BakedImageConfig,
}
impl BakedImagePlugin {
    /// Validates all work bounds before plugin installation.
    pub fn new(config: BakedImageConfig) -> Result<Self, BakedImageConfigError> {
        if config.max_bindings == 0
            || config.max_checks_per_frame == 0
            || config.max_publications_per_frame == 0
            || config.max_bytes_per_frame == 0
            || config.max_artifact_bytes == 0
        {
            return Err(BakedImageConfigError::ZeroBudget);
        }
        if config.max_artifact_bytes > config.max_bytes_per_frame {
            return Err(BakedImageConfigError::ArtifactExceedsFrameBudget);
        }
        Ok(Self { config })
    }
}
impl Plugin for BakedImagePlugin {
    fn build(&self, app: &mut App) {
        let world = app.world_mut();
        assert!(
            !world.contains_resource::<BakedImageRuntime>(),
            "baked image consumer already installed"
        );
        world.insert_resource(BakedImageRuntime {
            config: self.config,
            bindings: VecDeque::new(),
            frame: BakedImageFrame::default(),
            stopped: false,
        });
        world.register_component_hooks::<ImageSlot>(
            ComponentHooks::new().with_on_replace(remove_binding),
        );
        app.add_systems(PostUpdate, update_images);
    }
    fn shutdown(&self, app: &mut App) {
        let world = app.world_mut();
        if let Some(runtime) = world.get_resource_mut::<BakedImageRuntime>() {
            runtime.stopped = true;
            runtime.frame = BakedImageFrame::default();
        }
        // At most max_bindings removals, including bindings with no request.
        while let Some(entity) = world
            .get_resource_mut::<BakedImageRuntime>()
            .and_then(|runtime| runtime.bindings.pop_front())
        {
            BakedImageRuntime::unbind(world, entity);
        }
    }
}

fn remove_binding(ctx: HookContext<'_>) {
    if let Some(runtime) = ctx.world.get_resource_mut::<BakedImageRuntime>() {
        runtime.bindings.retain(|entity| *entity != ctx.entity);
    }
}

fn record(world: &mut World, entity: Entity, id: Option<BakeRequestId>, state: BakedImageState) {
    if let Some(mut slot) = world.get_mut::<ImageSlot>(entity) {
        slot.0.observed = id;
        slot.0.state = state;
    }
}

fn update_images(world: &mut World) {
    let Some(runtime) = world.get_resource_mut::<BakedImageRuntime>() else {
        return;
    };
    runtime.frame = BakedImageFrame::default();
    if runtime.stopped {
        return;
    }
    let config = runtime.config;
    let checks = runtime.bindings.len().min(config.max_checks_per_frame);
    for _ in 0..checks {
        let entity = world
            .resource_mut::<BakedImageRuntime>()
            .bindings
            .pop_front()
            .expect("bounded bindings");
        if world.get::<ImageSlot>(entity).is_none() {
            continue;
        }
        world.resource_mut::<BakedImageRuntime>().frame.checks += 1;
        if consume(world, entity, config) {
            // A ready artifact that cannot fit the remaining budget gets the
            // first turn next frame. Continuous small replacements therefore
            // cannot starve a larger artifact.
            world
                .resource_mut::<BakedImageRuntime>()
                .bindings
                .push_front(entity);
            break;
        }
        world
            .resource_mut::<BakedImageRuntime>()
            .bindings
            .push_back(entity);
    }
}

// True means a ready artifact needs a fresh frame's budget.
fn consume(world: &mut World, entity: Entity, config: BakedImageConfig) -> bool {
    // Do not retain an ECS component borrow across state publication below. In
    // particular, the expected key belongs to this exact current request, not
    // merely to whatever result happens to be self-consistent.
    let Some((id, revision, expected_key, output_kind, output_schema, output_alignment, cancelled)) =
        BakeRuntime::request(world, entity).map(|request| {
            (
                request.request_id(),
                request.revision(),
                request.request().request_key(),
                request.request().output_kind,
                request.request().output_schema,
                request.request().output_alignment,
                request.is_cancelled(),
            )
        })
    else {
        record(world, entity, None, BakedImageState::Waiting);
        return false;
    };
    if cancelled {
        record(world, entity, Some(id), BakedImageState::Cancelled);
        return false;
    }
    let slot = &world.get::<ImageSlot>(entity).expect("live binding").0;
    if slot.observed.as_ref() == Some(&id) && !matches!(slot.state, BakedImageState::Waiting) {
        return false;
    }
    if let Some(status) = world
        .get::<BakeStatus>(entity)
        .filter(|status| status.request_id() == id)
    {
        match &status.state {
            BakeState::Failed(error) => {
                let error = error.clone();
                record(
                    world,
                    entity,
                    Some(id),
                    BakedImageState::Failed(BakedImageError::Bake(error)),
                );
                return false;
            }
            BakeState::Cancelled => {
                record(world, entity, Some(id), BakedImageState::Cancelled);
                return false;
            }
            _ => {}
        }
    }
    let Some(output) = world
        .get::<BakeOutput>(entity)
        .filter(|output| output.request_id() == id)
    else {
        record(world, entity, Some(id), BakedImageState::Waiting);
        return false;
    };
    let result = &output.result;
    let bytes = result.output_bytes.len();
    let error = if result.descriptor.kind != IMAGE_ARTIFACT_KIND
        || result.descriptor.schema != IMAGE_MIP_ARTIFACT_SCHEMA
        || output_kind != IMAGE_ARTIFACT_KIND
        || output_schema != IMAGE_MIP_ARTIFACT_SCHEMA
        || result.key != expected_key
        || result.descriptor.key != result.key
        || result.descriptor.byte_len != bytes as u64
        || result.descriptor.alignment != output_alignment
        || output.revision != revision
    {
        Some(BakedImageError::InvalidDescriptor)
    } else if bytes > config.max_artifact_bytes {
        Some(BakedImageError::ArtifactTooLarge {
            bytes,
            limit: config.max_artifact_bytes,
        })
    } else {
        None
    };
    if let Some(error) = error {
        record(world, entity, Some(id), BakedImageState::Failed(error));
        return false;
    }
    let frame = world.resource::<BakedImageRuntime>().frame;
    if frame.publications >= config.max_publications_per_frame
        || bytes > config.max_bytes_per_frame - frame.bytes
    {
        record(world, entity, Some(id), BakedImageState::Waiting);
        return true;
    }
    let image = if result.descriptor.content_hash != ContentHash::digest(&result.output_bytes) {
        Err(BakedImageError::InvalidDescriptor)
    } else {
        ImageMipArtifact::decode(&result.output_bytes)
            .map_err(BakedImageError::Artifact)
            .and_then(|artifact| {
                artifact
                    .to_image()
                    .map_err(|_| BakedImageError::InvalidImage)
            })
    };
    world.resource_mut::<BakedImageRuntime>().frame.bytes += bytes;
    let image = match image {
        Ok(image) => image,
        Err(error) => {
            record(world, entity, Some(id), BakedImageState::Failed(error));
            return false;
        }
    };
    let Some(server) = world.get_resource::<AssetServer>() else {
        record(
            world,
            entity,
            Some(id),
            BakedImageState::Failed(BakedImageError::MissingAssetServer),
        );
        return false;
    };
    let handle = world
        .get::<ImageSlot>(entity)
        .expect("live binding")
        .0
        .handle
        .as_ref();
    let published = match handle {
        Some(handle) => server
            .replace_runtime(handle, image, [])
            .map(|()| handle.clone()),
        None => server.insert_runtime(image, []),
    };
    world.resource_mut::<BakedImageRuntime>().frame.publications += 1;
    match published {
        Ok(handle) => {
            let mut slot = world.get_mut::<ImageSlot>(entity).expect("live binding");
            slot.0.handle = Some(handle);
            slot.0.published = Some(id.clone());
            slot.0.observed = Some(id);
            slot.0.state = BakedImageState::Published;
            world.resource_mut::<BakedImageRuntime>().frame.applied += 1;
        }
        Err(error) => record(
            world,
            entity,
            Some(id),
            BakedImageState::Failed(BakedImageError::Publication(error)),
        ),
    }
    false
}
