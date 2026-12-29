//! Device replacement and render-world resource replay before GPU work resumes.

use alloc::string::{String, ToString};
use prism_ecs::prelude::Resource;
use prism_ecs::world::World;
use prism_render_driver::{FrameSync, Instance};
use prism_render_runtime::{RecoveryReport, RenderRuntime};
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::device_loss::DeviceLossSignal;
use crate::material::virtual_texture::{NativeMaterialVt, NativeVtScheduler, NativeVtSources};
use crate::material::{MaterialParameterBuffers, NativeExecutionTableBuffers};
use crate::mesh_pipeline::MeshPipelineSpecializer;
use crate::mesh_pipelines::MeshPipelines;
use crate::queue::RenderQueues;
use crate::render_asset::{
    invalidate_registered_render_assets, recovered_assets_pending, PrepareRecoveredAssets,
};
use crate::runtime_resource::RenderRuntimeResource;
use crate::scene::VisibilityWorkList;
use crate::startup::{ensure_render_startup, RenderStartupState};
use crate::target::RenderTarget;
use crate::texture_cache::TextureCache;

// A custom provider factory can be expensive and may fail repeatedly while
// its own compilation pipeline warms up. Back off only that retry class; asset
// preparation and startup failures remain immediately retryable so recovery
// does not add avoidable latency to ordinary transient work.
const PROVIDER_RETRY_BACKOFF_FRAMES: u32 = 2;

#[derive(Default, Resource)]
struct RecoveryState {
    active: bool,
    attempts: u64,
    provider_retry_backoff: u32,
    replacement: Option<RecoveryReport>,
    core_rebuilt: bool,
    /// Device generation whose post-replacement extraction the recovery has
    /// already deferred to. A generation is deferred at most once so a stale
    /// projection surfaces as an error instead of a silent retry loop.
    deferred_generation: Option<u64>,
}

pub(crate) fn is_recovering(world: &World) -> bool {
    world
        .get_resource::<RecoveryState>()
        .is_some_and(|state| state.active)
}

/// Returns true while a loss/recovery frame must skip the normal Render schedule.
pub(crate) fn recover_before_render<I>(world: &mut World) -> bool
where
    I: Instance + Send + Sync + 'static,
    I::Adapter: Send + Sync + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: Send + Sync + FrameSync + 'static,
    I::Surface: Send + Sync + 'static,
{
    world.init_resource::<RecoveryState>();
    let reason = world
        .resource::<RenderRuntimeResource<I>>()
        .runtime()
        .device_lost();
    if !world.resource::<RecoveryState>().active {
        let Some(reason) = reason else { return false };
        world.resource_mut::<RecoveryState>().active = true;
        invalidate_native_vt(world);
        abandon_native_vt::<I::Device>(world);
        world.resource::<DeviceLossSignal>().report(reason);
        world.resource_mut::<RenderQueues>().clear();
        world.resource_mut::<crate::SurfaceViewQueues>().clear();
        world.resource_mut::<VisibilityWorkList>().clear();
        // Give the main App a frame to observe DeviceLost before any restore.
        return true;
    }

    let mut state = world
        .remove_resource::<RecoveryState>()
        .expect("recovery state");
    // If the replacement itself was lost during startup, replace it again.
    if state.replacement.is_some() && reason.is_some() {
        invalidate_native_vt(world);
        abandon_native_vt::<I::Device>(world);
        state.replacement = None;
        state.core_rebuilt = false;
        state.deferred_generation = None;
        state.provider_retry_backoff = 0;
    }
    if state.provider_retry_backoff != 0 {
        state.provider_retry_backoff -= 1;
        world.insert_resource(state);
        return true;
    }
    // Count actual recovery work, not provider retry backoff frames. The
    // diagnostic is an attempt counter, so an idle backoff tick must not make
    // a later successful retry look like a fourth device rebuild.
    state.attempts = state.attempts.saturating_add(1);
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<bool, String> {
        world
            .resource::<MeshPipelines>()
            .check_recovery()
            .map_err(|e| e.to_string())?;
        if state.replacement.is_none() || !state.core_rebuilt {
            let mut runtime = world
                .remove_resource::<RenderRuntimeResource<I>>()
                .expect("render runtime");
            // Keep the runtime outside the unwind boundary so it is always
            // returned to the world, including a backend/replay recipe panic.
            let rebuilt = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
                if state.replacement.is_none() {
                    state.replacement = runtime
                        .runtime_mut()
                        .recover_if_lost()
                        .map_err(|e| e.to_string())?;
                    if state.replacement.is_none() {
                        return Err("recovery has no replacement device".into());
                    }
                    world.resource_mut::<MeshPipelines>().begin_recovery();
                    // A replacement device starts a new module generation.
                    // Drop feature mappings before provider recovery can fail,
                    // so no retry can observe pass descriptors from the old
                    // generation.
                    world
                        .resource_mut::<crate::scene::SceneRegistry>()
                        .invalidate_feature_mapping_cache();
                }
                let runtime = runtime.runtime();
                // Rebuild the original owner, retaining its exact revocation
                // tombstones. Constructing a new owner here would strand old
                // authored virtual rows after device replacement.
                let vt_required = world
                    .get_resource::<crate::config::RenderAppConfig>()
                    .is_some()
                    || world.get_resource::<NativeVtScheduler>().is_some()
                    || world
                        .get_resource::<NativeMaterialVt<I::Device>>()
                        .is_some()
                    || world.get_resource::<NativeVtSources>().is_some();
                if vt_required {
                    invalidate_native_vt(world);
                    if world.get_resource::<NativeVtSources>().is_none()
                        || world.get_resource::<NativeVtScheduler>().is_none()
                    {
                        return Err("native material VT recovery resources are missing".into());
                    }
                    world
                        .get_resource_mut::<NativeMaterialVt<I::Device>>()
                        .ok_or("native material VT recovery owner is missing")?
                        .recreate_for_device(runtime)
                        .map_err(|error| error.to_string())?;
                    world
                        .get_resource_mut::<NativeMaterialVt<I::Device>>()
                        .expect("native material VT recovery owner is present")
                        .activate_empty();
                }
                let extent = world.resource::<RenderTarget>().viewport().extent();
                world.insert_resource(RenderTarget::new(runtime.device(), extent));
                world
                    .resource_mut::<MeshPipelines>()
                    .recover(runtime.device())
                    .map_err(|e| e.to_string())?;
                world.insert_resource(MeshPipelineSpecializer::with_worker(
                    runtime.device_handle(),
                ));
                // Particle GPU buffers belong to the lost device. Drop the
                // resource without destroying through that device; the
                // invalidated startup schedule recreates it on the replacement.
                world.remove_resource::<crate::particle::EmberGpuAssetRegistry>();
                world.insert_resource(crate::particle::EmberGpuAssetRegistry::default());
                world.remove_resource::<crate::particle::ParticleGpuState>();
                let particle_status = world.resource_mut::<crate::particle::ParticleUploadStatus>();
                particle_status.error = None;
                particle_status.disabled_reason = None;
                let ember_status = world.resource_mut::<crate::particle::EmberPrepareStatus>();
                ember_status.error = None;
                ember_status.fatal = false;
                ember_status.error_kind = None;
                ember_status.updated_graphs = 0;
                ember_status.preserved_graphs = 0;
                ember_status.initial_failures = 0;
                ember_status.outcome = crate::particle::EmberPrepareOutcome::Idle;
                world
                    .resource_mut::<MaterialParameterBuffers>()
                    .recover_owned(runtime.device_handle(), runtime.queue());
                world
                    .resource_mut::<NativeExecutionTableBuffers>()
                    .recover(runtime.device_handle(), runtime.queue())
                    .map_err(|error| {
                        format!("native material execution-table recovery failed: {error:?}")
                    })?;
                if let Some(mut stats) =
                    world.get_resource_mut::<crate::material::MaterialUploadStats>()
                {
                    stats.execution_tables_ready = false;
                    stats.execution_tables_error = None;
                }
                world.insert_resource(TextureCache::new());
                invalidate_registered_render_assets(world);
                world.resource_mut::<RenderQueues>().clear();
                world.resource_mut::<crate::SurfaceViewQueues>().clear();
                world.resource_mut::<VisibilityWorkList>().clear();
                world.init_resource::<RenderStartupState>();
                world.resource_mut::<RenderStartupState>().invalidate();
                state.core_rebuilt = true;
                Ok(())
            }));
            world.insert_resource(runtime);
            match rebuilt {
                Ok(result) => result?,
                Err(payload) => return Err(panic_message(payload)),
            }
        }
        ensure_render_startup(world);
        // Startup can execute provider-owned systems that submit work to the
        // replacement device. Observe a loss here before an asset-recovery
        // deferral can turn this frame into an apparently clean retry; the
        // caller must retain the precise replacement-loss diagnostic.
        if world
            .resource::<RenderRuntimeResource<I>>()
            .runtime()
            .device_lost()
            .is_some()
        {
            return Err("replacement device was lost during startup".into());
        }
        let device_generation = world
            .resource::<RenderRuntimeResource<I>>()
            .runtime()
            .device_generation();
        // Geometry extraction runs inside the Render schedule, which a recovery
        // frame skips by design. Derive the replacement projection from the
        // authoritative CPU registry here instead of replaying the delta that
        // was measured against the lost device.
        refresh_native_geometry_for_replacement(world, device_generation)?;
        if state.deferred_generation != Some(device_generation)
            && (recovered_assets_pending(world)
                || native_scene_recovery_needs_extraction(world, device_generation))
        {
            // The replacement generation is only visible to the next one-way
            // extraction. Do not replay the scene or assets from the
            // pre-replacement extraction that preceded this frame.
            state.deferred_generation = Some(device_generation);
            return Ok(false);
        }
        let mut runtime_resource = world
            .remove_resource::<RenderRuntimeResource<I>>()
            .expect("render runtime");
        let deferred = catch_unwind(AssertUnwindSafe(|| {
            rebuild_post_startup_resources(world, runtime_resource.runtime())
        }));
        world.insert_resource(runtime_resource);
        match deferred {
            Ok(result) => result?,
            Err(payload) => return Err(panic_message(payload)),
        }
        world.run_schedule(PrepareRecoveredAssets);
        crate::transforms::prepare_transform_buffer::<I>(world)?;
        if recovered_assets_pending(world) {
            return Err(
                "render asset recovery is awaiting source data or successful preparation".into(),
            );
        }
        if world
            .resource::<RenderRuntimeResource<I>>()
            .runtime()
            .device_lost()
            .is_some()
        {
            return Err("replacement device was lost during resource recovery".into());
        }
        Ok(true)
    }));
    match result {
        Ok(Ok(true)) => {
            world.resource::<DeviceLossSignal>().restored(
                state.attempts,
                state.replacement.expect("successful recovery has a report"),
            );
            state = RecoveryState::default();
        }
        Ok(Ok(false)) => {}
        Ok(Err(error)) => {
            if error.starts_with("custom mesh pipeline recovery failed:") {
                state.provider_retry_backoff = PROVIDER_RETRY_BACKOFF_FRAMES;
            }
            world
                .resource::<DeviceLossSignal>()
                .failed(state.attempts, error);
        }
        Err(payload) => world
            .resource::<DeviceLossSignal>()
            .failed(state.attempts, panic_message(payload)),
    }
    world.insert_resource(state);
    true
}

fn rebuild_post_startup_resources<I>(
    world: &mut World,
    runtime: &RenderRuntime<I>,
) -> Result<(), String>
where
    I: Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: FrameSync,
{
    let mut extracted_scene = world.resource::<crate::ExtractedNativeScene>().clone();
    let scene_needs_full = world
        .resource::<crate::NativeSceneGpuState>()
        .needs_full_snapshot(runtime.device_generation());
    accept_scene_projection_for_device(scene_needs_full, &mut extracted_scene)?;
    world
        .resource_mut::<crate::NativeSceneGpuState>()
        .prepare(runtime, &extracted_scene)
        .map_err(|error| format!("native scene recovery failed: {error}"))?;

    let mut extracted_geometry = world.resource::<crate::ExtractedNativeGeometry>().clone();
    let geometry_needs_full = world
        .resource::<crate::NativeGeometryGpuState>()
        .needs_full_snapshot(runtime.device_generation());
    accept_geometry_projection_for_device(geometry_needs_full, &mut extracted_geometry)?;
    world
        .resource_mut::<crate::NativeGeometryGpuState>()
        .prepare(runtime, &extracted_geometry)
        .map_err(|error| format!("native geometry recovery failed: {error}"))?;

    if let Some(surface_layout) = world
        .resource::<MeshPipelines>()
        .surface_bind_group_layout()
    {
        let surface_vt_layout = world
            .resource::<MeshPipelines>()
            .surface_vt_bind_group_layout();
        let material_rows = world
            .resource::<MaterialParameterBuffers>()
            .header_capacity();
        let mut canonical = world
            .remove_resource::<crate::queue::CanonicalMaterialBindings>()
            .ok_or("canonical material bindings are missing")?;
        let rebuilt = canonical.ensure_layout(
            runtime.device(),
            runtime.device_generation(),
            Some(surface_layout),
        ) && canonical.ensure_vt_layout(
            runtime.device(),
            runtime.device_generation(),
            surface_vt_layout,
        ) && canonical.prepare_capacities(runtime.device(), material_rows, 0)
            && canonical.prepare_material_buffers(
                runtime.device(),
                world.resource::<MaterialParameterBuffers>(),
            );
        world.insert_resource(canonical);
        if !rebuilt {
            return Err("canonical material bindings recovery failed".into());
        }
    }
    Ok(())
}

/// Returns whether the scene projection still belongs to the lost device
/// generation and must wait for the next one-way main-world extraction.
///
/// A delta is only valid on top of a complete image that already lives on the
/// current device: [`NativeSceneGpuState`] only reaches a generation through a
/// successful full upload. When its generation still trails the replacement,
/// the extracted delta addresses rows of the lost device.
fn native_scene_recovery_needs_extraction(world: &World, device_generation: u64) -> bool {
    let state_needs_full = world
        .get_resource::<crate::NativeSceneGpuState>()
        .is_some_and(|state| state.needs_full_snapshot(device_generation));
    state_needs_full
        && world
            .get_resource::<crate::ExtractedNativeScene>()
            .is_some_and(|scene| !scene.full_snapshot && scene.capacity != 0)
}

/// Re-derives the geometry projection for the replacement device.
///
/// `extract_native_geometry` is a Render-schedule system, and recovery frames
/// skip that schedule entirely, so the stored projection would otherwise stay
/// frozen on the pre-loss generation forever. The render-world
/// [`SceneRegistry`](crate::SceneRegistry) is device-independent authoritative
/// CPU state, so a complete projection can be rebuilt from it without the main
/// world.
fn refresh_native_geometry_for_replacement(
    world: &mut World,
    device_generation: u64,
) -> Result<(), String> {
    let Some(state) = world.get_resource::<crate::NativeGeometryGpuState>() else {
        return Ok(());
    };
    let needs_full = state.needs_full_snapshot(device_generation);
    if !needs_full {
        return Ok(());
    }
    let projection = {
        let registry = world.resource::<crate::SceneRegistry>();
        crate::extract_geometry_projection(registry, true)
            .map_err(|error| format!("native geometry recovery extraction failed: {error}"))?
    };
    world.insert_resource(projection);
    Ok(())
}

/// Validates the scene projection against the device that must receive it.
///
/// When the GPU owner already holds this generation, the buffers contain a
/// complete image uploaded on this device, so a delta projection addresses
/// exactly the rows that changed since that upload. Otherwise the owner resets
/// to empty buffers and only a complete slot image can be applied.
fn accept_scene_projection_for_device(
    state_needs_full: bool,
    extracted: &mut crate::ExtractedNativeScene,
) -> Result<(), String> {
    if !state_needs_full {
        return Ok(());
    }
    if !extracted.full_snapshot && extracted.capacity != 0 {
        return Err("native scene recovery requires a full snapshot".into());
    }
    extracted.full_snapshot = true;
    Ok(())
}

/// Geometry analogue of [`accept_scene_projection_for_device`].
fn accept_geometry_projection_for_device(
    state_needs_full: bool,
    extracted: &mut crate::ExtractedNativeGeometry,
) -> Result<(), String> {
    if !state_needs_full {
        return Ok(());
    }
    if !extracted.full_snapshot && extracted.capacity != 0 {
        return Err("native geometry recovery requires a full snapshot".into());
    }
    extracted.full_snapshot = true;
    Ok(())
}

fn invalidate_native_vt(world: &mut World) {
    if let Some(scheduler) = world.get_resource_mut::<NativeVtScheduler>() {
        scheduler.invalidate();
    }
    if let Some(stats) = world.get_resource_mut::<crate::material::MaterialUploadStats>() {
        stats.native_vt_ready = false;
    }
}

fn abandon_native_vt<D: Send + Sync + 'static>(world: &mut World)
where
    D: prism_render_driver::RenderDevice,
{
    if let Some(owner) = world.get_resource_mut::<NativeMaterialVt<D>>() {
        owner.abandon_device();
    }
}

fn panic_message(payload: Box<dyn core::any::Any + Send>) -> String {
    let detail = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("non-string panic payload");
    format!("device recovery panicked: {detail}")
}

#[cfg(test)]
mod hardware_tests;
#[cfg(test)]
mod tests;
