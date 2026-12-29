//! Behavioural tests for the material ABI buffers.

use prism_render_driver::{
    BufferId, CommandBuffer, FrameSync, ImageDataLayout, RenderQueue, TextureWrite,
};
use prism_render_driver::{BufferUsages, DeviceDescriptor, Instance, RequestAdapterOptions};
use prism_render_driver_null::NullInstance;
use prism_render_material::{
    fallback_material_record, BuiltinProgram, ClosureKind, DynamicChannels, GpuMaterialHeader,
    GpuMaterialTexture, MaterialExecutionBinding, MaterialRecord, MaterialRegistry,
    MaterialTextureResidencyUpdate, ShadingPlan,
};

use prism_render_architecture::{abi::GenerationalHandle, gpu_scene::GpuCompletionValue};
use std::sync::{Arc, Mutex};

use crate::material::{
    MaterialFrameSnapshotBundle, MaterialFrameSnapshotError, MaterialParameterBuffers,
    NativeExecutionTableBuffers,
};

fn null_device() -> (
    prism_render_driver_null::NullDevice,
    impl prism_render_driver::RenderQueue + prism_render_driver::FrameSync,
) {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up")
}

#[derive(Default)]
struct DeferredCallbacks(Mutex<Vec<Box<dyn FnOnce() + Send + 'static>>>);

impl DeferredCallbacks {
    fn complete(&self, index: usize) {
        let callback = self.0.lock().unwrap().remove(index);
        callback();
    }

    fn pending(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

#[derive(Default)]
struct DeferredQueue(DeferredCallbacks);

impl RenderQueue for DeferredQueue {
    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        prism_render_driver_null::NullQueue.write_buffer(buffer, offset, data);
    }

    fn write_texture(&self, destination: TextureWrite, data: &[u8], layout: ImageDataLayout) {
        prism_render_driver_null::NullQueue.write_texture(destination, data, layout);
    }

    fn submit(&self, commands: &[CommandBuffer]) {
        prism_render_driver_null::NullQueue.submit(commands);
    }
}

impl FrameSync for DeferredQueue {
    fn submit_tracked(&self, commands: &[CommandBuffer]) -> prism_render_driver::CompletionToken {
        prism_render_driver_null::NullQueue.submit_tracked(commands)
    }

    fn wait_for(&self, token: &(dyn core::any::Any + Send + Sync)) -> bool {
        prism_render_driver_null::NullQueue.wait_for(token)
    }

    fn wait_idle(&self) -> bool {
        prism_render_driver_null::NullQueue.wait_idle()
    }

    fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
        self.0 .0.lock().unwrap().push(callback);
    }
}

/// A texture reference as the ABI carries it: the image's slot identity plus the
/// semantic it is bound as.
fn texture_entry(index: u32, semantic: u32) -> prism_render_material::GpuMaterialTexture {
    prism_render_material::GpuMaterialTexture::non_virtual(index, 1, semantic, 0)
}

/// A record whose packed block is wider than a plain dielectric's, so a test can
/// make a material change block size.
fn record_with_lobes(handle: GenerationalHandle, lobes: u32) -> MaterialRecord {
    let mut record = fallback_material_record(handle, 1);
    record.closure_mask = lobes;
    record
}

/// Isolate scene-material placement from the permanent fallback. The frame
/// tests below exercise uploading slot zero through the production stage.
fn registry_fixture(capacity: u32) -> MaterialRegistry {
    let mut registry = MaterialRegistry::new(capacity);
    assert_eq!(registry.take_dirty(), vec![0]);
    registry
}

#[test]
fn runtime_optical_spans_upload_with_owner_proof_and_detach_pinned_frames() {
    use prism_render_material::{directional_codegen::DirectionalOpticalTerminal,
        directional_parameters::{DirectionalParameterBlock,DirectionalParameterLayout},
        ClosureSchemaId,OpticalGraphBuilder};
    let (device,queue)=null_device(); let device=Arc::new(device);
    let mut registry=registry_fixture(2);
    let prefix=registry.allocate().unwrap();
    let mut prefix_record=fallback_material_record(prefix,1);
    prefix_record.textures=vec![GpuMaterialTexture::non_virtual(3,1,0,3)];
    registry.publish(prefix_record).unwrap();
    let handle=registry.allocate().unwrap();
    let mut builder=OpticalGraphBuilder::new();
    let root=builder.surface_with_content_hash(ClosureSchemaId::new(7),1).unwrap();
    let program=builder.finish(root,Default::default()).unwrap();
    let layout=Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
    let terminal=DirectionalOpticalTerminal::new(Default::default(),[0.7;3]).unwrap();
    let mut record=fallback_material_record(handle,1);
    record.optical_parameters=Some(DirectionalParameterBlock::new(layout.clone(),vec![terminal]).unwrap());
    record.textures=vec![GpuMaterialTexture::non_virtual(4,1,3,4)];
    record.optical_parameters.as_mut().unwrap().set_texture_partition(0,&[1]).unwrap();
    record.optical_program=Some(program);
    registry.publish(record.clone()).unwrap();
    let mut buffers=MaterialParameterBuffers::new_owned(device.clone(),3,512,1,BufferUsages::NONE);
    let dirty=registry.take_dirty();buffers.sync_registry(&*device,&queue,&registry,dirty);
    let header=*buffers.header(handle.index).unwrap();
    let words=buffers.parameters_of(handle.index).unwrap().to_vec();
    let surface_words=header.parameter_size as usize/4;
    assert_eq!(header.optical_parameter_offset,header.parameter_offset+surface_words as u32);
    assert_eq!(header.optical_parameter_size,layout.word_count());
    assert_eq!(&words[surface_words+4..surface_words+8],&[header.parameter_offset,handle.generation,1,prism_render_material::MATERIAL_ABI_VERSION]);
    assert!(header.texture_offset>0,"fixture proves nonzero texture owner offsets");
    assert_eq!(words[surface_words+10],header.texture_offset);
    assert_eq!(header.texture_count,0,"base fold must exclude layer-owned rows");
    assert_eq!(buffers.textures_of(handle.index).unwrap().len(),1);
    let old=buffers.snapshot().unwrap();
    let old_ids=(old.headers(),old.parameters(),old.textures());
    record.revision=2; let mut changed=terminal;changed.parameters.specular_roughness=0.77;
    record.optical_parameters.as_mut().unwrap().set_terminal(0,changed).unwrap();
    registry.publish(record).unwrap();let dirty=registry.take_dirty();
    let report=buffers.sync_registry(&*device,&queue,&registry,dirty);
    assert_eq!(report.parameters_written,1);
    let new=buffers.snapshot().unwrap();
    assert_ne!((new.headers(),new.parameters(),new.textures()),old_ids);
    let updated=buffers.parameters_of(handle.index).unwrap();
    assert_ne!(updated,words.as_slice());
    assert_eq!(updated[surface_words+6],2);
    assert!(new.material_epoch()>old.material_epoch());
}

/// Install a real verified package/table binding and nonzero dynamic channels;
/// resynchronizing a live row must not reconstruct an inert runtime tail.
fn install_runtime_tail(
    registry: &mut MaterialRegistry,
    handle: GenerationalHandle,
) -> (DynamicChannels, MaterialExecutionBinding) {
    use prism_render_architecture::{
        abi::{AbiHash, AbiVersion},
        shader_package::{
            ArtifactDigest, ManifestExpectation, ModuleId, PermutationSpace, ShaderPackageId,
            ShaderPackageManifest, ShaderPackageRegistry, ShaderPackageVariantManifest,
        },
    };
    use prism_render_material::{
        ChannelMask, CompiledEntry, ExecutionFamily, MaterialExecutionTables, ProgramRef,
    };

    let permutations = PermutationSpace::new([2]);
    let manifest = ShaderPackageManifest {
        id: ShaderPackageId::new("material-buffer-registry-fixture"),
        source_revision: "1".into(),
        entry_point: "main".into(),
        abi_version: AbiVersion::from_parts(1, 0),
        abi_hash: AbiHash::from_bytes(
            prism_render_material::response_source::RESPONSE_FUNCTION_ABI.as_bytes(),
        ),
        variants: ShaderPackageVariantManifest::from_digests(
            &permutations,
            [ArtifactDigest([1; 32]), ArtifactDigest([2; 32])],
        )
        .unwrap(),
    };
    let compiled = CompiledEntry::from_response_wgsl(
        manifest.clone(),
        vec![
            "var response: RegisteredResponse; return response;".into(),
            "var response: RegisteredResponse; return response;".into(),
        ],
    )
    .unwrap();
    let mut packages = ShaderPackageRegistry::new();
    packages
        .register_verified(compiled.artifact().clone())
        .unwrap();
    packages
        .validate(
            &manifest.id,
            &ManifestExpectation::new(manifest.abi_version, manifest.abi_hash),
        )
        .unwrap();
    let mut tables = MaterialExecutionTables::new();
    let package = tables.register_package(&compiled, &packages).unwrap();
    let mut binding = None;
    // Include a preceding plan/program so the tested identity is not all zero.
    for (index, builtin) in [BuiltinProgram::Unlit, BuiltinProgram::Lit]
        .into_iter()
        .enumerate()
    {
        let execution_family = match builtin {
            BuiltinProgram::Lit => ExecutionFamily::FusedBuiltin,
            BuiltinProgram::Unlit => ExecutionFamily::SplitResponse,
            _ => unreachable!("the fixture only registers Lit and Unlit"),
        };
        let program = tables
            .register_program(
                ProgramRef::Builtin(builtin),
                &compiled,
                package,
                ModuleId(index as u64),
                permutations.clone(),
            )
            .unwrap();
        let plan = tables
            .register_plan(
                ShadingPlan::single_builtin(builtin),
                program,
                None,
                execution_family,
                ChannelMask::default(),
            )
            .unwrap();
        binding = Some(
            tables
                .bind_raw(plan.get(), program.get(), package.get(), 1)
                .unwrap(),
        );
    }
    registry.install_execution_tables(&tables).unwrap();
    let binding = binding.unwrap();
    let dynamic = DynamicChannels {
        wetness: 0.25,
        snow: 0.5,
        damage: 0.75,
        dissolve: 1.0,
    };
    registry.set_dynamic_channels(handle, dynamic).unwrap();
    registry.set_execution_binding(handle, binding).unwrap();
    (dynamic, binding)
}

fn assert_runtime_tail(
    row: &GpuMaterialHeader,
    dynamic: DynamicChannels,
    binding: MaterialExecutionBinding,
) {
    assert_eq!(
        [
            row.dynamic_wetness,
            row.dynamic_snow,
            row.dynamic_damage,
            row.dynamic_dissolve,
        ],
        dynamic.to_words()
    );
    assert_eq!(row.execution_binding_words(), binding.to_words());
}

#[test]
fn native_execution_table_mirror_publishes_and_recovers_the_registry_version() {
    let (device, queue) = null_device();
    let device = std::sync::Arc::new(device);
    let mut registry = registry_fixture(2);
    let handle = registry.allocate().unwrap();
    registry.publish(record_with_lobes(handle, 1)).unwrap();
    install_runtime_tail(&mut registry, handle);
    let expected_version = registry.execution_table_version();
    let expected_plans = registry.execution_plan_rows().to_vec();
    let expected_programs = registry.execution_program_rows().to_vec();

    let mut mirror = NativeExecutionTableBuffers::new();
    assert!(mirror
        .sync_registry(std::sync::Arc::clone(&device), &queue, &registry)
        .unwrap());
    assert_eq!(mirror.execution_table_version(), Some(expected_version));
    assert_eq!(mirror.plan_rows(), expected_plans);
    assert_eq!(mirror.program_rows(), expected_programs);
    assert!(mirror.plan_buffer().is_some());
    assert!(mirror.program_buffer().is_some());

    mirror
        .recover(std::sync::Arc::clone(&device), &queue)
        .unwrap();
    assert_eq!(mirror.execution_table_version(), Some(expected_version));
    assert!(mirror.plan_buffer().is_some());
    assert!(mirror.program_buffer().is_some());

    mirror.release();
    assert_eq!(mirror.execution_table_version(), None);
}

#[test]
fn deferred_execution_table_replacement_keeps_active_snapshot_until_completion() {
    let (device, _) = null_device();
    let device = Arc::new(device);
    let queue = DeferredQueue::default();
    let mut registry = registry_fixture(2);
    let handle = registry.allocate().unwrap();
    registry.publish(record_with_lobes(handle, 1)).unwrap();
    install_runtime_tail(&mut registry, handle);
    let mut mirror = NativeExecutionTableBuffers::new();

    assert!(mirror
        .sync_registry(Arc::clone(&device), &queue, &registry)
        .unwrap());
    assert_eq!(
        mirror.execution_table_version(),
        None,
        "first upload is pending"
    );
    assert_eq!(queue.0.pending(), 1);
    queue.0.complete(0);
    let first = mirror
        .snapshot()
        .expect("completion publishes first snapshot");
    let first_version = first.version();
    let first_plan_buffer = first.plan_buffer();
    let first_program_buffer = first.program_buffer();
    let first_owner = first.external_owner();
    drop(first);

    // Installing a fresh verified table advances the registry generation.
    install_runtime_tail(&mut registry, handle);
    let replacement_version = registry.execution_table_version();
    assert_ne!(replacement_version, first_version);
    assert!(mirror
        .sync_registry(Arc::clone(&device), &queue, &registry)
        .unwrap());
    assert_eq!(mirror.execution_table_version(), Some(first_version));
    assert_eq!(mirror.plan_buffer(), Some(first_plan_buffer));
    assert_eq!(mirror.program_buffer(), Some(first_program_buffer));
    assert_eq!(
        device.live_resource_count(),
        8,
        "both generations stay allocated"
    );

    queue.0.complete(0);
    assert_eq!(mirror.execution_table_version(), Some(replacement_version));
    let replacement = mirror.snapshot().expect("callback publishes replacement");
    assert_ne!(replacement.plan_buffer(), first_plan_buffer);
    assert_ne!(replacement.program_buffer(), first_program_buffer);
    assert_eq!(
        device.live_resource_count(),
        8,
        "retained owner pins old buffers"
    );

    drop(replacement);
    assert!(!mirror
        .sync_registry(Arc::clone(&device), &queue, &registry)
        .unwrap());
    drop(first_owner);
    assert_eq!(
        device.live_resource_count(),
        4,
        "old buffers retire after owner release"
    );
    mirror.release();
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn execution_table_recovery_replays_rows_and_retires_through_the_creator_device() {
    let (old_device, _) = null_device();
    let old_device = Arc::new(old_device);
    let (new_device, _) = null_device();
    let new_device = Arc::new(new_device);
    let queue = DeferredQueue::default();
    let mut registry = registry_fixture(2);
    let handle = registry.allocate().unwrap();
    registry.publish(record_with_lobes(handle, 1)).unwrap();
    install_runtime_tail(&mut registry, handle);
    let expected_version = registry.execution_table_version();
    let expected_plans = registry.execution_plan_rows().to_vec();
    let expected_programs = registry.execution_program_rows().to_vec();
    let mut mirror = NativeExecutionTableBuffers::new();

    mirror
        .sync_registry(Arc::clone(&old_device), &queue, &registry)
        .unwrap();
    queue.0.complete(0);
    let old_snapshot = mirror.snapshot().unwrap();
    let old_owner = old_snapshot.external_owner();
    drop(old_snapshot);
    assert_eq!(old_device.live_resource_count(), 4);

    mirror.recover(Arc::clone(&new_device), &queue).unwrap();
    assert_eq!(
        mirror.execution_table_version(),
        None,
        "replay awaits completion"
    );
    assert_eq!(mirror.plan_rows(), expected_plans);
    assert_eq!(mirror.program_rows(), expected_programs);
    assert_eq!(
        old_device.live_resource_count(),
        4,
        "recovery never destroys via new device"
    );
    assert_eq!(new_device.live_resource_count(), 4);

    queue.0.complete(0);
    let recovered = mirror.snapshot().expect("replayed snapshot is published");
    assert_eq!(recovered.version(), expected_version);
    assert_eq!(recovered.plan_rows(), expected_plans);
    assert_eq!(recovered.program_rows(), expected_programs);
    assert_eq!(
        old_device.live_resource_count(),
        4,
        "external graph owner still pins old buffers"
    );

    drop(recovered);
    drop(old_owner);
    // The abandoned generation keeps ownership of its ids: a lost device's
    // teardown retires them, so dropping the last owner must not hand them back
    // to `destroy_*` through the replacement device. The live-device case above
    // still asserts the ordinary retirement (`4 -> 0`).
    assert_eq!(
        old_device.live_resource_count(),
        4,
        "abandoned generation is retired by its own device, not by owner release"
    );
    mirror.release();
    assert_eq!(new_device.live_resource_count(), 0);
}

#[test]
fn pinned_texture_row_update_detaches_the_entire_material_allocation() {
    let (device, queue) = null_device();
    let device = Arc::new(device);
    let mut registry = registry_fixture(2);
    let handle = registry.allocate().unwrap();
    let mut record = fallback_material_record(handle, 1);
    record
        .textures
        .push(GpuMaterialTexture::non_virtual(3, 1, 0, 3));
    registry.publish(record).unwrap();

    let mut buffers =
        MaterialParameterBuffers::new_owned(Arc::clone(&device), 2, 64, 8, BufferUsages::NONE);
    let dirty = registry.take_dirty();
    buffers.sync_registry(&*device, &queue, &registry, dirty);
    let old = buffers.snapshot().expect("initial material allocation");
    let old_ids = (old.headers(), old.parameters(), old.textures());

    let expected = registry.record_at(handle.index).unwrap().textures[0];
    let replacement = GpuMaterialTexture::with_virtual_texture(3, 1, 0, 3, 7, 128, 128, 64);
    assert_eq!(
        registry
            .update_texture_residency(&[MaterialTextureResidencyUpdate {
                handle,
                expected_revision: 1,
                texture_index: 0,
                expected,
                replacement,
            }])
            .unwrap(),
        1
    );
    let dirty = registry.take_dirty();
    let report = buffers.sync_registry(&*device, &queue, &registry, dirty);
    assert_eq!(report.textures_written, 1);

    let current = buffers.snapshot().expect("replacement material allocation");
    assert_ne!(
        (current.headers(), current.parameters(), current.textures()),
        old_ids,
        "a pinned texture-row mutation must not rewrite any member of the old allocation"
    );
    assert_eq!(device.live_resource_count(), 6);
    drop(old);
    assert_eq!(device.live_resource_count(), 3);
    drop(current);
    buffers.release(device.as_ref());
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn material_and_execution_replacements_only_admit_after_execution_completion() {
    let (device, _) = null_device();
    let device = Arc::new(device);
    let queue = DeferredQueue::default();
    let mut registry = registry_fixture(2);
    let handle = registry.allocate().unwrap();
    let mut initial_record = fallback_material_record(handle, 1);
    initial_record
        .textures
        .push(GpuMaterialTexture::non_virtual(3, 1, 0, 3));
    registry.publish(initial_record).unwrap();
    registry
        .install_execution_tables(&prism_render_material::MaterialExecutionTables::new())
        .unwrap();

    let mut materials =
        MaterialParameterBuffers::new_owned(Arc::clone(&device), 2, 64, 8, BufferUsages::NONE);
    let mut executions = NativeExecutionTableBuffers::new();
    assert!(executions
        .sync_registry(Arc::clone(&device), &queue, &registry)
        .unwrap());
    let dirty = registry.take_dirty();
    materials.sync_registry(&*device, &queue, &registry, dirty);
    let first_material = materials.snapshot().expect("first material publication");
    assert!(
        executions.snapshot().is_none(),
        "an incomplete execution upload cannot be consumed"
    );
    assert_eq!(queue.0.pending(), 1);

    queue.0.complete(0);
    let first_execution = executions.snapshot().expect("first execution publication");
    let first_bundle = MaterialFrameSnapshotBundle::new(first_material.clone(), first_execution)
        .expect("the first material/execution/texture generation is coherent");
    assert_eq!(
        first_bundle.material().textures(),
        first_material.textures(),
        "the frame bundle must retain the texture buffer from the same allocation generation"
    );

    registry
        .install_execution_tables(&prism_render_material::MaterialExecutionTables::new())
        .unwrap();
    let expected_texture = registry.record_at(handle.index).unwrap().textures[0];
    let replacement_texture = GpuMaterialTexture::with_virtual_texture(3, 1, 0, 3, 7, 128, 128, 64);
    assert_eq!(
        registry
            .update_texture_residency(&[MaterialTextureResidencyUpdate {
                handle,
                expected_revision: 1,
                texture_index: 0,
                expected: expected_texture,
                replacement: replacement_texture,
            }])
            .unwrap(),
        1
    );
    assert!(executions
        .sync_registry(Arc::clone(&device), &queue, &registry)
        .unwrap());
    let dirty = registry.take_dirty();
    materials.sync_registry(&*device, &queue, &registry, dirty);
    let replacement_material = materials
        .snapshot()
        .expect("replacement material publication");
    assert_ne!(
        replacement_material.textures(),
        first_bundle.material().textures(),
        "a texture-row replacement must publish a fresh material generation"
    );
    let old_execution = executions
        .snapshot()
        .expect("old execution remains active while replacement uploads");
    assert!(matches!(
        MaterialFrameSnapshotBundle::new(replacement_material.clone(), old_execution),
        Err(MaterialFrameSnapshotError::VersionMismatch { .. })
    ));

    queue.0.complete(0);
    let replacement_execution = executions
        .snapshot()
        .expect("replacement execution publication");
    assert!(MaterialFrameSnapshotBundle::new(replacement_material, replacement_execution).is_ok());
    assert_eq!(
        first_bundle.material().textures(),
        first_material.textures(),
        "the retained frame bundle must keep its original texture generation immutable"
    );
}

#[test]
fn syncing_materials_places_their_blocks_and_writes_their_rows() {
    let (device, queue) = null_device();
    // Sized generously so the assertions below are about *placement*, not about
    // the growth path (which its own test covers).
    let mut buffers = MaterialParameterBuffers::new(&device, 4, 512, 64, BufferUsages::NONE);
    assert_eq!(buffers.header_capacity(), 4);

    let mut registry = registry_fixture(2);
    let first = record_with_lobes(registry.allocate().unwrap(), 1);
    let second = record_with_lobes(registry.allocate().unwrap(), 1);
    let first_words = first.packed_parameters().pack().len() as u32;
    let second_words = second.packed_parameters().pack().len() as u32;
    registry.publish(first.clone()).unwrap();
    registry.publish(second.clone()).unwrap();
    let epoch = registry.snapshot().epoch;
    let dirty = registry.take_dirty();
    let report = buffers.sync_registry(&device, &queue, &registry, dirty);

    assert_eq!(report.headers_written, 2, "both rows are new");
    assert_eq!(report.parameters_written, 2, "both blocks are new");
    assert!(!report.grew);
    assert_eq!(
        buffers.used_words(),
        first_words + second_words,
        "the heap covers both blocks"
    );

    let row = buffers.header(first.handle.index).expect("first row");
    assert_eq!(row.is_active, 1);
    assert_eq!(row.generation, first.handle.generation);
    assert_eq!(
        row.material_epoch_low, epoch as u32,
        "the epoch rides the row"
    );
    assert_eq!(
        row.parameter_offset, 0,
        "the first block starts at the heap's origin"
    );
    assert_eq!(
        row.parameter_size as usize,
        first.packed_parameters().packed_size_bytes()
    );
    let words = buffers
        .parameters_of(first.handle.index)
        .expect("first block");
    assert_eq!(
        words,
        first.packed_parameters().pack().as_slice(),
        "the words are the ABI's packed block"
    );

    let row = buffers.header(second.handle.index).expect("second row");
    assert_eq!(
        row.parameter_offset, first_words,
        "the second block follows the first"
    );
    assert_eq!(
        buffers
            .parameters_of(second.handle.index)
            .expect("second block"),
        second.packed_parameters().pack().as_slice()
    );
}

/// A quiet frame writes nothing, and a re-sync of unchanged records is a no-op.
#[test]
fn an_unchanged_sync_writes_nothing() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 2, 32, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(1);
    let record = record_with_lobes(registry.allocate().unwrap(), 1);
    let handle = record.handle;
    registry.publish(record.clone()).unwrap();
    let (dynamic, binding) = install_runtime_tail(&mut registry, handle);
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);
    let expected = *buffers.header(handle.index).expect("live row");
    assert_runtime_tail(&expected, dynamic, binding);

    // Force the same live row through the upload path, without republishing:
    // publication deliberately resets runtime state and is not a quiet frame.
    let report = buffers.sync_registry(&device, &queue, &registry, [handle.index]);

    assert_eq!(report.headers_written, 0);
    assert_eq!(report.parameters_written, 0);
    assert_eq!(report.textures_written, 0);
    assert_eq!(report.relocated, 0);
    assert!(!report.grew);
    assert_eq!(*buffers.header(handle.index).unwrap(), expected);
    assert_runtime_tail(buffers.header(handle.index).unwrap(), dynamic, binding);
    assert_eq!(registry.get(handle), Some(&record));
    assert_eq!(registry.dynamic_channels_at(handle.index), dynamic);
    assert_eq!(registry.execution_binding_at(handle.index), Some(binding));
    let dirty = registry.take_dirty();
    assert!(
        dirty.is_empty(),
        "a resync does not republish or dirty the row"
    );
    assert_eq!(
        buffers.sync_registry(&device, &queue, &registry, dirty),
        crate::material::MaterialSyncReport::default()
    );
    assert_runtime_tail(buffers.header(handle.index).unwrap(), dynamic, binding);
}

/// A material that gains a lobe needs a wider block, so its old run goes back to
/// the heap and the new one is placed (and the row follows it).
#[test]
fn a_wider_block_relocates_and_frees_the_old_run() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 2, 64, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(1);
    let narrow = record_with_lobes(registry.allocate().unwrap(), 1);
    let handle = narrow.handle;
    registry.publish(narrow.clone()).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);
    let narrow_words = buffers.used_words();
    assert_eq!(
        buffers.header(handle.index).expect("row").parameter_offset,
        0
    );

    // A second closure kind makes the derived lobe set larger, so the packed
    // block grows.
    let mut wider = record_with_lobes(handle, 1 | (1 << ClosureKind::ClearCoat as u32));
    wider.revision = narrow.revision + 1;
    assert!(
        wider.packed_parameters().pack().len() > narrow.packed_parameters().pack().len(),
        "the fixture really changes the block width"
    );
    registry.publish(wider.clone()).unwrap();
    let dirty = registry.take_dirty();
    let report = buffers.sync_registry(&device, &queue, &registry, dirty);

    assert_eq!(report.relocated, 1, "the block moved");
    assert!(buffers.used_words() > narrow_words);
    assert_eq!(
        buffers.parameters_of(handle.index).expect("block"),
        wider.packed_parameters().pack().as_slice()
    );
}

/// A material index past the current capacity grows the buffers, and the mirrors
/// refill the new allocation.
#[test]
fn a_higher_index_grows_and_refills() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 2, 8, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(9);
    let first = registry.allocate().unwrap();
    registry.publish(record_with_lobes(first, 1)).unwrap();
    let (dynamic, binding) = install_runtime_tail(&mut registry, first);
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);
    let expected = *buffers.header(first.index).unwrap();
    assert_runtime_tail(&expected, dynamic, binding);

    // Allocate intermediate handles without publishing them: only the ninth
    // scene slot should become active, with the gap left explicitly inactive.
    let mut higher = first;
    for _ in 0..8 {
        higher = registry.allocate().unwrap();
    }
    assert_eq!(higher.index, 9);
    registry.publish(record_with_lobes(higher, 1)).unwrap();
    let dirty = registry.take_dirty();
    let report = buffers.sync_registry(&device, &queue, &registry, dirty);

    assert!(report.grew, "index 9 does not fit in two rows");
    assert!(buffers.header_capacity() >= 10);
    assert_eq!(
        buffers.header(first.index).expect("first row").is_active,
        1,
        "the mirror refilled the existing material"
    );
    assert_eq!(buffers.header(9).expect("row 9").is_active, 1);
    assert_eq!(*buffers.header(first.index).unwrap(), expected);
    assert_runtime_tail(buffers.header(first.index).unwrap(), dynamic, binding);
    assert_eq!(
        buffers.header(5).expect("row 5").is_active,
        0,
        "rows nobody claimed stay explicitly inactive"
    );
}

/// Retiring a material frees its run and leaves a generation-tagged inactive
/// row, so a stale handle cannot read freed words.
#[test]
fn removing_a_material_frees_its_run_and_retires_its_row() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 2, 64, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(3);
    let first = registry.allocate().unwrap();
    let second = registry.allocate().unwrap();
    registry.publish(record_with_lobes(first, 1)).unwrap();
    registry.publish(record_with_lobes(second, 1)).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);
    let second_offset = buffers.header(second.index).unwrap().parameter_offset;

    registry.retire(first, GpuCompletionValue(0)).unwrap();
    assert!(buffers.remove(&queue, first.index, first.generation));

    let row = buffers.header(first.index).expect("retired row");
    assert_eq!(row.is_active, 0, "the row is retired");
    assert_eq!(
        row.generation, first.generation,
        "and tagged with the slot's generation"
    );
    assert!(
        buffers.parameters_of(first.index).is_none(),
        "its run is gone"
    );

    // Its words are reusable: the next material placed gets the freed run, which
    // is what "returned to the heap" means for a first-fit free list (the
    // high-water mark only falls when the *tail* is freed).
    let third = registry.allocate().unwrap();
    registry.publish(record_with_lobes(third, 1)).unwrap();
    let dirty = registry.take_dirty();
    let report = buffers.sync_registry(&device, &queue, &registry, dirty);
    assert_eq!(report.relocated, 0, "the third material is new");
    assert_eq!(
        buffers
            .header(third.index)
            .expect("third row")
            .parameter_offset,
        0,
        "the freed run at the origin was reused"
    );
    assert_eq!(
        buffers
            .header(second.index)
            .expect("second row")
            .parameter_offset,
        second_offset,
        "the second material keeps its own run"
    );
}

/// The buffers are released together, and releasing twice is not an error.
#[test]
fn releasing_frees_both_buffers() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 2, 32, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(1);
    let handle = registry.allocate().unwrap();
    registry.publish(record_with_lobes(handle, 1)).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);
    assert_eq!(
        device.live_resource_count(),
        3,
        "headers + parameters + texture rows"
    );

    buffers.release(&device);
    assert_eq!(device.live_resource_count(), 0);
    buffers.release(&device);
    assert_eq!(
        device.live_resource_count(),
        0,
        "releasing twice is a no-op"
    );
}

#[test]
fn authoring_illumination_is_preserved_without_polluting_the_gpu_header() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 1, 32, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(1);
    let handle = registry.allocate().unwrap();
    let mut record = fallback_material_record(handle, 1);
    record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Npr);

    registry.publish(record.clone()).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);

    let row = buffers.header(handle.index).expect("row");
    assert_eq!(
        row.execution_binding_words(),
        [u32::MAX; 5],
        "an unbound authoring record must use the ABI8 fallback tuple"
    );
    assert_eq!(
        buffers.parameters_of(handle.index).expect("block"),
        record.packed_parameters().pack().as_slice(),
        "the packed block matches the record"
    );
}

/// The material binding layout declares the ABI buffers and arrays, and the two
/// arrays carry a `count`: an entry without one would bind a single resource
/// where the shader indexes dynamically.
#[test]
fn the_material_binding_layout_declares_the_abi_and_its_arrays() {
    use crate::material::MaterialBindingLayout;
    use prism_render_driver::{
        BindingType, BufferBindingType, SamplerBindingType, TextureSampleType,
    };

    let entries = MaterialBindingLayout::entries(64);
    assert_eq!(
        entries.len(),
        6,
        "three buffers, two arrays, and generations"
    );
    assert_eq!(
        entries
            .iter()
            .map(|entry| entry.binding)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 9]
    );
    for entry in &entries {
        assert!(matches!(
            entry.ty,
            BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                ..
            } | BindingType::TextureArray {
                sample_type: TextureSampleType::Float,
                ..
            } | BindingType::SamplerArray(SamplerBindingType::Filtering)
        ));
    }
    assert_eq!(entries[4].count, Some(64), "the sampler array is sized");
    assert_eq!(entries[3].count, Some(64), "the texture array is sized");
    assert!(
        entries
            .iter()
            .filter(|entry| [0, 1, 2, 9].contains(&entry.binding))
            .all(|entry| entry.count.is_none()),
        "the buffers are not arrays"
    );
    assert!(matches!(entries[5].ty, BindingType::Buffer { .. }));
}

#[test]
fn bindless_layout_and_owner_reject_a_heap_larger_than_the_device_contract() {
    use crate::material::{
        MaterialBindingLayout, NativeMaterialTextureBindingOwner, TextureSlotHeap,
    };
    use prism_render_driver::{Backend, DeviceCapabilities, Features, Limits, RenderDevice};
    use prism_render_driver_null::{NullDevice, NullQueue};

    let device: Arc<dyn RenderDevice + Send + Sync> =
        Arc::new(NullDevice::new_with_capabilities(DeviceCapabilities {
            backend: Backend::Noop,
            features: Features::BINDLESS,
            limits: Limits {
                max_bindings_per_bind_group: 8,
                ..Limits::baseline()
            },
        }));
    let layout = MaterialBindingLayout::new(device.as_ref(), 64).expect("bindless layout");
    assert_eq!(layout.slots, 8, "layout clamps to the exposed limit");

    let images = crate::RenderAssets::<crate::GpuImage>::new();
    let oversized_heap = TextureSlotHeap::new(9);
    assert!(
        NativeMaterialTextureBindingOwner::build(
            Arc::clone(&device),
            &NullQueue::new(),
            &images,
            &oversized_heap,
        )
        .is_none(),
        "owner must not publish arrays with a count the device cannot address"
    );
    let _ = device.capabilities();
}

/// The binding is accepted by a real device: the layout's array counts and the
/// resources bound must agree, which only the backend can confirm (a mismatch is
/// a validation error at group creation).
#[test]
fn the_material_binding_creates_on_a_gpu() {
    use crate::material::texture_heap::FIRST_DYNAMIC_SLOT;
    use crate::material::{FallbackTextures, MaterialBindingLayout, MaterialTextureSlots};
    use prism_render_driver::{BufferDescriptor, BufferUsages, Extent3d, Instance, RenderDevice};
    use prism_render_driver_wgpu::WgpuInstance;

    let extent = Extent3d::new_2d(4, 4);
    let Ok(runtime) = prism_render_runtime::RenderRuntime::<WgpuInstance>::wgpu(extent) else {
        assert!(
            !crate::tests::require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    };
    let device = runtime.device();
    let queue = runtime.queue();

    let Some(layout) = MaterialBindingLayout::new(device, FIRST_DYNAMIC_SLOT + 1) else {
        // A backend without bindless has no business building this group; the
        // caller takes its non-bindless path instead. A strict run of this
        // specifically bindless gate must not report a capability skip as GPU
        // validation success.
        assert!(
            !crate::tests::require_gpu(),
            "PRISM_REQUIRE_GPU is set but the adapter lacks bindless support"
        );
        return;
    };
    assert_eq!(layout.slots, FIRST_DYNAMIC_SLOT + 1);

    let storage = || {
        device.create_buffer(&BufferDescriptor {
            label: Some("material abi".into()),
            size: 256,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let fallbacks = FallbackTextures::new(device, queue);
    let slots = MaterialTextureSlots::build(
        device,
        queue,
        &crate::RenderAssets::<crate::GpuImage>::new(),
        &fallbacks,
        &crate::TextureSlotHeap::new(FIRST_DYNAMIC_SLOT + 1),
    );
    assert_eq!(slots.len(), (FIRST_DYNAMIC_SLOT + 1) as usize);

    let group = layout.create_group(device, storage(), storage(), storage(), &slots);
    assert!(runtime.wait_idle());
    device.destroy_bind_group(group);
    let mut slots = slots;
    slots.release(device);
    fallbacks.release(device);
}

/// The bindless arrays are *dense* and slot-addressed: a resident image's view
/// sits at its slot, a reserved slot holds its own fallback texture, and a freed
/// slot goes back to the fallback rather than keeping a stale view.
#[test]
fn the_bindless_arrays_place_one_view_and_sampler_per_slot() {
    use crate::material::texture_heap::{FIRST_DYNAMIC_SLOT, WHITE_SLOT};
    use crate::material::{
        FallbackTextures, MaterialTextureSlots, RenderMaterials, TextureRequest,
    };
    use crate::render_asset::{RenderAsset, RenderAssets};
    use prism_asset::{AssetId, AssetIndex};
    use prism_image::Image;

    let (device, queue) = null_device();
    let fallbacks = FallbackTextures::new(&device, &queue);
    let image_id = |tag: u32| AssetId::<Image>::new(AssetIndex::from_parts(tag, 1));

    // Two prepared images, as the asset pipeline would have produced them.
    let mut images = RenderAssets::<crate::GpuImage>::new();
    for tag in [10_u32, 20] {
        let source = Image::new(
            prism_render_driver::Extent3d::new_2d(2, 2),
            prism_render_driver::TextureFormat::Rgba8Unorm,
            vec![tag as u8; 16],
        )
        .expect("valid");
        images.insert(
            image_id(tag),
            crate::GpuImage::prepare(&source, image_id(tag), &device, &queue, None)
                .expect("prepares"),
        );
    }

    let mut materials = RenderMaterials::new(8);
    materials
        .resolve_textures(
            1,
            [
                (0, TextureRequest::Image(image_id(10))),
                (
                    1,
                    TextureRequest::Fallback(crate::TextureFallback::FlatNormal),
                ),
                (2, TextureRequest::Image(image_id(20))),
            ],
        )
        .expect("texture references fit the default heap");
    // A small capacity so the arrays are cheap to check; re-clamping is allowed
    // here because the heap holds references but the *capacity* clamp is only
    // forbidden while images are resident — release first, then clamp.
    materials.release_textures(1);
    materials.set_texture_capacity(FIRST_DYNAMIC_SLOT + 4);
    materials
        .resolve_textures(
            1,
            [
                (0, TextureRequest::Image(image_id(10))),
                (
                    1,
                    TextureRequest::Fallback(crate::TextureFallback::FlatNormal),
                ),
                (2, TextureRequest::Image(image_id(20))),
            ],
        )
        .expect("texture references fit the configured heap");

    let slots =
        MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, materials.textures());
    assert_eq!(slots.len(), materials.textures().capacity() as usize);
    assert_eq!(
        slots.len(),
        slots.samplers().len(),
        "every slot gets both a view and a sampler"
    );

    // Reserved slots hold their own fallback textures.
    assert_eq!(slots.views()[WHITE_SLOT as usize], fallbacks.white.view);
    assert_eq!(
        slots.views()[crate::material::texture_heap::FLAT_NORMAL_SLOT as usize],
        fallbacks.flat_normal.view,
        "the flat normal is a *different* texture from white"
    );
    assert_eq!(
        slots.views()[crate::material::texture_heap::BLACK_SLOT as usize],
        fallbacks.black.view
    );

    // Resident images sit at their slots, with their own samplers.
    let first = materials.texture_slot(image_id(10)).expect("resident");
    let second = materials.texture_slot(image_id(20)).expect("resident");
    assert_eq!(
        slots.views()[first.index as usize],
        images.get(image_id(10)).expect("prepared").view
    );
    assert_eq!(
        slots.samplers()[first.index as usize],
        images.get(image_id(10)).expect("prepared").sampler
    );
    assert_eq!(
        slots.views()[second.index as usize],
        images.get(image_id(20)).expect("prepared").view
    );

    // A freed slot falls back rather than keeping the stale view.
    materials.release_textures(1);
    let slots =
        MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, materials.textures());
    assert_eq!(
        slots.views()[first.index as usize],
        fallbacks.white.view,
        "the freed slot is a fallback again"
    );
}

/// Binding 9 mirrors the slot heap exactly: permanent fallbacks are generation
/// one, never-used slots are invalid zero, and recycled slots keep their bumped
/// generation so stale material rows fail the shader guard.
#[test]
fn material_texture_generation_table_tracks_empty_and_recycled_slots() {
    use crate::material::texture_heap::{FIRST_DYNAMIC_SLOT, RESERVED_GENERATION};
    use crate::material::{FallbackTextures, MaterialTextureSlots, TextureSlotHeap};
    use crate::render_asset::RenderAssets;
    use prism_asset::{AssetId, AssetIndex};
    use prism_image::Image;

    let (device, queue) = null_device();
    let fallbacks = FallbackTextures::new(&device, &queue);
    let images = RenderAssets::<crate::GpuImage>::new();
    let image = AssetId::<Image>::new(AssetIndex::from_parts(91, 1));
    let mut heap = TextureSlotHeap::new(FIRST_DYNAMIC_SLOT + 1);

    let resources_before_table = device.live_resource_count();
    let mut slots = MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, &heap);
    assert_eq!(device.live_resource_count(), resources_before_table + 1);
    assert_eq!(slots.generations().len(), heap.capacity() as usize);
    assert!(slots.generations()[..FIRST_DYNAMIC_SLOT as usize]
        .iter()
        .all(|&generation| generation == RESERVED_GENERATION));
    assert_eq!(slots.generations()[FIRST_DYNAMIC_SLOT as usize], 0);
    assert!(slots.generation_buffer().is_some());
    slots.release(&device);
    assert_eq!(slots.generation_buffer(), None);
    slots.release(&device);
    assert_eq!(device.live_resource_count(), resources_before_table);

    let first = heap.acquire(image).expect("dynamic slot is available");
    assert_eq!(first.index, FIRST_DYNAMIC_SLOT);
    assert_eq!(first.generation, 1);
    let mut slots = MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, &heap);
    assert_eq!(slots.generations()[first.index as usize], first.generation);
    slots.release(&device);

    assert!(heap.release(image));
    let recycled_generation = heap.generation_of(first.index).expect("recycled slot");
    assert_eq!(recycled_generation, first.generation + 1);
    let mut slots = MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, &heap);
    assert_eq!(
        slots.generations()[first.index as usize],
        recycled_generation
    );
    slots.release(&device);
    fallbacks.release(&device);
}

/// Resolving a material's texture requests assigns bindless slots: real images
/// get dynamic slots (reference counted, so two materials share one), and a
/// semantic that has no map names its reserved fallback.
#[test]
fn resolving_textures_assigns_slots_and_counts_references() {
    use crate::material::texture_heap::FIRST_DYNAMIC_SLOT;
    use crate::material::{RenderMaterials, TextureRequest};
    use prism_asset::{AssetId, AssetIndex};
    use prism_image::Image;

    let image = |tag: u32| AssetId::<Image>::new(AssetIndex::from_parts(tag, 1));
    let mut materials = RenderMaterials::new(8);

    let rows = materials
        .resolve_textures(
            1,
            [
                (0, TextureRequest::Image(image(10))),
                (
                    1,
                    TextureRequest::Fallback(crate::TextureFallback::FlatNormal),
                ),
                (2, TextureRequest::Image(image(20))),
            ],
        )
        .expect("both authored images fit the heap");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].index, FIRST_DYNAMIC_SLOT, "the first image");
    assert_eq!(
        rows[0].semantic, 0,
        "the ABI's semantic number rides the row"
    );
    assert_eq!(
        rows[0].sampler_index, rows[0].index,
        "sampler shares the slot"
    );
    assert_eq!(
        rows[1].index,
        crate::material::texture_heap::FLAT_NORMAL_SLOT,
        "a missing normal map is the reserved flat normal, not white"
    );
    assert_eq!(rows[2].index, FIRST_DYNAMIC_SLOT + 1, "the second image");
    assert_eq!(materials.textures().refcount(image(10)), 1);
    assert_eq!(materials.textures().stats().live_images, 2);

    // A second material referencing the same image shares its slot.
    let shared = materials
        .resolve_textures(2, [(0, TextureRequest::Image(image(10)))])
        .expect("resident image can be shared");
    assert_eq!(shared[0].index, rows[0].index, "the slot is shared");
    assert_eq!(materials.textures().refcount(image(10)), 2);
    assert_eq!(materials.textures().stats().live_images, 2);
}

/// Republishing a material releases exactly the references it no longer holds,
/// and retiring it releases the rest — so a slot comes back only when the last
/// user is done with the image.
#[test]
fn republish_and_retire_release_exactly_what_was_held() {
    use crate::material::{RenderMaterials, TextureRequest};
    use prism_asset::{AssetId, AssetIndex};
    use prism_image::Image;

    let image = |tag: u32| AssetId::<Image>::new(AssetIndex::from_parts(tag, 1));
    let mut materials = RenderMaterials::new(8);
    materials
        .resolve_textures(
            1,
            [
                (0, TextureRequest::Image(image(10))),
                (1, TextureRequest::Image(image(20))),
            ],
        )
        .expect("initial images fit the heap");
    let kept_slot = materials.texture_slot(image(20)).expect("resident");

    // Republish keeping only the second image.
    let rows = materials
        .resolve_textures(1, [(0, TextureRequest::Image(image(20)))])
        .expect("retained image remains resolvable");
    assert_eq!(
        rows[0].index, kept_slot.index,
        "the kept image keeps its slot"
    );
    assert_eq!(
        materials.textures().refcount(image(10)),
        0,
        "the dropped image's reference was released"
    );
    assert_eq!(materials.textures().refcount(image(20)), 1);

    assert_eq!(materials.release_textures(1), 1, "one reference was held");
    assert_eq!(
        materials.textures().refcount(image(20)),
        0,
        "and now released"
    );
    assert_eq!(materials.texture_slot(image(20)), None);
    assert_eq!(
        materials.release_textures(1),
        0,
        "releasing twice is a no-op"
    );
}

/// A device-limit re-clamp is only safe while nothing is resident.
#[test]
fn the_slot_capacity_can_be_clamped_before_anything_is_published() {
    use crate::material::{RenderMaterials, TextureRequest};
    use prism_asset::{AssetId, AssetIndex};
    use prism_image::Image;

    let mut materials = RenderMaterials::new(8);
    materials.set_texture_capacity(64);
    assert_eq!(materials.textures().capacity(), 64);
    materials
        .resolve_textures(
            0,
            [(
                0,
                TextureRequest::Image(AssetId::<Image>::new(AssetIndex::from_parts(1, 1))),
            )],
        )
        .expect("image fits the configured heap");
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        materials.set_texture_capacity(128);
    }));
    assert!(result.is_err(), "clamping under live rows panics");
}

/// The stage end to end: a material published into the render registry lands in
/// the ABI buffers during a frame, and retiring it leaves an inactive row.
#[test]
fn the_frame_packs_published_materials_into_the_buffers() {
    use crate::material::{MaterialUploadStats, RenderMaterials};
    use crate::RenderAppConfig;
    use prism_render_architecture::gpu_scene::GpuCompletionValue;
    use prism_render_driver::Extent3d;

    let mut app = prism_app::App::new();
    app.add_plugins(crate::PrismRenderPlugin::with_config(
        NullInstance::new(),
        RenderAppConfig::new(Extent3d::new_2d(8, 8)).with_material_capacity(8),
    ));

    let handle = {
        let render = app
            .sub_app_mut(crate::RenderApp)
            .expect("the render sub-app");
        let materials = render.world.resource_mut::<RenderMaterials>();
        let handle = materials
            .registry_mut()
            .allocate()
            .expect("the fixture capacity has room");
        let record = record_with_lobes(handle, 1);
        materials.publish(record).expect("the record publishes");
        handle
    };

    app.update();

    {
        let render = app
            .get_sub_app(crate::RenderApp)
            .expect("the render sub-app");
        let stats = render.world.resource::<MaterialUploadStats>();
        assert!(
            stats.last.headers_written >= 1,
            "the frame wrote the material's row (plus the permanent fallback)"
        );
        assert!(stats.last.parameters_written >= 1);
        assert_eq!(
            render
                .world
                .resource::<MaterialParameterBuffers>()
                .header(0)
                .expect("the fallback row")
                .is_active,
            1,
            "slot zero holds a live fallback, never a retired row"
        );
        let buffers = render.world.resource::<MaterialParameterBuffers>();
        let row = buffers.header(handle.index).expect("row");
        assert_eq!(row.is_active, 1);
        assert_eq!(row.generation, handle.generation);
        let fallback_words = render
            .world
            .resource::<MaterialParameterBuffers>()
            .header(0)
            .expect("the fallback row")
            .parameter_size
            / 4;
        assert_eq!(
            row.parameter_offset, fallback_words,
            "the material's block follows the permanent fallback's"
        );
    }

    // Retire it: the next frame's sync must find no record for the dirty index
    // and retire the row.
    {
        let render = app
            .sub_app_mut(crate::RenderApp)
            .expect("the render sub-app");
        render
            .world
            .resource_mut::<RenderMaterials>()
            .registry_mut()
            .retire(handle, GpuCompletionValue(0))
            .expect("the handle retires");
    }
    app.update();

    let render = app
        .get_sub_app(crate::RenderApp)
        .expect("the render sub-app");
    let buffers = render.world.resource::<MaterialParameterBuffers>();
    assert_eq!(
        buffers.header(handle.index).expect("row").is_active,
        0,
        "the retired material's row is inactive"
    );
    assert!(
        buffers.parameters_of(handle.index).is_none(),
        "and its words went back to the heap"
    );
}
/// A material's texture references own their own run in the texture table, and the
/// header's `texture_offset` / `texture_count` name exactly that run — the two
/// have to agree, or a shader reads another material's textures.
#[test]
fn texture_rows_are_placed_and_named_by_the_header() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 4, 512, 64, BufferUsages::NONE);

    let mut registry = registry_fixture(3);
    let mut first = record_with_lobes(registry.allocate().unwrap(), 1);
    first.textures = vec![texture_entry(3, 1), texture_entry(4, 2)];
    let mut second = record_with_lobes(registry.allocate().unwrap(), 1);
    second.textures = vec![texture_entry(7, 1)];

    registry.publish(first.clone()).unwrap();
    registry.publish(second.clone()).unwrap();
    let dirty = registry.take_dirty();
    let report = buffers.sync_registry(&device, &queue, &registry, dirty);
    assert_eq!(report.textures_written, 2, "both materials' rows");
    assert_eq!(buffers.used_texture_rows(), 3, "2 + 1 rows");

    let first_row = buffers.header(first.handle.index).expect("first row");
    assert_eq!(first_row.texture_count, 2);
    let first_texture_offset = first_row.texture_offset;
    let first_texture_count = first_row.texture_count;
    assert_eq!(
        buffers
            .textures_of(first.handle.index)
            .expect("first material's rows"),
        first.textures.as_slice()
    );
    let second_row = buffers.header(second.handle.index).expect("second row");
    assert_eq!(second_row.texture_count, 1);
    assert_eq!(
        second_row.texture_offset,
        first_texture_offset + first_texture_count,
        "the second material's rows follow the first's"
    );
    assert_eq!(
        buffers
            .textures_of(second.handle.index)
            .expect("second material's rows"),
        second.textures.as_slice()
    );
    assert_eq!(
        second_row.sampler_offset, second_row.texture_offset,
        "the sampler table shares the texture run's addresses today"
    );

    // Retiring the first material frees its rows for the next one.
    registry
        .retire(first.handle, GpuCompletionValue(0))
        .unwrap();
    assert!(buffers.remove(&queue, first.handle.index, first.handle.generation));
    assert!(buffers.textures_of(first.handle.index).is_none());
    // Two rows, so they fit the hole the retired material left (a three-row
    // request would not, and would bump the table's high-water mark instead).
    let mut third = record_with_lobes(registry.allocate().unwrap(), 1);
    third.textures = vec![texture_entry(9, 1), texture_entry(10, 2)];
    registry.publish(third.clone()).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);
    assert_eq!(
        buffers
            .header(third.handle.index)
            .expect("third row")
            .texture_offset,
        first_texture_offset,
        "the freed rows were reused"
    );
    assert_eq!(
        buffers
            .textures_of(third.handle.index)
            .expect("third material's rows"),
        third.textures.as_slice()
    );
    assert_eq!(
        buffers.used_texture_rows(),
        3,
        "the freed rows were reused rather than the table growing"
    );
}

/// A material with no textures names an *empty* run rather than pointing at
/// somebody else's rows.
#[test]
fn a_material_without_textures_gets_an_empty_run() {
    let (device, queue) = null_device();
    let mut buffers = MaterialParameterBuffers::new(&device, 2, 512, 16, BufferUsages::NONE);
    let mut registry = registry_fixture(1);
    let handle = registry.allocate().unwrap();
    registry.publish(record_with_lobes(handle, 1)).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&device, &queue, &registry, dirty);

    let row = buffers.header(handle.index).expect("row");
    assert_eq!(row.texture_count, 0);
    assert_eq!(
        buffers.textures_of(handle.index).expect("an empty run"),
        &[][..],
        "a zero-length run, not the fallback's rows"
    );
}

/// The ABI lands byte-exact on hardware: after a frame packs the registry's
/// materials, the header rows read back from the GPU *are* the headers the ABI
/// builds at those offsets, and the word heap read back is their packed surface
/// blocks.
///
/// The buffers are replaced with `COPY_SRC` variants first — a diagnostic
/// readback is the only reason to want that usage — which also exercises the
/// growth path from an empty mirror (`mark_all_dirty`).
#[test]
fn the_abi_lands_byte_exact_on_a_gpu() {
    use crate::material::RenderMaterials;
    use crate::RenderAppConfig;
    use prism_render_architecture::abi::GenerationalHandle;
    use prism_render_driver::{BufferUsages, Extent3d};
    use prism_render_driver_wgpu::WgpuInstance;

    const CAPACITY: u32 = 4;
    let extent = Extent3d::new_2d(8, 8);
    if prism_render_runtime::RenderRuntime::<WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !crate::tests::require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = prism_app::App::new();
    app.add_plugins(crate::PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(extent).with_material_capacity(CAPACITY),
    ));

    // Two materials whose lobe sets differ, so their blocks differ in width and
    // the placement (not just the contents) has to be right.
    let (first, second) = {
        let render = app
            .sub_app_mut(crate::RenderApp)
            .expect("the render sub-app");
        let materials = render.world.resource_mut::<RenderMaterials>();
        let first = materials
            .registry_mut()
            .allocate()
            .expect("capacity for two");
        let second = materials
            .registry_mut()
            .allocate()
            .expect("capacity for two");
        let mut first_record = record_with_lobes(first, 1);
        first_record.textures = vec![texture_entry(3, 1), texture_entry(4, 2)];
        materials
            .publish(first_record)
            .expect("the first record publishes");
        let mut second_record = record_with_lobes(second, 1 | (1 << ClosureKind::ClearCoat as u32));
        second_record.textures = vec![texture_entry(7, 1)];
        materials
            .publish(second_record)
            .expect("the second record publishes");
        (first, second)
    };
    {
        // A fresh resource has an empty mirror, so the frame uploads every row.
        let render = app
            .sub_app_mut(crate::RenderApp)
            .expect("the render sub-app");
        let runtime = render
            .world
            .resource::<crate::RenderRuntimeResource<WgpuInstance>>();
        let device = runtime.runtime().device();
        render.world.insert_resource(MaterialParameterBuffers::new(
            device,
            CAPACITY,
            512,
            64,
            BufferUsages::COPY_SRC,
        ));
        render
            .world
            .resource_mut::<RenderMaterials>()
            .registry_mut()
            .mark_all_dirty();
    }

    // The first native-VT publication is completion-gated. Drive a bounded
    // number of real frames so the queue callback can publish the empty/default
    // residency before asserting material ABI uploads.
    for _ in 0..4 {
        app.update();
        let ready = app
            .get_sub_app(crate::RenderApp)
            .expect("the render sub-app")
            .world
            .resource::<crate::MaterialUploadStats>()
            .native_vt_ready;
        if ready {
            break;
        }
    }

    let upload_stats = app
        .get_sub_app(crate::RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<crate::MaterialUploadStats>();
    assert!(
        upload_stats.native_vt_ready,
        "native material-VT publication must be ready before material upload: missing={}, errors={:?}",
        upload_stats.native_vt_missing_resources,
        upload_stats.native_vt_errors
    );
    assert!(
        upload_stats.last.headers_written >= 3,
        "fallback and both authored rows must be uploaded, got {:?}",
        upload_stats.last
    );

    let render = app
        .get_sub_app(crate::RenderApp)
        .expect("the render sub-app");
    let (headers, parameters, word_len, epoch) = {
        let buffers = render.world.resource::<MaterialParameterBuffers>();
        (
            buffers.headers().expect("the header buffer"),
            buffers.parameters().expect("the word heap"),
            buffers.used_words(),
            render.world.resource::<RenderMaterials>().snapshot().epoch,
        )
    };
    let (textures, texture_rows) = {
        let buffers = render.world.resource::<MaterialParameterBuffers>();
        (buffers.textures(), buffers.texture_capacity_rows())
    };
    let runtime = render
        .world
        .resource::<crate::RenderRuntimeResource<WgpuInstance>>();
    assert!(runtime.runtime().wait_idle(), "the upload completes");
    let queue = runtime.runtime().queue();

    let header_bytes = queue
        .read_buffer(
            headers,
            crate::material::header_row_bytes() * u64::from(CAPACITY),
        )
        .expect("material header GPU readback must complete");
    let row_bytes = crate::material::header_row_bytes() as usize;
    let row = |index: u32| -> prism_render_material::GpuMaterialHeader {
        let start = index as usize * row_bytes;
        // `pod_read_unaligned` wants exactly one value's bytes, so the slice is
        // one row rather than the rest of the buffer.
        bytemuck::pod_read_unaligned(&header_bytes[start..start + row_bytes])
    };
    let words = queue
        .read_buffer(parameters, u64::from(word_len) * 4)
        .expect("material parameter GPU readback must complete");
    let words_at = |offset: u32, len: u32| -> Vec<u32> {
        words[offset as usize * 4..(offset + len) as usize * 4]
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect()
    };

    // Slot zero is the permanent fallback, at the heap's origin.
    let fallback = fallback_material_record(GenerationalHandle::new(0, 0), epoch);
    let fallback_words = fallback.packed_parameters().pack();
    assert_eq!(
        row(0),
        fallback.header(0, 0, epoch),
        "the fallback row read from the GPU is the ABI's header"
    );
    assert_eq!(
        words_at(0, fallback_words.len() as u32),
        fallback_words,
        "the fallback's packed block is at the heap's origin"
    );

    // Each published material: the row names an offset, and the words at that
    // offset *are* its packed block — and the row is what the ABI builds for it.
    let texture_bytes_read = queue
        .read_buffer(
            textures.expect("the texture table"),
            crate::material::texture_row_bytes() * u64::from(texture_rows),
        )
        .expect("material texture GPU readback must complete");
    let texture_row = |row: u32| -> prism_render_material::GpuMaterialTexture {
        let row_bytes = crate::material::texture_row_bytes() as usize;
        let start = row as usize * row_bytes;
        bytemuck::pod_read_unaligned(&texture_bytes_read[start..start + row_bytes])
    };
    for (handle, lobes, expected_textures) in [
        (first, 1_u32, 2_u32),
        (second, 1 | (1 << ClosureKind::ClearCoat as u32), 1_u32),
    ] {
        let mut record = record_with_lobes(handle, lobes);
        record.textures = match handle.index {
            i if i == first.index => vec![texture_entry(3, 1), texture_entry(4, 2)],
            _ => vec![texture_entry(7, 1)],
        };
        assert_eq!(
            row(handle.index).texture_count,
            expected_textures,
            "the header names the material's texture rows"
        );
        let offset = row(handle.index).texture_offset;
        let read: Vec<prism_render_material::GpuMaterialTexture> = (0..expected_textures)
            .map(|i| texture_row(offset + i))
            .collect();
        assert_eq!(
            read, record.textures,
            "the texture rows read back are the ABI's entries"
        );
        let block = record.packed_parameters().pack();
        let gpu_row = row(handle.index);
        assert_eq!(gpu_row.is_active, 1, "material {} is live", handle.index);
        assert_eq!(gpu_row.generation, handle.generation);
        assert_eq!(
            gpu_row.parameter_size as usize,
            block.len() * 4,
            "the row's size is the block's byte length"
        );
        assert_eq!(
            words_at(gpu_row.parameter_offset, block.len() as u32),
            block,
            "the words at the row's offset are the material's packed block"
        );
        assert_eq!(
            gpu_row,
            record.header(gpu_row.parameter_offset, gpu_row.texture_offset, epoch),
            "the row read from the GPU is the ABI's header for that material"
        );
    }
    assert_ne!(
        row(first.index).parameter_offset,
        row(second.index).parameter_offset,
        "the two blocks are placed separately"
    );
}
