//! Texture-only graph bindings against the real Null RHI resource tables.
//! The !Sync wrapper additionally observes descriptors, threads and drop order;
//! this is CPU contract coverage, not native GPU validation/completion evidence.

use alloc::vec;
use core::cell::{Cell, RefCell};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::thread::{self, ThreadId};

use prism_render_driver as rhi;
use prism_render_driver::{RenderDevice, RenderQueue};
use prism_render_driver_null::{NullDevice, NullQueue};

use crate::{
    ImportedTexture, Lifetime, PassFlags, RenderGraph, TextureBindGroupHandle, TextureDesc,
    TextureHandle,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Destroyed {
    Group(rhi::BindGroupId),
    View(rhi::TextureViewId),
    Texture(rhi::TextureId),
}

// RefCell/Cell intentionally prevent sharing the device with worker callbacks.
struct ObservedNull {
    device: NullDevice,
    caller: ThreadId,
    groups: RefCell<Vec<(rhi::BindGroupId, rhi::BindGroupDescriptor)>>,
    views: RefCell<Vec<(rhi::TextureViewId, rhi::TextureId)>>,
    textures: RefCell<Vec<rhi::TextureDescriptor>>,
    destroyed: RefCell<Vec<Destroyed>>,
    group_attempts: Cell<usize>,
    panic_at_group: Cell<Option<usize>>,
}

impl ObservedNull {
    fn new() -> Self {
        Self {
            device: NullDevice::new_with_capabilities(rhi::DeviceCapabilities {
                backend: rhi::Backend::Noop,
                features: rhi::Features::NONE,
                limits: rhi::Limits::default(),
            }),
            caller: thread::current().id(),
            groups: RefCell::new(Vec::new()),
            views: RefCell::new(Vec::new()),
            textures: RefCell::new(Vec::new()),
            destroyed: RefCell::new(Vec::new()),
            group_attempts: Cell::new(0),
            panic_at_group: Cell::new(None),
        }
    }

    fn check_thread(&self) {
        assert_eq!(
            thread::current().id(),
            self.caller,
            "device stays on caller"
        );
    }

    fn live(&self) -> usize {
        self.device.live_resource_count()
    }
}

macro_rules! forward_resources {
    ($($create:ident($descriptor:ty) -> $id:ty, $destroy:ident;)*) => {
        $(
            fn $create(&self, descriptor: &$descriptor) -> $id {
                self.check_thread();
                self.device.$create(descriptor)
            }
            fn $destroy(&self, id: $id) {
                self.check_thread();
                self.device.$destroy(id);
            }
        )*
    };
}

impl RenderDevice for ObservedNull {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        self.device.capabilities()
    }

    fn create_texture(&self, descriptor: &rhi::TextureDescriptor) -> rhi::TextureId {
        self.check_thread();
        self.textures.borrow_mut().push(descriptor.clone());
        self.device.create_texture(descriptor)
    }

    fn create_texture_view(
        &self,
        texture: rhi::TextureId,
        descriptor: &rhi::TextureViewDescriptor,
    ) -> rhi::TextureViewId {
        self.check_thread();
        let view = self.device.create_texture_view(texture, descriptor);
        self.views.borrow_mut().push((view, texture));
        view
    }

    fn create_bind_group(&self, descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId {
        self.check_thread();
        let attempt = self.group_attempts.get() + 1;
        self.group_attempts.set(attempt);
        assert_ne!(
            self.panic_at_group.get(),
            Some(attempt),
            "injected bind group creation panic"
        );
        let group = self.device.create_bind_group(descriptor);
        self.groups.borrow_mut().push((group, descriptor.clone()));
        group
    }

    fn destroy_bind_group(&self, group: rhi::BindGroupId) {
        self.check_thread();
        self.destroyed.borrow_mut().push(Destroyed::Group(group));
        self.device.destroy_bind_group(group);
    }

    fn destroy_texture_view(&self, view: rhi::TextureViewId) {
        self.check_thread();
        for (group, descriptor) in self.groups.borrow().iter() {
            if descriptor
                .entries
                .iter()
                .any(|entry| entry.resource == rhi::BindingResource::TextureView(view))
            {
                assert!(
                    self.destroyed.borrow().contains(&Destroyed::Group(*group)),
                    "groups must die before referenced views"
                );
            }
        }
        self.destroyed.borrow_mut().push(Destroyed::View(view));
        self.device.destroy_texture_view(view);
    }

    fn destroy_texture(&self, texture: rhi::TextureId) {
        self.check_thread();
        for &(view, parent) in self.views.borrow().iter() {
            if parent == texture {
                assert!(
                    self.destroyed.borrow().contains(&Destroyed::View(view)),
                    "views must die before textures"
                );
            }
        }
        self.destroyed
            .borrow_mut()
            .push(Destroyed::Texture(texture));
        self.device.destroy_texture(texture);
    }

    forward_resources! {
        create_buffer(rhi::BufferDescriptor) -> rhi::BufferId, destroy_buffer;
        create_sampler(rhi::SamplerDescriptor) -> rhi::SamplerId, destroy_sampler;
        create_shader_module(rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId, destroy_shader_module;
        create_bind_group_layout(rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId, destroy_bind_group_layout;
        create_pipeline_layout(rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId, destroy_pipeline_layout;
        create_render_pipeline(rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId, destroy_render_pipeline;
        create_compute_pipeline(rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId, destroy_compute_pipeline;
    }
}

fn extent() -> rhi::Extent3d {
    rhi::Extent3d::new_2d(64, 32)
}

fn depth_desc() -> TextureDesc {
    TextureDesc::depth(rhi::TextureFormat::Depth32Float)
}

fn layout(device: &ObservedNull, slots: &[u32]) -> rhi::BindGroupLayoutId {
    device.create_bind_group_layout(&rhi::BindGroupLayoutDescriptor {
        label: Some("depth layout".into()),
        entries: slots
            .iter()
            .map(|&binding| rhi::BindGroupLayoutEntry {
                binding,
                visibility: rhi::ShaderStages::FRAGMENT | rhi::ShaderStages::COMPUTE,
                ty: rhi::BindingType::Texture {
                    sample_type: rhi::TextureSampleType::Depth,
                    view_dimension: rhi::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            })
            .collect(),
    })
}

fn declare_depth(graph: &mut RenderGraph, persistent: bool) -> TextureHandle {
    let mut result = None;
    graph.add_raster_pass("depth producer", PassFlags::EMPTY, |builder| {
        let texture = if persistent {
            builder.create_persistent_texture("history depth", depth_desc())
        } else {
            builder.create_texture("frame depth", depth_desc())
        };
        result = Some(builder.depth_attachment(texture));
        |_| {}
    });
    result.unwrap()
}

fn add_reader(
    graph: &mut RenderGraph,
    depth: TextureHandle,
    group: TextureBindGroupHandle,
    panic: bool,
) {
    graph.add_raster_pass("depth consumer", PassFlags::SIDE_EFFECT, move |builder| {
        builder.read_texture(depth);
        builder.read_depth_attachment(depth);
        move |context| {
            let resolved = context.texture_bind_group(group.clone());
            assert_eq!(resolved, context.texture_bind_group(group));
            context.set_render_bind_group(2, resolved, vec![]);
            context.draw(0..3, 0..1);
            assert!(
                !panic,
                "injected recording panic after bind group resolution"
            );
        }
    });
}

fn frame(
    layout: rhi::BindGroupLayoutId,
    readers: usize,
    persistent: bool,
    panic: bool,
) -> RenderGraph {
    let mut graph = RenderGraph::new(extent());
    let depth = declare_depth(&mut graph, persistent);
    let group =
        graph.create_texture_bind_group(layout, vec![(7, depth)], Some("scene depth".into()));
    for index in 0..readers {
        add_reader(&mut graph, depth, group.clone(), panic && index == 0);
    }
    graph
}

#[test]
fn declaring_preparing_and_cancelling_allocate_no_driver_resources() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    drop(frame(layout, 1, false, false));
    let graph = frame(layout, 1, false, false);
    graph.compile().unwrap();
    drop(graph.prepare().unwrap());
    assert_eq!(device.live(), 1, "only the caller-owned layout exists");
    assert!(device.groups.borrow().is_empty());
    assert!(device.views.borrow().is_empty());
    assert!(device.textures.borrow().is_empty());
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn record_resolves_default_depth_view_and_retains_group_for_later_submission() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    let recorded = frame(layout, 1, false, false).record(&device).unwrap();
    let owned = recorded.allocations().textures()[0].2;
    let group = recorded.allocations().texture_bind_groups()[0].1;
    assert_eq!(
        device.groups.borrow().as_slice(),
        &[(
            group,
            rhi::BindGroupDescriptor {
                label: Some("scene depth".into()),
                layout: Some(layout),
                entries: vec![rhi::BindGroupEntry {
                    binding: 7,
                    resource: rhi::BindingResource::TextureView(owned.default_view),
                }],
            }
        )]
    );
    assert_eq!(
        device.views.borrow().as_slice(),
        &[(owned.default_view, owned.texture)]
    );
    assert!(device.textures.borrow()[0]
        .usage
        .contains(rhi::TextureUsages::TEXTURE_BINDING));
    let rhi::Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[1]
    else {
        panic!("expected render consumer")
    };
    assert_eq!(
        descriptor.depth_stencil_attachment.unwrap().view,
        owned.default_view
    );
    assert!(descriptor.depth_stencil_attachment.unwrap().depth.is_none());
    assert!(commands.contains(&rhi::RenderCommand::SetBindGroup {
        index: 2,
        bind_group: group,
        dynamic_offsets: vec![]
    }));
    assert_eq!(device.live(), 4, "layout + texture + default view + group");

    let (commands, _, allocations) = recorded.into_parts();
    NullQueue::new().submit(core::slice::from_ref(&commands));
    assert!(
        device.destroyed.borrow().is_empty(),
        "record/submit is not retirement"
    );
    drop(commands);
    allocations.release(&device);
    assert_eq!(
        device.destroyed.borrow().as_slice(),
        &[
            Destroyed::Group(group),
            Destroyed::View(owned.default_view),
            Destroyed::Texture(owned.texture),
        ]
    );
    assert_eq!(device.live(), 1);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn multiple_entries_resolve_owned_and_imported_default_views_without_extra_views() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[9, 3]);
    let texture =
        device.create_texture(&depth_desc().lower(extent(), rhi::TextureUsages::TEXTURE_BINDING));
    // Deliberately not the first view: imports must use the supplied default,
    // not an invented/recreated view or the texture ID's numeric slot.
    let other_view = device.create_texture_view(texture, &rhi::TextureViewDescriptor::default());
    let default_view = device.create_texture_view(
        texture,
        &rhi::TextureViewDescriptor {
            label: Some("imported default depth-only view".into()),
            aspect: rhi::TextureAspect::DepthOnly,
            ..Default::default()
        },
    );
    let mut graph = RenderGraph::new(extent());
    let imported = graph.import_texture(
        "external depth",
        depth_desc(),
        ImportedTexture {
            texture,
            default_view,
            entry_state: rhi::TextureState::initial(),
            exit_state: rhi::TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        },
    );
    let owned = declare_depth(&mut graph, false);
    let group = graph.create_texture_bind_group(layout, vec![(9, imported), (3, owned)], None);
    graph.add_compute_pass("sample both", PassFlags::SIDE_EFFECT, move |builder| {
        builder.read_texture(imported);
        builder.read_texture(owned);
        move |context| {
            assert_eq!(context.texture_view(imported), default_view);
            context.set_compute_bind_group(0, context.texture_bind_group(group), vec![]);
        }
    });
    let recorded = graph.record(&device).unwrap();
    let owned_view = recorded.allocations().textures()[0].2.default_view;
    assert_eq!(
        device.groups.borrow()[0].1.entries,
        vec![
            rhi::BindGroupEntry {
                binding: 9,
                resource: rhi::BindingResource::TextureView(default_view)
            },
            rhi::BindGroupEntry {
                binding: 3,
                resource: rhi::BindingResource::TextureView(owned_view)
            },
        ]
    );
    assert_eq!(
        device.views.borrow().len(),
        3,
        "only one owned default view was added"
    );
    recorded.release(&device);
    assert_eq!(
        device.live(),
        4,
        "layout and imported texture/two views survive"
    );
    assert!(!device
        .destroyed
        .borrow()
        .contains(&Destroyed::View(default_view)));
    device.destroy_texture_view(default_view);
    device.destroy_texture_view(other_view);
    device.destroy_texture(texture);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn release_transients_destroys_groups_even_when_their_texture_is_persistent() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    for persistent in [false, true] {
        let recorded = frame(layout, 1, persistent, false).record(&device).unwrap();
        let group = recorded.allocations().texture_bind_groups()[0].1;
        let (commands, _, mut allocations) = recorded.into_parts();
        drop(commands); // explicit pre-submit cancellation
        allocations.release_transients(&device);
        assert!(allocations.texture_bind_groups().is_empty());
        assert_eq!(allocations.is_empty(), !persistent);
        if persistent {
            assert_eq!(allocations.textures()[0].1, Lifetime::Persistent);
        }
        assert_eq!(device.live(), if persistent { 3 } else { 1 });
        assert!(device.destroyed.borrow().contains(&Destroyed::Group(group)));
        let before = device.destroyed.borrow().len();
        allocations.release_transients(&device);
        assert_eq!(
            device.destroyed.borrow().len(),
            before,
            "idempotent retirement"
        );
        allocations.release(&device);
        assert_eq!(device.live(), 1);
    }
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn repeated_frames_do_not_accumulate_bind_groups() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    for _ in 0..32 {
        let recorded = frame(layout, 2, false, false).record(&device).unwrap();
        assert_eq!(device.live(), 4);
        recorded.release(&device);
        assert_eq!(device.live(), 1);
    }
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn imported_only_groups_are_owned_and_retired_without_destroying_imports() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    let texture =
        device.create_texture(&depth_desc().lower(extent(), rhi::TextureUsages::TEXTURE_BINDING));
    let default_view = device.create_texture_view(texture, &rhi::TextureViewDescriptor::default());
    for transients_only in [false, true] {
        let mut graph = RenderGraph::new(extent());
        let depth = graph.import_texture(
            "imported depth",
            depth_desc(),
            ImportedTexture {
                texture,
                default_view,
                entry_state: rhi::TextureState::initial(),
                exit_state: rhi::TextureState::initial(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let group = graph.create_texture_bind_group(layout, vec![(7, depth)], None);
        graph.add_compute_pass(
            "sample external depth",
            PassFlags::SIDE_EFFECT,
            move |builder| {
                builder.read_texture(depth);
                move |context| {
                    let _ = context.texture_bind_group(group);
                }
            },
        );
        let recorded = graph.record(&device).unwrap();
        assert!(
            !recorded.allocations().is_empty(),
            "the bind group alone is owned"
        );
        assert!(recorded.allocations().textures().is_empty());
        assert_eq!(device.live(), 4);
        let (commands, _, mut allocations) = recorded.into_parts();
        drop(commands);
        if transients_only {
            allocations.release_transients(&device);
            assert!(allocations.is_empty());
        }
        allocations.release(&device);
        assert_eq!(device.live(), 3);
        assert!(device
            .destroyed
            .borrow()
            .iter()
            .all(|event| matches!(event, Destroyed::Group(_))));
    }
    assert_eq!(
        device.views.borrow().len(),
        1,
        "the imported default view is reused"
    );
    device.destroy_texture_view(default_view);
    device.destroy_texture(texture);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn declaration_does_not_keep_a_culled_texture_or_its_producer_alive() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    let graph = frame(layout, 0, false, false);
    let plan = graph.compile().unwrap();
    assert_eq!(plan.alive, vec![false]);
    assert_eq!(plan.used_textures, vec![false]);
    let recorded = graph.record(&device).unwrap();
    assert!(recorded.allocations().is_empty());
    assert!(device.groups.borrow().is_empty());
    assert!(device.textures.borrow().is_empty());
    recorded.release(&device);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn missing_explicit_texture_read_fails_resolution_without_leaking() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    let mut graph = RenderGraph::new(extent());
    let depth = declare_depth(&mut graph, false);
    let group = graph.create_texture_bind_group(layout, vec![(7, depth)], None);
    graph.add_compute_pass("missing read", PassFlags::SIDE_EFFECT, move |_| {
        move |context| {
            let _ = context.texture_bind_group(group);
        }
    });
    assert!(catch_unwind(AssertUnwindSafe(|| graph.record(&device))).is_err());
    assert_eq!(device.live(), 1);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn foreign_group_handle_cannot_resolve_same_index_in_another_graph() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    let mut foreign = RenderGraph::new(extent());
    let foreign_depth = declare_depth(&mut foreign, false);
    let foreign_group = foreign.create_texture_bind_group(layout, vec![(7, foreign_depth)], None);
    let mut graph = frame(layout, 1, false, false);
    graph.add_compute_pass("foreign handle", PassFlags::SIDE_EFFECT, move |_| {
        move |context| {
            let _ = context.texture_bind_group(foreign_group);
        }
    });
    assert!(catch_unwind(AssertUnwindSafe(|| graph.record(&device))).is_err());
    assert_eq!(device.live(), 1);
    drop(foreign);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[test]
fn creation_panic_releases_preceding_groups_before_views_and_textures() {
    for panic_at in [1, 2] {
        let device = ObservedNull::new();
        let layout = layout(&device, &[7]);
        let mut graph = frame(layout, 1, false, false);
        let depth = TextureHandle::new(crate::ResourceIndex(0), 1);
        let _second = graph.create_texture_bind_group(layout, vec![(7, depth)], None);
        device.panic_at_group.set(Some(panic_at));
        assert!(catch_unwind(AssertUnwindSafe(|| graph.record(&device))).is_err());
        assert_eq!(device.groups.borrow().len(), panic_at - 1);
        assert_eq!(device.live(), 1);
        device.destroy_bind_group_layout(layout);
        assert_eq!(device.live(), 0);
    }
}

#[test]
fn callback_panic_releases_groups_in_sequential_and_default_recording() {
    for sequential in [false, true] {
        let device = ObservedNull::new();
        let layout = layout(&device, &[7]);
        let prepared = frame(layout, 8, false, true).prepare().unwrap();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            if sequential {
                prepared.record_sequential(&device)
            } else {
                prepared.record(&device)
            }
        }))
        .is_err());
        assert_eq!(device.groups.borrow().len(), 1);
        assert_eq!(device.live(), 1);
        device.destroy_bind_group_layout(layout);
        assert_eq!(device.live(), 0);
    }
}

#[test]
fn culled_callback_drop_panic_still_releases_realized_groups() {
    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("injected culled capture drop panic");
        }
    }

    for sequential in [false, true] {
        let device = ObservedNull::new();
        let layout = layout(&device, &[7]);
        let mut graph = frame(layout, 4, false, false);
        let capture = PanicOnDrop;
        graph.add_compute_pass("culled capture", PassFlags::EMPTY, move |_| {
            move |_| drop(capture)
        });
        let prepared = graph.prepare().unwrap();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            if sequential {
                prepared.record_sequential(&device)
            } else {
                prepared.record(&device)
            }
        }))
        .is_err());
        assert_eq!(device.groups.borrow().len(), 1);
        assert_eq!(device.live(), 1);
        device.destroy_bind_group_layout(layout);
        assert_eq!(device.live(), 0);
    }
}

#[test]
fn invalid_entries_and_limits_fail_before_any_driver_allocation() {
    let device = ObservedNull::new();
    let layout = layout(&device, &[7]);
    let mut graph = RenderGraph::new(extent());
    let depth = declare_depth(&mut graph, false);
    for entries in [
        vec![(7, depth), (7, depth)],
        vec![(7, TextureHandle::new(crate::ResourceIndex(99), 0))],
        vec![(7, TextureHandle::new(depth.resource(), depth.version() + 1))],
    ] {
        assert!(catch_unwind(AssertUnwindSafe(
            || graph.create_texture_bind_group(layout, entries, None)
        ))
        .is_err());
    }
    let mut limited = RenderGraph::with_limits(
        extent(),
        crate::capacity::GraphLimits {
            resources: 1,
            accesses_per_pass: 1,
            ..Default::default()
        },
    );
    let depth = declare_depth(&mut limited, false);
    assert!(
        catch_unwind(AssertUnwindSafe(|| limited.create_texture_bind_group(
            layout,
            vec![(7, depth), (8, depth)],
            None
        )))
        .is_err()
    );
    let _first = limited.create_texture_bind_group(layout, vec![(7, depth)], None);
    assert!(
        catch_unwind(AssertUnwindSafe(|| limited.create_texture_bind_group(
            layout,
            vec![(7, depth)],
            None
        )))
        .is_err()
    );
    assert_eq!(device.live(), 1);
    device.destroy_bind_group_layout(layout);
    assert_eq!(device.live(), 0);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_passes_share_one_realized_group_and_match_sequential_commands() {
    fn record(parallel: bool) -> rhi::CommandBuffer {
        let device = ObservedNull::new();
        let layout = layout(&device, &[7]);
        let mut graph = frame(layout, 16, false, false);
        let caller = thread::current().id();
        graph.add_compute_pass("worker observation", PassFlags::SIDE_EFFECT, move |_| {
            move |_| {
                assert_eq!(thread::current().id() != caller, parallel);
            }
        });
        let prepared = graph.prepare().unwrap();
        let recorded = if parallel {
            prepared.record_parallel(&device)
        } else {
            prepared.record_sequential(&device)
        };
        assert_eq!(
            device.groups.borrow().len(),
            1,
            "no lazy/per-worker allocation"
        );
        assert_eq!(recorded.allocations().texture_bind_groups().len(), 1);
        let group = recorded.allocations().texture_bind_groups()[0].1;
        for pass in &recorded.commands().passes[1..17] {
            let rhi::Pass::Render { commands, .. } = pass else {
                panic!("expected reader")
            };
            assert!(commands.contains(&rhi::RenderCommand::SetBindGroup {
                index: 2,
                bind_group: group,
                dynamic_offsets: vec![]
            }));
        }
        let commands = recorded.commands().clone();
        recorded.release(&device);
        assert_eq!(device.live(), 1);
        device.destroy_bind_group_layout(layout);
        assert_eq!(device.live(), 0);
        commands
    }
    assert_eq!(record(false), record(true));
}
