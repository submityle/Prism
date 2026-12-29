//! Native Prism App/ECS -> GPU simulation -> bridge -> Mesh + strip -> HDR.
//! See native_particles.md. This is a headless capture, not a windowed runner.

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use prism_app::{App, FixedPreUpdate};
use prism_ecs::world::World;
use prism_particle_app::{
    set_particle_fixed_timestep, ParticleMaterialStyle, ParticleMeshVertex,
    ParticleRendererComponent, ParticleRendererConfig, ParticleSimulationConfig,
    ParticleSimulationPlugin, ParticleSimulationSource, ParticleSurfaceRenderer,
};
use prism_render_app::{
    extract_particle_simulation_inputs, ParticleGpuSimulationInputs, ParticleGpuState,
    RenderAppConfig,
};
use prism_render_architecture::particle::SortStrategy;
use prism_render_driver::{self as rhi, RenderDevice};
use prism_render_driver_wgpu::{WgpuDevice, WgpuInstance, WgpuQueue};
use prism_render_gpudriven::particle::renderer_matrix::PARTICLE_RENDER_INPUT_BYTES;
use prism_render_graph::{ImportedTexture, PassFlags, RenderGraph, SizeClass, TextureDesc};

type DemoResult<T> = Result<T, Box<dyn Error>>;
const CAPACITY: u32 = 32;
const RIBBON_ID: u32 = 73;
const DT: f32 = 0.03125;
const LIFETIME: f32 = 16.5 * DT;
const HELP: &str = "Native Prism particles (physical GPU required; no Bevy/window)\n\
    --strip ribbon|beam  Strip consumer alongside custom Mesh (default ribbon)\n\
    --steps N            Fixed 31.25ms ticks, at least 64 (default 96)\n\
    --size N             Square HDR extent, 128..2048 (default 512)\n\
    --output DIR         NEW output directory (default native-particles-STRIP)\n\
    Outputs: scene.pfm (linear HDR), preview.ppm (tonemapped), frames.csv, report.txt";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Strip {
    Ribbon,
    Beam,
}

impl Strip {
    fn name(self) -> &'static str {
        match self {
            Self::Ribbon => "ribbon",
            Self::Beam => "beam",
        }
    }

    fn surface(self) -> ParticleSurfaceRenderer {
        match self {
            Self::Ribbon => ParticleSurfaceRenderer::Ribbon {
                ribbon_id: RIBBON_ID,
            },
            Self::Beam => ParticleSurfaceRenderer::Beam {
                ribbon_id: RIBBON_ID,
            },
        }
    }
}

#[derive(Debug)]
struct Options {
    strip: Strip,
    steps: u32,
    size: u32,
    output: PathBuf,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> DemoResult<Option<Self>> {
        let mut args = args.into_iter();
        let (mut strip, mut steps, mut size, mut output) = (Strip::Ribbon, 96, 512, None);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            if !matches!(flag.as_str(), "--strip" | "--steps" | "--size" | "--output") {
                return Err(format!("unknown option {flag}; use --help").into());
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--strip" => {
                    strip = match value.as_str() {
                        "ribbon" => Strip::Ribbon,
                        "beam" => Strip::Beam,
                        _ => return Err("--strip must be ribbon or beam".into()),
                    };
                }
                "--steps" => steps = value.parse()?,
                "--size" => size = value.parse()?,
                "--output" => output = Some(PathBuf::from(value)),
                _ => unreachable!(),
            }
        }
        if !(64..=4096).contains(&steps) || !(128..=2048).contains(&size) {
            return Err("require --steps 64..4096 and --size 128..2048; no silent resizing".into());
        }
        Ok(Some(Self {
            strip,
            steps,
            size,
            output: output
                .unwrap_or_else(|| PathBuf::from(format!("native-particles-{}", strip.name()))),
        }))
    }
}

fn authored_consumers(strip: Strip) -> ParticleRendererComponent {
    ParticleRendererComponent {
        renderers: vec![
            ParticleRendererConfig {
                // XYZ mesh geometry; this demo keeps the triangle in its local Z=0 plane.
                // Offset above the chain so both materials are independently visible.
                renderer: ParticleSurfaceRenderer::Mesh {
                    vertices: Arc::from([
                        ParticleMeshVertex {
                            position: [-1.0, 2.0, 0.0],
                            uv: [0.0, 0.0],
                        },
                        ParticleMeshVertex {
                            position: [1.0, 2.0, 0.0],
                            uv: [1.0, 0.0],
                        },
                        ParticleMeshVertex {
                            position: [0.0, 6.0, 0.0],
                            uv: [0.5, 1.0],
                        },
                    ]),
                    indices: Arc::from([0, 1, 2]),
                },
                sort: SortStrategy::None,
                material: ParticleMaterialStyle {
                    scale: [1.0, 1.0],
                    softness: 0.0,
                    tint: [3.0, 0.0, 0.0, 1.0],
                    ..Default::default()
                },
            },
            ParticleRendererConfig {
                renderer: strip.surface(),
                sort: SortStrategy::None,
                material: ParticleMaterialStyle {
                    softness: 0.0,
                    tint: [0.0, 2.0, 0.0, 1.0],
                    ribbon_width: 0.025,
                    ..Default::default()
                },
            },
        ],
    }
}

fn prepare(
    app: &mut App,
    render: &mut World,
    state: &mut ParticleGpuState,
    queue: &WgpuQueue,
    config: &RenderAppConfig,
    frame: u64,
) -> DemoResult<()> {
    extract_particle_simulation_inputs(app.world_mut(), render);
    let mut inputs = render
        .remove_resource::<ParticleGpuSimulationInputs>()
        .ok_or("particle extraction did not publish its resource")?;
    if inputs.error.is_some() || inputs.overflow.is_some() || inputs.recovering {
        return Err(format!(
            "extraction rejected: {:?}, {:?}, recovering={}",
            inputs.error, inputs.overflow, inputs.recovering
        )
        .into());
    }
    let lifecycle = inputs
        .lifecycle
        .as_ref()
        .ok_or("missing authored lifecycle")?;
    if !lifecycle.bootstrap.is_empty() || lifecycle.spawn_renderer.renderers.len() != 2 {
        return Err("demo requires empty bootstrap and two authored spawn consumers".into());
    }
    state
        .prepare_gpu_snapshot(queue, config, &mut inputs, frame)
        .map_err(|error| format!("GPU prepare: {error:?}"))?;
    if frame > 0 && inputs.committed_steps != frame {
        return Err(format!(
            "GPU fixed-step backlog: {} != {frame}",
            inputs.committed_steps
        )
        .into());
    }
    render.insert_resource(inputs);
    if let Some(error) = state.fabric_binding_error() {
        return Err(format!("Fabric binding: {error:?}").into());
    }
    Ok(())
}

struct Target {
    device: WgpuDevice,
    size: u32,
    color: rhi::TextureId,
    depth: rhi::TextureId,
    color_view: rhi::TextureViewId,
    depth_view: rhi::TextureViewId,
    initialized: bool,
}

impl Target {
    fn new(device: &WgpuDevice, size: u32) -> Self {
        let extent = rhi::Extent3d::new_2d(size, size);
        let color = device.create_texture(&rhi::TextureDescriptor::new_2d(
            extent,
            rhi::TextureFormat::Rgba16Float,
            rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::COPY_SRC,
        ));
        let depth = device.create_texture(&rhi::TextureDescriptor::new_2d(
            extent,
            rhi::TextureFormat::Depth32Float,
            rhi::TextureUsages::RENDER_ATTACHMENT | rhi::TextureUsages::TEXTURE_BINDING,
        ));
        Self {
            device: device.clone(),
            size,
            color,
            depth,
            color_view: device.create_texture_view(color, &Default::default()),
            depth_view: device.create_texture_view(depth, &Default::default()),
            initialized: false,
        }
    }

    fn render(&mut self, queue: &WgpuQueue, state: &ParticleGpuState) -> DemoResult<Vec<[u32; 5]>> {
        let mut graph = RenderGraph::new(rhi::Extent3d::new_2d(self.size, self.size));
        let color = graph.import_texture(
            "native-particle-hdr",
            TextureDesc::color(rhi::TextureFormat::Rgba16Float)
                .with_size(SizeClass::absolute_2d(self.size, self.size))
                .with_usage(rhi::TextureUsages::COPY_SRC),
            ImportedTexture {
                texture: self.color,
                default_view: self.color_view,
                entry_state: if self.initialized {
                    rhi::TextureState::copy_src()
                } else {
                    rhi::TextureState::initial()
                },
                exit_state: rhi::TextureState::copy_src(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth = graph.import_texture(
            "native-particle-depth",
            TextureDesc::depth(rhi::TextureFormat::Depth32Float)
                .with_size(SizeClass::absolute_2d(self.size, self.size)),
            ImportedTexture {
                texture: self.depth,
                default_view: self.depth_view,
                entry_state: if self.initialized {
                    rhi::TextureState::depth_read()
                } else {
                    rhi::TextureState::initial()
                },
                exit_state: rhi::TextureState::depth_read(),
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let (mut clear_color, mut clear_depth) = (color, depth);
        graph.add_raster_pass("clear native scene", PassFlags::SIDE_EFFECT, |builder| {
            clear_color = builder.color_attachment(color);
            clear_depth = builder.depth_attachment(depth);
            |_| {}
        });
        state
            .append_gpu_to_graph(&mut graph, clear_color, clear_depth)
            .map_err(|error| format!("particle graph: {error:?}"))?;
        let recorded = graph
            .execute(&self.device, queue)
            .map_err(|error| format!("submit graph: {error:?}"))?;
        if !self.device.poll_wait() {
            recorded.release(&self.device);
            return Err("device lost during particle raster".into());
        }
        let buffers = recorded
            .commands()
            .passes
            .iter()
            .flat_map(|pass| match pass {
                rhi::Pass::Render { commands, .. } => commands
                    .iter()
                    .filter_map(|command| match command {
                        rhi::RenderCommand::DrawIndexedIndirect { buffer, .. } => Some(*buffer),
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect::<Vec<_>>();
        let result = if buffers.len() != 2 || buffers[0] == buffers[1] {
            Err("expected two independent Mesh/strip indexed indirect buffers".into())
        } else {
            Ok(buffers
                .iter()
                .map(|&buffer| {
                    let bytes = queue.read_buffer(buffer, 20);
                    core::array::from_fn(|index| word(&bytes, index * 4))
                })
                .collect())
        };
        recorded.release(&self.device);
        self.initialized = true;
        result
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        self.device.destroy_texture_view(self.color_view);
        self.device.destroy_texture_view(self.depth_view);
        self.device.destroy_texture(self.color);
        self.device.destroy_texture(self.depth);
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("GPU ABI word"))
}

#[derive(Default)]
struct ConsumerBirths {
    seen: BTreeSet<u64>,
    previous: Option<u64>,
}

impl ConsumerBirths {
    fn observe(&mut self, birth: u64, ordered: bool) -> DemoResult<()> {
        // Zero is a valid first birth from an empty simulation bootstrap.
        // Topology validity comes from topology_flags, not a birth sentinel.
        if self.seen.contains(&birth) {
            return Err(format!("duplicate actual bridge birth {birth}").into());
        }
        if ordered && self.previous.is_some_and(|previous| birth <= previous) {
            return Err(format!(
                "strip birth order is not strictly increasing: {:?} -> {birth}",
                self.previous
            )
            .into());
        }
        self.seen.insert(birth);
        self.previous = Some(birth);
        Ok(())
    }
}

#[derive(Default)]
struct Evidence {
    slot_births: BTreeMap<u32, u64>,
    previous_live: BTreeSet<u64>,
    observed_births: BTreeSet<u64>,
    reuse_events: usize,
    disappeared_births: usize,
    trace: String,
}

impl Evidence {
    fn observe(
        &mut self,
        queue: &WgpuQueue,
        state: &ParticleGpuState,
        args: &[[u32; 5]],
        frame: u64,
    ) -> DemoResult<()> {
        let fabric = state.fabric_gpu_frame().ok_or("no live Fabric frame")?;
        let draws = fabric.draws();
        if fabric.frame() != frame || draws.len() != 2 || args.len() != 2 {
            return Err("expected two authored consumers in the current Fabric frame".into());
        }
        // Object identity belongs to the emitter. Each authored consumer uses
        // its renderer ordinal as the Fabric history key on that same object.
        let mesh_identity = (draws[0].object_id, draws[0].renderer_index);
        let strip_identity = (draws[1].object_id, draws[1].renderer_index);
        if mesh_identity == strip_identity
            || mesh_identity.0 != strip_identity.0
            || (mesh_identity.1, strip_identity.1) != (0, 1)
        {
            return Err(
                "expected one emitter with distinct (object_id, renderer_index) identities 0/1"
                    .into(),
            );
        }
        if draws[0].stream.buffer != draws[1].stream.buffer
            || draws[0].alive.buffer == draws[1].alive.buffer
        {
            return Err(
                "authoring did not produce two independent consumers of one bridge stream".into(),
            );
        }
        let count = args[0][1];
        if count == 0
            || count > CAPACITY
            || args[1][1] != count
            || args[0][0] != 3
            || args[1][0] != 6
            || args.iter().any(|a| a[2..] != [0, 0, 0])
        {
            return Err(format!("unexpected live indexed indirect arguments: {args:?}").into());
        }
        let stride = PARTICLE_RENDER_INPUT_BYTES as usize;
        let stream = queue.read_buffer(
            draws[0].stream.buffer,
            u64::from(CAPACITY) * PARTICLE_RENDER_INPUT_BYTES,
        );
        let mut selected = Vec::new();
        let mut live = BTreeSet::new();
        for (consumer, draw) in draws.iter().enumerate() {
            let visible = queue.read_buffer(draw.alive.buffer, u64::from(count) * 4);
            let mut births = ConsumerBirths::default();
            for index in visible.chunks_exact(4) {
                let source = word(index, 0) as usize;
                if source >= CAPACITY as usize {
                    return Err("visible index exceeds actual pool capacity".into());
                }
                let record = &stream[source * stride..(source + 1) * stride];
                let birth = u64::from(word(record, 36)) | (u64::from(word(record, 40)) << 32);
                if word(record, 20) >= CAPACITY
                    || word(record, 24) & 1 != 0
                    || word(record, 28) != 0
                    || word(record, 32) != RIBBON_ID
                    || word(record, 44) != 1
                {
                    return Err(format!(
                        "invalid bridge metadata: frame={frame}, consumer={consumer}, source={source}, slot={}, flags={}, emitter={}, RibbonId={}, topology={}, birth={birth}",
                        word(record, 20), word(record, 24), word(record, 28),
                        word(record, 32), word(record, 44),
                    ).into());
                }
                births.observe(birth, consumer == 1)?;
                if consumer == 0 {
                    selected.push((word(record, 20), birth));
                }
            }
            if consumer == 0 {
                live = births.seen;
            } else if births.seen != live {
                return Err("Mesh/strip consumers disagree on live births".into());
            }
        }
        for (slot, birth) in selected {
            if self
                .slot_births
                .insert(slot, birth)
                .is_some_and(|old| old != birth)
            {
                self.reuse_events += 1;
            }
            self.observed_births.insert(birth);
        }
        self.disappeared_births += self.previous_live.difference(&live).count();
        self.previous_live = live;
        self.trace.push_str(&format!(
            "{frame},{count},{},{},{},{},{}\n",
            args[0][0],
            args[1][0],
            self.observed_births.len(),
            self.disappeared_births,
            self.reuse_events
        ));
        Ok(())
    }
}

fn new_file(path: &Path) -> std::io::Result<BufWriter<File>> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map(BufWriter::new)
}

fn write_images(dir: &Path, size: u32, pixels: &[[f32; 4]]) -> DemoResult<()> {
    let mut hdr = new_file(&dir.join("scene.pfm"))?;
    write!(hdr, "PF\n{size} {size}\n-1.0\n")?;
    // PFM has bottom-to-top rows; GPU readback and PPM have top-to-bottom rows.
    for row in pixels.chunks_exact(size as usize).rev() {
        for pixel in row {
            for channel in &pixel[..3] {
                hdr.write_all(&channel.to_le_bytes())?;
            }
        }
    }
    hdr.flush()?;
    let mut preview = new_file(&dir.join("preview.ppm"))?;
    write!(preview, "P6\n{size} {size}\n255\n")?;
    for pixel in pixels {
        for channel in &pixel[..3] {
            let mapped = channel.max(0.0) / (1.0 + channel.max(0.0));
            let srgb = if mapped <= 0.0031308 {
                12.92 * mapped
            } else {
                1.055 * mapped.powf(1.0 / 2.4) - 0.055
            };
            preview.write_all(&[(srgb.clamp(0.0, 1.0) * 255.0).round() as u8])?;
        }
    }
    preview.flush()?;
    Ok(())
}

fn run(
    options: &Options,
    device: &WgpuDevice,
    queue: &WgpuQueue,
    state: &mut ParticleGpuState,
) -> DemoResult<()> {
    let mut app = App::new();
    app.add_plugins(ParticleSimulationPlugin);
    set_particle_fixed_timestep(&mut app, Duration::from_micros(31_250));
    app.world_mut()
        .resource_mut::<ParticleSimulationConfig>()
        .capacity = CAPACITY;
    let author = authored_consumers(options.strip);
    author
        .validate()
        .map_err(|error| format!("authoring: {error:?}"))?;
    app.world_mut().spawn((ParticleSimulationSource, author));
    let mut render = World::new();
    let config = RenderAppConfig::default()
        .with_particle_capacity(CAPACITY)
        .with_particle_size(0.025);
    prepare(&mut app, &mut render, state, queue, &config, 0)?;
    let mut target = Target::new(device, options.size);
    let mut evidence = Evidence {
        trace:
            "frame,live,mesh_indices,strip_indices,observed_births,disappeared_births,slot_reuses\n"
                .into(),
        ..Default::default()
    };
    for tick in 1..=options.steps {
        // Authored emitter moves; each old birth stays at its spawn position.
        // One birth/tick, ~17 alive, 32 actual slots: no saturation/reduced scale.
        let phase = tick as f32 * core::f32::consts::TAU / 64.0;
        let sim = app.world_mut().resource_mut::<ParticleSimulationConfig>();
        sim.params.spawn_count = 1;
        sim.params.spawn_position = [0.72 * phase.cos(), 0.25 * phase.sin() - 0.2, 0.5];
        sim.params.spawn_velocity = [0.0; 3];
        sim.params.spawn_lifetime = LIFETIME;
        // Explicit offline runner: one native fixed schedule, one GPU prepare,
        // one graph submission. No wall clock or hidden App runner catch-up.
        app.world_mut().run_schedule(FixedPreUpdate);
        prepare(
            &mut app,
            &mut render,
            state,
            queue,
            &config,
            u64::from(tick),
        )?;
        let args = target.render(queue, state)?;
        evidence.observe(queue, state, &args, u64::from(tick))?;
    }
    if evidence.observed_births.len() != options.steps as usize
        || evidence.disappeared_births == 0
        || evidence.reuse_events == 0
    {
        return Err("real continuous births/death/slot reuse were not all observed".into());
    }
    let pixels = queue.read_texture_rgba16f(target.color, options.size, options.size);
    if pixels.len() != (options.size * options.size) as usize
        || !pixels.iter().flatten().all(|channel| channel.is_finite())
    {
        return Err("invalid HDR pixel readback".into());
    }
    let mesh_pixels = pixels
        .iter()
        .filter(|p| p[0] > 1.0 && p[1].abs() < 0.01)
        .count();
    let strip_pixels = pixels
        .iter()
        .filter(|p| p[1] > 1.0 && p[0].abs() < 0.01)
        .count();
    if mesh_pixels < 8 || strip_pixels < 8 {
        return Err(format!("both independent HDR materials must rasterize: mesh={mesh_pixels}, strip={strip_pixels}").into());
    }
    // Create-only output: never replace a previous capture or its evidence.
    fs::create_dir(&options.output)?;
    write_images(&options.output, options.size, &pixels)?;
    let mut trace = new_file(&options.output.join("frames.csv"))?;
    trace.write_all(evidence.trace.as_bytes())?;
    trace.flush()?;
    let report = format!(
        "Prism-native headless particle demo\nstrip={}\ncapacity={}\nsteps={}\nfixed_dt={}\nlifetime={}\nsize={}\nobserved_births={}\ndisappeared_births={}\nslot_reuses={}\nmesh_hdr_pixels={}\nstrip_hdr_pixels={}\nrenderer_input_stride={}\n\
         Source: empty authored ParticleSimulationSource, one emitter, Mesh + strip.\n\
         Real GPU simulation -> bridge -> per-consumer cull/sort/indirect -> external HDR/depth.\n\
         No uploaded renderer-input fixtures; metadata readback uses the public Fabric stream.\n\
         PFM is linear float RGB; preview uses Reinhard + sRGB. No GPU timestamp measurement.\n",
        options.strip.name(), CAPACITY, options.steps, DT, LIFETIME, options.size,
        evidence.observed_births.len(), evidence.disappeared_births, evidence.reuse_events,
        mesh_pixels, strip_pixels, PARTICLE_RENDER_INPUT_BYTES,
    );
    let mut report_file = new_file(&options.output.join("report.txt"))?;
    report_file.write_all(report.as_bytes())?;
    report_file.flush()?;
    println!("{report}Output: {}", options.output.display());
    Ok(())
}

fn main() -> DemoResult<()> {
    let Some(options) = Options::parse(std::env::args().skip(1))? else {
        println!("{HELP}");
        return Ok(());
    };
    if options.output.exists() {
        return Err(format!(
            "output already exists (never overwritten): {}",
            options.output.display()
        )
        .into());
    }
    let (device, queue) = WgpuInstance::new()
        .request_default_hardware_device()
        .map_err(|error| format!("physical GPU required; no skip/fallback: {error:?}"))?;
    let mut state = ParticleGpuState::new(&device, Arc::new(device.clone()), 1, CAPACITY)
        .map_err(|error| format!("GPU state: {error:?}"))?;
    let result = run(&options, &device, &queue, &mut state);
    let idle = queue.wait_idle();
    state.destroy();
    result?;
    if !idle {
        return Err("GPU device lost at shutdown".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_birth_oracle_accepts_zero_and_u64_word_carry() {
        let mut births = ConsumerBirths::default();
        for birth in [0, 1, u64::from(u32::MAX), 1_u64 << 32, u64::MAX] {
            births
                .observe(birth, true)
                .expect("valid ordered u64 birth");
        }
        assert_eq!(births.seen.len(), 5);
        assert!(births.seen.contains(&0));
    }

    #[test]
    fn demo_birth_oracle_rejects_duplicate_and_reversed_strip_births() {
        for ordered in [false, true] {
            let mut births = ConsumerBirths::default();
            births.observe(0, ordered).expect("valid first birth zero");
            assert!(births.observe(0, ordered).is_err(), "duplicate zero birth");
            births.observe(2, ordered).expect("valid new birth");
            assert!(
                births.observe(2, ordered).is_err(),
                "duplicate nonzero birth"
            );
            if ordered {
                assert!(births.observe(1, ordered).is_err(), "reversed strip order");
            } else {
                births
                    .observe(1, ordered)
                    .expect("Mesh need not sort births");
            }
        }
    }

    #[test]
    fn demo_options_reject_invalid_scale_and_workload() {
        for args in [
            vec!["--strip", "sprite"],
            vec!["--steps", "1"],
            vec!["--size", "64"],
            vec!["--unknown", "1"],
        ] {
            assert!(Options::parse(args.into_iter().map(str::to_owned)).is_err());
        }
    }

    #[test]
    fn demo_authoring_shares_nonzero_strip_identity() {
        for strip in [Strip::Ribbon, Strip::Beam] {
            let author = authored_consumers(strip);
            assert_eq!(author.validate(), Ok(()));
            assert_eq!(author.renderers.len(), 2);
            assert_eq!(author.ribbon_id(), Some(RIBBON_ID));
            assert!(matches!(
                author.renderers[0].renderer,
                ParticleSurfaceRenderer::Mesh { .. }
            ));
        }
    }
}
