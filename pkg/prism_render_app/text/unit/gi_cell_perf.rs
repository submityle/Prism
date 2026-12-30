// What the GI screen-cell bilateral upsample costs a frame, measured.
//
// The D1/D2 gauntlet in `gi_bilateral.rs` owns correctness. This file owns the
// other half of the P3 question: the cell route is opt-in (`with_gi_cells`),
// and the only reason it can stay opt-in is that somebody counted what turning
// it on costs. The count is a wall-clock measurement of the real composite
// pipeline at a real 1080p extent, one `wait_idle` per submission, plus the
// arithmetic the shader's memory traffic implies.
//
// ## The load algebra
//
// `composite_gi_bilateral` (lighting_gpu.rs) reads, per covered pixel:
//
//   material mode (`params.gi.z == 0`)
//     gi[fallback_slot]                             1 storage read
//
//   cell mode
//     gi[fallback_slot]                             1 storage read, unconditional
//     composite_gi_world_per_pixel                  2 axes *
//         textureLoad(normal_gbuffer, probe)            1 texture
//         composite_gi_position(probe)                  3 textures (x/y/z)
//                                                   -> 8 texture loads
//     4 taps, each
//         textureLoad(normal_gbuffer, centre)          1 texture
//         composite_gi_position(centre)                 3 textures
//         gi[cell]                                     1 storage
//                                                   -> 16 texture + 4 storage
//
//     total                                         24 texture + 5 storage
//
// so the cell route turns one storage read into 29 video-memory reads, a 29x
// read amplification at the pixel. `position` is three separate `R32Float`
// planes (COMPOSITE_POSITION_X_FORMAT), which is why one position sample costs
// three loads instead of one: `R32Float` is unfilterable, so `textureGather`
// cannot fold them, and there is no packed position attachment to sample
// instead.
//
// Two of those reads are avoidable without moving a single result, because the
// upsample's gates are a pure conjunction:
//
//  * the fallback slot read is only *used* on the four branch exits, so reading
//    it lazily removes one storage read from every pixel that resolves;
//  * the normal gate only needs the centre's normal word, not its position, so
//    evaluating it before the three position loads removes them from every
//    neighbour the gate rejects.
//
// The flat fixture below is the *worst* case for the second change (a coplanar
// plane passes the normal gate at every tap), so it is measured alongside a
// fixture whose geometry is identical and whose normals are creased: the pair
// bounds both ends of the change instead of reporting only the flattering one.
//
// ## What this harness measures, and what it does not
//
// Measured: the production composite pipeline (`composite_pipeline`,
// `composite_target_bind_group`, the real material and shadow groups) over a
// real `RenderTarget` whose GBuffer is fully covered, dispatched once per
// submission with a `wait_idle` after each dispatch. Both modes run the
// identical GBuffer, material tables and dispatch geometry; the only difference
// is `params.gi`/`params.counts.x`, which is exactly the switch the frame graph
// flips when a world opts in.
//
// Not measured, and not claimed: the GI trace, the cell build, the temporal
// blend, and every other pass in a frame. Those are separate dispatches with
// their own budget; this number is the composite's share only.
//
// The composite path in `crate::tests::dispatch_lighting_test_composite` rebuilds
// its canonical material snapshot per call, so every sample carries a constant
// host-side setup cost. The harness measures that constant at an 8x8 extent
// (where the dispatch itself is ~nothing) and subtracts it, so the reported
// numbers are dispatch-dominated rather than setup-dominated. The subtraction
// is stated in the output instead of being hidden, and the *difference* between
// the two modes never involves it at all: setup is identical for both.
//
// The build is unoptimized Rust. That cannot change the WGSL the GPU runs, but
// it does inflate the host side of every submission — which is exactly the part
// the 8x8 subtraction prices out. Absolute milliseconds are therefore a debug
// build's numbers; the relative difference between two modes measured in the
// same build is not.
//
// Run it (it is `#[ignore]`d so the default suite stays fast) with:
//
//   PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib -- gi_cell_perf \
//       --ignored --nocapture --test-threads=1

use super::{GiCellGrid, LightingGpuState, GI_OUTPUT_SLOT_BYTES, LIGHTING_PARAMS_BYTES};
use crate::lighting::{ExtractedLightingInputs, LightingSurfaceInput};
use crate::target::RenderTarget;
use crate::tests::{
    dispatch_lighting_test_composite, require_gpu, write_lighting_test_gbuffer_pixel,
};
use prism_render_architecture::lighting::contract::{
    GiCandidateSource, LightingPlan, RecipeId, Tier,
};
use prism_render_architecture::particle::half_float_f16::f32_to_f16_bits;
use prism_render_driver::{Extent3d, ImageDataLayout, RenderQueue, TextureWrite};
use prism_render_driver_wgpu::WgpuInstance;
use prism_render_runtime::RenderRuntime;
use std::time::Instant;

/// The `params.gi` word: the uniform's `counts, flags, stylized, gi` record's
/// fourth `vec4`, i.e. the last-but-one.
const GI_WORD_OFFSET: u64 = LIGHTING_PARAMS_BYTES - 32;

/// The extent the headline number is quoted at, and the one the task's
/// "14400 cells" claim is about. A multiple of 64 keeps every GBuffer row a
/// whole number of 256-byte aligned copy rows.
const PERF_WIDTH: u32 = 1920;
const PERF_HEIGHT: u32 = 1080;

/// Setup is not free and is not the thing being measured. The same pipeline is
/// dispatched at this extent to price it.
const CALIBRATION_EDGE: u32 = 8;

/// One hundredth of a metre per texel: a 12-texel cell is 12 cm wide, and the
/// tangential cap (`2.5 * cell_size * world_per_pixel`) is 30 texels, wider
/// than the 12-texel neighbourhood. A flat plane at this scale therefore takes
/// every tap's *full* path -- all four cells, all 24 texture loads -- which is
/// the worst case the algebra above describes, not a gated-out best case.
const TEXEL_METRES: f32 = 0.01;

/// Frames per mode. The task floor is 60; one more pair costs milliseconds.
fn iterations() -> usize {
    std::env::var("PRISM_GI_PERF_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(64)
}

fn plan() -> LightingPlan {
    LightingPlan {
        tier: Tier::Balanced,
        // Both recipes set the execution flag word to 3, which is the one state
        // in which the composite reads `gi`. The fixture publishes the slots
        // itself instead of tracing, so the source stays disabled.
        recipes: vec![RecipeId::SpecializedDeterministic, RecipeId::WorldRestir],
        candidate_source: GiCandidateSource::Disabled,
        partition: Default::default(),
        budget: Default::default(),
        rejected: Vec::new(),
    }
}

/// Which `params.gi` state a sample runs under.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// `gi.z == 0`: the composite returns `gi[fallback_slot]` and nothing else.
    Material,
    /// A published cell grid: the composite bilinearly upsamples four cells.
    Cell,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Material => "material (gi.z == 0)",
            Mode::Cell => "cell (bilinear upsample)",
        }
    }
}

/// How the fixture's normals vary across the extent.
///
/// The two variants share every other byte of the GBuffer, so a difference
/// between them is a difference in the normal gate alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Normals {
    /// One tangent plane everywhere: every tap passes the normal gate, so every
    /// tap pays for its position load. The worst case for the reordering.
    Flat,
    /// Cells alternate between facing the camera and tilting 45 degrees, while
    /// every *position* stays on the same plane. A flat pixel then owns two
    /// centre neighbours at `cos(45)` -- outside the 30-degree gate -- so about
    /// half the taps take the reject path. This is the content the gate exists
    /// for (a surface crease every cell wide), and the case where evaluating
    /// the gate before the position loads saves them.
    Chequerboard,
}

impl Normals {
    fn label(self) -> &'static str {
        match self {
            Normals::Flat => "flat",
            Normals::Chequerboard => "chequered",
        }
    }
}

struct Fixture {
    runtime: RenderRuntime<WgpuInstance>,
    target: RenderTarget,
    lighting: LightingGpuState<WgpuInstance>,
    plan: LightingPlan,
    grid: GiCellGrid,
    width: u32,
    height: u32,
    normals: Normals,
    /// Whether the GBuffer is filled with whole-texture uploads (large extents)
    /// or one write per pixel (the 8x8 calibration extent, whose rows are too
    /// short to satisfy the 256-byte copy-row alignment).
    bulk: bool,
}

impl Fixture {
    fn open(width: u32, height: u32, normals: Normals, bulk: bool) -> Option<Fixture> {
        let extent = Extent3d::new_2d(width, height);
        let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
            Ok(runtime) => runtime,
            Err(error) => {
                assert!(
                    !require_gpu(),
                    "PRISM_REQUIRE_GPU=1 but the GPU runtime failed: {error}"
                );
                eprintln!("SKIPPED gi cell perf: {error}");
                return None;
            }
        };
        if !matches!(
            runtime.adapter_info().device_type,
            prism_render_driver::DeviceType::IntegratedGpu
                | prism_render_driver::DeviceType::DiscreteGpu
        ) {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?}",
                runtime.adapter_info().device_type
            );
            eprintln!("SKIPPED gi cell perf: non-hardware adapter");
            return None;
        }
        let target = RenderTarget::new(runtime.device(), extent);
        let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
        Some(Fixture {
            runtime,
            target,
            lighting,
            plan: plan(),
            grid: GiCellGrid::for_extent(width, height),
            width,
            height,
            normals,
            bulk,
        })
    }

    /// The covered surface every pixel shares: a flat plane at z = -2 facing the
    /// camera, one surface id, so the identity pass admits every pixel and the
    /// composite shades all of them.
    fn surface(&self) -> LightingSurfaceInput {
        LightingSurfaceInput {
            position: [0.0, 0.0, -2.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0, 1.0, 1.0],
            ambient: [0.0; 3],
        }
    }

    /// Fills the whole GBuffer with the fixture surface.
    ///
    /// The per-pixel writer in `crate::tests` issues nine `write_texture` calls
    /// per pixel, which is a fine fixture at 64 pixels and unusable at two
    /// million, so large extents upload each plane as one image instead. Both
    /// paths write the same bytes and carry the same canonical flag word in the
    /// material-C plane, without which the composite treats the sample as
    /// uncovered and shades nothing -- a trap that would make a "fast" cell
    /// frame measure an early-out.
    fn fill(&self) {
        if !self.bulk {
            for y in 0..self.height {
                for x in 0..self.width {
                    write_lighting_test_gbuffer_pixel(
                        self.runtime.queue(),
                        &self.target,
                        x,
                        y,
                        self.surface(),
                        1,
                    );
                }
            }
            return;
        }

        let texels = (self.width as usize) * (self.height as usize);
        let position = |axis: usize| {
            let mut bytes = Vec::with_capacity(texels * 4);
            for y in 0..self.height {
                for x in 0..self.width {
                    let world = match axis {
                        0 => x as f32 * TEXEL_METRES,
                        1 => y as f32 * TEXEL_METRES,
                        _ => -2.0,
                    };
                    bytes.extend_from_slice(&world.to_le_bytes());
                }
            }
            bytes
        };
        for (texture, axis) in [
            (self.target.position_x_texture(), 0),
            (self.target.position_y_texture(), 1),
            (self.target.position_z_texture(), 2),
        ] {
            self.upload(texture, 4, &position(axis));
        }

        // `w` is the coverage word and must stay 1.0: the gate reads it before
        // it looks at anything else. A chequered normal is 45 degrees in x, i.e.
        // `sqrt(0.5)` on both components, which is `cos(45)` apart from the flat
        // cell's `+z` and therefore well outside the 30-degree gate.
        let tilted = f32_to_f16_bits(core::f32::consts::FRAC_1_SQRT_2);
        let axis = f32_to_f16_bits(1.0);
        let coverage = f32_to_f16_bits(1.0);
        let mut normal = Vec::with_capacity(texels * 8);
        for y in 0..self.height {
            for x in 0..self.width {
                let chequered = self.normals == Normals::Chequerboard
                    && (x / self.grid.cell_size + y / self.grid.cell_size) % 2 == 1;
                let values = if chequered {
                    [tilted, 0x0000_u16, tilted, coverage]
                } else {
                    [0x0000_u16, 0x0000, axis, coverage]
                };
                for value in values {
                    normal.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        self.upload(self.target.normal_texture(), 8, &normal);

        // White albedo, so the shaded value is the transport and not a
        // material tint shared out of the comparison.
        let albedo = vec![255_u8; texels * 4];
        self.upload(self.target.albedo_texture(), 4, &albedo);

        let mut surface_id = Vec::with_capacity(texels * 4);
        for _ in 0..texels {
            surface_id.extend_from_slice(&1_u32.to_le_bytes());
        }
        self.upload(self.target.surface_id_texture(), 4, &surface_id);

        let plane = |values: [f32; 4]| {
            let mut texel = Vec::with_capacity(8);
            for value in values {
                texel.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
            }
            let mut bytes = Vec::with_capacity(texels * 8);
            for _ in 0..texels {
                bytes.extend_from_slice(&texel);
            }
            bytes
        };
        self.upload(
            self.target.surface_data_texture(),
            8,
            &plane([0.0, 0.0, 0.0, 1.0]),
        );
        self.upload(
            self.target.surface_material_a_texture(),
            8,
            &plane([0.0, 0.0, 0.0, 0.0]),
        );
        self.upload(
            self.target.surface_material_b_texture(),
            8,
            &plane([0.3, 1.0, 0.0, 0.0]),
        );

        // The canonical surface flag word. The composite rejects a sample whose
        // flag lane carries bits outside the declared mask and then requires
        // SURFACE_VALID | TEXTURE_CONTRACT_VALID | UV_GRADIENTS_VALID.
        const FLAG_SURFACE_VALID: u32 = 1;
        const FLAG_TEXTURE_CONTRACT_VALID: u32 = 2;
        const FLAG_UV_GRADIENTS_VALID: u32 = 16;
        let flags = FLAG_SURFACE_VALID | FLAG_TEXTURE_CONTRACT_VALID | FLAG_UV_GRADIENTS_VALID;
        let coat_roughness = (0.5_f32 * 255.0).round() as u32;
        // The normal is +z, whose octahedral encoding is (0, 0) -> byte 128.
        let word = 128_u32 | (128_u32 << 8) | (coat_roughness << 16) | (flags << 24);
        let mut material_c = Vec::with_capacity(texels * 4);
        for _ in 0..texels {
            material_c.extend_from_slice(&word.to_le_bytes());
        }
        self.upload(self.target.surface_material_c_texture(), 4, &material_c);
    }

    fn upload(&self, texture: prism_render_driver::TextureId, texel_bytes: u32, bytes: &[u8]) {
        let row_bytes = self.width * texel_bytes;
        assert_eq!(
            row_bytes % 256,
            0,
            "a {0}x{1} plane of {2}-byte texels is {row_bytes} bytes per row; pick an extent \
             whose rows are 256-byte aligned",
            self.width,
            self.height,
            texel_bytes
        );
        self.runtime.queue().write_texture(
            TextureWrite {
                texture,
                mip_level: 0,
                origin: [0, 0, 0],
                size: Extent3d::new_2d(self.width, self.height),
            },
            bytes,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(self.height),
            },
        );
    }

    /// Prepares the frame once and publishes the whole GI slot table.
    ///
    /// `prepare` owns the `params` uniform, so the mode switch is written
    /// afterwards; `target_pass` reads both words back from the buffer instead
    /// of republishing them, which is what lets the same prepared frame be
    /// dispatched under either mode without a re-prepare and without a mode's
    /// sample paying for its own slot upload.
    fn prepare_frame(&self) {
        let inputs = ExtractedLightingInputs {
            surfaces: vec![self.surface()],
            // Material 1 (the fixture's surface id) maps to lighting slot 0, so
            // the identity pass admits every pixel.
            surface_material_indices: vec![1],
            ..Default::default()
        };
        self.lighting
            .prepare(&self.plan, &inputs, 0, &self.runtime)
            .expect("the fixture frame prepares");
        // Every admitted slot carries the same radiance. Either the taps pass
        // their gates and blend the same value four times, or they fail and the
        // fallback returns the same value: the measurement cannot be moved by
        // which branch the gates take. The table is published at the cell
        // count, so the material mode's single fallback slot is its first row.
        let slots = self.grid.cell_count.max(1) as usize;
        let mut bytes = Vec::with_capacity(slots * GI_OUTPUT_SLOT_BYTES as usize);
        for _ in 0..slots {
            bytes.extend_from_slice(bytemuck::bytes_of(&[0.35_f32, 0.35, 0.35, 1.0]));
        }
        self.runtime
            .queue()
            .write_buffer(self.lighting.gi_output_buffer(), 0, &bytes);
    }

    /// Flips the two uniform words that select the mode. Two 16-byte writes, run
    /// before the timer starts.
    fn patch(&self, mode: Mode) {
        let params = self.lighting.bundle.current().params;
        let grid = self.grid;
        let gi = match mode {
            Mode::Material => [0, 0, 0, 0],
            Mode::Cell => [grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size],
        };
        let admitted = match mode {
            Mode::Material => 1,
            Mode::Cell => grid.cell_count,
        };
        self.runtime
            .queue()
            .write_buffer(params, GI_WORD_OFFSET, bytemuck::bytes_of(&gi));
        // The composite bounds the slot read by `counts.x`, and in a real cell
        // frame `counts.x` *is* the cell count.
        self.runtime
            .queue()
            .write_buffer(params, 0, bytemuck::bytes_of(&[admitted, 0, 0, 0]));
    }

    /// Paired wall-clock milliseconds: one material sample and one cell sample
    /// per tick, in the same process, over the same prepared frame.
    ///
    /// Each sample is one submission plus the `wait_idle` the production
    /// dispatch helper performs, so the number is a frame's worth of composite
    /// work and not a queue-fill measurement. Interleaving the two modes is what
    /// makes the difference trustworthy: the GPU's clock and the host's
    /// scheduling drift across a run by more than the effect being measured (two
    /// runs of the same shader in this harness differ by ~10% in absolute
    /// milliseconds), and a pair measured microseconds apart shares that drift.
    fn measure_paired(&self) -> Paired {
        self.prepare_frame();
        let dispatch = || {
            dispatch_lighting_test_composite(
                &self.lighting,
                &self.plan,
                &self.target,
                &self.runtime,
            )
        };
        // Warm the pipeline, the bind groups and the driver's submission path.
        for _ in 0..4 {
            self.patch(Mode::Material);
            dispatch();
            self.patch(Mode::Cell);
            dispatch();
        }
        let mut paired = Paired::default();
        for _ in 0..iterations() {
            self.patch(Mode::Material);
            let start = Instant::now();
            dispatch();
            paired.material.push(start.elapsed().as_secs_f64() * 1.0e3);

            self.patch(Mode::Cell);
            let start = Instant::now();
            dispatch();
            paired.cell.push(start.elapsed().as_secs_f64() * 1.0e3);
        }
        paired.delta = paired
            .cell
            .iter()
            .zip(&paired.material)
            .map(|(cell, material)| cell - material)
            .collect();
        paired
    }
}

/// The two modes' samples from one interleaved run, plus their per-tick
/// difference.
#[derive(Default)]
struct Paired {
    material: Vec<f64>,
    cell: Vec<f64>,
    delta: Vec<f64>,
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn percentile(samples: &[f64], percent: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * percent).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}

struct Row {
    fixture: String,
    extent: (u32, u32),
    cells: u32,
    cell_size: u32,
    material: f64,
    cell: f64,
    material_p95: f64,
    cell_p95: f64,
    /// Median of the per-tick differences, which is the drift-free form of
    /// "what the upsample adds".
    delta: f64,
}

fn measure_fixture(fixture: &Fixture, label: &str) -> Row {
    let paired = fixture.measure_paired();
    Row {
        fixture: label.to_owned(),
        extent: (fixture.width, fixture.height),
        cells: fixture.grid.cell_count,
        cell_size: fixture.grid.cell_size,
        material: median(&paired.material),
        cell: median(&paired.cell),
        material_p95: percentile(&paired.material, 0.95),
        cell_p95: percentile(&paired.cell, 0.95),
        delta: median(&paired.delta),
    }
}

#[test]
#[ignore = "wall-clock composite benchmark; run with PRISM_REQUIRE_GPU=1 --ignored --nocapture"]
fn physical_gpu_the_cell_upsample_costs_what_the_load_algebra_says() {
    let Some(flat) = Fixture::open(PERF_WIDTH, PERF_HEIGHT, Normals::Flat, true) else {
        return;
    };
    flat.fill();
    let chequered = Fixture::open(PERF_WIDTH, PERF_HEIGHT, Normals::Chequerboard, true)
        .expect("the second fixture shares the adapter the first opened");
    chequered.fill();

    // Price the constant per-submission host work the production dispatch
    // helper rebuilds (canonical material snapshot, execution tables, bind
    // groups) with the identical paired loop at an extent where the dispatch
    // itself is nothing.
    let calibration = Fixture::open(CALIBRATION_EDGE, CALIBRATION_EDGE, Normals::Flat, false)
        .expect("the calibration fixture shares the adapter the perf fixture opened");
    calibration.fill();

    let rows = vec![
        measure_fixture(&flat, "flat"),
        measure_fixture(&chequered, "chequered"),
        measure_fixture(&calibration, "setup"),
    ];

    eprintln!();
    eprintln!(
        "GI cell upsample cost: {} interleaved pairs per scene, one wait_idle per dispatch",
        iterations()
    );
    eprintln!(
        "{:<10} {:>10} {:>5} {:>11} {:>11} {:>11} {:>9}",
        "scene", "extent", "edge", "material ms", "cell ms", "delta ms", "delta %"
    );
    for row in &rows {
        eprintln!(
            "{:<10} {:>10} {:>5} {:>11.4} {:>11.4} {:>11.4} {:>8.2}%",
            row.fixture,
            format!("{}x{}", row.extent.0, row.extent.1),
            row.cell_size,
            row.material,
            row.cell,
            row.delta,
            row.delta / (row.material - rows[2].material) * 100.0
        );
    }
    eprintln!(
        "{:<10} {:>10} {:>5} {:>11} {:>11}",
        "", "", "", "p95 ms", "p95 ms"
    );
    for row in &rows {
        eprintln!(
            "{:<10} {:>10} {:>5} {:>11.4} {:>11.4}",
            row.fixture,
            format!("{}x{}", row.extent.0, row.extent.1),
            row.cell_size,
            row.material_p95,
            row.cell_p95
        );
    }
    let setup = rows[2].material;
    for row in &rows[..2] {
        eprintln!(
            "{}: setup-subtracted composite material {:.4} ms, cell {:.4} ms, +{:.4} ms (+{:.2}%)",
            row.fixture,
            row.material - setup,
            row.cell - setup,
            row.delta,
            row.delta / (row.material - setup) * 100.0
        );
    }
    eprintln!("per-pixel reads: material 1 storage; cell 24 texture + 5 storage = 29 (29x)");
    eprintln!();

    // The measurement exists to keep one claim honest: the cell route is not
    // free. If a future change made it cheaper than the material read, this
    // threshold is the line that has to move, deliberately.
    for row in &rows[..2] {
        assert!(
            row.delta > 0.0,
            "{}: the cell route measured cheaper than the material read ({} ms against {} ms              over {} pairs): the premise behind the opt-in default changed",
            row.fixture,
            row.cell,
            row.material,
            iterations()
        );
    }
}

/// The grid the cost claim is quoted against, pinned without a GPU.
///
/// 1080p spends the whole 65,536-ray trace budget on a 160x90 grid of 12-texel
/// cells: 14,400 cells at four rays each is 57,600 rays, inside the budget, and
/// one step finer (11-texel edges, 175x99 = 17,325 cells) is not. The composite
/// upsamples four of those cells per pixel, which is the 29-read figure this
/// file measures the cost of.
#[test]
fn the_1080p_grid_spends_its_trace_budget_on_14400_cells() {
    let grid = GiCellGrid::for_extent(PERF_WIDTH, PERF_HEIGHT);
    assert_eq!(grid.cells_x, 160);
    assert_eq!(grid.cells_y, 90);
    assert_eq!(grid.cell_size, 12);
    assert_eq!(grid.cell_count, 14_400);
    assert!(u64::from(grid.cell_count) * 4 <= 65_536);

    // One texel finer overshoots the ray budget: 175x99 = 17,325 cells at four
    // rays each is 69,300 rays, past the 65,536 budget that coarsened the grid.
    let width = PERF_WIDTH.div_ceil(11);
    let height = PERF_HEIGHT.div_ceil(11);
    assert!(
        u64::from(width) * u64::from(height) * 4 > 65_536,
        "an 11-texel grid must not fit the ray budget, or the edge would be 11"
    );

    // The calibration extent collapses to one-texel cells, so the fixture's
    // 8x8 setup measurement runs the same four-tap shader.
    let small = GiCellGrid::for_extent(CALIBRATION_EDGE, CALIBRATION_EDGE);
    assert_eq!(small.cell_size, 1);
    assert_eq!(small.cell_count, 64);
}
