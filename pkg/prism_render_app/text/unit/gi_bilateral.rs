// The GI screen-cell bilateral upsample, gated on real hardware.
//
// Two evidence levels, one file:
//
//  * D1 — `gi_bilateral_taps` / `gi_bilateral_weights` / `gi_bilateral_resolve`
//    are the CPU mirror of the composite's inlined upsample. They own the
//    arithmetic the shader runs: the 2x2 bilinear cell neighbourhood, the hard
//    tangent-plane/normal gates, the tangential cap, the covered-centre rule and
//    the fallback.
//  * D2 — the real Metal pipeline: the composite reads a published cell grid
//    through the target's own GBuffer and HDR attachments. The default frame
//    (`gi.z == 0`) is pinned to a bit-exact hash of every pixel it writes, so
//    "the cell route cannot move a default frame" is measured, not argued.
//
// The pre-P3 frames this file compares against were captured on the same
// fixture before the shader changed; the numbers are recorded next to the
// assertions that own them.

use super::{
    gi_bilateral_resolve, gi_bilateral_tangent_limit, gi_bilateral_taps, gi_bilateral_weights,
    GiBilateralTap, GiCellGrid, LightingGpuState, GI_BILATERAL_NORMAL_COS,
    GI_BILATERAL_PLANE_METRES, GI_BILATERAL_TANGENT_CELLS, GI_OUTPUT_SLOT_BYTES,
    LIGHTING_PARAMS_BYTES,
};
use crate::lighting::{ExtractedLightingInputs, LightingSurfaceInput};
use crate::target::RenderTarget;
use crate::tests::{
    dispatch_lighting_test_composite, require_gpu, write_lighting_test_gbuffer_pixel,
};
use prism_render_architecture::lighting::contract::{
    GiCandidateSource, LightingPlan, RecipeId, Tier,
};
use prism_render_driver::{Extent3d, ImageDataLayout, RenderQueue, TextureWrite};
use prism_render_driver_wgpu::WgpuInstance;
use prism_render_runtime::RenderRuntime;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 8;
const CELL_SIZE: u32 = 4;
const CELLS_X: u32 = 2;
const CELLS_Y: u32 = 2;
const CELL_COUNT: u32 = CELLS_X * CELLS_Y;
/// The `params.gi` word is the uniform's `counts, flags, stylized, gi, cull`
/// record's fourth `vec4`, i.e. the last-but-one.
const GI_WORD_OFFSET: u64 = LIGHTING_PARAMS_BYTES - 32;

fn grid() -> GiCellGrid {
    GiCellGrid {
        cells_x: CELLS_X,
        cells_y: CELLS_Y,
        cell_size: CELL_SIZE,
        cell_count: CELL_COUNT,
    }
}

/// The fixture's flat geometry: one hundredth of a metre per texel, so a cell
/// of four texels is four centimetres wide.
const TEXEL_METRES: f32 = 0.01;

fn tap(position: [f32; 3]) -> GiBilateralTap {
    GiBilateralTap {
        position,
        normal: [0.0, 0.0, 1.0],
        covered: true,
    }
}

/// A flat quad at `depth`: every tap on the same plane, so only the bilinear
/// fraction decides.
fn flat_taps(depth: f32) -> [GiBilateralTap; 4] {
    [tap([0.0, 0.0, depth]); 4]
}

// ---------------------------------------------------------------------------
// D1 — the pure filter
// ---------------------------------------------------------------------------

/// The shipped 45° normal, `(1, 0, 1)/sqrt(2)`, i.e. the outward normal of the
/// plane `x + z = 0`.
const SLOPE: [f32; 3] = [0.707_106_78, 0.0, 0.707_106_78];

/// A pixel at a cell centre reads exactly that cell.
///
/// `cell_size = 4` puts cell 0's centre on texel (2, 2); the bilinear fraction
/// there is 1/8 on both axes, and every tap is on the same plane, so the blend
/// must reproduce the centre cell's own value.
#[test]
fn a_pixel_at_a_cell_centre_reads_that_cell() {
    let grid = grid();
    let cells = gi_bilateral_taps([2, 2], grid);
    assert_eq!(cells, [0, 1, 2, 3], "the 2x2 neighbourhood of cell 0");
    let weights = gi_bilateral_weights(
        [2, 2],
        grid,
        [0.0, 0.0, -2.0],
        [0.0, 0.0, 1.0],
        0.0,
        flat_taps(-2.0),
    );
    assert!(
        (weights.iter().sum::<f32>() - 1.0).abs() <= 1.0e-6,
        "a flat plane normalizes to one: {weights:?}"
    );
    assert!(
        (weights[0] - 0.765_625).abs() <= 1.0e-6,
        "the centre tap carries (1-1/8)^2 = 0.765625, got {}",
        weights[0]
    );
    let resolved = gi_bilateral_resolve(weights, [[0.4, 0.4, 0.4]; 4]).expect("a weighted resolve");
    assert!(
        (resolved[0] - 0.4).abs() <= 1.0e-6,
        "a constant field is preserved"
    );
}

/// Border pixels clamp to the grid instead of addressing cells that do not
/// exist, and the clamped taps still form a partition of unity.
#[test]
fn border_pixels_clamp_to_the_grid() {
    let grid = grid();
    assert_eq!(
        gi_bilateral_taps([0, 0], grid),
        [0, 0, 0, 0],
        "the top-left pixel extrapolates outside the grid and clamps onto cell 0"
    );
    assert_eq!(gi_bilateral_taps([7, 7], grid), [3, 3, 3, 3]);
    assert_eq!(
        gi_bilateral_taps([4, 0], grid),
        [0, 1, 0, 1],
        "x crosses the cell column, y clamps onto the first row"
    );
    for pixel in [[0u32, 0u32], [3, 5], [7, 7]] {
        let weights = gi_bilateral_weights(
            pixel,
            grid,
            [0.0, 0.0, -2.0],
            [0.0, 0.0, 1.0],
            0.0,
            flat_taps(-2.0),
        );
        assert!(
            (weights.iter().sum::<f32>() - 1.0).abs() <= 1.0e-6,
            "pixel {pixel:?} still partitions unity: {weights:?}"
        );
    }
}

/// The gate is a distance to the receiver's own tangent plane, so a slope whose
/// neighbours sit far apart *along an axis* still blends.
///
/// This is the regression the plane distance exists for. On the 45° plane the
/// neighbour's centre is `0.24 m` away along `z` — almost five times the gate —
/// while lying exactly *on* the plane, so an axis test (`|Δz| <= 0.05`) rejects
/// it and every pixel of a slope falls back to its own cell, which is the
/// 14,400-square grid on precisely the geometry where the squares show worst.
#[test]
fn the_plane_gate_accepts_a_sloped_neighbour_an_axis_gate_would_reject() {
    let grid = grid();
    let neighbour: [f32; 3] = [0.24, 0.0, -0.24];
    assert!(
        neighbour[2].abs() > GI_BILATERAL_PLANE_METRES,
        "the fixture only means something while the axis difference alone is out of gate"
    );
    let mut taps = [GiBilateralTap {
        position: [0.0, 0.0, 0.0],
        normal: SLOPE,
        covered: true,
    }; 4];
    taps[1].position = neighbour;
    // One texel is 5 cm here: a cell of four texels is 20 cm of surface, and the
    // neighbour is one cell away, so the tangential cap (2.5 cells) admits it.
    let weights = gi_bilateral_weights([2, 2], grid, [0.0; 3], SLOPE, 0.05, taps);
    assert!(
        weights[1] > 0.0,
        "a coplanar neighbour 0.24 m away along z is the same surface: {weights:?}"
    );
    assert!(
        (weights.iter().sum::<f32>() - 1.0).abs() <= 1.0e-6,
        "and it still partitions unity: {weights:?}"
    );
}

/// A real step is out of the receiver's plane, so it is still refused: the gate
/// was not loosened to make slopes work.
#[test]
fn a_plane_step_beyond_five_centimetres_drops_the_neighbour() {
    let grid = grid();
    let mut taps = flat_taps(-2.0);
    taps[1] = tap([0.0, 0.0, -2.0 - GI_BILATERAL_PLANE_METRES - 0.001]);
    taps[3] = tap([0.0, 0.0, 2.0]);
    let weights = gi_bilateral_weights([2, 2], grid, [0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.0, taps);
    assert_eq!(
        weights[1], 0.0,
        "one millimetre past the gate is a different surface"
    );
    assert_eq!(weights[3], 0.0, "and so is a tap four metres away");
    assert!(
        weights[0] > 0.0 && weights[2] > 0.0,
        "the near taps survive"
    );
}

/// A neighbour exactly at the gate passes: the shipped comparison is `<=`.
#[test]
fn the_plane_gate_includes_exactly_five_centimetres() {
    let grid = grid();
    let mut taps = flat_taps(0.0);
    taps[1] = tap([0.0, 0.0, GI_BILATERAL_PLANE_METRES]);
    let weights = gi_bilateral_weights([2, 2], grid, [0.0; 3], [0.0, 0.0, 1.0], 0.0, taps);
    assert!(
        weights[1] > 0.0,
        "a plane distance of exactly 0.05 m is inside the gate, got {}",
        weights[1]
    );
}

/// Being in the plane is not enough: a coplanar surface further away than a
/// couple of cell widths is not the neighbour the bilinear weights were built
/// for (the same wall across a window hole, a shelf at the same height).
#[test]
fn the_tangential_cap_refuses_a_coplanar_neighbour_far_inside_the_plane() {
    let grid = grid();
    let mut taps = flat_taps(0.0);
    taps[1] = tap([0.5, 0.0, 0.0]);
    // One texel is 1 cm, so one cell is 4 cm and the cap is 10 cm: the tap is
    // coplanar (`plane == 0`) but five cells away *along* the surface.
    let refused = gi_bilateral_weights([2, 2], grid, [0.0; 3], [0.0, 0.0, 1.0], 0.01, taps);
    assert_eq!(refused[1], 0.0, "the cap is what refuses it: {refused:?}");
    assert!(refused[0] > 0.0 && refused[2] > 0.0, "its neighbours stay");
    // The same taps with a 10x texel: 0.5 m is inside 2.5 cells now, so the only
    // thing that changed is the cap that measures them.
    let admitted = gi_bilateral_weights([2, 2], grid, [0.0; 3], [0.0, 0.0, 1.0], 0.1, taps);
    assert!(
        admitted[1] > 0.0,
        "with a coarser texel the same tap is one cell away: {admitted:?}"
    );
}

/// An unmeasurable pixel scale (`0.0` from both G-buffer probes, or a non-finite
/// one) leaves the cap off instead of rejecting everything: a bound we could not
/// compute must not be the reason a pixel keeps its square.
#[test]
fn an_unmeasurable_pixel_scale_leaves_the_tangential_cap_off() {
    let grid = grid();
    let mut taps = flat_taps(0.0);
    taps[1] = tap([0.5, 0.0, 0.0]);
    for unusable in [0.0f32, f32::NAN, f32::INFINITY, -1.0] {
        let weights = gi_bilateral_weights([2, 2], grid, [0.0; 3], [0.0, 0.0, 1.0], unusable, taps);
        assert!(
            weights[1] > 0.0,
            "an unmeasurable scale ({unusable}) cannot cap anything: {weights:?}"
        );
    }
}

/// The cap is 2.5 cell widths, and it needs a usable scale on both inputs.
#[test]
fn the_tangential_cap_is_two_and_a_half_cells() {
    assert_eq!(GI_BILATERAL_TANGENT_CELLS, 2.5);
    let coarse = gi_bilateral_tangent_limit(4, 0.01).expect("a measurable scale");
    assert!(
        (coarse - 0.1).abs() <= 1.0e-6,
        "4 px x 1 cm x 2.5, got {coarse}"
    );
    assert_eq!(
        gi_bilateral_tangent_limit(0, 0.01),
        None,
        "no cell, no width"
    );
    assert_eq!(gi_bilateral_tangent_limit(4, 0.0), None);
    assert_eq!(gi_bilateral_tangent_limit(4, f32::NAN), None);
}

/// The normal gate is `dot >= cos(30°)`. A 40° bend is a different surface, a
/// 20° bend is the same one.
#[test]
fn the_normal_gate_separates_a_bent_surface_from_a_neighbouring_one() {
    let grid = grid();
    let bent = |degrees: f32| {
        let radians = degrees.to_radians();
        [radians.sin(), 0.0, radians.cos()]
    };
    let mut taps = flat_taps(0.0);
    taps[1].normal = bent(20.0);
    taps[3].normal = bent(40.0);
    let weights = gi_bilateral_weights([2, 2], grid, [0.0; 3], [0.0, 0.0, 1.0], 0.0, taps);
    assert!(weights[1] > 0.0, "a 20° bend is still the same surface");
    assert_eq!(weights[3], 0.0, "a 40° bend is not");
    assert!(
        GI_BILATERAL_NORMAL_COS <= 30.0_f32.to_radians().cos() + 1.0e-7,
        "the shipped cosine is cos(30°)"
    );
}

/// A cell whose centre sampled the background carries no weight: its radiance
/// was traced from empty space, so it is not this pixel's transport.
#[test]
fn an_uncovered_cell_contributes_nothing() {
    let grid = grid();
    let mut taps = flat_taps(-2.0);
    taps[1].covered = false;
    taps[2].covered = false;
    let weights = gi_bilateral_weights([2, 2], grid, [0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.0, taps);
    assert_eq!(weights[1], 0.0);
    assert_eq!(weights[2], 0.0);
    assert!(weights[0] > 0.0 && weights[3] > 0.0);
}

/// When every neighbour is gated out the resolve reports "no answer" so the
/// caller keeps the cell read it would have made without the upsample. It never
/// returns black.
#[test]
fn a_fully_gated_pixel_falls_back_instead_of_darkening() {
    let grid = grid();
    let mut taps = flat_taps(-2.0);
    for tap in &mut taps {
        tap.covered = false;
    }
    let weights = gi_bilateral_weights([2, 2], grid, [0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.0, taps);
    assert_eq!(weights, [0.0; 4]);
    assert_eq!(gi_bilateral_resolve(weights, [[0.4, 0.4, 0.4]; 4]), None);
}

/// A NaN G-buffer sample closes every gate instead of poisoning the sum.
#[test]
fn a_non_finite_pixel_has_no_neighbours_and_resolves_to_nan_free_weights() {
    let grid = grid();
    let weights = gi_bilateral_weights(
        [2, 2],
        grid,
        [f32::NAN, 0.0, -2.0],
        [0.0, 0.0, 1.0],
        0.0,
        flat_taps(-2.0),
    );
    assert_eq!(weights, [0.0; 4], "a NaN position cannot be gated");
    let weights = gi_bilateral_weights(
        [2, 2],
        grid,
        [0.0, 0.0, -2.0],
        [0.0, 0.0, 1.0],
        0.0,
        [tap([f32::NAN, 0.0, -2.0]); 4],
    );
    assert_eq!(weights, [0.0; 4], "a NaN neighbour cannot be gated either");
    // A NaN normal on a sloped pixel must not produce a plane distance either.
    let weights = gi_bilateral_weights(
        [2, 2],
        grid,
        [0.0; 3],
        [f32::NAN, 0.0, 1.0],
        0.0,
        flat_taps(0.0),
    );
    assert_eq!(weights, [0.0; 4], "a NaN normal closes the plane gate");
    assert_eq!(gi_bilateral_resolve([0.0; 4], [[f32::NAN; 3]; 4]), None);
}

/// A degenerate normal is not "up": it is a sample the composite cannot orient,
/// so it does not blend.
#[test]
fn a_degenerate_normal_does_not_blend() {
    let grid = grid();
    let weights =
        gi_bilateral_weights([2, 2], grid, [0.0; 3], [0.0, 0.0, 0.0], 0.0, flat_taps(0.0));
    assert_eq!(weights, [0.0; 4]);
}

/// The upsample is a weighted average, so it cannot invent energy: on a
/// two-value field the result stays inside the input range.
#[test]
fn the_resolve_never_leaves_the_input_range() {
    let weights = [0.5, 0.25, 0.125, 0.125];
    let radiances = [
        [0.1, 0.1, 0.1],
        [0.3, 0.3, 0.3],
        [0.1, 0.1, 0.1],
        [0.3, 0.3, 0.3],
    ];
    let resolved = gi_bilateral_resolve(weights, radiances).expect("a weighted resolve");
    for channel in resolved {
        assert!((0.1..=0.3).contains(&channel), "resolved {resolved:?}");
    }
}

// ---------------------------------------------------------------------------
// D2 — the real pipeline
// ---------------------------------------------------------------------------

struct Fixture {
    runtime: RenderRuntime<WgpuInstance>,
    target: RenderTarget,
    lighting: LightingGpuState<WgpuInstance>,
    plan: LightingPlan,
}

fn plan() -> LightingPlan {
    LightingPlan {
        tier: Tier::Balanced,
        // Both recipes set the execution flag word to 3, which is the one state
        // in which the composite reads `gi`. The candidate source stays disabled
        // so the fixture publishes the GI slots itself instead of tracing.
        recipes: vec![RecipeId::SpecializedDeterministic, RecipeId::WorldRestir],
        candidate_source: GiCandidateSource::Disabled,
        partition: Default::default(),
        budget: Default::default(),
        rejected: Vec::new(),
    }
}

/// Opens an 8x8 headless target over a physical adapter, or `None` on a machine
/// without one when `PRISM_REQUIRE_GPU` does not demand it.
fn gpu_fixture() -> Option<Fixture> {
    let extent = Extent3d::new_2d(WIDTH, HEIGHT);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but the GPU runtime failed: {error}"
            );
            eprintln!("SKIPPED gi bilateral: {error}");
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
        eprintln!("SKIPPED gi bilateral: non-hardware adapter");
        return None;
    }
    let target = RenderTarget::new(runtime.device(), extent);
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    Some(Fixture {
        runtime,
        target,
        lighting,
        plan: plan(),
    })
}

impl Fixture {
    /// Publishes one frame and returns the whole HDR attachment.
    ///
    /// The GBuffer is filled with one covered sample per listed pixel, then the
    /// frame is prepared (which is the step that owns the `params` uniform) and
    /// `params.gi`, `params.counts.x` and the four GI slots are overwritten
    /// afterwards. That ordering is what lets the fixture admit a cell grid
    /// without running a cell build: `target_pass` reads both back from the
    /// buffers, it does not republish them.
    ///
    /// `counts.x` moves with the admission word because the composite bounds the
    /// slot read by it (`slot < params.counts.x`), and in the real cell frame
    /// `counts.x` *is* the cell count.
    fn render(
        &self,
        admitted_cells: u32,
        pixels: &[(u32, u32, f32)],
        normals: &[(u32, u32, [f32; 3])],
        slots: &[[f32; 3]],
    ) -> Vec<[f32; 4]> {
        let positions: Vec<(u32, u32, [f32; 3])> = pixels
            .iter()
            .map(|&(x, y, z)| (x, y, [x as f32 * TEXEL_METRES, y as f32 * TEXEL_METRES, z]))
            .collect();
        self.render_with_positions(admitted_cells, &positions, normals, slots)
    }

    /// The same frame over explicit world positions, for the slanted cases whose
    /// per-texel step is not the flat `TEXEL_METRES`.
    fn render_with_positions(
        &self,
        admitted_cells: u32,
        positions: &[(u32, u32, [f32; 3])],
        normals: &[(u32, u32, [f32; 3])],
        slots: &[[f32; 3]],
    ) -> Vec<[f32; 4]> {
        let mut first = None;
        for &(x, y, position) in positions {
            let surface = write_lighting_test_gbuffer_pixel(
                self.runtime.queue(),
                &self.target,
                x,
                y,
                LightingSurfaceInput {
                    position,
                    normal: [0.0, 0.0, 1.0],
                    albedo: [1.0, 1.0, 1.0],
                    ambient: [0.0; 3],
                },
                1,
            );
            first.get_or_insert(surface);
        }
        // The tilted-normal cases run after the GBuffer writes, or the fixture
        // would overwrite the normals they set.
        for &(x, y, normal) in normals {
            self.write_normal(x, y, normal);
        }
        let inputs = ExtractedLightingInputs {
            surfaces: vec![first.unwrap_or_default()],
            // Material 1 (the fixture's surface id) maps to lighting slot 0, so
            // the identity pass admits these pixels and hands out their cell.
            surface_material_indices: vec![1],
            ..Default::default()
        };
        self.lighting
            .prepare(&self.plan, &inputs, 0, &self.runtime)
            .expect("the fixture frame prepares");
        let params = self.lighting.bundle.current().params;
        let gi = [CELLS_X, CELLS_Y, admitted_cells, CELL_SIZE];
        self.runtime
            .queue()
            .write_buffer(params, GI_WORD_OFFSET, bytemuck::bytes_of(&gi));
        self.runtime.queue().write_buffer(
            params,
            0,
            bytemuck::bytes_of(&[admitted_cells.max(1), 0, 0, 0]),
        );
        let mut bytes = Vec::with_capacity(slots.len() * GI_OUTPUT_SLOT_BYTES as usize);
        for slot in slots {
            bytes.extend_from_slice(bytemuck::bytes_of(&[slot[0], slot[1], slot[2], 1.0]));
        }
        self.runtime
            .queue()
            .write_buffer(self.lighting.gi_output_buffer(), 0, &bytes);
        dispatch_lighting_test_composite(&self.lighting, &self.plan, &self.target, &self.runtime);
        self.runtime
            .queue()
            .read_texture_rgba16f(self.target.texture(), WIDTH, HEIGHT)
            .expect("the HDR attachment is readable")
    }

    /// Overwrites one pixel's G-buffer normal with an arbitrary direction.
    ///
    /// `write_lighting_test_gbuffer_pixel` only accepts exact axis normals, and
    /// the normal gate is meaningless on an axis, so the tilted cases write the
    /// plane themselves. Alpha stays `1.0`, which is the coverage word.
    fn write_normal(&self, x: u32, y: u32, normal: [f32; 3]) {
        let mut bytes = Vec::with_capacity(8);
        for value in [normal[0], normal[1], normal[2], 1.0] {
            let bits = prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(value);
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        self.runtime.queue().write_texture(
            TextureWrite {
                texture: self.target.normal_texture(),
                mip_level: 0,
                origin: [x, y, 0],
                size: Extent3d::new_2d(1, 1),
            },
            &bytes,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(bytes.len() as u32),
                rows_per_image: Some(1),
            },
        );
    }

    /// What a pixel reads when every cell holds `value`.
    ///
    /// The composite's transport is a chain of scalings the fixture does not
    /// want to re-derive, so the "own cell, no neighbour" reference is measured
    /// on the same fixture instead of being computed. A gated frame must then
    /// match this number exactly, which is a stronger statement than matching a
    /// decimal approximation of it.
    fn own_cell_reference(&self, value: f32) -> f32 {
        let pixels: Vec<(u32, u32, f32)> = Fixture::all_pixels()
            .into_iter()
            .map(|(x, y)| (x, y, -2.0))
            .collect();
        let slots = [[value; 3]; CELL_COUNT as usize];
        let hdr = self.render(CELL_COUNT, &pixels, &[], &slots);
        Fixture::pixel(&hdr, 0, 0)[0]
    }

    fn pixel(hdr: &[[f32; 4]], x: u32, y: u32) -> [f32; 4] {
        hdr[(y * WIDTH + x) as usize]
    }

    fn all_pixels() -> Vec<(u32, u32)> {
        (0..HEIGHT)
            .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
            .collect()
    }
}

/// The HDR attachment is `Rgba16Float`, so every radiance it carries is the
/// binary16 nearest to the value the composite computed. `quantize` spells that
/// out instead of pasting decimal approximations of half floats.
fn quantize(value: f32) -> f32 {
    let bits = prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(value);
    prism_render_architecture::particle::half_float_f16::f16_bits_to_f32(bits)
}

/// FNV-1a over every bit a default frame writes: the fixture's own proof that
/// the cell route cannot move a frame that admits no cell.
///
/// Captured on the fixture *before* the upsample existed: 8011148701657395269.
const DEFAULT_FRAME_HASH: u64 = 8_011_148_701_657_395_269;

fn hash_frame(hdr: &[[f32; 4]]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for pixel in hdr {
        for channel in pixel {
            for byte in channel.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

/// The default frame (`gi.z == 0`) is bit-for-bit the frame the composite wrote
/// before the upsample existed.
///
/// The pixels are covered and the GI slots are populated, so the digest is a
/// live reading of the pre-existing `gi[slot]` path rather than a black
/// control: `gi.z == 0` must return the slot read unchanged, and every other
/// pixel of the attachment must stay at its cleared value.
#[test]
fn physical_gpu_default_frame_is_bit_identical_to_the_pre_p3_golden() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let pixels = [
        (0u32, 0u32, -2.0f32),
        (1, 1, -2.0),
        (6, 6, -2.0),
        (7, 0, -2.0),
    ];
    let slots = [
        [0.4, 0.2, 0.1],
        [0.05, 0.1, 0.2],
        [0.0, 0.0, 0.0],
        [0.25, 0.5, 0.75],
    ];
    let hdr = fixture.render(0, &pixels, &[], &slots);
    for &(x, y, _) in &pixels {
        let pixel = Fixture::pixel(&hdr, x, y);
        assert!(
            pixel[3] > 0.0,
            "the fixture shades covered pixels, ({x},{y}) is {pixel:?}"
        );
    }
    // The material route has one slot for every pixel, so the whole frame reads
    // slot 0 whatever the pixel.
    let expected = [quantize(0.4), quantize(0.2), quantize(0.1)];
    for &(x, y, _) in &pixels {
        let pixel = Fixture::pixel(&hdr, x, y);
        assert_eq!(
            [pixel[0], pixel[1], pixel[2]],
            expected,
            "({x},{y}) reads the material slot exactly: {pixel:?}"
        );
    }
    let digest = hash_frame(&hdr);
    assert_eq!(digest, DEFAULT_FRAME_HASH, "the default frame moved");
}

/// The defect the task names: two adjacent pixels inside one cell read one
/// constant, so the cell is a visible square.
///
/// Before the upsample this fixture produced
/// `[0.19995117 x4, 0.2199707 x4]` — a within-cell delta of exactly `0.0` and a
/// `0.02001953` cliff between x=3 and x=4 (the whole cell delta, one texel
/// wide). The gates below pin the two numbers the fix is about: the delta
/// inside a cell must now be non-zero, and no adjacent pair anywhere in the
/// frame may step more than a quarter of the cell delta, which is the slope a
/// linear ramp over four texels must have.
#[test]
fn physical_gpu_cell_frame_removes_the_cell_boundary() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let pixels: Vec<(u32, u32, f32)> = Fixture::all_pixels()
        .into_iter()
        .map(|(x, y)| (x, y, -2.0))
        .collect();
    // Neighbouring cells differ by 0.02, the scale of real GI variation.
    let slots = [
        [0.20, 0.20, 0.20],
        [0.22, 0.22, 0.22],
        [0.20, 0.20, 0.20],
        [0.22, 0.22, 0.22],
    ];
    let hdr = fixture.render(CELL_COUNT, &pixels, &[], &slots);
    let mut worst_inside = 0.0f32;
    let mut worst = 0.0f32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH - 1 {
            let left = Fixture::pixel(&hdr, x, y)[0];
            let right = Fixture::pixel(&hdr, x + 1, y)[0];
            let delta = (left - right).abs();
            if x / CELL_SIZE == (x + 1) / CELL_SIZE {
                worst_inside = worst_inside.max(delta);
            }
            worst = worst.max(delta);
        }
    }
    assert!(
        worst_inside > 0.0,
        "every pixel inside a cell still reads one constant: the upsample is not running"
    );
    // Four texels per cell means one texel moves the bilinear fraction by a
    // quarter, so a linear ramp steps by a quarter of the cell delta every
    // texel — inside a cell and across the boundary alike. The boundary is no
    // longer a special place.
    let delta = quantize(0.22) - quantize(0.20);
    let quarter = delta * 0.25;
    assert!(
        (worst_inside - quarter).abs() <= 5.0e-5,
        "inside a cell the frame ramps by a quarter of the cell delta ({quarter}), got {worst_inside}"
    );
    assert!(
        (worst - quarter).abs() <= 5.0e-5,
        "no adjacent pair steps more than a quarter of the cell delta ({quarter}), got {worst}"
    );
    // The ends of the grid are the cells' own values: interpolation moves the
    // interior, never the sample it interpolates between.
    for x in [0u32, 1] {
        assert_eq!(
            Fixture::pixel(&hdr, x, 0)[0],
            quantize(0.20),
            "the first cell keeps its own radiance"
        );
    }
    for x in [6u32, 7] {
        assert_eq!(
            Fixture::pixel(&hdr, x, 0)[0],
            quantize(0.22),
            "the last cell keeps its own radiance"
        );
    }
}

/// The slanted frame the plane distance exists for.
///
/// The whole frame lies on a real 45° plane — normals `(1,0,1)/sqrt(2)`, one
/// texel 6 cm along both `x` and `z`, so a single cell (four texels) spans
/// 0.24 m of `z`: almost five times the gate, on every cell, in both directions.
/// The axis gate the upsample shipped with refused every one of those neighbours
/// and the cells stayed flat squares; the plane distance admits them, so the
/// same ramp the flat frame shows must show up here.
#[test]
fn physical_gpu_a_forty_five_degree_plane_blends_instead_of_staying_square() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    // The fixture is only meaningful while one cell really is out of an axis
    // gate: `cell_size * step` must exceed the plane gate along `z`.
    let step = 0.06f32;
    assert!(
        step * CELL_SIZE as f32 > GI_BILATERAL_PLANE_METRES,
        "the slope has to exceed the gate along z or the axis gate would pass too"
    );
    let positions: Vec<(u32, u32, [f32; 3])> = Fixture::all_pixels()
        .into_iter()
        .map(|(x, y)| {
            let along = x as f32 * step;
            (x, y, [along, y as f32 * TEXEL_METRES, -3.0 - along])
        })
        .collect();
    // Every pixel is tilted the same way, so only the plane distance decides.
    let normals: Vec<(u32, u32, [f32; 3])> = Fixture::all_pixels()
        .into_iter()
        .map(|(x, y)| (x, y, SLOPE))
        .collect();
    let slots = [
        [0.20, 0.20, 0.20],
        [0.22, 0.22, 0.22],
        [0.20, 0.20, 0.20],
        [0.22, 0.22, 0.22],
    ];
    let hdr = fixture.render_with_positions(CELL_COUNT, &positions, &normals, &slots);
    let mut worst_inside = 0.0f32;
    let mut worst = 0.0f32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH - 1 {
            let left = Fixture::pixel(&hdr, x, y)[0];
            let right = Fixture::pixel(&hdr, x + 1, y)[0];
            let delta = (left - right).abs();
            if x / CELL_SIZE == (x + 1) / CELL_SIZE {
                worst_inside = worst_inside.max(delta);
            }
            worst = worst.max(delta);
        }
    }
    assert!(
        worst_inside > 0.0,
        "the slope is still one constant per cell: every neighbour was gated out"
    );
    let quarter = (quantize(0.22) - quantize(0.20)) * 0.25;
    assert!(
        (worst_inside - quarter).abs() <= 5.0e-5,
        "on the slope a texel still ramps by a quarter of the cell delta ({quarter}), got {worst_inside}"
    );
    assert!(
        (worst - quarter).abs() <= 5.0e-5,
        "and no adjacent pair steps more than that ({quarter}), got {worst}"
    );
    // Interpolation moves the interior only: the sample cells keep their values.
    for x in [0u32, 1] {
        assert_eq!(
            Fixture::pixel(&hdr, x, 0)[0],
            quantize(0.20),
            "the first cell keeps its value"
        );
    }
    for x in [6u32, 7] {
        assert_eq!(
            Fixture::pixel(&hdr, x, 0)[0],
            quantize(0.22),
            "the last cell keeps its value"
        );
    }
}

/// A depth step wider than the gate is a silhouette: nothing leaks across it.
///
/// Two flat halves 0.20 m apart (four times `GI_BILATERAL_PLANE_METRES`) with
/// cells that read `0.20` on the near side and `0.60` on the far side. Every
/// pixel must read its own side's value exactly: leakage would show up as a
/// near-side pixel above `0.20` or a far-side pixel below `0.60`.
#[test]
fn physical_gpu_depth_step_blocks_all_leakage() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let pixels: Vec<(u32, u32, f32)> = Fixture::all_pixels()
        .into_iter()
        .map(|(x, y)| (x, y, if x < CELL_SIZE { -2.0 } else { -2.2 }))
        .collect();
    let slots = [
        [0.20, 0.20, 0.20],
        [0.60, 0.60, 0.60],
        [0.20, 0.20, 0.20],
        [0.60, 0.60, 0.60],
    ];
    let near_reference = fixture.own_cell_reference(0.20);
    let far_reference = fixture.own_cell_reference(0.60);
    let hdr = fixture.render(CELL_COUNT, &pixels, &[], &slots);
    let mut worst_near = 0.0f32;
    let mut worst_far = 0.0f32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let value = Fixture::pixel(&hdr, x, y)[0];
            if x < CELL_SIZE {
                worst_near = worst_near.max((value - near_reference).abs());
            } else {
                worst_far = worst_far.max((value - far_reference).abs());
            }
        }
    }
    assert_eq!(
        worst_near, 0.0,
        "a near-side pixel must not see the far cell"
    );
    assert_eq!(
        worst_far, 0.0,
        "a far-side pixel must not see the near cells"
    );
}

/// The control for the gate above: the same two-cell layout on *one* plane does
/// blend, so the hard edge in the step fixture comes from the depth gate and not
/// from the upsample being switched off.
#[test]
fn physical_gpu_the_same_cells_blend_when_the_plane_agrees() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let pixels: Vec<(u32, u32, f32)> = Fixture::all_pixels()
        .into_iter()
        .map(|(x, y)| (x, y, -2.0))
        .collect();
    let slots = [
        [0.20, 0.20, 0.20],
        [0.60, 0.60, 0.60],
        [0.20, 0.20, 0.20],
        [0.60, 0.60, 0.60],
    ];
    let near_reference = fixture.own_cell_reference(0.20);
    let far_reference = fixture.own_cell_reference(0.60);
    let hdr = fixture.render(CELL_COUNT, &pixels, &[], &slots);
    // x=3 and x=4 straddle the boundary; on flat geometry each is a 5/8..3/8
    // and 3/8..5/8 mix of the two cells.
    let left = Fixture::pixel(&hdr, 3, 0)[0];
    let right = Fixture::pixel(&hdr, 4, 0)[0];
    assert!(
        (left - (0.625 * near_reference + 0.375 * far_reference)).abs() <= 2.0e-3,
        "x=3 blends the far cell in, got {left}"
    );
    assert!(
        (right - (0.375 * near_reference + 0.625 * far_reference)).abs() <= 2.0e-3,
        "x=4 blends the near cell in, got {right}"
    );
    assert!(
        right - left > 0.1,
        "the pair straddles the blend, got {left} and {right}"
    );
}

/// The normal gate on hardware: a neighbour 40 deg away is a different surface
/// and contributes nothing; the flat neighbour still blends.
#[test]
fn physical_gpu_normal_gate_blocks_a_folded_neighbour() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let pixels: Vec<(u32, u32, f32)> = Fixture::all_pixels()
        .into_iter()
        .map(|(x, y)| (x, y, -2.0))
        .collect();
    // The whole frame shares one plane, so only the normal can gate. The right
    // half is tilted 40 deg about Y: `dot == cos(40 deg) == 0.766` < cos(30 deg).
    let tilt = 40.0f32.to_radians();
    let folded: Vec<(u32, u32, [f32; 3])> = (0..HEIGHT)
        .flat_map(|y| (CELL_SIZE..WIDTH).map(move |x| (x, y)))
        .map(|(x, y)| (x, y, [tilt.sin(), 0.0, tilt.cos()]))
        .collect();
    let slots = [
        [0.20, 0.20, 0.20],
        [0.60, 0.60, 0.60],
        [0.20, 0.20, 0.20],
        [0.60, 0.60, 0.60],
    ];
    let near_reference = fixture.own_cell_reference(0.20);
    let far_reference = fixture.own_cell_reference(0.60);
    let hdr = fixture.render(CELL_COUNT, &pixels, &folded, &slots);
    for y in 0..HEIGHT {
        for x in CELL_SIZE..WIDTH {
            let value = Fixture::pixel(&hdr, x, y)[0];
            assert_eq!(
                value, far_reference,
                "({x},{y}) is on the folded side and must keep its own cell"
            );
        }
        for x in 0..CELL_SIZE {
            let value = Fixture::pixel(&hdr, x, y)[0];
            assert_eq!(
                value, near_reference,
                "({x},{y}) is on the flat side and must keep its own cell"
            );
        }
    }
}
