//! Evidence that collision cells carry and honour LOD morph state and
//! representation switch windows.
//!
//! Every case drives the real `PTCC` v2 codec and the real
//! [`TerrainCollisionCellHost`](prism_world_physics_cell_runtime::TerrainCollisionCellHost).
//! A display mirror host stands in for the display side, so the physics answer
//! is compared against an independently computed display height rather than
//! against itself:
//!
//! * `switch_windows_never_gap_over_one_hundred_switches` walks a morph ladder of
//!   eight rungs with a stride of three (coprime, so every switch is a real move
//!   and the cycle visits every rung) and checks `h_collision >= h_display` at
//!   four interior lattice points per switch, for one hundred switches.
//! * `window_residency_is_exactly_both_sides` pins the byte, transition byte and
//!   morph sample counts before, during and after a window.
//! * `outgoing_side_is_protected_while_the_target_is_in_flight` builds the
//!   counterexample the brief asks for: a budget that fits exactly one side must
//!   reject the transition instead of evicting first and loading second.
//! * `mapped_path_stays_zero_copy` reuses the repository's pointer-distance
//!   assertion on both sides of an open window.
//! * `every_phase_bit_flip_and_every_truncation_fails_closed` re-seals the CRC
//!   after each mutation, so a rejection can only come from a phase decision and
//!   never from the checksum.
//! * `two_passes_produce_identical_state` runs the same driver twice and compares
//!   every observable field.
//! * `every_budget_minus_one_rejects_and_publishes_nothing` shrinks each of the
//!   six residency dimensions by one and proves the host keeps its previous
//!   snapshot.

extern crate alloc;

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use prism_world_physics_cell_runtime::{
    CellCollisionPhase, CollisionSide, TerrainCollisionCellCodec, TerrainCollisionCellHost,
    TerrainCollisionCellHostError, TerrainCollisionCellSnapshot, TerrainCollisionCodecError,
    TerrainCollisionMesh, TerrainCollisionPatch, TerrainCollisionQueryBudget,
    TerrainCollisionResidencyBudget, TERRAIN_COLLISION_CHECKSUM_BYTES,
    TERRAIN_COLLISION_HEADER_BYTES,
};
use prism_world_runtime::SceneHost;
use prism_world_stream::{AabbI64, CellManifest, DataLayerMask, GlobalPos, SectorId};
use prism_world_terrain::{CollisionFormat, MorphWeight, SwitchAnswer};

/// Number of lattice cells along one patch axis.
const SEGMENTS: u32 = 2;

/// Number of lattice vertices along one patch axis.
const SIDE: usize = 3;

/// Logical bytes of one heightfield cell.
///
/// `9 vertices * 12 bytes * 2 streams + 8 triangles * 12 bytes + 9 heights * 4
/// bytes`; the same number the host charges, restated here so the byte evidence
/// is derived from the payload shape instead of from the host's own counter.
const LATTICE_BYTES: usize =
    SIDE * SIDE * 12 * 2 + (SIDE - 1) * (SIDE - 1) * 2 * 12 + SIDE * SIDE * 4;

/// Rungs on the morph ladder; the switch stride three is coprime with it.
const LADDER: u32 = 8;

/// Morph delta carried by every side; the whole ladder fits inside it.
const DELTA: u32 = 8;

/// Switches exercised by the no-gap evidence.
const SWITCHES: u32 = 100;

/// Interior lattice points queried on every switch.
const SAMPLES: [(f64, f64); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];

/// Test-only error type for helper conversions and for the scene host.
#[derive(Debug)]
struct TestError(&'static str);

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Error for TestError {}

/// Control surface shared with a [`Scene`], so a test can count what reached the
/// downstream scene while the adapter still exclusively borrows it.
#[derive(Default)]
struct Control {
    loads: AtomicUsize,
    evictions: AtomicUsize,
}

impl Control {
    /// Returns how many loads reached the scene.
    fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }

    /// Returns how many authoritative evictions reached the scene.
    fn evictions(&self) -> usize {
        self.evictions.load(Ordering::SeqCst)
    }
}

/// Downstream scene host that records what it was asked to do.
struct Scene(Arc<Control>);

impl Scene {
    /// Creates a scene sharing the given control surface.
    fn new(control: Arc<Control>) -> Self {
        Self(control)
    }
}

impl SceneHost for Scene {
    type Error = TestError;

    fn load_cell(&mut self, _: &CellManifest, _: &[u8]) -> Result<(), Self::Error> {
        self.0.loads.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn evict_cell(&mut self, _: SectorId) -> Result<(), Self::Error> {
        self.0.evictions.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

/// Returns the cell used by the switch evidence.
fn cell() -> SectorId {
    SectorId::new(0, 0, 0, 0)
}

/// Returns the manifest of a cell.
fn manifest(sector: SectorId) -> Result<CellManifest, TestError> {
    let bounds = AabbI64::new(GlobalPos::new(0, 0, 0), GlobalPos::new(16, 16, 16))
        .ok_or(TestError("bounds are ordered"))?;
    Ok(CellManifest {
        sector,
        bounds,
        scene_key: 1,
        content_version: 1,
        derived_hash: 1,
        io_bytes: 1,
        data_layers: DataLayerMask::EMPTY,
    })
}

/// Returns the codec with default limits.
fn codec() -> TerrainCollisionCellCodec {
    TerrainCollisionCellCodec::default()
}

/// Returns a query budget large enough for the whole switch evidence.
fn query_budget() -> TerrainCollisionQueryBudget {
    TerrainCollisionQueryBudget::new(65_536)
}

/// Returns a residency budget generous enough to admit any window.
fn residency() -> TerrainCollisionResidencyBudget {
    TerrainCollisionResidencyBudget::new(4, 4 * LATTICE_BYTES, 1_024, 1_024, LATTICE_BYTES, 32)
}

/// Returns the morph weight of a ladder rung.
fn weight(level: u32) -> Result<MorphWeight, Box<dyn Error>> {
    Ok(MorphWeight::new(level, DELTA)?)
}

/// Returns the heightfield side of a ladder rung.
fn heightfield(level: u32) -> Result<CollisionSide, Box<dyn Error>> {
    Ok(CollisionSide::heightfield(weight(level)?)?)
}

/// Returns a stable heightfield phase on a ladder rung.
fn stable(level: u32) -> Result<CellCollisionPhase, Box<dyn Error>> {
    Ok(CellCollisionPhase::stable(heightfield(level)?))
}

/// Returns a window that moves from `outgoing` to `target`.
fn window(target: u32, outgoing: u32) -> Result<CellCollisionPhase, Box<dyn Error>> {
    Ok(CellCollisionPhase::transitioning(
        heightfield(target)?,
        heightfield(outgoing)?,
    )?)
}

/// Returns the lattice height of a rung at a lattice vertex.
///
/// The rung offset is monotone in the rung number, so a coarser side is always
/// above a finer side and the display height of the finer side is never an upper
/// bound of the collision answer by accident.
fn lattice_height(level: u32, x: usize, z: usize) -> f32 {
    1.0 + 0.125 * level as f32 + 0.1 * x as f32 - 0.05 * z as f32
}

/// Returns the heightfield payload of one ladder rung.
fn lattice_mesh(level: u32) -> Result<TerrainCollisionMesh, Box<dyn Error>> {
    let mut positions = Vec::new();
    let mut heights = Vec::new();
    for z in 0..SIDE {
        for x in 0..SIDE {
            let height = lattice_height(level, x, z);
            positions.push([x as f32 * 0.5, height, z as f32 * 0.5]);
            heights.push(height);
        }
    }
    let normals = alloc::vec![[0.0, 1.0, 0.0]; positions.len()];
    let mut indices = Vec::new();
    for z in 0..SIDE - 1 {
        for x in 0..SIDE - 1 {
            let base = (z * SIDE + x) as u32;
            let step = SIDE as u32;
            indices.push([base, base + step, base + 1]);
            indices.push([base + 1, base + step, base + step + 1]);
        }
    }
    let patch = TerrainCollisionPatch::new([0.0, 0.0], [0.5, 0.5], SEGMENTS, SIDE as u32, heights)?;
    Ok(TerrainCollisionMesh::new(
        CollisionFormat::HeightfieldPatch,
        positions,
        normals,
        indices,
        Some(patch),
    )?)
}

/// Returns a stable snapshot of one ladder rung.
fn stable_snapshot(
    sector: SectorId,
    revision: u64,
    level: u32,
) -> Result<TerrainCollisionCellSnapshot, Box<dyn Error>> {
    Ok(TerrainCollisionCellSnapshot::new(
        sector,
        revision,
        lattice_mesh(level)?,
        stable(level)?,
    )?)
}

/// Returns a window snapshot that moves from `outgoing` to `target`.
fn window_snapshot(
    sector: SectorId,
    revision: u64,
    target: u32,
    outgoing: u32,
) -> Result<TerrainCollisionCellSnapshot, Box<dyn Error>> {
    Ok(TerrainCollisionCellSnapshot::new(
        sector,
        revision,
        lattice_mesh(target)?,
        window(target, outgoing)?,
    )?)
}

/// Returns the CRC-32/IEEE of a byte slice.
///
/// The codec's own variant is crate private, so a mutation that must be judged by
/// a phase check instead of by the checksum has to re-seal the frame here.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Recomputes the trailing checksum of a mutated frame.
fn reseal(payload: &mut [u8]) {
    let Some(body) = payload.len().checked_sub(TERRAIN_COLLISION_CHECKSUM_BYTES) else {
        return;
    };
    let Some(framed) = payload.get(..body) else {
        return;
    };
    let checksum = crc32(framed);
    if let Some(tail) = payload.get_mut(body..) {
        tail.copy_from_slice(&checksum.to_le_bytes());
    }
}

/// Labels the residency rejection that a host reported.
fn classify(
    error: &TerrainCollisionCellHostError<TerrainCollisionCodecError, TestError>,
) -> (&'static str, usize, usize) {
    match error {
        TerrainCollisionCellHostError::ResidentCellCapacityExceeded { required, capacity } => {
            ("cells", *required, *capacity)
        }
        TerrainCollisionCellHostError::ResidentByteBudgetExceeded { required, limit } => {
            ("bytes", *required, *limit)
        }
        TerrainCollisionCellHostError::ResidentTriangleBudgetExceeded { required, limit } => {
            ("triangles", *required, *limit)
        }
        TerrainCollisionCellHostError::ResidentVertexBudgetExceeded { required, limit } => {
            ("vertices", *required, *limit)
        }
        TerrainCollisionCellHostError::ResidentTransitionBudgetExceeded { required, limit } => {
            ("transition", *required, *limit)
        }
        TerrainCollisionCellHostError::ResidentMorphSampleBudgetExceeded { required, limit } => {
            ("morph", *required, *limit)
        }
        _ => ("other", 0, 0),
    }
}

/// Flips one bit of a frame and re-seals it.
fn flip(payload: &[u8], index: usize, bit: u32) -> Option<Vec<u8>> {
    let mut mutated = payload.to_vec();
    let byte = mutated.get_mut(index)?;
    *byte ^= 1_u8.checked_shl(bit)?;
    reseal(&mut mutated);
    Some(mutated)
}

/// Observable state of one host, used by the determinism evidence.
#[derive(Debug, PartialEq)]
struct Snapshot {
    usage: (usize, usize, usize, usize),
    transition_bytes: usize,
    morph_samples: usize,
    phase: Option<CellCollisionPhase>,
    heights: Vec<(Option<u32>, u32, Option<u32>, Option<u32>)>,
}

/// Collects the observable state of a host.
fn observe(
    host: &mut TerrainCollisionCellHost<'_, Scene, TerrainCollisionCellCodec>,
    sector: SectorId,
) -> Result<Snapshot, Box<dyn Error>> {
    let mut heights = Vec::new();
    for (x, z) in SAMPLES {
        let sample = host.height_at(sector, x, z)?;
        heights.push((
            sample.height.map(f32::to_bits),
            switch_tag(sample.answer),
            sample.target.map(f32::to_bits),
            sample.outgoing.map(f32::to_bits),
        ));
    }
    Ok(Snapshot {
        usage: host.resident_usage(),
        transition_bytes: host.transition_bytes(),
        morph_samples: host.morph_samples(),
        phase: host.phase(sector),
        heights,
    })
}

/// Returns a stable discriminant for a switch answer.
fn switch_tag(answer: SwitchAnswer) -> u32 {
    match answer {
        SwitchAnswer::Single => 0,
        SwitchAnswer::Both => 1,
        SwitchAnswer::Degraded => 2,
    }
}

/// Switches every window on one host pair and returns the observed counters.
///
/// The display mirror holds the side the display already committed, which is the
/// target side; the collision host holds the open window. The physics answer must
/// therefore dominate the display answer at every point, and it must equal the
/// supremum of the two sides rather than the target side alone.
fn run_switches(
    host: &mut TerrainCollisionCellHost<'_, Scene, TerrainCollisionCellCodec>,
    display: &mut TerrainCollisionCellHost<'_, Scene, TerrainCollisionCellCodec>,
) -> Result<(usize, usize, usize, usize), Box<dyn Error>> {
    let sector = cell();
    let mut queries = 0_usize;
    let mut failures = 0_usize;
    let mut violations = 0_usize;
    let mut needed = 0_usize;
    let mut from = 0_u32;
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, from)?)?,
    )?;
    for step in 0..SWITCHES {
        let target = (from + 3) % LADDER;
        let revision = u64::from(step) * 2 + 2;
        display.load_cell(
            &manifest(sector)?,
            &codec().encode(&stable_snapshot(sector, revision, target)?)?,
        )?;
        host.load_cell(
            &manifest(sector)?,
            &codec().encode(&window_snapshot(sector, revision + 1, target, from)?)?,
        )?;
        for (x, z) in SAMPLES {
            let display_sample = display.height_at(sector, x, z)?;
            let collision_sample = host.height_at(sector, x, z)?;
            queries += 2;
            if collision_sample.answer != SwitchAnswer::Both {
                failures += 1;
            }
            let Some(display_height) = display_sample.height else {
                failures += 1;
                continue;
            };
            let Some(collision_height) = collision_sample.height else {
                failures += 1;
                continue;
            };
            if collision_height < display_height {
                violations += 1;
            }
            match (collision_sample.target, collision_sample.outgoing) {
                (Some(target_height), Some(outgoing_height)) => {
                    let supremum = if target_height > outgoing_height {
                        target_height
                    } else {
                        outgoing_height
                    };
                    if supremum.to_bits() != collision_height.to_bits() {
                        violations += 1;
                    }
                    if outgoing_height > target_height {
                        needed += 1;
                    }
                }
                _ => failures += 1,
            }
        }
        let dropped = host.settle(sector)?;
        if dropped != Some(heightfield(from)?) {
            failures += 1;
        }
        for (x, z) in SAMPLES {
            let display_sample = display.height_at(sector, x, z)?;
            let collision_sample = host.height_at(sector, x, z)?;
            queries += 2;
            if collision_sample.answer != SwitchAnswer::Single {
                failures += 1;
            }
            if collision_sample.outgoing.is_some() {
                failures += 1;
            }
            if let (Some(settled), Some(display_height)) =
                (collision_sample.height, display_sample.height)
            {
                if settled.to_bits() != display_height.to_bits() {
                    violations += 1;
                }
            } else {
                failures += 1;
            }
        }
        from = target;
    }
    Ok((queries, failures, violations, needed))
}

/// One hundred switches, each a real move, never a gap.
#[test]
fn switch_windows_never_gap_over_one_hundred_switches() -> Result<(), Box<dyn Error>> {
    let display_control = Arc::new(Control::default());
    let mut display_scene = Scene::new(Arc::clone(&display_control));
    let mut display =
        TerrainCollisionCellHost::new(&mut display_scene, codec(), residency(), query_budget());
    let collision_control = Arc::new(Control::default());
    let mut collision_scene = Scene::new(Arc::clone(&collision_control));
    let mut collision =
        TerrainCollisionCellHost::new(&mut collision_scene, codec(), residency(), query_budget());
    let (queries, failures, violations, needed) = run_switches(&mut collision, &mut display)?;
    assert_eq!(
        queries,
        (SWITCHES as usize) * SAMPLES.len() * 4,
        "every point is queried once per side and per phase"
    );
    assert_eq!(
        failures, 0,
        "no switch may answer nothing, drop the outgoing side early or settle wrong"
    );
    assert_eq!(
        violations, 0,
        "h_collision must dominate h_display and must equal the supremum of both sides"
    );
    assert_eq!(needed, 148, "148 of 400 window points hold a strictly higher outgoing side, so the evidence is not vacuous");
    assert_eq!(display_control.loads(), SWITCHES as usize);
    assert_eq!(
        collision_control.loads(),
        SWITCHES as usize + 1,
        "one seed load plus one window per switch"
    );
    assert_eq!(
        collision_control.evictions(),
        0,
        "a window never evicts the side it is replacing"
    );
    Ok(())
}

/// The byte, transition byte and morph sample counts of a window.
#[test]
fn window_residency_is_exactly_both_sides() -> Result<(), Box<dyn Error>> {
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(&mut scene, codec(), residency(), query_budget());
    let sector = cell();
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
    )?;
    assert_eq!(host.resident_usage(), (1, SIDE * SIDE, 8, LATTICE_BYTES));
    assert_eq!(host.transition_bytes(), 0);
    assert_eq!(host.morph_samples(), SIDE * SIDE);

    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&window_snapshot(sector, 2, 5, 0)?)?,
    )?;
    assert_eq!(
        host.resident_usage(),
        (1, 2 * SIDE * SIDE, 16, 2 * LATTICE_BYTES),
        "during a window the resident bytes are exactly the sum of both sides"
    );
    assert_eq!(host.transition_bytes(), LATTICE_BYTES);
    assert_eq!(host.morph_samples(), 2 * SIDE * SIDE);
    assert!(host.resident_outgoing(sector).is_some());

    let dropped = host.settle(sector)?;
    assert_eq!(dropped, Some(heightfield(0)?));
    assert_eq!(
        host.resident_usage(),
        (1, SIDE * SIDE, 8, LATTICE_BYTES),
        "after the window only the target side stays resident"
    );
    assert_eq!(host.transition_bytes(), 0);
    assert_eq!(host.morph_samples(), SIDE * SIDE);
    assert!(host.resident_outgoing(sector).is_none());
    assert_eq!(
        host.settle(sector)?,
        None,
        "settling a settled cell is a no-op"
    );
    assert_eq!(control.loads(), 2);
    assert_eq!(control.evictions(), 0);
    Ok(())
}

/// A budget that fits exactly one side must refuse the window, not evict first.
#[test]
fn outgoing_side_is_protected_while_the_target_is_in_flight() -> Result<(), Box<dyn Error>> {
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let sector = cell();
    let one_side = TerrainCollisionResidencyBudget::new(
        4,
        LATTICE_BYTES,
        1_024,
        1_024,
        usize::MAX,
        usize::MAX,
    );
    let mut host = TerrainCollisionCellHost::new(&mut scene, codec(), one_side, query_budget());
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
    )?;
    let seeded = host.height_at(sector, 0.25, 0.25)?;
    let rejected = host.load_cell(
        &manifest(sector)?,
        &codec().encode(&window_snapshot(sector, 2, 5, 0)?)?,
    );
    let rejected = rejected
        .err()
        .ok_or(TestError("a window that does not fit is refused"))?;
    assert_eq!(
        classify(&rejected),
        ("bytes", 2 * LATTICE_BYTES, LATTICE_BYTES),
        "a window that does not fit must be refused explicitly"
    );
    assert_eq!(
        control.loads(),
        1,
        "the rejected payload never reaches the scene"
    );
    assert_eq!(
        control.evictions(),
        0,
        "the outgoing side is never evicted to make room"
    );
    assert_eq!(host.resident_usage(), (1, SIDE * SIDE, 8, LATTICE_BYTES));
    assert_eq!(host.phase(sector), Some(stable(0)?));
    assert!(host.resident_outgoing(sector).is_none());
    let still_serving = host.height_at(sector, 0.25, 0.25)?;
    assert_eq!(still_serving.answer, SwitchAnswer::Single);
    assert_eq!(
        still_serving.height.map(f32::to_bits),
        seeded.height.map(f32::to_bits),
        "the old geometry keeps answering while the target payload is in flight"
    );
    Ok(())
}

/// The mapped path keeps pointing straight at the resident streams.
#[test]
fn mapped_path_stays_zero_copy() -> Result<(), Box<dyn Error>> {
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(&mut scene, codec(), residency(), query_budget());
    let sector = cell();
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
    )?;
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&window_snapshot(sector, 2, 5, 0)?)?,
    )?;
    let target = host
        .resident(sector)
        .ok_or(TestError("the target side is resident"))?;
    let target_positions = target.mesh().positions().as_ptr();
    let target_normals = target.mesh().normals().as_ptr();
    let target_indices = target.mesh().indices().as_ptr();
    let target_heights = target.mesh().patch().map(|patch| patch.heights().as_ptr());
    let outgoing = host
        .resident_outgoing(sector)
        .ok_or(TestError("the outgoing side is resident"))?;
    let outgoing_positions = outgoing.mesh().positions().as_ptr();
    let outgoing_heights = outgoing
        .mesh()
        .patch()
        .map(|patch| patch.heights().as_ptr());

    let (target_view, outgoing_view) = host.views(sector)?;
    let outgoing_view = outgoing_view.ok_or(TestError("the outgoing view is exposed"))?;
    assert_eq!(target_view.positions().as_ptr(), target_positions);
    assert_eq!(target_view.normals().as_ptr(), target_normals);
    assert_eq!(target_view.indices().as_ptr(), target_indices);
    assert_eq!(
        target_view.patch().map(|patch| patch.heights().as_ptr()),
        target_heights
    );
    assert_eq!(outgoing_view.positions().as_ptr(), outgoing_positions);
    assert_eq!(
        outgoing_view.patch().map(|patch| patch.heights().as_ptr()),
        outgoing_heights
    );
    let distance =
        (target_view.positions().as_ptr() as isize - target_positions as isize).unsigned_abs();
    assert_eq!(
        distance, 0,
        "the view must not allocate a new position stream"
    );
    let distance =
        (outgoing_view.positions().as_ptr() as isize - outgoing_positions as isize).unsigned_abs();
    assert_eq!(
        distance, 0,
        "the outgoing view must not allocate a new position stream either"
    );
    Ok(())
}

/// Every bit of the phase block and every truncation is refused.
#[test]
fn every_phase_bit_flip_and_every_truncation_fails_closed() -> Result<(), Box<dyn Error>> {
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(&mut scene, codec(), residency(), query_budget());
    let sector = cell();
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
    )?;
    let payload = codec().encode(&window_snapshot(sector, 2, 5, 0)?)?;
    let mut resealed = payload.clone();
    reseal(&mut resealed);
    assert_eq!(
        resealed, payload,
        "the frame is already sealed, so the test checksum matches the codec"
    );
    host.load_cell(&manifest(sector)?, &resealed)?;
    assert_eq!(control.loads(), 2);

    let mut flips = 0_usize;
    let mut accepted = 0_usize;
    for index in TERRAIN_COLLISION_HEADER_BYTES - 32..TERRAIN_COLLISION_HEADER_BYTES {
        for bit in 0..8 {
            let mutated =
                flip(&payload, index, bit).ok_or(TestError("the frame is long enough"))?;
            flips += 1;
            let fresh_control = Arc::new(Control::default());
            let mut fresh_scene = Scene::new(Arc::clone(&fresh_control));
            let mut fresh = TerrainCollisionCellHost::new(
                &mut fresh_scene,
                codec(),
                residency(),
                query_budget(),
            );
            fresh.load_cell(
                &manifest(sector)?,
                &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
            )?;
            if fresh.load_cell(&manifest(sector)?, &mutated).is_ok() {
                accepted += 1;
            }
            assert_eq!(
                fresh_control.loads(),
                1,
                "a corrupt frame never reaches the scene"
            );
        }
    }
    assert_eq!(flips, 256, "the phase block is 32 bytes");
    assert_eq!(
        accepted, 0,
        "every single bit flip of the phase block is refused"
    );

    let mut truncations = 0_usize;
    for length in 0..payload.len() {
        truncations += 1;
        let truncated = payload
            .get(..length)
            .ok_or(TestError("the prefix exists"))?;
        let fresh_control = Arc::new(Control::default());
        let mut fresh_scene = Scene::new(Arc::clone(&fresh_control));
        let mut fresh =
            TerrainCollisionCellHost::new(&mut fresh_scene, codec(), residency(), query_budget());
        fresh.load_cell(
            &manifest(sector)?,
            &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
        )?;
        assert!(
            fresh.load_cell(&manifest(sector)?, truncated).is_err(),
            "length {length} must be refused"
        );
        assert_eq!(fresh_control.loads(), 1);
    }
    assert_eq!(truncations, payload.len());
    Ok(())
}

/// Two passes over the same input agree field by field.
#[test]
fn two_passes_produce_identical_state() -> Result<(), Box<dyn Error>> {
    let payload = codec().encode(&window_snapshot(cell(), 7, 5, 3)?)?;
    assert_eq!(payload, codec().encode(&window_snapshot(cell(), 7, 5, 3)?)?);

    let first_control = Arc::new(Control::default());
    let mut first_scene = Scene::new(Arc::clone(&first_control));
    let mut first =
        TerrainCollisionCellHost::new(&mut first_scene, codec(), residency(), query_budget());
    let second_control = Arc::new(Control::default());
    let mut second_scene = Scene::new(Arc::clone(&second_control));
    let mut second =
        TerrainCollisionCellHost::new(&mut second_scene, codec(), residency(), query_budget());
    for host in [&mut first, &mut second] {
        host.load_cell(
            &manifest(cell())?,
            &codec().encode(&stable_snapshot(cell(), 1, 3)?)?,
        )?;
        host.load_cell(&manifest(cell())?, &payload)?;
    }
    assert_eq!(observe(&mut first, cell())?, observe(&mut second, cell())?);
    assert_eq!(first.resident_usage(), second.resident_usage());
    assert_eq!(first.transition_bytes(), second.transition_bytes());
    assert_eq!(first.morph_samples(), second.morph_samples());
    assert_eq!(first_control.loads(), second_control.loads());
    let first_dropped = first.settle(cell())?;
    let second_dropped = second.settle(cell())?;
    assert_eq!(first_dropped, second_dropped);
    assert_eq!(observe(&mut first, cell())?, observe(&mut second, cell())?);
    Ok(())
}

/// Every residency dimension refuses at one below the fingerprint it admitted.
#[test]
fn every_budget_minus_one_rejects_and_publishes_nothing() -> Result<(), Box<dyn Error>> {
    let sector = cell();
    let payload = codec().encode(&window_snapshot(sector, 2, 5, 0)?)?;
    let admitted = TerrainCollisionResidencyBudget::new(
        1,
        2 * LATTICE_BYTES,
        16,
        2 * SIDE * SIDE,
        LATTICE_BYTES,
        2 * SIDE * SIDE,
    );
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(&mut scene, codec(), admitted, query_budget());
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
    )?;
    host.load_cell(&manifest(sector)?, &payload)?;
    assert_eq!(
        host.resident_usage(),
        (1, 2 * SIDE * SIDE, 16, 2 * LATTICE_BYTES)
    );
    assert_eq!(control.loads(), 2);

    // The cell dimension does not grow with a window, so it is measured on a
    // second sector: two cells need capacity two, and one below that is refused.
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(
        &mut scene,
        codec(),
        TerrainCollisionResidencyBudget::new(
            1,
            2 * LATTICE_BYTES,
            16,
            2 * SIDE * SIDE,
            LATTICE_BYTES,
            2 * SIDE * SIDE,
        ),
        query_budget(),
    );
    let other = SectorId::new(0, 1, 0, 0);
    host.load_cell(
        &manifest(sector)?,
        &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
    )?;
    let rejection = host
        .load_cell(
            &manifest(other)?,
            &codec().encode(&stable_snapshot(other, 1, 0)?)?,
        )
        .err()
        .ok_or(TestError("one below the admitted cell count is refused"))?;
    assert_eq!(
        classify(&rejection),
        ("cells", 2, 1),
        "one below the admitted cell count must be refused"
    );
    assert_eq!(control.loads(), 1);
    assert_eq!(host.resident_usage(), (1, SIDE * SIDE, 8, LATTICE_BYTES));

    let dims: [(TerrainCollisionResidencyBudget, &'static str, usize, usize); 5] = [
        (
            TerrainCollisionResidencyBudget::new(
                1,
                2 * LATTICE_BYTES - 1,
                16,
                2 * SIDE * SIDE,
                LATTICE_BYTES,
                2 * SIDE * SIDE,
            ),
            "bytes",
            2 * LATTICE_BYTES,
            2 * LATTICE_BYTES - 1,
        ),
        (
            TerrainCollisionResidencyBudget::new(
                1,
                2 * LATTICE_BYTES,
                15,
                2 * SIDE * SIDE,
                LATTICE_BYTES,
                2 * SIDE * SIDE,
            ),
            "triangles",
            16,
            15,
        ),
        (
            TerrainCollisionResidencyBudget::new(
                1,
                2 * LATTICE_BYTES,
                16,
                2 * SIDE * SIDE - 1,
                LATTICE_BYTES,
                2 * SIDE * SIDE,
            ),
            "vertices",
            2 * SIDE * SIDE,
            2 * SIDE * SIDE - 1,
        ),
        (
            TerrainCollisionResidencyBudget::new(
                1,
                2 * LATTICE_BYTES,
                16,
                2 * SIDE * SIDE,
                LATTICE_BYTES - 1,
                2 * SIDE * SIDE,
            ),
            "transition",
            LATTICE_BYTES,
            LATTICE_BYTES - 1,
        ),
        (
            TerrainCollisionResidencyBudget::new(
                1,
                2 * LATTICE_BYTES,
                16,
                2 * SIDE * SIDE,
                LATTICE_BYTES,
                2 * SIDE * SIDE - 1,
            ),
            "morph",
            2 * SIDE * SIDE,
            2 * SIDE * SIDE - 1,
        ),
    ];

    for (budget, label, required, limit) in dims {
        let control = Arc::new(Control::default());
        let mut scene = Scene::new(Arc::clone(&control));
        let mut host = TerrainCollisionCellHost::new(&mut scene, codec(), budget, query_budget());
        host.load_cell(
            &manifest(sector)?,
            &codec().encode(&stable_snapshot(sector, 1, 0)?)?,
        )?;
        let rejection = host
            .load_cell(&manifest(sector)?, &payload)
            .err()
            .ok_or(TestError("one below the admitted dimension is refused"))?;
        assert_eq!(
            classify(&rejection),
            (label, required, limit),
            "one below the admitted dimension must be refused"
        );
        assert_eq!(control.loads(), 1, "a refused transition publishes nothing");
        assert_eq!(control.evictions(), 0);
        assert_eq!(host.resident_usage(), (1, SIDE * SIDE, 8, LATTICE_BYTES));
        assert_eq!(host.phase(sector), Some(stable(0)?));
        assert!(host.resident_outgoing(sector).is_none());
        let sample = host.height_at(sector, 0.25, 0.25)?;
        assert_eq!(sample.answer, SwitchAnswer::Single);
        assert!(sample.height.is_some());
    }
    Ok(())
}
