//! End-to-end evidence: the streaming driver plans over a real
//! [`TerrainCollisionCellHost`] and publishes through [`PhysicsCellHostSink`].
//!
//! The unit suite drives the planner against test doubles. This suite proves the
//! same contracts end to end with real `PTCC` payloads produced by a real terrain
//! export: a cell that a frame queries is always complete, an evicted cell is gone
//! from the host, and two runs over one input sequence publish identically.

extern crate alloc;

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use prism_world_physics_cell_runtime::{
    CellCollisionPhase, CellPriority, CollisionLodRequirement, CollisionSide, FetchOutcome,
    PhysicsCellApplyReport, PhysicsCellBudget, PhysicsCellBudgetError, PhysicsCellDemand,
    PhysicsCellHostSink, PhysicsCellPlan, PhysicsCellPlanError, PhysicsCellSource,
    PhysicsCellStreaming, TerrainCollisionCellCodec, TerrainCollisionCellHost,
    TerrainCollisionCellSnapshot, TerrainCollisionMesh, TerrainCollisionPatch,
    TerrainCollisionQueryBudget, TerrainCollisionQueryError, TerrainCollisionResidencyBudget,
};
use prism_world_runtime::SceneHost;
use prism_world_stream::{AabbI64, CellManifest, DataLayerMask, GlobalPos, SectorId};
use prism_world_terrain::{
    export_collision, CollisionExportLimits, CollisionFormat, CubeFace, MorphWeight, RegionSurface,
    TileEdge, TileKey,
};

/// Returns the stable collision phase that matches a payload's own format.
///
/// A heightfield side owns a lattice and must back a patch payload; a
/// dual-contoured side owns no lattice and must back a soup payload.
fn stable_phase(patch: bool) -> Result<CellCollisionPhase, Box<dyn Error>> {
    let weight = MorphWeight::new(0, 1)?;
    let side = if patch {
        CollisionSide::heightfield(weight)?
    } else {
        CollisionSide::dual_contouring(weight)?
    };
    Ok(CellCollisionPhase::stable(side))
}

/// Test-only error type.
#[derive(Debug)]
struct TestError(&'static str);

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Error for TestError {}

/// Counts what actually reached the scene host.
#[derive(Default)]
struct Control {
    loads: AtomicUsize,
    evictions: AtomicUsize,
}

impl Control {
    /// Returns how many authoritative loads reached the scene host.
    fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }

    /// Returns how many authoritative evictions reached the scene host.
    fn evictions(&self) -> usize {
        self.evictions.load(Ordering::SeqCst)
    }
}

/// Scene host standing in for the world's authoritative storage.
struct Scene(Arc<Control>);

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

/// The collision host the driver publishes into.
type Host<'a> = TerrainCollisionCellHost<'a, Scene, TerrainCollisionCellCodec>;

/// A backend that serves the encoded payload of each cell exactly once per fetch.
struct CellSource {
    cells: Vec<(SectorId, Vec<u8>)>,
    fetches: usize,
    pending: bool,
}

impl CellSource {
    /// Serves the given cells.
    fn new(cells: Vec<(SectorId, Vec<u8>)>) -> Self {
        Self {
            cells,
            fetches: 0,
            pending: false,
        }
    }

    /// Makes every later fetch stay in flight instead of answering.
    fn set_pending(&mut self, pending: bool) {
        self.pending = pending;
    }

    /// Replaces the payload a sector serves, keeping the fixture addressable.
    fn replace(&mut self, sector: SectorId, payload: Vec<u8>) -> Result<(), TestError> {
        for (entry, stored) in &mut self.cells {
            if *entry == sector {
                *stored = payload;
                return Ok(());
            }
        }
        Err(TestError("the fixture has no payload for the sector"))
    }

    /// Returns the payload of one sector.
    fn payload(&self, sector: SectorId) -> Option<&Vec<u8>> {
        self.cells
            .iter()
            .find(|(entry, _)| *entry == sector)
            .map(|(_, payload)| payload)
    }

    /// Returns the payload length of one sector.
    fn bytes(&self, sector: SectorId) -> Result<usize, TestError> {
        self.payload(sector)
            .map(Vec::len)
            .ok_or(TestError("the fixture has no payload for the sector"))
    }
}

impl PhysicsCellSource for CellSource {
    type Error = TestError;

    fn fetch(
        &mut self,
        load: &prism_world_physics_cell_runtime::PhysicsCellLoad,
    ) -> Result<FetchOutcome, Self::Error> {
        self.fetches += 1;
        if self.pending {
            return Ok(FetchOutcome::Pending);
        }
        self.payload(load.sector)
            .map(|payload| FetchOutcome::Ready(payload.clone()))
            .ok_or(TestError("the backend has no payload for the sector"))
    }
}

/// Returns the first cell of the scenario.
fn cell_a() -> SectorId {
    SectorId::new(2, 3, 0, 0)
}

/// Returns the second cell of the scenario.
fn cell_b() -> SectorId {
    SectorId::new(2, 4, 0, 0)
}

/// Returns the third cell of the scenario.
fn cell_c() -> SectorId {
    SectorId::new(2, 5, 0, 0)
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

/// Returns the export limits used by the fixture.
fn export_limits() -> CollisionExportLimits {
    CollisionExportLimits::new(64, 64, 1 << 16, 1 << 16, 128.0)
}

/// Returns a `3 x 3` planar heightfield lattice over `[0, 1]^2`, `0.5 m` spacing.
fn plane_heightfield(level: u8) -> Result<RegionSurface, Box<dyn Error>> {
    let tile = TileKey::new(CubeFace::PositiveX, level, 0, 0)
        .map_err(|_| TestError("tile key is valid"))?;
    let side = (1_usize << u32::from(level)) + 1;
    let spacing = 0.5_f32;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for z in 0..side {
        for x in 0..side {
            positions.push([x as f32 * spacing, 0.25, z as f32 * spacing]);
            normals.push([0.0, 1.0, 0.0]);
        }
    }
    let mut indices = Vec::new();
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let base = (z * side + x) as u32;
            let step = side as u32;
            indices.extend_from_slice(&[base, base + step, base + 1]);
            indices.extend_from_slice(&[base + 1, base + step, base + step + 1]);
        }
    }
    Ok(
        RegionSurface::heightfield(tile, positions, normals, indices, TileEdge::South)
            .map_err(|_| TestError("heightfield surface is valid"))?,
    )
}

/// Encodes the collision payload of one cell through a real export.
fn payload(sector: SectorId) -> Result<Vec<u8>, Box<dyn Error>> {
    let surface = plane_heightfield(1)?;
    let collision = export_collision(
        &[surface],
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits(),
    )?;
    let mesh = TerrainCollisionMesh::from_export(&collision)?;
    let patch = mesh.patch().is_some();
    let snapshot = TerrainCollisionCellSnapshot::new(sector, 1, mesh, stable_phase(patch)?)?;
    Ok(TerrainCollisionCellCodec::default().encode(&snapshot)?)
}

/// Publishes one plan through the real host, with every manifest registered.
fn publish(
    driver: &mut PhysicsCellStreaming,
    plan: &PhysicsCellPlan,
    source: &mut CellSource,
    host: &mut Host<'_>,
) -> Result<PhysicsCellApplyReport, Box<dyn Error>> {
    let mut sink = PhysicsCellHostSink::new(host);
    for sector in [cell_a(), cell_b(), cell_c()] {
        sink.insert_manifest(manifest(sector)?);
    }
    Ok(driver.apply(plan, source, &mut sink)?)
}

/// What one full scenario run observed.
#[derive(Debug, Eq, PartialEq)]
struct Run {
    plans: Vec<PhysicsCellPlan>,
    revisions: Vec<(SectorId, u64)>,
    resident: (usize, usize, usize, usize),
    loads: usize,
    evictions: usize,
    fetches: usize,
}

/// Runs the scenario twice and returns both observations.
fn run() -> Result<Run, Box<dyn Error>> {
    let cells = Vec::from([
        (cell_a(), payload(cell_a())?),
        (cell_b(), payload(cell_b())?),
        (cell_c(), payload(cell_c())?),
    ]);
    let mut source = CellSource::new(cells);
    let (bytes_a, bytes_b, bytes_c) = (
        source.bytes(cell_a())?,
        source.bytes(cell_b())?,
        source.bytes(cell_c())?,
    );
    let budget = PhysicsCellBudget::new()
        .with_max_loads(4)
        .with_max_in_flight(4)
        .with_max_bytes(bytes_a + bytes_b)
        .with_max_evictions(2)
        .with_max_work(8);
    let mut driver = PhysicsCellStreaming::new(budget);
    let control = Arc::new(Control::default());
    let mut scene = Scene(Arc::clone(&control));
    let mut host: Host<'_> = TerrainCollisionCellHost::new(
        &mut scene,
        TerrainCollisionCellCodec::default(),
        TerrainCollisionResidencyBudget::new(4, 1 << 16, 1 << 12, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(64),
    );
    let mut plans = Vec::new();
    let mut revisions = Vec::new();

    // Frame 1: the observer stands in cell A and prefetches its neighbour.
    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::for_observer(
        cell_a(),
        cell_a(),
        1,
        bytes_a,
    ))?;
    driver.request(PhysicsCellDemand::for_observer(
        cell_b(),
        cell_a(),
        1,
        bytes_b,
    ))?;
    let plan = driver.plan()?;
    publish(&mut driver, &plan, &mut source, &mut host)?;
    for sector in [cell_a(), cell_b()] {
        revisions.push((sector, host.view(sector)?.revision()));
    }
    driver.end_frame()?;
    plans.push(plan);

    // Frame 2: the observer moved into cell B, so cell C enters and cell A leaves.
    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::for_observer(
        cell_b(),
        cell_b(),
        1,
        bytes_b,
    ))?;
    driver.request(PhysicsCellDemand::for_observer(
        cell_c(),
        cell_b(),
        1,
        bytes_c,
    ))?;
    let plan = driver.plan()?;
    assert_eq!(
        plan.evictions
            .iter()
            .map(|entry| entry.sector)
            .collect::<Vec<_>>(),
        vec![cell_a()],
        "the cell behind the observer makes room"
    );
    publish(&mut driver, &plan, &mut source, &mut host)?;
    for sector in [cell_b(), cell_c()] {
        revisions.push((sector, host.view(sector)?.revision()));
    }
    assert_eq!(
        host.view(cell_a()),
        Err(TerrainCollisionQueryError::Evicted { sector: cell_a() }),
        "the evicted cell is gone from the host, not half present"
    );
    driver.end_frame()?;
    plans.push(plan);

    // Frame 3: a frame with no demand publishes nothing and closes directly.
    driver.begin_frame(3)?;
    let report = driver.end_frame()?;
    assert_eq!(report.loads, 0);
    assert_eq!(report.resident_bytes, bytes_b + bytes_c);

    let resident = host.resident_usage();
    assert_eq!(resident.0, 2, "exactly the two near cells stay resident");
    let loads = control.loads();
    let evictions = control.evictions();
    drop(host);
    Ok(Run {
        plans,
        revisions,
        resident,
        loads,
        evictions,
        fetches: source.fetches,
    })
}

/// Every cell a frame queries is complete when the frame queries it.
#[test]
fn every_queried_cell_is_complete_in_the_frame_that_queries_it() -> Result<(), Box<dyn Error>> {
    let run = run()?;
    assert_eq!(
        run.revisions,
        Vec::from([(cell_a(), 1), (cell_b(), 1), (cell_b(), 1), (cell_c(), 1),]),
        "each queried cell answered from a fully published snapshot"
    );
    assert_eq!(
        run.loads, 3,
        "the host loaded A, B, and C exactly once each"
    );
    assert_eq!(run.evictions, 1, "only cell A was evicted from the host");
    assert_eq!(run.fetches, 3, "no payload was fetched twice");
    assert_eq!(run.plans[0].loads.len(), 2);
    assert_eq!(
        run.plans[1].loads.len(),
        1,
        "the resident cell was not reloaded"
    );
    assert_eq!(
        run.plans[1].loads[0].priority,
        CellPriority::Near,
        "the entering neighbour loads at near priority"
    );
    Ok(())
}

/// Two runs over one input sequence publish identically, field for field.
#[test]
fn two_runs_through_a_real_host_are_identical() -> Result<(), Box<dyn Error>> {
    let first = run()?;
    let second = run()?;
    assert_eq!(first, second, "the whole observable run is deterministic");
    assert_eq!(first.resident, second.resident);
    Ok(())
}

/// A refused budget republishes nothing: the host and the driver are unchanged.
#[test]
fn a_refused_budget_leaves_the_host_untouched() -> Result<(), Box<dyn Error>> {
    let cells = Vec::from([
        (cell_a(), payload(cell_a())?),
        (cell_c(), payload(cell_c())?),
    ]);
    let mut source = CellSource::new(cells);
    let bytes_a = source.bytes(cell_a())?;
    let bytes_c = source.bytes(cell_c())?;
    let control = Arc::new(Control::default());
    let mut scene = Scene(Arc::clone(&control));
    let mut host: Host<'_> = TerrainCollisionCellHost::new(
        &mut scene,
        TerrainCollisionCellCodec::default(),
        TerrainCollisionResidencyBudget::new(4, 1 << 16, 1 << 12, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(64),
    );
    let mut driver = PhysicsCellStreaming::new(
        PhysicsCellBudget::new()
            .with_max_loads(2)
            .with_max_in_flight(2)
            .with_max_bytes(1 << 16)
            .with_max_evictions(2)
            .with_max_work(8),
    );
    driver.begin_frame(1)?;
    driver.request(PhysicsCellDemand::for_observer(
        cell_a(),
        cell_a(),
        1,
        bytes_a,
    ))?;
    let plan = driver.plan()?;
    publish(&mut driver, &plan, &mut source, &mut host)?;
    driver.end_frame()?;
    let before = host.resident_usage();
    assert_eq!(before.0, 1);

    driver.set_budget(
        PhysicsCellBudget::new()
            .with_max_loads(0)
            .with_max_in_flight(2)
            .with_max_bytes(bytes_c)
            .with_max_evictions(2)
            .with_max_work(8),
    )?;
    driver.begin_frame(2)?;
    driver.request(PhysicsCellDemand::for_observer(
        cell_c(),
        cell_a(),
        1,
        bytes_c,
    ))?;
    let fingerprint = driver.fingerprint();
    assert_eq!(
        driver.plan(),
        Err(PhysicsCellPlanError::Budget(
            PhysicsCellBudgetError::Loads {
                required: 1,
                limit: 0,
            }
        )),
        "a load ceiling of zero refuses the frame instead of degrading silently"
    );
    assert_eq!(
        driver.fingerprint(),
        fingerprint,
        "the refused plan changed nothing"
    );
    assert_eq!(host.resident_usage(), before, "the host published nothing");
    assert_eq!(control.loads(), 1, "no extra load reached the scene host");
    Ok(())
}

/// Number of lattice vertices along one axis of a morph fixture.
const LOD_SIDE: usize = 3;

/// Returns the morph weight of one ladder rung in the streaming fixtures.
fn lod_weight(level: u32) -> Result<MorphWeight, Box<dyn Error>> {
    Ok(MorphWeight::new(level, 8)?)
}

/// Returns a stable heightfield phase on one ladder rung.
fn lod_phase(level: u32) -> Result<CellCollisionPhase, Box<dyn Error>> {
    Ok(CellCollisionPhase::stable(CollisionSide::heightfield(
        lod_weight(level)?,
    )?))
}

/// Returns a window that moves from `outgoing` to `target`.
fn lod_window(target: u32, outgoing: u32) -> Result<CellCollisionPhase, Box<dyn Error>> {
    Ok(CellCollisionPhase::transitioning(
        CollisionSide::heightfield(lod_weight(target)?)?,
        CollisionSide::heightfield(lod_weight(outgoing)?)?,
    )?)
}

/// Encodes a `3 x 3` heightfield payload for one cell, revision and phase.
fn lod_payload(
    sector: SectorId,
    revision: u64,
    phase: CellCollisionPhase,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let level = phase.target().level();
    let mut positions = Vec::new();
    let mut heights = Vec::new();
    for z in 0..LOD_SIDE {
        for x in 0..LOD_SIDE {
            let height = 1.0 + 0.125 * level as f32 + 0.1 * x as f32 - 0.05 * z as f32;
            positions.push([x as f32 * 0.5, height, z as f32 * 0.5]);
            heights.push(height);
        }
    }
    let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    let mut indices = Vec::new();
    for z in 0..LOD_SIDE - 1 {
        for x in 0..LOD_SIDE - 1 {
            let base = (z * LOD_SIDE + x) as u32;
            let step = LOD_SIDE as u32;
            indices.push([base, base + step, base + 1]);
            indices.push([base + 1, base + step, base + step + 1]);
        }
    }
    let patch = TerrainCollisionPatch::new([0.0, 0.0], [0.5, 0.5], 2, LOD_SIDE as u32, heights)?;
    let mesh = TerrainCollisionMesh::new(
        CollisionFormat::HeightfieldPatch,
        positions,
        normals,
        indices,
        Some(patch),
    )?;
    let snapshot = TerrainCollisionCellSnapshot::new(sector, revision, mesh, phase)?;
    Ok(TerrainCollisionCellCodec::default().encode(&snapshot)?)
}

/// A demanded LOD tier that is not resident yet is reported, never hidden.
#[test]
fn an_unready_lod_target_is_reported_as_degraded_instead_of_a_hole() -> Result<(), Box<dyn Error>> {
    let sector = cell_a();
    let first = lod_phase(0)?;
    let second = lod_window(5, 0)?;
    let third = lod_window(6, 5)?;
    let mut source = CellSource::new(Vec::from([(sector, lod_payload(sector, 1, first)?)]));
    let bytes = source.bytes(sector)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene(Arc::clone(&control));
    let mut host: Host<'_> = TerrainCollisionCellHost::new(
        &mut scene,
        TerrainCollisionCellCodec::default(),
        TerrainCollisionResidencyBudget::new(4, 1 << 16, 1 << 12, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(64),
    );
    let mut driver = PhysicsCellStreaming::new(
        PhysicsCellBudget::new()
            .with_max_loads(2)
            .with_max_in_flight(2)
            .with_max_bytes(2 * bytes)
            .with_max_evictions(2)
            .with_max_work(8),
    );

    driver.begin_frame(1)?;
    driver.request(
        PhysicsCellDemand::new(sector, CellPriority::Near, 0, bytes)
            .with_lod(CollisionLodRequirement::Exact(first)),
    )?;
    let plan = driver.plan()?;
    assert_eq!(plan.loads.len(), 1);
    assert_eq!(plan.loads[0].lod, CollisionLodRequirement::Exact(first));
    let report = publish(&mut driver, &plan, &mut source, &mut host)?;
    assert!(
        report.degraded.is_empty(),
        "an exact demand that is served is not degraded"
    );
    driver.end_frame()?;
    assert_eq!(host.phase(sector), Some(first));

    driver.begin_frame(2)?;
    driver.request(
        PhysicsCellDemand::new(sector, CellPriority::Near, 0, bytes)
            .with_lod(CollisionLodRequirement::Exact(second)),
    )?;
    let plan = driver.plan()?;
    assert_eq!(
        plan.loads.len(),
        1,
        "a different LOD tier reloads the cell even though the sector is resident"
    );
    assert_eq!(plan.loads[0].lod, CollisionLodRequirement::Exact(second));
    source.replace(sector, lod_payload(sector, 2, second)?)?;
    let report = publish(&mut driver, &plan, &mut source, &mut host)?;
    assert!(report.degraded.is_empty());
    assert_eq!(report.loaded.len(), 1);
    driver.end_frame()?;
    assert_eq!(host.phase(sector), Some(second));

    driver.begin_frame(3)?;
    driver.request(
        PhysicsCellDemand::new(sector, CellPriority::Near, 0, bytes)
            .with_lod(CollisionLodRequirement::Exact(third)),
    )?;
    let plan = driver.plan()?;
    assert_eq!(plan.loads.len(), 1, "the missing tier is demanded");
    source.set_pending(true);
    let report = publish(&mut driver, &plan, &mut source, &mut host)?;
    assert_eq!(report.loaded.len(), 0, "nothing was published");
    assert_eq!(
        report.pending.len(),
        1,
        "the target payload is still in flight"
    );
    assert_eq!(
        report.degraded.len(),
        1,
        "the frame answers with an explicit state"
    );
    assert_eq!(report.degraded[0].sector, sector);
    assert_eq!(report.degraded[0].wanted, third);
    assert_eq!(
        report.degraded[0].serving,
        Some(second),
        "the state names what is still answering"
    );
    driver.end_frame()?;
    assert!(driver.is_loading(sector), "the target stays in flight");
    assert_eq!(
        host.phase(sector),
        Some(second),
        "the outgoing tier keeps answering while the target is in flight"
    );
    assert_eq!(
        control.loads(),
        2,
        "the third payload never reached the scene"
    );
    assert_eq!(control.evictions(), 0, "the serving cell was never evicted");
    Ok(())
}

/// A reload that cannot fit is refused instead of evicting what it replaces.
#[test]
fn a_reload_that_cannot_fit_never_evicts_the_cell_it_replaces() -> Result<(), Box<dyn Error>> {
    let sector = cell_a();
    let first = lod_phase(0)?;
    let second = lod_window(5, 0)?;
    let mut source = CellSource::new(Vec::from([(sector, lod_payload(sector, 1, first)?)]));
    let bytes = source.bytes(sector)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene(Arc::clone(&control));
    let mut host: Host<'_> = TerrainCollisionCellHost::new(
        &mut scene,
        TerrainCollisionCellCodec::default(),
        TerrainCollisionResidencyBudget::new(4, 1 << 16, 1 << 12, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(64),
    );
    let mut driver = PhysicsCellStreaming::new(
        PhysicsCellBudget::new()
            .with_max_loads(2)
            .with_max_in_flight(2)
            .with_max_bytes(bytes)
            .with_max_evictions(2)
            .with_max_work(8),
    );
    driver.begin_frame(1)?;
    driver.request(
        PhysicsCellDemand::new(sector, CellPriority::Near, 0, bytes)
            .with_lod(CollisionLodRequirement::Exact(first)),
    )?;
    let plan = driver.plan()?;
    publish(&mut driver, &plan, &mut source, &mut host)?;
    driver.end_frame()?;
    let resident = host.resident_usage();
    assert_eq!(resident.0, 1);
    assert_eq!(driver.resident_bytes(), bytes);

    driver.begin_frame(2)?;
    driver.request(
        PhysicsCellDemand::new(sector, CellPriority::Near, 0, bytes)
            .with_lod(CollisionLodRequirement::Exact(second)),
    )?;
    let fingerprint = driver.fingerprint();
    assert_eq!(
        driver.plan(),
        Err(PhysicsCellPlanError::Budget(
            PhysicsCellBudgetError::Bytes {
                required: 2 * bytes,
                limit: bytes,
            }
        )),
        "the reload needs room for both tiers and says so instead of evicting"
    );
    assert_eq!(
        driver.fingerprint(),
        fingerprint,
        "the refused plan changed nothing"
    );
    assert_eq!(
        host.resident_usage(),
        resident,
        "the host published nothing"
    );
    assert_eq!(
        host.phase(sector),
        Some(first),
        "the old tier keeps answering"
    );
    assert_eq!(control.loads(), 1);
    assert_eq!(
        control.evictions(),
        0,
        "the cell was never evicted to make room"
    );
    Ok(())
}
