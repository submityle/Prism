//! Cell lifecycle evidence for terrain-derived collision meshes.
//!
//! Every case drives the real `PTCC` codec and the real
//! [`TerrainCollisionCellHost`](prism_world_physics_cell_runtime::TerrainCollisionCellHost):
//! round trips compare every field bit for bit, the failure cases prove the
//! previous snapshot is untouched, and the malformed cases cover every
//! truncation length and every single-bit flip of a valid frame.

extern crate alloc;

use alloc::sync::Arc;
use core::error::Error;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use prism_world_physics_cell_runtime::{
    CellCollisionPhase, CollisionSide, TerrainCollisionCellCodec, TerrainCollisionCellHost,
    TerrainCollisionCellHostError, TerrainCollisionCellSnapshot, TerrainCollisionCodecError,
    TerrainCollisionCodecLimits, TerrainCollisionCodecResource, TerrainCollisionMesh,
    TerrainCollisionMeshError, TerrainCollisionPatch, TerrainCollisionQueryBudget,
    TerrainCollisionQueryError, TerrainCollisionResidencyBudget, TERRAIN_COLLISION_CHECKSUM_BYTES,
    TERRAIN_COLLISION_HEADER_BYTES,
};
use prism_world_runtime::SceneHost;
use prism_world_stream::{AabbI64, CellManifest, DataLayerMask, GlobalPos, SectorId};
use prism_world_terrain::{CollisionFormat, MorphWeight};

/// Test-only error type for helper conversions and for the scene host.
#[derive(Debug)]
struct TestError(&'static str);

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Error for TestError {}

/// Control surface shared with a [`Scene`], so a test can reject a transition
/// while the adapter still exclusively borrows the host.
#[derive(Default)]
struct Control {
    loads: AtomicUsize,
    evictions: AtomicUsize,
    reject_loads: AtomicUsize,
    reject_evictions: AtomicUsize,
}

impl Control {
    /// Returns how many loads reached the host.
    fn loads(&self) -> usize {
        self.loads.load(Ordering::SeqCst)
    }

    /// Returns how many authoritative evictions reached the host.
    fn evictions(&self) -> usize {
        self.evictions.load(Ordering::SeqCst)
    }

    /// Consumes one rejection permit, if any is armed.
    fn take(permits: &AtomicUsize) -> bool {
        permits
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |pending| {
                (pending > 0).then(|| pending - 1)
            })
            .is_ok()
    }
}

/// Downstream scene host that can be told to reject the next operations.
struct Scene(Arc<Control>);

impl Scene {
    /// Creates a host sharing the given control surface.
    fn new(control: Arc<Control>) -> Self {
        Self(control)
    }
}

impl SceneHost for Scene {
    type Error = TestError;

    fn load_cell(&mut self, _: &CellManifest, _: &[u8]) -> Result<(), Self::Error> {
        if Control::take(&self.0.reject_loads) {
            return Err(TestError("scene host rejected the cell"));
        }
        self.0.loads.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn evict_cell(&mut self, _: SectorId) -> Result<(), Self::Error> {
        if Control::take(&self.0.reject_evictions) {
            return Err(TestError("scene host rejected the eviction"));
        }
        self.0.evictions.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

/// Returns a distinct sector for a level and X coordinate.
fn sector(level: u8, x: i64) -> SectorId {
    SectorId::new(level, x, 0, 0)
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

/// Returns a two-triangle soup quad, shifted along X.
fn soup_mesh(offset: f32) -> Result<TerrainCollisionMesh, TerrainCollisionMeshError> {
    let positions = vec![
        [offset, 0.0, 0.0],
        [offset + 1.0, 0.0, 0.0],
        [offset + 1.0, 0.5, 1.0],
        [offset, 0.5, 1.0],
    ];
    let normals = vec![[0.0, 1.0, 0.0]; 4];
    let indices = vec![[0, 2, 1], [0, 3, 2]];
    TerrainCollisionMesh::new(
        CollisionFormat::TriangleSoup,
        positions,
        normals,
        indices,
        None,
    )
}

/// Returns a `3 x 3` lattice patch quad, `2 x 2` cells.
fn patch_mesh(offset: f32) -> Result<TerrainCollisionMesh, TerrainCollisionMeshError> {
    let side = 3_usize;
    let mut positions = Vec::new();
    let mut heights = Vec::new();
    for z in 0..side {
        for x in 0..side {
            let height = 0.25 * (x as f32) - 0.1 * (z as f32) + offset;
            positions.push([x as f32 * 0.5, height, z as f32 * 0.5]);
            heights.push(height);
        }
    }
    let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    let mut indices = Vec::new();
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let base = (z * side + x) as u32;
            let step = side as u32;
            indices.push([base, base + step, base + 1]);
            indices.push([base + 1, base + step, base + step + 1]);
        }
    }
    let patch = TerrainCollisionPatch::new([0.0, 0.0], [0.5, 0.5], 2, 3, heights)?;
    TerrainCollisionMesh::new(
        CollisionFormat::HeightfieldPatch,
        positions,
        normals,
        indices,
        Some(patch),
    )
}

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

/// Returns a soup snapshot for one cell and revision.
fn soup_snapshot(
    sector: SectorId,
    revision: u64,
    offset: f32,
) -> Result<TerrainCollisionCellSnapshot, Box<dyn Error>> {
    Ok(TerrainCollisionCellSnapshot::new(
        sector,
        revision,
        soup_mesh(offset)?,
        stable_phase(false)?,
    )?)
}

/// Returns a patch snapshot for one cell and revision.
fn patch_snapshot(
    sector: SectorId,
    revision: u64,
    offset: f32,
) -> Result<TerrainCollisionCellSnapshot, Box<dyn Error>> {
    Ok(TerrainCollisionCellSnapshot::new(
        sector,
        revision,
        patch_mesh(offset)?,
        stable_phase(true)?,
    )?)
}

/// Asserts two `f32` values are bit-identical, including signed zero and NaN.
fn assert_bits_eq(left: f32, right: f32) {
    assert_eq!(
        left.to_bits(),
        right.to_bits(),
        "expected bit-identical coordinates"
    );
}

/// Asserts every vertex stream of two meshes is bit-identical.
fn assert_mesh_bits(left: &TerrainCollisionMesh, right: &TerrainCollisionMesh) {
    assert_eq!(left.format(), right.format());
    assert_eq!(left.positions().len(), right.positions().len());
    assert_eq!(left.normals().len(), right.normals().len());
    assert_eq!(left.indices(), right.indices());
    for (a, b) in left.positions().iter().zip(right.positions()) {
        for axis in 0..3 {
            assert_bits_eq(a[axis], b[axis]);
        }
    }
    for (a, b) in left.normals().iter().zip(right.normals()) {
        for axis in 0..3 {
            assert_bits_eq(a[axis], b[axis]);
        }
    }
    assert_eq!(left.content_hash(), right.content_hash());
    assert_eq!(left.bounds(), right.bounds());
}

/// Both wire forms survive encode/decode field for field, including coordinates.
#[test]
fn soup_and_patch_round_trips_are_bit_exact() -> Result<(), Box<dyn Error>> {
    let sector = sector(3, -2);
    for snapshot in [
        soup_snapshot(sector, 41, 0.0)?,
        patch_snapshot(sector, 42, 0.125)?,
    ] {
        let manifest = manifest(sector)?;
        let frame = codec().encode(&snapshot)?;
        let decoded = codec().decode(&manifest, &frame)?;
        assert_eq!(decoded.sector(), snapshot.sector());
        assert_eq!(decoded.revision(), snapshot.revision());
        assert_eq!(decoded.format(), snapshot.format());
        assert_eq!(decoded.vertex_count(), snapshot.vertex_count());
        assert_eq!(decoded.triangle_count(), snapshot.triangle_count());
        assert_eq!(decoded.logical_bytes(), snapshot.logical_bytes());
        assert_mesh_bits(decoded.mesh(), snapshot.mesh());
        match (snapshot.mesh().patch(), decoded.mesh().patch()) {
            (Some(left), Some(right)) => {
                assert_eq!(left.segments(), right.segments());
                assert_eq!(left.side(), right.side());
                for axis in 0..2 {
                    assert_eq!(
                        left.origin()[axis].to_bits(),
                        right.origin()[axis].to_bits()
                    );
                    assert_eq!(
                        left.spacing()[axis].to_bits(),
                        right.spacing()[axis].to_bits()
                    );
                }
                assert_eq!(left.heights().len(), right.heights().len());
                for (a, b) in left.heights().iter().zip(right.heights()) {
                    assert_bits_eq(*a, *b);
                }
            }
            (None, None) => {}
            _ => return Err(Box::new(TestError("patch presence differs"))),
        }
    }
    Ok(())
}

/// The frame is a pure function of the snapshot.
#[test]
fn encoding_is_deterministic() -> Result<(), Box<dyn Error>> {
    let sector = sector(1, 5);
    let snapshot = patch_snapshot(sector, 7, 0.0)?;
    let first = codec().encode(&snapshot)?;
    let second = codec().encode(&snapshot)?;
    assert_eq!(first, second);
    assert_eq!(
        first.len(),
        TERRAIN_COLLISION_HEADER_BYTES
            + snapshot.logical_bytes()
            + TERRAIN_COLLISION_CHECKSUM_BYTES
    );
    Ok(())
}

/// A published view borrows the decoded storage instead of copying it.
#[test]
fn view_borrows_the_decoded_storage() -> Result<(), Box<dyn Error>> {
    let sector = sector(2, 9);
    let snapshot = patch_snapshot(sector, 3, 0.0)?;
    let manifest = manifest(sector)?;
    let payload = codec().encode(&snapshot)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(
        &mut scene,
        codec(),
        TerrainCollisionResidencyBudget::new(1, 1 << 16, 1 << 10, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(4),
    );
    host.load_cell(&manifest, &payload)?;
    let recorded = host
        .stats(sector)
        .ok_or(TestError("cell is resident"))?
        .bytes;
    let (position_ptr, normal_ptr, index_ptr, height_ptr, vertices, triangles) = {
        let resident = host.resident(sector).ok_or(TestError("cell is resident"))?;
        let heights = resident
            .mesh()
            .patch()
            .map(|patch| patch.heights().as_ptr());
        (
            resident.mesh().positions().as_ptr(),
            resident.mesh().normals().as_ptr(),
            resident.mesh().indices().as_ptr(),
            heights,
            resident.vertex_count(),
            resident.triangle_count(),
        )
    };
    let view = host.view(sector)?;
    assert_eq!(view.positions().as_ptr(), position_ptr);
    assert_eq!(view.normals().as_ptr(), normal_ptr);
    assert_eq!(view.indices().as_ptr(), index_ptr);
    assert_eq!(view.vertex_count(), vertices);
    assert_eq!(view.triangle_count(), triangles);
    let patch = view.patch().ok_or(TestError("patch is present"))?;
    assert_eq!(Some(patch.heights().as_ptr()), height_ptr);
    assert!(vertices * 12 + triangles * 12 + patch.heights().len() * 4 <= recorded);
    let distance = (view.positions().as_ptr() as isize - position_ptr as isize).unsigned_abs();
    assert_eq!(
        distance, 0,
        "the view must not allocate a new position stream"
    );
    let triangle = view
        .triangle(1)
        .ok_or(TestError("second triangle exists"))?;
    assert_eq!(triangle.len(), 3);
    Ok(())
}

/// A successful stage publishes the new snapshot and charges its usage once.
#[test]
fn successful_stage_publishes_and_bumps_revision() -> Result<(), Box<dyn Error>> {
    let sector = sector(4, 1);
    let manifest = manifest(sector)?;
    let first = soup_snapshot(sector, 10, 0.0)?;
    let second = soup_snapshot(sector, 11, 2.0)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    {
        let mut host = TerrainCollisionCellHost::new(
            &mut scene,
            codec(),
            TerrainCollisionResidencyBudget::new(
                2,
                1 << 16,
                1 << 10,
                1 << 12,
                usize::MAX,
                usize::MAX,
            ),
            TerrainCollisionQueryBudget::new(8),
        );
        host.load_cell(&manifest, &codec().encode(&first)?)?;
        let expected = first.logical_bytes();
        assert_eq!(
            host.resident_usage(),
            (1, first.vertex_count(), first.triangle_count(), expected)
        );
        host.load_cell(&manifest, &codec().encode(&second)?)?;
        let resident = host.resident(sector).ok_or(TestError("cell is resident"))?;
        assert_eq!(resident.revision(), 11);
        assert_eq!(resident.content_hash(), second.content_hash());
        assert_eq!(
            host.resident_usage(),
            (
                1,
                second.vertex_count(),
                second.triangle_count(),
                second.logical_bytes()
            )
        );
    }
    assert_eq!(control.loads(), 2);
    Ok(())
}

/// A downstream failure leaves the previous snapshot and usage untouched.
#[test]
fn host_failure_preserves_previous_snapshot() -> Result<(), Box<dyn Error>> {
    let sector = sector(5, 3);
    let manifest = manifest(sector)?;
    let first = soup_snapshot(sector, 20, 0.0)?;
    let second = soup_snapshot(sector, 21, 4.0)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(
        &mut scene,
        codec(),
        TerrainCollisionResidencyBudget::new(2, 1 << 16, 1 << 10, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(8),
    );
    host.load_cell(&manifest, &codec().encode(&first)?)?;
    let before = host
        .resident(sector)
        .ok_or(TestError("cell is resident"))?
        .stats();
    let usage_before = host.resident_usage();
    control.reject_loads.store(1, Ordering::SeqCst);
    let payload = codec().encode(&second)?;
    let error = host.load_cell(&manifest, &payload).err();
    match error {
        Some(TerrainCollisionCellHostError::Host(_)) => {}
        _ => return Err(Box::new(TestError("host failure must surface as Host"))),
    }
    let after = host
        .resident(sector)
        .ok_or(TestError("cell is still resident"))?
        .stats();
    assert_eq!(before, after);
    assert_eq!(after.revision, 20);
    assert_eq!(host.resident_usage(), usage_before);
    let view = host.view(sector)?;
    assert_eq!(view.revision(), 20);
    assert_bits_eq(view.positions()[0][0], 0.0);
    Ok(())
}

/// A same-cell reload that is not newer is refused before staging.
#[test]
fn stale_revision_is_rejected() -> Result<(), Box<dyn Error>> {
    let sector = sector(6, 0);
    let manifest = manifest(sector)?;
    let first = soup_snapshot(sector, 30, 0.0)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    {
        let mut host = TerrainCollisionCellHost::new(
            &mut scene,
            codec(),
            TerrainCollisionResidencyBudget::new(
                1,
                1 << 16,
                1 << 10,
                1 << 12,
                usize::MAX,
                usize::MAX,
            ),
            TerrainCollisionQueryBudget::new(4),
        );
        host.load_cell(&manifest, &codec().encode(&first)?)?;
        let again = soup_snapshot(sector, 30, 1.0)?;
        let error = host.load_cell(&manifest, &codec().encode(&again)?).err();
        match error {
            Some(TerrainCollisionCellHostError::StaleRevision { current, incoming }) => {
                assert_eq!((current, incoming), (30, 30));
            }
            _ => return Err(Box::new(TestError("equal revisions are stale"))),
        }
    }
    assert_eq!(control.loads(), 1);
    Ok(())
}

/// Evicting the derived snapshot frees only that cell's collision state.
#[test]
fn evict_derived_cell_frees_only_that_snapshot() -> Result<(), Box<dyn Error>> {
    let soup_cell = sector(7, 1);
    let patch_cell = sector(8, 2);
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(
        &mut scene,
        codec(),
        TerrainCollisionResidencyBudget::new(4, 1 << 16, 1 << 10, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(16),
    );
    host.load_cell(
        &manifest(soup_cell)?,
        &codec().encode(&soup_snapshot(soup_cell, 1, 0.0)?)?,
    )?;
    host.load_cell(
        &manifest(patch_cell)?,
        &codec().encode(&patch_snapshot(patch_cell, 1, 0.0)?)?,
    )?;
    let patch_hash = host
        .resident(patch_cell)
        .ok_or(TestError("patch cell is resident"))?
        .content_hash();
    assert!(host.evict_derived_cell(soup_cell)?);
    assert!(host.stats(soup_cell).is_none());
    match host.view(soup_cell).err() {
        Some(TerrainCollisionQueryError::Evicted { sector }) => assert_eq!(sector, soup_cell),
        _ => return Err(Box::new(TestError("evicted cell must be explicit"))),
    }
    let survivors = host.resident_usage();
    assert_eq!(
        (survivors.0, survivors.1 > 0, survivors.2 > 0),
        (1, true, true)
    );
    let patch = host
        .resident(patch_cell)
        .ok_or(TestError("patch cell survives"))?;
    assert_eq!(patch.content_hash(), patch_hash);
    assert!(patch.mesh().patch().is_some());
    assert!(!host.evict_derived_cell(SectorId::new(9, 0, 0, 0))?);
    assert_eq!(
        control.evictions(),
        0,
        "derived eviction must not reach the scene host"
    );
    Ok(())
}

/// Each of the four residency bounds rejects exactly one byte or item less.
#[test]
fn residency_budgets_reject_one_less() -> Result<(), Box<dyn Error>> {
    let cell = sector(10, 4);
    let manifest = manifest(cell)?;
    let snapshot = soup_snapshot(cell, 1, 0.0)?;
    let payload = codec().encode(&snapshot)?;
    let vertices = snapshot.vertex_count();
    let triangles = snapshot.triangle_count();
    let bytes = snapshot.logical_bytes();
    let exact =
        TerrainCollisionResidencyBudget::new(1, bytes, triangles, vertices, usize::MAX, usize::MAX);
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    {
        let mut host = TerrainCollisionCellHost::new(
            &mut scene,
            codec(),
            exact,
            TerrainCollisionQueryBudget::new(2),
        );
        host.load_cell(&manifest, &payload)?;
        assert_eq!(host.resident_usage(), (1, vertices, triangles, bytes));
    }
    let cases = [
        TerrainCollisionResidencyBudget::new(0, bytes, triangles, vertices, usize::MAX, usize::MAX),
        TerrainCollisionResidencyBudget::new(
            1,
            bytes - 1,
            triangles,
            vertices,
            usize::MAX,
            usize::MAX,
        ),
        TerrainCollisionResidencyBudget::new(
            1,
            bytes,
            triangles - 1,
            vertices,
            usize::MAX,
            usize::MAX,
        ),
        TerrainCollisionResidencyBudget::new(
            1,
            bytes,
            triangles,
            vertices - 1,
            usize::MAX,
            usize::MAX,
        ),
    ];
    for budget in cases {
        let control = Arc::new(Control::default());
        let mut scene = Scene::new(Arc::clone(&control));
        let mut host = TerrainCollisionCellHost::new(
            &mut scene,
            codec(),
            budget,
            TerrainCollisionQueryBudget::new(2),
        );
        let error = host.load_cell(&manifest, &payload).err();
        let refused = matches!(
            error,
            Some(
                TerrainCollisionCellHostError::ResidentCellCapacityExceeded { .. }
                    | TerrainCollisionCellHostError::ResidentVertexBudgetExceeded { .. }
                    | TerrainCollisionCellHostError::ResidentTriangleBudgetExceeded { .. }
                    | TerrainCollisionCellHostError::ResidentByteBudgetExceeded { .. }
            )
        );
        assert!(refused, "a one-less residency bound must be refused");
        assert_eq!(host.resident_usage(), (0, 0, 0, 0));
        assert!(host.stats(cell).is_none());
        assert_eq!(control.loads(), 0, "a refused stage publishes nothing");
    }
    Ok(())
}

/// Each of the four codec bounds rejects exactly one byte or item less.
#[test]
fn codec_limits_reject_one_less() -> Result<(), Box<dyn Error>> {
    let cell = sector(11, 6);
    let manifest = manifest(cell)?;
    let snapshot = patch_snapshot(cell, 1, 0.0)?;
    let payload = codec().encode(&snapshot)?;
    let body = snapshot.logical_bytes();
    let exact = TerrainCollisionCodecLimits::new(
        payload.len(),
        snapshot.vertex_count(),
        snapshot.triangle_count(),
        body,
    );
    TerrainCollisionCellCodec::new(exact).decode(&manifest, &payload)?;
    let cases = [
        (
            TerrainCollisionCodecLimits::new(
                payload.len() - 1,
                snapshot.vertex_count(),
                snapshot.triangle_count(),
                body,
            ),
            TerrainCollisionCodecResource::PayloadBytes,
        ),
        (
            TerrainCollisionCodecLimits::new(
                payload.len(),
                snapshot.vertex_count() - 1,
                snapshot.triangle_count(),
                body,
            ),
            TerrainCollisionCodecResource::Vertices,
        ),
        (
            TerrainCollisionCodecLimits::new(
                payload.len(),
                snapshot.vertex_count(),
                snapshot.triangle_count() - 1,
                body,
            ),
            TerrainCollisionCodecResource::Triangles,
        ),
        (
            TerrainCollisionCodecLimits::new(
                payload.len(),
                snapshot.vertex_count(),
                snapshot.triangle_count(),
                body - 1,
            ),
            TerrainCollisionCodecResource::DecodedBytes,
        ),
    ];
    for (limits, resource) in cases {
        match TerrainCollisionCellCodec::new(limits).decode(&manifest, &payload) {
            Err(TerrainCollisionCodecError::LimitExceeded {
                resource: found, ..
            }) => assert_eq!(found, resource),
            _ => return Err(Box::new(TestError("one-less codec limit must be refused"))),
        }
    }
    Ok(())
}

/// The query allowance is charged per borrow and can be reset.
#[test]
fn query_budget_exhausts_and_resets() -> Result<(), Box<dyn Error>> {
    let cell = sector(12, 8);
    let manifest = manifest(cell)?;
    let snapshot = soup_snapshot(cell, 1, 0.0)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(
        &mut scene,
        codec(),
        TerrainCollisionResidencyBudget::new(1, 1 << 16, 1 << 10, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(2),
    );
    host.load_cell(&manifest, &codec().encode(&snapshot)?)?;
    host.view(cell)?;
    host.terrain_triangles(cell)?;
    match host.view(cell).err() {
        Some(TerrainCollisionQueryError::BudgetExhausted { used, limit }) => {
            assert_eq!((used, limit), (2, 2));
        }
        _ => return Err(Box::new(TestError("the third query must be refused"))),
    }
    assert_eq!(host.queries_used(), 2);
    host.reset_query_allowance();
    host.view(cell)?;
    Ok(())
}

/// A payload encoded for another sector is refused before publishing.
#[test]
fn manifest_sector_mismatch_is_rejected() -> Result<(), Box<dyn Error>> {
    let encoded_cell = sector(13, 1);
    let claimed_cell = sector(13, 2);
    let snapshot = soup_snapshot(encoded_cell, 1, 0.0)?;
    let payload = codec().encode(&snapshot)?;
    let control = Arc::new(Control::default());
    let mut scene = Scene::new(Arc::clone(&control));
    let mut host = TerrainCollisionCellHost::new(
        &mut scene,
        codec(),
        TerrainCollisionResidencyBudget::new(2, 1 << 16, 1 << 10, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(4),
    );
    let error = host.load_cell(&manifest(claimed_cell)?, &payload).err();
    assert!(matches!(
        error,
        Some(TerrainCollisionCellHostError::Decoder(
            TerrainCollisionCodecError::ManifestSectorMismatch { .. }
        ))
    ));
    assert_eq!(host.resident_usage(), (0, 0, 0, 0));
    assert_eq!(control.loads(), 0);
    Ok(())
}

/// Every truncation length of a valid frame is an explicit error, never a panic.
#[test]
fn every_truncation_is_an_error() -> Result<(), Box<dyn Error>> {
    let cell = sector(14, 3);
    let manifest = manifest(cell)?;
    let payload = codec().encode(&patch_snapshot(cell, 5, 0.0)?)?;
    for length in 0..payload.len() {
        let Some(prefix) = payload.get(..length) else {
            return Err(Box::new(TestError("prefix is in bounds")));
        };
        assert!(
            codec().decode(&manifest, prefix).is_err(),
            "a frame truncated to {length} bytes must be refused"
        );
    }
    codec().decode(&manifest, &payload)?;
    Ok(())
}

/// Every single-bit flip of a valid frame is an explicit error, never a panic.
#[test]
fn every_single_bit_flip_is_an_error() -> Result<(), Box<dyn Error>> {
    let cell = sector(15, 7);
    let manifest = manifest(cell)?;
    let payload = codec().encode(&soup_snapshot(cell, 9, 0.0)?)?;
    let mut flipped = 0_u32;
    for byte in 0..payload.len() {
        for bit in 0..8 {
            let mut corrupted = payload.clone();
            let Some(slot) = corrupted.get_mut(byte) else {
                return Err(Box::new(TestError("byte is in bounds")));
            };
            *slot ^= 1 << bit;
            assert!(
                codec().decode(&manifest, &corrupted).is_err(),
                "flipping byte {byte} bit {bit} must be refused"
            );
            flipped += 1;
        }
    }
    assert_eq!(flipped as usize, payload.len() * 8);
    Ok(())
}

/// Malformed geometry is refused by the constructors before it is published.
#[test]
fn malformed_geometry_is_refused() -> Result<(), Box<dyn Error>> {
    let finite = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]];
    let normals = vec![[0.0_f32, 1.0, 0.0]; 3];
    let indices = vec![[0_u32, 1, 2]];
    let mut not_finite = finite.clone();
    not_finite[1][2] = f32::NAN;
    match TerrainCollisionMesh::new(
        CollisionFormat::TriangleSoup,
        not_finite,
        normals.clone(),
        indices.clone(),
        None,
    ) {
        Err(TerrainCollisionMeshError::NonFiniteCoordinate { .. }) => {}
        _ => return Err(Box::new(TestError("a NaN coordinate must be refused"))),
    }
    match TerrainCollisionMesh::new(
        CollisionFormat::TriangleSoup,
        finite.clone(),
        normals.clone(),
        vec![[0, 1, 9]],
        None,
    ) {
        Err(TerrainCollisionMeshError::IndexOutOfRange { index: 9, .. }) => {}
        _ => return Err(Box::new(TestError("an out-of-range index must be refused"))),
    }
    match TerrainCollisionMesh::new(
        CollisionFormat::TriangleSoup,
        finite.clone(),
        normals.clone(),
        indices,
        Some(TerrainCollisionPatch::new(
            [0.0, 0.0],
            [1.0, 1.0],
            1,
            2,
            vec![0.0; 4],
        )?),
    ) {
        Err(TerrainCollisionMeshError::FormatPatchMismatch { .. }) => {}
        _ => return Err(Box::new(TestError("a soup must not carry a patch"))),
    }
    match TerrainCollisionPatch::new([0.0, 0.0], [0.0, 1.0], 1, 2, vec![0.0; 4]) {
        Err(TerrainCollisionMeshError::PatchSpacingInvalid { axis: 0 }) => {}
        _ => return Err(Box::new(TestError("zero spacing must be refused"))),
    }
    match TerrainCollisionPatch::new([0.0, 0.0], [1.0, 1.0], 1, 2, vec![0.0; 3]) {
        Err(TerrainCollisionMeshError::PatchHeightCountMismatch { .. }) => {}
        _ => return Err(Box::new(TestError("a short lattice must be refused"))),
    }
    match TerrainCollisionMesh::new(CollisionFormat::TriangleSoup, finite, normals, vec![], None) {
        Err(TerrainCollisionMeshError::EmptyGeometry { .. }) => {}
        _ => return Err(Box::new(TestError("an empty mesh must be refused"))),
    }
    Ok(())
}
