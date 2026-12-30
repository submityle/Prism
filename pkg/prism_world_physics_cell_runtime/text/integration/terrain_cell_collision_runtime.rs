//! End-to-end evidence: a real `export_collision` result crosses the `PTCC`
//! wire format into a cell host, and collision residency coexists with SDF
//! residency over one shared scene host.

extern crate alloc;

use alloc::sync::Arc;
use core::convert::Infallible;
use core::error::Error;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use prism_world_physics_bridge::{SdfPhysicsBridgeBudget, WorldSdfSnapshot, WorldSdfTransform};
use prism_world_physics_cell_runtime::{
    CellCollisionPhase, CollisionSide, SdfCellDecoder, SdfCellSnapshot, SdfPhysicsCellHost,
    SdfResidencyBudget, TerrainCollisionCellCodec, TerrainCollisionCellHost, TerrainCollisionMesh,
    TerrainCollisionQueryBudget, TerrainCollisionResidencyBudget,
};
use prism_world_residency::{BrickCoord, SparseSdfBrickGrid};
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

/// Control surface shared by every scene host wrapper.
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

/// One scene-host wrapper over the shared control surface each decorator owns.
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

/// Decoder that hands back one prepared SDF snapshot.
struct SdfDecoder(SdfCellSnapshot);

impl SdfCellDecoder for SdfDecoder {
    type Error = Infallible;

    fn decode(&mut self, _: &CellManifest, _: &[u8]) -> Result<SdfCellSnapshot, Self::Error> {
        Ok(self.0.clone())
    }
}

/// Returns a cell identity.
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

/// Returns the export limits used by the fixtures.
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
            let px = x as f32 * spacing;
            let pz = z as f32 * spacing;
            positions.push([px, 0.25, pz]);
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

/// Returns a `2 x 2` planar triangle soup over `[0, 2]^2`.
fn plane_soup(level: u8) -> Result<RegionSurface, Box<dyn Error>> {
    let tile = TileKey::new(CubeFace::PositiveX, level, 0, 0)
        .map_err(|_| TestError("tile key is valid"))?;
    let segments = 1_usize << u32::from(level);
    let side = segments + 1;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for z in 0..side {
        for x in 0..side {
            positions.push([x as f32, 0.0, z as f32]);
            normals.push([0.0, 1.0, 0.0]);
        }
    }
    let mut indices = Vec::new();
    for z in 0..segments {
        for x in 0..segments {
            let base = (z * side + x) as u32;
            let step = side as u32;
            indices.extend_from_slice(&[base, base + step, base + 1]);
            indices.extend_from_slice(&[base + 1, base + step, base + step + 1]);
        }
    }
    Ok(
        RegionSurface::dual_contouring(tile, positions, normals, indices)
            .map_err(|_| TestError("dual contouring surface is valid"))?,
    )
}

/// Asserts two coordinate streams are bit-identical.
fn assert_stream_bits(left: &[[f32; 3]], right: &[[f32; 3]]) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
        for axis in 0..3 {
            assert_eq!(
                a[axis].to_bits(),
                b[axis].to_bits(),
                "coordinate bits must survive the export and the wire"
            );
        }
    }
}

/// A real export survives the wire and answers physics through a borrowed view.
#[test]
fn exported_collision_meshes_publish_and_answer_queries() -> Result<(), Box<dyn Error>> {
    let cell = sector(2, 3);
    let manifest = manifest(cell)?;
    for (format, surface) in [
        (CollisionFormat::HeightfieldPatch, plane_heightfield(1)?),
        (CollisionFormat::TriangleSoup, plane_soup(1)?),
    ] {
        let collision = export_collision(&[surface], &[], format, export_limits())?;
        assert_eq!(collision.format(), format);
        assert_eq!(collision.vertex_count(), 9);
        assert_eq!(collision.triangle_count(), 8);
        assert_eq!(
            collision.patch().is_some(),
            format == CollisionFormat::HeightfieldPatch
        );
        let mesh = TerrainCollisionMesh::from_export(&collision)?;
        assert_eq!(mesh.bounds(), collision.bounds());
        assert_stream_bits(mesh.positions(), collision.positions());
        assert_eq!(mesh.indices(), collision.indices());
        let patch = mesh.patch().is_some();
        let snapshot = prism_world_physics_cell_runtime::TerrainCollisionCellSnapshot::new(
            cell,
            5,
            mesh,
            stable_phase(patch)?,
        )?;
        let payload = TerrainCollisionCellCodec::default().encode(&snapshot)?;
        let control = Arc::new(Control::default());
        let mut scene = Scene(Arc::clone(&control));
        let mut host = TerrainCollisionCellHost::new(
            &mut scene,
            TerrainCollisionCellCodec::default(),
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
        host.load_cell(&manifest, &payload)?;
        let triangles = host.terrain_triangles(cell)?;
        assert_eq!(triangles.indices(), collision.indices());
        assert_stream_bits(triangles.positions(), collision.positions());
        assert_eq!(triangles.triangle_count(), collision.triangle_count());
        let view = host.view(cell)?;
        assert_eq!(view.revision(), 5);
        assert_eq!(view.sector(), cell);
        match (collision.patch(), view.patch()) {
            (Some(exported), Some(viewed)) => {
                assert_eq!(exported.segments(), viewed.segments());
                assert_eq!(exported.side(), viewed.side());
                for axis in 0..2 {
                    assert_eq!(
                        exported.origin()[axis].to_bits(),
                        viewed.origin()[axis].to_bits()
                    );
                    assert_eq!(
                        exported.spacing()[axis].to_bits(),
                        viewed.spacing()[axis].to_bits()
                    );
                }
                for (a, b) in exported.heights().iter().zip(viewed.heights()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            (None, None) => {}
            _ => return Err(Box::new(TestError("patch presence must be preserved"))),
        }
        assert_eq!(control.loads(), 1);
    }
    Ok(())
}

/// SDF and collision residency coexist; neither eviction path disturbs the other.
#[test]
fn sdf_and_collision_residency_are_independent() -> Result<(), Box<dyn Error>> {
    let cell = sector(3, 4);
    let manifest = manifest(cell)?;
    let collision = export_collision(
        &[plane_heightfield(1)?],
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits(),
    )?;
    let mesh = TerrainCollisionMesh::from_export(&collision)?;
    let patch = mesh.patch().is_some();
    let snapshot = prism_world_physics_cell_runtime::TerrainCollisionCellSnapshot::new(
        cell,
        2,
        mesh,
        stable_phase(patch)?,
    )?;
    let payload = TerrainCollisionCellCodec::default().encode(&snapshot)?;
    let control = Arc::new(Control::default());
    let mut terrain_scene = Scene(Arc::clone(&control));
    let mut sdf_scene = Scene(Arc::clone(&control));
    let mut grid = SparseSdfBrickGrid::new(2, 1).map_err(|_| TestError("grid shape is valid"))?;
    grid.insert_brick(BrickCoord::new(0, 0, 0, 0), [1_i16; 8].to_vec())
        .map_err(|_| TestError("brick is admitted"))?;
    let transform =
        WorldSdfTransform::new([0; 3], 100, 10).map_err(|_| TestError("transform is valid"))?;
    let sdf_snapshot = SdfCellSnapshot::new(cell, WorldSdfSnapshot::new(transform, 9, grid));
    let mut sdf_host = SdfPhysicsCellHost::new(
        &mut sdf_scene,
        SdfDecoder(sdf_snapshot),
        SdfPhysicsBridgeBudget::new(1, 8, 80).map_err(|_| TestError("bridge budget"))?,
        SdfResidencyBudget::new(1, 1, 8, 80),
    );
    let mut terrain_host = TerrainCollisionCellHost::new(
        &mut terrain_scene,
        TerrainCollisionCellCodec::default(),
        TerrainCollisionResidencyBudget::new(1, 1 << 16, 1 << 10, 1 << 12, usize::MAX, usize::MAX),
        TerrainCollisionQueryBudget::new(8),
    );
    sdf_host.load_cell(&manifest, &[])?;
    terrain_host.load_cell(&manifest, &payload)?;
    assert_eq!(control.loads(), 2);
    assert!(sdf_host.resident(cell).is_some());
    assert!(terrain_host.resident(cell).is_some());
    let sdf_revision = sdf_host
        .resident(cell)
        .ok_or(TestError("sdf cell is resident"))?
        .revision();
    assert!(terrain_host.evict_derived_cell(cell)?);
    assert!(terrain_host.resident(cell).is_none());
    assert_eq!(
        control.evictions(),
        0,
        "derived eviction must not retire the authoritative cell"
    );
    let survivor = sdf_host
        .resident(cell)
        .ok_or(TestError("sdf residency is unaffected"))?;
    assert_eq!(survivor.revision(), sdf_revision);
    assert!(sdf_host.resident_usage().0 > 0);
    terrain_host.load_cell(&manifest, &payload)?;
    assert!(sdf_host.resident(cell).is_some());
    assert_eq!(control.evictions(), 0);
    Ok(())
}
