//! Hardening for authored-count caps: resource-exhaustion inputs must be
//! rejected with a typed error (or clamped to an explicit cap) instead of
//! attempting an unbounded allocation.

use glam::Vec3;
use prism_physics_core::fluid::mac_grid::{MacGrid, MacGridError, MAX_CELLS};
use prism_physics_core::fracture::pattern::{clustered_count, scatter_impact, scatter_uniform};
use prism_physics_core::fracture::voronoi::shatter_box;
use prism_physics_core::fracture::{FractureConfig, FractureConfigError, MAX_FRACTURE_SEEDS};

fn config(seed_count: usize) -> FractureConfig {
    FractureConfig {
        seed_count,
        ..FractureConfig::default()
    }
}

/// Every dimension boundary: 0, 1, the cap, the cap plus one, `u32::MAX`, and
/// products that overflow the platform word. Nothing here may allocate, and
/// nothing here may panic.
#[test]
fn mac_grid_try_new_boundary_matrix() {
    // Accepted shapes.
    for (nx, ny, nz) in [(1, 1, 1), (2, 2, 2), (16, 16, 16), (1, 1, 64)] {
        let grid = MacGrid::try_new(nx, ny, nz, 0.1, Vec3::ZERO)
            .unwrap_or_else(|e| panic!("{nx}x{ny}x{nz} must be allocatable: {e}"));
        assert_eq!((grid.nx(), grid.ny(), grid.nz()), (nx, ny, nz));
    }

    // A zero extent is not a usable grid: the interpolation stencils clamp
    // against `extent - 1`, so it must be rejected rather than built.
    for (dims, axis) in [
        ((0usize, 2usize, 2usize), "x"),
        ((2, 0, 2), "y"),
        ((2, 2, 0), "z"),
    ] {
        assert_eq!(
            MacGrid::try_new(dims.0, dims.1, dims.2, 0.1, Vec3::ZERO),
            Err(MacGridError::ZeroDimension { axis })
        );
    }

    // One past the cap: the x-face count is `(MAX + 1) * 1 * 1 = MAX + 1`, and
    // face counts are validated in x-face order before anything is allocated.
    assert_eq!(
        MacGrid::try_new(MAX_CELLS, 1, 1, 0.1, Vec3::ZERO),
        Err(MacGridError::TooManyCells {
            cells: MAX_CELLS + 1,
            max: MAX_CELLS,
        })
    );

    // Products that overflow `usize` are caught by checked arithmetic.
    for dims in [
        (usize::MAX, usize::MAX, usize::MAX),
        (u32::MAX as usize, u32::MAX as usize, 2),
        (3, usize::MAX / 2, 3),
    ] {
        assert_eq!(
            MacGrid::try_new(dims.0, dims.1, dims.2, 0.1, Vec3::ZERO),
            Err(MacGridError::SizeOverflow),
            "{dims:?} must be reported as a size overflow"
        );
    }

    // Non-finite or non-positive spacing poisons every kernel that divides by
    // `dx`, so it is rejected up front.
    for dx in [0.0, -0.1, f32::NAN, f32::INFINITY] {
        assert!(
            matches!(
                MacGrid::try_new(2, 2, 2, dx, Vec3::ZERO),
                Err(MacGridError::InvalidSpacing { .. })
            ),
            "dx = {dx} must be rejected"
        );
    }

    // The total constructor must survive the same inputs and still return a
    // grid whose sampling kernels are safe to call.
    for dims in [
        (0usize, 0usize, 0usize),
        (MAX_CELLS, 1, 1),
        (usize::MAX, usize::MAX, usize::MAX),
    ] {
        let mut grid = MacGrid::new(dims.0, dims.1, dims.2, 0.1, Vec3::ZERO);
        assert!(grid.nx() > 0 && grid.ny() > 0 && grid.nz() > 0);
        let velocity = grid.sample_velocity(Vec3::new(1.0, 2.0, 3.0));
        assert!(velocity.is_finite());
        grid.scatter_velocity(Vec3::new(0.5, 0.5, 0.5), Vec3::X);
        assert!(grid.sample_velocity(Vec3::ZERO).is_finite());
        let grid = MacGrid::new(2, 2, 2, f32::NAN, Vec3::ZERO);
        assert!(grid.sample_velocity(Vec3::ZERO).is_finite());
        assert!(grid.dx().is_finite() && grid.dx() > 0.0);
    }
}

/// `seed_count` is authored (and serialized) data that drives a quadratic
/// decomposition, so it is capped. `validate` rejects an over-cap request while
/// the infallible scatters clamp to the same cap instead of allocating from the
/// requested count.
#[test]
fn fracture_seed_count_is_capped_and_clamped() {
    assert_eq!(config(MAX_FRACTURE_SEEDS).validate(), Ok(()));
    for count in [MAX_FRACTURE_SEEDS + 1, u32::MAX as usize, usize::MAX] {
        assert_eq!(
            config(count).validate(),
            Err(FractureConfigError::TooManySeeds {
                count,
                max: MAX_FRACTURE_SEEDS,
            })
        );
    }

    for count in [usize::MAX, MAX_FRACTURE_SEEDS + 1] {
        let cfg = config(count);
        let sites = scatter_uniform(Vec3::ZERO, Vec3::splat(4.0), &cfg);
        assert_eq!(sites.len(), MAX_FRACTURE_SEEDS);
        assert!(sites.iter().all(|s| s.is_finite()));
        let sites = scatter_impact(Vec3::ZERO, Vec3::splat(4.0), Vec3::ONE, &cfg);
        assert_eq!(sites.len(), MAX_FRACTURE_SEEDS);
        assert!(clustered_count(&cfg) <= MAX_FRACTURE_SEEDS);
    }

    // Below the cap the count is honoured exactly, so the clamp is not hiding a
    // mismatch between the config and the scattered pattern.
    for count in [0usize, 1, 5, 64] {
        let cfg = config(count);
        assert_eq!(scatter_uniform(Vec3::ZERO, Vec3::splat(4.0), &cfg).len(), count);
        assert_eq!(
            scatter_impact(Vec3::ZERO, Vec3::splat(4.0), Vec3::ONE, &cfg).len(),
            count
        );
    }
}

/// Non-finite (and, for the strictly positive parameters, negative) authored
/// values are rejected by name so a caller can point at the offending field.
#[test]
fn fracture_validate_rejects_non_finite_parameters() {
    for param in ["impact_cluster_radius", "min_fragment_volume", "seed_jitter"] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let mut cfg = config(8);
            match param {
                "impact_cluster_radius" => cfg.impact_cluster_radius = value,
                "min_fragment_volume" => cfg.min_fragment_volume = value,
                _ => cfg.seed_jitter = value,
            }
            assert_eq!(
                cfg.validate(),
                Err(FractureConfigError::InvalidParameter { name: param }),
                "{param} = {value} must be rejected"
            );
        }
    }

    // The cluster fraction is a fraction: a negative value is clamped to zero
    // by `clustered_count`, but non-finite values are always rejected.
    let mut cfg = config(8);
    cfg.impact_cluster_fraction = -0.5;
    assert_eq!(cfg.validate(), Ok(()));
    assert_eq!(clustered_count(&cfg), 0);
    for value in [f32::NAN, f32::INFINITY] {
        cfg.impact_cluster_fraction = value;
        assert_eq!(
            cfg.validate(),
            Err(FractureConfigError::InvalidParameter {
                name: "impact_cluster_fraction"
            })
        );
        // The scatter must still be finite even with validation bypassed.
        assert!(cluster_fraction_is_sane(&cfg));
    }
}

fn cluster_fraction_is_sane(cfg: &FractureConfig) -> bool {
    scatter_impact(Vec3::ZERO, Vec3::splat(1.0), Vec3::ONE, cfg)
        .iter()
        .all(|s| s.is_finite())
}

/// Degenerate authored bounds must not produce NaN fragments: `shatter_box` is
/// a public entry point that takes bounds straight from a caller or a level
/// file, so it filters unusable sites instead of trusting them.
#[test]
fn shatter_box_survives_degenerate_bounds() {
    let cfg = config(8);
    let cases = [
        (Vec3::splat(f32::NAN), Vec3::splat(1.0)),
        (Vec3::ZERO, Vec3::splat(f32::NAN)),
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::INFINITY)),
        (Vec3::splat(1.0), Vec3::ZERO), // inverted min/max
        (Vec3::ZERO, Vec3::ZERO),       // zero-volume box
    ];
    for (min, max) in cases {
        let fragments = shatter_box(min, max, &cfg);
        for fragment in &fragments {
            assert!(
                fragment.volume().is_finite(),
                "volume {} from bounds {min:?}..{max:?}",
                fragment.volume()
            );
            assert!(fragment.centroid().is_finite());
            assert!(fragment.site().is_finite());
            assert!(fragment.cell().vertices().iter().all(|v| v.is_finite()));
        }
    }

    // A well-formed box still shatters into a non-empty, bounded set.
    let fragments = shatter_box(Vec3::splat(-1.0), Vec3::splat(1.0), &config(4));
    assert!(!fragments.is_empty());
    assert!(fragments.iter().all(|f| f.volume().is_finite()));
}
