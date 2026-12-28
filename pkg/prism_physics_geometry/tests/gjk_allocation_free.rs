//! Allocation regression for the GJK distance query.
//!
//! `gjk_closest_points` runs once per candidate pair, per substep: at ten
//! thousand pairs and four substeps, a heap allocation per query is forty
//! thousand allocations per frame. The simplex and its barycentric reductions
//! are therefore fixed-size values, and this test fails if either regresses to
//! a `Vec`.

use glam::Vec3;
use prism_physics_geometry::{BoundingSphere, Obb, gjk_closest_points};

// Keep unsafe forwarding confined to this test crate. Per-thread counters that
// are only active inside the measured window exclude allocations made by
// parallel tests and the test harness itself.
#[allow(
    unsafe_code,
    reason = "GlobalAlloc requires unsafe forwarding to System"
)]
mod allocation_probe {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    thread_local! {
        /// `Some(count)` while a measurement window is active.
        static ACTIVE: Cell<Option<usize>> = const { Cell::new(None) };
    }

    fn count() {
        // TLS may already be unavailable while the thread is shutting down.
        let _ = ACTIVE.try_with(|active| {
            if let Some(count) = active.get() {
                active.set(Some(count.saturating_add(1)));
            }
        });
    }

    struct Probe;

    // SAFETY: Each operation forwards the caller's pointer/layout contract
    // unchanged to System; counter bookkeeping never accesses allocated data.
    unsafe impl GlobalAlloc for Probe {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count();
            // SAFETY: Guaranteed by the GlobalAlloc caller.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            count();
            // SAFETY: Guaranteed by the GlobalAlloc caller.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            count();
            // SAFETY: Guaranteed by the GlobalAlloc caller.
            unsafe { System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: Guaranteed by the GlobalAlloc caller.
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Probe = Probe;

    /// Runs `body` inside a measurement window and returns the allocation count
    /// it performed on this thread.
    pub fn allocations_during(body: impl FnOnce()) -> usize {
        ACTIVE.with(|active| active.set(Some(0)));
        body();
        ACTIVE.with(|active| active.replace(None).unwrap_or(0))
    }
}

use allocation_probe::allocations_during;

/// Runs `query` enough times to settle any lazily-initialised state, then
/// asserts the measured loop allocated nothing.
fn assert_query_is_allocation_free(query: impl Fn()) {
    for _ in 0..8 {
        query();
    }
    let allocations = allocations_during(|| {
        for _ in 0..64 {
            query();
        }
    });
    assert_eq!(
        allocations, 0,
        "GJK distance query allocated on the hot path"
    );
}

#[test]
fn separated_spheres_query_does_not_allocate() {
    let a = BoundingSphere::new(Vec3::ZERO, 1.0);
    let b = BoundingSphere::new(Vec3::new(5.0, 0.0, 0.0), 1.0);
    assert_query_is_allocation_free(|| {
        assert!(gjk_closest_points(&a, &b).is_some());
    });
}

#[test]
fn separated_boxes_query_does_not_allocate() {
    let a = Obb::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0), glam::Quat::IDENTITY);
    let b = Obb::new(
        Vec3::new(2.5, 0.1, -0.2),
        Vec3::new(1.0, 1.0, 1.0),
        glam::Quat::from_rotation_y(0.3),
    );
    assert_query_is_allocation_free(|| {
        assert!(gjk_closest_points(&a, &b).is_some());
    });
}

#[test]
fn overlapping_boxes_query_does_not_allocate() {
    let a = Obb::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0), glam::Quat::IDENTITY);
    let b = Obb::new(
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 1.0),
        glam::Quat::IDENTITY,
    );
    // Overlap exercises the tetrahedron reduction, the deepest branch.
    assert_query_is_allocation_free(|| {
        assert!(gjk_closest_points(&a, &b).is_none());
    });
}
